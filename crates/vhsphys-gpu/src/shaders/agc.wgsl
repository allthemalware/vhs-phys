// Feed-forward AGC via single-workgroup df32 initial mean reduction and
// 3-dispatch df32 1st-order affine prefix scan with zero f64 in WGSL.

const WG_SIZE: u32 = 256u;
const LOG2_WG: u32 = 8u;
const BLOCK_K: u32 = 8u;
const BLOCK_MASK: u32 = 7u;
const BLOCK_SHIFT: u32 = 3u;
// Pad per-thread rows by +1 so sequential LDS reads avoid 32-bank conflicts.
const TILE_STRIDE: u32 = 9u;
const WG_SPAN: u32 = 2048u;
// 256 * 9 floats = 9,216 bytes, well inside the 16,384-byte default LDS limit.
const SMEM_FLOATS: u32 = 2304u;
// Double-buffered SoA scan halves inside smem: bank 0 at [0..512), bank 1 at [512..1024).
const SCAN_BANK_STRIDE: u32 = 512u;
// Binary powers decay^(BLOCK_K * 2^p) covering lengths up to MAX_LEN = 2^22.
const NUM_DECAY_POWS: u32 = 19u;
// Matches std::f32::consts::FRAC_PI_2 used in vhsphys_core::electronics.
const FRAC_PI_2: f32 = 1.5707964;
// Floor preventing division by zero when the input envelope is silent.
const MIN_ENV_DENOM: f32 = 1.0e-6;
// Clears the low 12 mantissa bits for exact Veltkamp splitting under FMA contraction.
const SPLIT_MASK: u32 = 0xFFFFF000u;

struct Params {
    n: u32,
    num_blocks: u32,
    num_wg: u32,
    spine_chunk: u32,
    spine_log2_chunk: u32,
    zero_guard: u32,
    k_init: u32,
    _pad0: u32,
    fm_gain: f32,
    reference: f32,
    min_gain: f32,
    max_gain: f32,
    // Packed as (decay.hi, decay.lo, alpha.hi, alpha.lo).
    decay_alpha: vec4<f32>,
    // Each entry stores (decay_pow[p].hi, decay_pow[p].lo, 0, 0) for 16-byte uniform stride.
    decay_pows: array<vec4<f32>, NUM_DECAY_POWS>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> data_rw: array<f32>;
@group(0) @binding(3) var<storage, read_write> block_incl: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> wg_sum: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> wg_start: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> init_state: array<vec4<f32>>;

var<workgroup> smem: array<f32, SMEM_FLOATS>;

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    // Runtime-zero XOR prevents Mesa NIR from folding (a + b) - a -> b.
    let s_op = bitcast<f32>(bitcast<u32>(s) ^ params.zero_guard);
    let v = s_op - a;
    let v_op = bitcast<f32>(bitcast<u32>(v) ^ params.zero_guard);
    let e = (a - (s_op - v_op)) + (b - v_op);
    return vec2<f32>(s, e);
}

fn split_f32(a: f32) -> vec2<f32> {
    let a_hi = bitcast<f32>(bitcast<u32>(a) & SPLIT_MASK);
    let a_lo = a - a_hi;
    return vec2<f32>(a_hi, a_lo);
}

fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let sa = split_f32(a);
    let sb = split_f32(b);
    let e = ((sa.x * sb.x - p) + sa.x * sb.y + sa.y * sb.x) + sa.y * sb.y;
    return vec2<f32>(p, e);
}

fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x);
    let t = two_sum(a.y, b.y);
    let c = s.y + t.x;
    let v = two_sum(s.x, c);
    let w = v.y + t.y;
    return two_sum(v.x, w);
}

fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df_add(a, vec2<f32>(-b.x, -b.y));
}

fn df_add_f32(a: vec2<f32>, b: f32) -> vec2<f32> {
    let s = two_sum(a.x, b);
    let lo = s.y + a.y;
    return two_sum(s.x, lo);
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = two_prod(a.x, b.x);
    let lo = p.y + (a.x * b.y + a.y * b.x);
    return two_sum(p.x, lo);
}

fn df_mul_f32(a: vec2<f32>, b: f32) -> vec2<f32> {
    let p = two_prod(a.x, b);
    let lo = p.y + a.y * b;
    return two_sum(p.x, lo);
}

fn df_div_f32(s: vec2<f32>, d: f32) -> vec2<f32> {
    let q1 = s.x / d;
    let p = two_prod(q1, d);
    let r = df_sub(s, p);
    let q2 = (r.x + r.y) / d;
    return two_sum(q1, q2);
}

// Step A: single-workgroup df32 mean of |fm_gain * src[0..k_init]| kept in VRAM.
@compute @workgroup_size(256, 1, 1)
fn mean_init(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    var sum = vec2<f32>(0.0, 0.0);
    var i = lid;
    loop {
        if i >= params.k_init {
            break;
        }
        let a = abs(src[i] * params.fm_gain);
        sum = df_add_f32(sum, a);
        i = i + WG_SIZE;
    }

    smem[lid] = sum.x;
    smem[WG_SIZE + lid] = sum.y;
    workgroupBarrier();

    var stride = WG_SIZE >> 1u;
    loop {
        if stride == 0u {
            break;
        }
        if lid < stride {
            let a = vec2<f32>(smem[lid], smem[WG_SIZE + lid]);
            let b = vec2<f32>(smem[lid + stride], smem[WG_SIZE + lid + stride]);
            let r = df_add(a, b);
            smem[lid] = r.x;
            smem[WG_SIZE + lid] = r.y;
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if lid == 0u {
        let total = vec2<f32>(smem[0u], smem[WG_SIZE]);
        let avg0 = df_div_f32(total, f32(params.k_init));
        init_state[0u] = vec4<f32>(avg0.x, avg0.y, 0.0, 0.0);
    }
}

// Pass 1+2: evaluate each K-sample block from zero state, then scan across the workgroup.
@compute @workgroup_size(256, 1, 1)
fn local_scan(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let wg_base = wg_id.x * WG_SPAN;
    for (var c = 0u; c < BLOCK_K; c = c + 1u) {
        let t = c * WG_SIZE + lid;
        let idx = wg_base + t;
        var v = 0.0;
        if idx < params.n {
            v = src[idx];
        }
        let slot = (t >> BLOCK_SHIFT) * TILE_STRIDE + (t & BLOCK_MASK);
        smem[slot] = v;
    }
    workgroupBarrier();

    let b = wg_id.x * WG_SIZE + lid;
    let decay = params.decay_alpha.xy;
    let alpha = params.decay_alpha.zw;
    var state = vec2<f32>(0.0, 0.0);
    if b < params.num_blocks {
        let base_slot = lid * TILE_STRIDE;
        let start = b * BLOCK_K;
        for (var k = 0u; k < BLOCK_K; k = k + 1u) {
            let idx = start + k;
            if idx >= params.n {
                break;
            }
            let a = abs(smem[base_slot + k] * params.fm_gain);
            state = df_add(df_mul(decay, state), df_mul_f32(alpha, a));
        }
    }
    workgroupBarrier();

    smem[lid] = state.x;
    smem[WG_SIZE + lid] = state.y;
    workgroupBarrier();

    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * SCAN_BANK_STRIDE;
        let dst_off = ((s + 1u) & 1u) * SCAN_BANK_STRIDE;
        let d = 1u << s;
        var val = vec2<f32>(smem[src_off + lid], smem[src_off + WG_SIZE + lid]);
        if lid >= d {
            let prev = vec2<f32>(smem[src_off + lid - d], smem[src_off + WG_SIZE + lid - d]);
            val = df_add(df_mul(params.decay_pows[s].xy, prev), val);
        }
        smem[dst_off + lid] = val.x;
        smem[dst_off + WG_SIZE + lid] = val.y;
        workgroupBarrier();
    }

    let incl = vec2<f32>(smem[lid], smem[WG_SIZE + lid]);
    if b < params.num_blocks {
        block_incl[b] = incl;
    }
    if lid == WG_SIZE - 1u {
        wg_sum[wg_id.x] = incl;
    }
}

// Pass 3: single-workgroup spine scan propagating initial mean avg0 from meta[0].
@compute @workgroup_size(256, 1, 1)
fn wg_scan(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    let w_start = lid * params.spine_chunk;
    let wg_pow = params.decay_pows[LOG2_WG].xy;

    var acc = vec2<f32>(0.0, 0.0);
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            acc = df_add(df_mul(wg_pow, acc), wg_sum[w]);
        }
    }

    smem[lid] = acc.x;
    smem[WG_SIZE + lid] = acc.y;
    workgroupBarrier();

    let chunk_pow_base = LOG2_WG + params.spine_log2_chunk;
    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * SCAN_BANK_STRIDE;
        let dst_off = ((s + 1u) & 1u) * SCAN_BANK_STRIDE;
        let d = 1u << s;
        var val = vec2<f32>(smem[src_off + lid], smem[src_off + WG_SIZE + lid]);
        if lid >= d {
            let prev = vec2<f32>(smem[src_off + lid - d], smem[src_off + WG_SIZE + lid - d]);
            val = df_add(df_mul(params.decay_pows[chunk_pow_base + s].xy, prev), val);
        }
        smem[dst_off + lid] = val.x;
        smem[dst_off + WG_SIZE + lid] = val.y;
        workgroupBarrier();
    }

    var chunk_excl = vec2<f32>(0.0, 0.0);
    if lid > 0u {
        chunk_excl = vec2<f32>(smem[lid - 1u], smem[WG_SIZE + lid - 1u]);
    }

    var prop_init = init_state[0u].xy;
    for (var bit = 0u; bit < LOG2_WG; bit = bit + 1u) {
        if ((lid >> bit) & 1u) != 0u {
            prop_init = df_mul(params.decay_pows[chunk_pow_base + bit].xy, prop_init);
        }
    }

    var cur_start = df_add(chunk_excl, prop_init);
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            wg_start[w] = cur_start;
            cur_start = df_add(df_mul(wg_pow, cur_start), wg_sum[w]);
        }
    }
}

// Applies resolved exclusive avg_i gain scaling inside smem before coalesced writeback.
fn agc_finalize_smem(wg_idx: u32, lid: u32) {
    let b = wg_idx * WG_SIZE + lid;
    if b >= params.num_blocks {
        return;
    }

    var s_prop = wg_start[wg_idx];
    for (var bit = 0u; bit < LOG2_WG; bit = bit + 1u) {
        if ((lid >> bit) & 1u) != 0u {
            s_prop = df_mul(params.decay_pows[bit].xy, s_prop);
        }
    }

    var local_excl = vec2<f32>(0.0, 0.0);
    if lid > 0u {
        local_excl = block_incl[b - 1u];
    }

    var avg = df_add(local_excl, s_prop);
    let decay = params.decay_alpha.xy;
    let alpha = params.decay_alpha.zw;
    let base_slot = lid * TILE_STRIDE;
    let start = b * BLOCK_K;
    for (var k = 0u; k < BLOCK_K; k = k + 1u) {
        let idx = start + k;
        if idx >= params.n {
            break;
        }
        let vx = smem[base_slot + k] * params.fm_gain;
        let a = abs(vx);
        let denom = max((avg.x + avg.y) * FRAC_PI_2, MIN_ENV_DENOM);
        let g = clamp(params.reference / denom, params.min_gain, params.max_gain);
        smem[base_slot + k] = vx * g;
        avg = df_add(df_mul(decay, avg), df_mul_f32(alpha, a));
    }
}

@compute @workgroup_size(256, 1, 1)
fn finalize_inout(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let wg_base = wg_id.x * WG_SPAN;
    for (var c = 0u; c < BLOCK_K; c = c + 1u) {
        let t = c * WG_SIZE + lid;
        let idx = wg_base + t;
        var v = 0.0;
        if idx < params.n {
            v = src[idx];
        }
        let slot = (t >> BLOCK_SHIFT) * TILE_STRIDE + (t & BLOCK_MASK);
        smem[slot] = v;
    }
    workgroupBarrier();

    agc_finalize_smem(wg_id.x, lid);
    workgroupBarrier();

    for (var c = 0u; c < BLOCK_K; c = c + 1u) {
        let t = c * WG_SIZE + lid;
        let idx = wg_base + t;
        if idx < params.n {
            let slot = (t >> BLOCK_SHIFT) * TILE_STRIDE + (t & BLOCK_MASK);
            data_rw[idx] = smem[slot];
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn finalize_inplace(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let wg_base = wg_id.x * WG_SPAN;
    for (var c = 0u; c < BLOCK_K; c = c + 1u) {
        let t = c * WG_SIZE + lid;
        let idx = wg_base + t;
        var v = 0.0;
        if idx < params.n {
            v = data_rw[idx];
        }
        let slot = (t >> BLOCK_SHIFT) * TILE_STRIDE + (t & BLOCK_MASK);
        smem[slot] = v;
    }
    workgroupBarrier();

    agc_finalize_smem(wg_id.x, lid);
    workgroupBarrier();

    for (var c = 0u; c < BLOCK_K; c = c + 1u) {
        let t = c * WG_SIZE + lid;
        let idx = wg_base + t;
        if idx < params.n {
            let slot = (t >> BLOCK_SHIFT) * TILE_STRIDE + (t & BLOCK_MASK);
            data_rw[idx] = smem[slot];
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn scale_inout(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx < params.n {
        data_rw[idx] = src[idx] * params.fm_gain;
    }
}

@compute @workgroup_size(256, 1, 1)
fn scale_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx < params.n {
        data_rw[idx] = data_rw[idx] * params.fm_gain;
    }
}

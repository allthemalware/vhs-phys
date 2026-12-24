// Feed-forward AGC via single-workgroup f64 initial mean reduction and
// 3-dispatch f64 1st-order affine prefix scan.

const WG_SIZE: u32 = 256u;
const LOG2_WG: u32 = 8u;
const BLOCK_K: u32 = 8u;
const BLOCK_MASK: u32 = 7u;
const BLOCK_SHIFT: u32 = 3u;
// Pad per-thread rows by +1 so sequential LDS reads avoid 32-bank conflicts.
const TILE_STRIDE: u32 = 9u;
const WG_SPAN: u32 = 2048u;
// 256 * 9 floats (9,216 B) + 512 f64 scan slots (4,096 B) = 13,312 B (<= 16,384 B).
const SMEM_FLOATS: u32 = 2304u;
// Binary powers decay^(BLOCK_K * 2^p) covering lengths up to MAX_LEN = 2^22.
const NUM_DECAY_POWS: u32 = 19u;
// Matches std::f64::consts::FRAC_PI_2.
const FRAC_PI_2_F64: f64 = 1.5707963267948966lf;
// Floor preventing division by zero when the input envelope is silent.
const MIN_ENV_DENOM_F64: f64 = 1.0e-6lf;

struct Params {
    n: u32,
    num_blocks: u32,
    num_wg: u32,
    spine_chunk: u32,
    spine_log2_chunk: u32,
    zero_guard: u32,
    k_init: u32,
    _pad0: u32,
    fm_gain: f64,
    reference: f64,
    min_gain: f64,
    max_gain: f64,
    decay: f64,
    alpha: f64,
    // Each entry stores (decay_pow[p], 0.0lf) for 16-byte uniform array stride.
    decay_pows: array<vec2<f64>, NUM_DECAY_POWS>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> data_rw: array<f32>;
@group(0) @binding(3) var<storage, read_write> block_incl: array<f64>;
@group(0) @binding(4) var<storage, read_write> wg_sum: array<f64>;
@group(0) @binding(5) var<storage, read_write> wg_start: array<f64>;
@group(0) @binding(6) var<storage, read_write> init_state: array<vec2<f64>>;

var<workgroup> smem: array<f32, SMEM_FLOATS>;
var<workgroup> scan_s: array<f64, 512u>;

// Step A: single-workgroup f64 mean of |fm_gain * src[0..k_init]| kept in VRAM.
@compute @workgroup_size(256, 1, 1)
fn mean_init(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    var sum = 0.0lf;
    var i = lid;
    loop {
        if i >= params.k_init {
            break;
        }
        let a = abs(f64(src[i]) * params.fm_gain);
        sum = sum + a;
        i = i + WG_SIZE;
    }

    scan_s[lid] = sum;
    workgroupBarrier();

    var stride = WG_SIZE >> 1u;
    loop {
        if stride == 0u {
            break;
        }
        if lid < stride {
            scan_s[lid] = scan_s[lid] + scan_s[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if lid == 0u {
        let avg0 = scan_s[0u] / f64(params.k_init);
        init_state[0u] = vec2<f64>(avg0, 0.0lf);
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
    var state = 0.0lf;
    if b < params.num_blocks {
        let base_slot = lid * TILE_STRIDE;
        let start = b * BLOCK_K;
        for (var k = 0u; k < BLOCK_K; k = k + 1u) {
            let idx = start + k;
            if idx >= params.n {
                break;
            }
            let a = abs(f64(smem[base_slot + k]) * params.fm_gain);
            state = params.decay * state + params.alpha * a;
        }
    }

    scan_s[lid] = state;
    workgroupBarrier();

    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * WG_SIZE;
        let dst_off = ((s + 1u) & 1u) * WG_SIZE;
        let d = 1u << s;
        var val = scan_s[src_off + lid];
        if lid >= d {
            val = params.decay_pows[s].x * scan_s[src_off + lid - d] + val;
        }
        scan_s[dst_off + lid] = val;
        workgroupBarrier();
    }

    let incl = scan_s[lid];
    if b < params.num_blocks {
        block_incl[b] = incl;
    }
    if lid == WG_SIZE - 1u {
        wg_sum[wg_id.x] = incl;
    }
}

// Pass 3: single-workgroup spine scan propagating initial mean avg0 from init_state[0].
@compute @workgroup_size(256, 1, 1)
fn wg_scan(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    let w_start = lid * params.spine_chunk;
    let wg_pow = params.decay_pows[LOG2_WG].x;

    var acc = 0.0lf;
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            acc = wg_pow * acc + wg_sum[w];
        }
    }

    scan_s[lid] = acc;
    workgroupBarrier();

    let chunk_pow_base = LOG2_WG + params.spine_log2_chunk;
    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * WG_SIZE;
        let dst_off = ((s + 1u) & 1u) * WG_SIZE;
        let d = 1u << s;
        var val = scan_s[src_off + lid];
        if lid >= d {
            val = params.decay_pows[chunk_pow_base + s].x * scan_s[src_off + lid - d] + val;
        }
        scan_s[dst_off + lid] = val;
        workgroupBarrier();
    }

    var chunk_excl = 0.0lf;
    if lid > 0u {
        chunk_excl = scan_s[lid - 1u];
    }

    var prop_init = init_state[0u].x;
    for (var bit = 0u; bit < LOG2_WG; bit = bit + 1u) {
        if ((lid >> bit) & 1u) != 0u {
            prop_init = params.decay_pows[chunk_pow_base + bit].x * prop_init;
        }
    }

    var cur_start = chunk_excl + prop_init;
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            wg_start[w] = cur_start;
            cur_start = wg_pow * cur_start + wg_sum[w];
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
            s_prop = params.decay_pows[bit].x * s_prop;
        }
    }

    var local_excl = 0.0lf;
    if lid > 0u {
        local_excl = block_incl[b - 1u];
    }

    var avg = local_excl + s_prop;
    let base_slot = lid * TILE_STRIDE;
    let start = b * BLOCK_K;
    for (var k = 0u; k < BLOCK_K; k = k + 1u) {
        let idx = start + k;
        if idx >= params.n {
            break;
        }
        let vx = f64(smem[base_slot + k]) * params.fm_gain;
        let a = abs(vx);
        let denom = max(avg * FRAC_PI_2_F64, MIN_ENV_DENOM_F64);
        let g = clamp(params.reference / denom, params.min_gain, params.max_gain);
        smem[base_slot + k] = f32(vx * g);
        avg = params.decay * avg + params.alpha * a;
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
        data_rw[idx] = src[idx] * f32(params.fm_gain);
    }
}

@compute @workgroup_size(256, 1, 1)
fn scale_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx < params.n {
        data_rw[idx] = data_rw[idx] * f32(params.fm_gain);
    }
}

// Deck playback baseband plumbing, contour low-band helpers, single-workgroup reductions,
// frequency-to-IRE conversion, and split-phase supply disturbance kernels.

// Workgroup size matches MAX_LEN (1 << 22) within the 65,535 workgroup-per-dimension limit.
const WG_SIZE: u32 = 256u;
// Decimation/boxcar oversampling ratio between RF and baseband domains (OS = 3).
const OS_FACTOR: u32 = 3u;
const LDS_TILE_F32: u32 = 768u;
const LDS_TILE_U32: u32 = 768u;
const PI: f32 = 3.1415927;

// Reduction operation selectors matching host ReduceOp discriminant values.
const REDUCE_FIRST_F32: u32 = 0u;
const REDUCE_MEAN_F32: u32 = 1u;
const REDUCE_MEAN_U32_MASK: u32 = 2u;
const REDUCE_RMS_F32: u32 = 3u;

struct DeckOpsParams {
    len: u32,
    aux_u0: u32,
    aux_u1: u32,
    aux_u2: u32,
    zero_mask: u32,
    aux_f0: f32,
    aux_f1: f32,
    aux_f2: f32,
    aux_f3: f32,
    hum_c3: f32,
    hum_add_scale: f32,
    hum_gm_scale: f32,
    smps_add_scale: f32,
    hum_phi0_hi: f32,
    hum_phi0_lo: f32,
    hum_s0_hi: f32,
    hum_s0_lo: f32,
    hum_s1_hi: f32,
    hum_s1_lo: f32,
    hum_s2_hi: f32,
    hum_s2_lo: f32,
    smps_phi0_hi: f32,
    smps_phi0_lo: f32,
    smps_s0_hi: f32,
    smps_s0_lo: f32,
    smps_s1_hi: f32,
    smps_s1_lo: f32,
    smps_s2_hi: f32,
    smps_s2_lo: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: DeckOpsParams;
@group(0) @binding(1) var<storage, read> src0_f32: array<f32>;
@group(0) @binding(2) var<storage, read> src1_f32: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst_f32: array<f32>;
@group(0) @binding(4) var<storage, read> src_u32: array<u32>;
@group(0) @binding(5) var<storage, read_write> dst_u32: array<u32>;

// Total workgroup storage stays at 6,144 bytes (<= 16,384 byte limit).
var<workgroup> tile_f32: array<f32, LDS_TILE_F32>;
var<workgroup> tile_u32: array<u32, LDS_TILE_U32>;

// Bottom 12 mantissa bits cleared (~12-bit significand) for exact IEEE Dekker splitting.
const VELTKAMP_MASK: u32 = 0xFFFFF000u;

// Runtime-zero XOR prevents SPIR-V/LLVM optimizers from collapsing (a + b) - a -> b.
fn f32_guard(x: f32, zero_mask: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ zero_mask);
}

fn two_sum(a: f32, b: f32, zero_mask: u32) -> vec2<f32> {
    let s = a + b;
    let s_op = f32_guard(s, zero_mask);
    let bb = s_op - a;
    let bb_op = f32_guard(bb, zero_mask);
    let err = (a - (s_op - bb_op)) + (b - bb_op);
    return vec2<f32>(s, err);
}

fn split_f32(a: f32) -> vec2<f32> {
    let a_hi = bitcast<f32>(bitcast<u32>(a) & VELTKAMP_MASK);
    let a_lo = a - a_hi;
    return vec2<f32>(a_hi, a_lo);
}

fn two_prod(a: f32, b: f32, zero_mask: u32) -> vec2<f32> {
    let p = f32_guard(a * b, zero_mask);
    let sa = split_f32(a);
    let sb = split_f32(b);
    let err = ((f32_guard(sa.x * sb.x - p, zero_mask) + sa.x * sb.y) + sa.y * sb.x) + sa.y * sb.y;
    return vec2<f32>(p, err);
}

fn df_add(a: vec2<f32>, b: vec2<f32>, zero_mask: u32) -> vec2<f32> {
    let s = two_sum(a.x, b.x, zero_mask);
    let t = two_sum(a.y, b.y, zero_mask);
    let c = s.y + t.x;
    let v = two_sum(s.x, c, zero_mask);
    return two_sum(v.x, v.y + t.y, zero_mask);
}

fn df_sub(a: vec2<f32>, b: vec2<f32>, zero_mask: u32) -> vec2<f32> {
    return df_add(a, vec2<f32>(-b.x, -b.y), zero_mask);
}

fn df_mul(a: vec2<f32>, b: vec2<f32>, zero_mask: u32) -> vec2<f32> {
    let p = two_prod(a.x, b.x, zero_mask);
    let cross = a.x * b.y + a.y * b.x;
    return two_sum(p.x, p.y + cross, zero_mask);
}

fn u32_to_df32(v: u32, zero_mask: u32) -> vec2<f32> {
    let hi = f32(v >> 16u) * 65536.0;
    let lo = f32(v & 0xFFFFu);
    return two_sum(hi, lo, zero_mask);
}

fn contour_weight(idx: u32, len: u32, fade: u32) -> f32 {
    let k = min(idx, len - 1u - idx);
    if k >= fade {
        return 1.0;
    }
    return 0.5 * (1.0 - cos(PI * f32(k) / f32(fade)));
}

// Evaluates fractional supply phase in cycles using a 7/7/8-bit radix split for k < 2^22.
fn eval_carrier_cycles(
    k: u32,
    phi0_hi: f32,
    phi0_lo: f32,
    s0_hi: f32,
    s0_lo: f32,
    s1_hi: f32,
    s1_lo: f32,
    s2_hi: f32,
    s2_lo: f32,
    zero_mask: u32,
) -> vec2<f32> {
    let fk0 = f32(k & 127u);
    let fk1 = f32((k >> 7u) & 127u);
    let fk2 = f32(k >> 14u);

    var cyc = vec2<f32>(phi0_hi, phi0_lo);
    // Each fk_j * s_j_hi fits within 24 bits of mantissa, so fract() loses zero phase bits.
    cyc = df_add(cyc, two_sum(fract(fk2 * s2_hi), fk2 * s2_lo, zero_mask), zero_mask);
    cyc = df_add(cyc, two_sum(fract(fk1 * s1_hi), fk1 * s1_lo, zero_mask), zero_mask);
    cyc = df_add(cyc, two_sum(fract(fk0 * s0_hi), fk0 * s0_lo, zero_mask), zero_mask);
    let whole = floor(cyc.x);
    return two_sum(cyc.x - whole, cyc.y, zero_mask);
}

fn sin_cycles_df(cyc: vec2<f32>, tau_df: vec2<f32>, zero_mask: u32) -> f32 {
    // Wrap cycles into [-0.5, 0.5] so the trig argument remains strictly within [-pi, pi].
    let whole = floor(cyc.x + 0.5);
    let centered = two_sum(cyc.x - whole, cyc.y, zero_mask);
    let w = df_mul(centered, tau_df, zero_mask);
    return sin(w.x) + cos(w.x) * w.y;
}

@compute @workgroup_size(WG_SIZE)
fn reverse_f32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let out_base = wg_id.x * WG_SIZE;
    let tile_len = select(0u, min(WG_SIZE, params.len - out_base), out_base < params.len);
    let src_lo = params.len - out_base - tile_len;

    if lid < tile_len {
        tile_f32[lid] = src0_f32[src_lo + lid];
    }
    workgroupBarrier();
    if lid < tile_len {
        dst_f32[out_base + lid] = tile_f32[tile_len - 1u - lid];
    }
}

@compute @workgroup_size(WG_SIZE)
fn contour_fade_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let d = params.aux_u1;
    let fade = params.aux_u0;
    if i < d || i + d >= params.len {
        return;
    }
    let w_left = contour_weight(i - d, params.len, fade);
    let w_right = contour_weight(i + d, params.len, fade);
    let echo = params.aux_f0 * (w_left * src0_f32[i - d] + w_right * src0_f32[i + d]);
    dst_f32[i] = dst_f32[i] + echo;
}

@compute @workgroup_size(WG_SIZE)
fn scale_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.len {
        return;
    }
    dst_f32[i] = dst_f32[i] * params.aux_f0;
}

@compute @workgroup_size(WG_SIZE)
fn chroma_extract_box3(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let base_k = wg_id.x * WG_SIZE;
    let tile_nb = select(0u, min(WG_SIZE, params.len - base_k), base_k < params.len);
    let rf_base = base_k * OS_FACTOR;
    let rf_tile_len = tile_nb * OS_FACTOR;

    for (var j: u32 = 0u; j < OS_FACTOR; j = j + 1u) {
        let local_i = lid + j * WG_SIZE;
        if local_i < rf_tile_len {
            tile_f32[local_i] = src0_f32[rf_base + local_i];
        }
    }
    workgroupBarrier();

    if lid < tile_nb {
        let t = lid * OS_FACTOR;
        dst_f32[base_k + lid] = (tile_f32[t] + tile_f32[t + 1u] + tile_f32[t + 2u]) / 3.0;
    }
}

@compute @workgroup_size(WG_SIZE)
fn chroma_kill_dropout(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let base_k = wg_id.x * WG_SIZE;
    let tile_nb = select(0u, min(WG_SIZE, params.len - base_k), base_k < params.len);
    let rf_base = base_k * OS_FACTOR;
    let rf_tile_len = tile_nb * OS_FACTOR;

    for (var j: u32 = 0u; j < OS_FACTOR; j = j + 1u) {
        let local_i = lid + j * WG_SIZE;
        if local_i < rf_tile_len {
            tile_u32[local_i] = src_u32[rf_base + local_i];
        }
    }
    workgroupBarrier();

    if lid < tile_nb {
        let t = lid * OS_FACTOR;
        let hit = tile_u32[t] | tile_u32[t + 1u] | tile_u32[t + 2u];
        let flag = select(0u, 1u, hit != 0u);
        dst_u32[base_k + lid] = flag;
        if flag != 0u {
            dst_f32[base_k + lid] = 0.0;
        }
    }
}

@compute @workgroup_size(WG_SIZE)
fn reduce_stats_f32(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let start = params.aux_u0;
    let mode = params.aux_u1;
    let out_slot = params.aux_u2;
    let zm = params.zero_mask;

    if mode == REDUCE_FIRST_F32 {
        if lid == 0u {
            dst_f32[out_slot] = src0_f32[start];
        }
        return;
    }

    let end_idx = start + params.len;
    var acc = vec2<f32>(0.0, 0.0);
    var idx = start + lid;
    while idx < end_idx {
        let x = src0_f32[idx];
        let term = select(vec2<f32>(x, 0.0), two_prod(x, x, zm), mode == REDUCE_RMS_F32);
        acc = df_add(acc, term, zm);
        idx = idx + WG_SIZE;
    }

    tile_f32[lid] = acc.x;
    tile_f32[WG_SIZE + lid] = acc.y;
    workgroupBarrier();

    var stride: u32 = WG_SIZE / 2u;
    while stride > 0u {
        if lid < stride {
            let a = vec2<f32>(tile_f32[lid], tile_f32[WG_SIZE + lid]);
            let b = vec2<f32>(tile_f32[lid + stride], tile_f32[WG_SIZE + lid + stride]);
            let s = df_add(a, b, zm);
            tile_f32[lid] = s.x;
            tile_f32[WG_SIZE + lid] = s.y;
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if lid == 0u {
        let sum = vec2<f32>(tile_f32[0u], tile_f32[WG_SIZE]);
        let cnt = u32_to_df32(params.len, zm);
        let q1 = sum.x / cnt.x;
        let rem = df_sub(sum, df_mul(vec2<f32>(q1, 0.0), cnt, zm), zm);
        let q2 = rem.x / cnt.x;
        let mean_df = two_sum(q1, q2, zm);

        if mode == REDUCE_RMS_F32 {
            if mean_df.x <= 0.0 {
                dst_f32[out_slot] = 0.0;
            } else {
                let s0 = sqrt(mean_df.x);
                let err = df_sub(mean_df, two_prod(s0, s0, zm), zm);
                dst_f32[out_slot] = s0 + (err.x + err.y) / (2.0 * s0);
            }
        } else {
            dst_f32[out_slot] = mean_df.x + mean_df.y;
        }
    }
}

// Two-level form of the mean / rms reduction for long spans. `reduce_partial_f32` sums one
// chunk per workgroup, so the whole device works on the span instead of a single
// workgroup; `reduce_final_f32` adds the chunk sums. Each chunk sum is handed over as
// three f32 words that together hold it exactly.
const REDUCE_CHUNK: u32 = 16384u;
const REDUCE_WORDS: u32 = 3u;

@compute @workgroup_size(WG_SIZE)
fn reduce_partial_f32(
    @builtin(workgroup_id) wg_v: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let mode = params.aux_u1;
    let zm = params.zero_mask;
    let end_idx = params.aux_u0 + params.len;
    let chunk0 = params.aux_u0 + wg_v.x * REDUCE_CHUNK;
    let chunk_end = min(chunk0 + REDUCE_CHUNK, end_idx);

    var acc = vec2<f32>(0.0, 0.0);
    var idx = chunk0 + lid;
    while idx < chunk_end {
        let x = src0_f32[idx];
        let term = select(vec2<f32>(x, 0.0), two_prod(x, x, zm), mode == REDUCE_RMS_F32);
        acc = df_add(acc, term, zm);
        idx = idx + WG_SIZE;
    }

    tile_f32[lid] = acc.x;
    tile_f32[WG_SIZE + lid] = acc.y;
    workgroupBarrier();

    var stride: u32 = WG_SIZE / 2u;
    while stride > 0u {
        if lid < stride {
            let a = vec2<f32>(tile_f32[lid], tile_f32[WG_SIZE + lid]);
            let b = vec2<f32>(tile_f32[lid + stride], tile_f32[WG_SIZE + lid + stride]);
            let s = df_add(a, b, zm);
            tile_f32[lid] = s.x;
            tile_f32[WG_SIZE + lid] = s.y;
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if lid == 0u {
        let w = REDUCE_WORDS * wg_v.x;
        dst_f32[w] = tile_f32[0u];
        dst_f32[w + 1u] = tile_f32[WG_SIZE];
        dst_f32[w + 2u] = 0.0;
    }
}

@compute @workgroup_size(WG_SIZE)
fn reduce_final_f32(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let start = params.aux_u0;
    let mode = params.aux_u1;
    let out_slot = params.aux_u2;
    let zm = params.zero_mask;

    if mode == REDUCE_FIRST_F32 {
        if lid == 0u {
            dst_f32[out_slot] = src0_f32[start];
        }
        return;
    }

    var acc = vec2<f32>(0.0, 0.0);
    if lid < start {
        let w = REDUCE_WORDS * lid;
        acc = vec2<f32>(src0_f32[w], src0_f32[w + 1u]);
    }

    tile_f32[lid] = acc.x;
    tile_f32[WG_SIZE + lid] = acc.y;
    workgroupBarrier();

    var stride: u32 = WG_SIZE / 2u;
    while stride > 0u {
        if lid < stride {
            let a = vec2<f32>(tile_f32[lid], tile_f32[WG_SIZE + lid]);
            let b = vec2<f32>(tile_f32[lid + stride], tile_f32[WG_SIZE + lid + stride]);
            let s = df_add(a, b, zm);
            tile_f32[lid] = s.x;
            tile_f32[WG_SIZE + lid] = s.y;
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if lid == 0u {
        let sum = vec2<f32>(tile_f32[0u], tile_f32[WG_SIZE]);
        let cnt = u32_to_df32(params.len, zm);
        let q1 = sum.x / cnt.x;
        let rem = df_sub(sum, df_mul(vec2<f32>(q1, 0.0), cnt, zm), zm);
        let q2 = rem.x / cnt.x;
        let mean_df = two_sum(q1, q2, zm);

        if mode == REDUCE_RMS_F32 {
            if mean_df.x <= 0.0 {
                dst_f32[out_slot] = 0.0;
            } else {
                let s0 = sqrt(mean_df.x);
                let err = df_sub(mean_df, two_prod(s0, s0, zm), zm);
                dst_f32[out_slot] = s0 + (err.x + err.y) / (2.0 * s0);
            }
        } else {
            dst_f32[out_slot] = mean_df.x + mean_df.y;
        }
    }
}

@compute @workgroup_size(WG_SIZE)
fn reduce_stats_u32(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let start = params.aux_u0;
    let out_slot = params.aux_u2;
    let zm = params.zero_mask;
    let end_idx = start + params.len;

    // Integer count fits well inside u32 up to MAX_LEN (1 << 22), avoiding any fp error.
    var sum_u: u32 = 0u;
    var idx = start + lid;
    while idx < end_idx {
        sum_u = sum_u + select(0u, 1u, src_u32[idx] != 0u);
        idx = idx + WG_SIZE;
    }

    tile_u32[lid] = sum_u;
    workgroupBarrier();

    var stride: u32 = WG_SIZE / 2u;
    while stride > 0u {
        if lid < stride {
            tile_u32[lid] = tile_u32[lid] + tile_u32[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if lid == 0u {
        let total = u32_to_df32(tile_u32[0u], zm);
        let cnt = u32_to_df32(params.len, zm);
        let q1 = total.x / cnt.x;
        let rem = df_sub(total, df_mul(vec2<f32>(q1, 0.0), cnt, zm), zm);
        let q2 = rem.x / cnt.x;
        dst_f32[out_slot] = q1 + q2;
    }
}

@compute @workgroup_size(WG_SIZE)
fn prod_to_ire(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.len {
        return;
    }
    let zm = params.zero_mask;
    let slope = vec2<f32>(params.aux_f0, params.aux_f1);
    let intercept = vec2<f32>(params.aux_f2, params.aux_f3);
    let prod = vec2<f32>(src0_f32[i], 0.0);
    let y = df_add(df_mul(slope, prod, zm), intercept, zm);
    dst_f32[i] = y.x + y.y;
}

@compute @workgroup_size(WG_SIZE)
fn add_scalar_and_decimate3(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= params.len {
        return;
    }
    let scalar = src1_f32[params.aux_u0];
    dst_f32[k] = src0_f32[k * OS_FACTOR + 1u] + scalar;
}

@compute @workgroup_size(WG_SIZE)
fn supply_disturbance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= params.len {
        return;
    }
    let zm = params.zero_mask;
    let tau_df = vec2<f32>(params.aux_f1, params.aux_f2);
    var add: f32 = 0.0;
    var gm: f32 = 0.0;

    if params.aux_u0 != 0u {
        let cyc = eval_carrier_cycles(
            k,
            params.hum_phi0_hi,
            params.hum_phi0_lo,
            params.hum_s0_hi,
            params.hum_s0_lo,
            params.hum_s1_hi,
            params.hum_s1_lo,
            params.hum_s2_hi,
            params.hum_s2_lo,
            zm,
        );
        let cyc2 = vec2<f32>(2.0 * cyc.x, 2.0 * cyc.y);
        let cyc3 = df_add(cyc, cyc2, zm);
        let s1 = sin_cycles_df(cyc, tau_df, zm);
        let s2 = sin_cycles_df(cyc2, tau_df, zm);
        let s3 = sin_cycles_df(cyc3, tau_df, zm);
        let saw = s1 + params.aux_f3 * s2 + params.hum_c3 * s3;
        add = add + params.hum_add_scale * saw;
        gm = gm + params.hum_gm_scale * saw;
    }

    if params.aux_u1 != 0u {
        let cyc = eval_carrier_cycles(
            k,
            params.smps_phi0_hi,
            params.smps_phi0_lo,
            params.smps_s0_hi,
            params.smps_s0_lo,
            params.smps_s1_hi,
            params.smps_s1_lo,
            params.smps_s2_hi,
            params.smps_s2_lo,
            zm,
        );
        add = add + params.smps_add_scale * sin_cycles_df(cyc, tau_df, zm);
    }

    let v = dst_f32[k] * (1.0 + gm) + add;
    dst_f32[k] = v + params.aux_f0;
}

// Lanes on the mains sag and frequency leave no closed form to evaluate here, so the host hands over the core's own
// supply per sample: offset in src0_f32, gain modulation in src1_f32.
@compute @workgroup_size(WG_SIZE)
fn supply_table(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= params.len {
        return;
    }
    let v = dst_f32[k] * (1.0 + src1_f32[k]) + src0_f32[k];
    dst_f32[k] = v + params.aux_f0;
}

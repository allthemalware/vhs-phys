// Deck playback baseband plumbing, contour low-band helpers, single-workgroup reductions,
// frequency-to-IRE conversion, and split-phase supply disturbance kernels (f64 path).
// Expects `math_f64.wgsl` to be prepended ahead of this module.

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
    aux_f32: f32,
    _pad0: u32,
    aux_f64_0: f64,
    aux_f64_1: f64,
    dc_error_ire: f64,
    hum_c2: f64,
    hum_c3: f64,
    hum_add_scale: f64,
    hum_gm_scale: f64,
    smps_add_scale: f64,
    hum_phi0: f64,
    hum_step_hi: f64,
    hum_step_lo: f64,
    smps_phi0: f64,
    smps_step_hi: f64,
    smps_step_lo: f64,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: DeckOpsParams;
@group(0) @binding(1) var<storage, read> src0_f32: array<f32>;
@group(0) @binding(2) var<storage, read> src1_f32: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst_f32: array<f32>;
@group(0) @binding(4) var<storage, read> src_u32: array<u32>;
@group(0) @binding(5) var<storage, read_write> dst_u32: array<u32>;

// Total workgroup storage stays at 8,192 bytes (<= 16,384 byte limit).
var<workgroup> tile_f32: array<f32, LDS_TILE_F32>;
var<workgroup> tile_u32: array<u32, LDS_TILE_U32>;
var<workgroup> tile_f64: array<f64, WG_SIZE>;

fn contour_weight(idx: u32, len: u32, fade: u32) -> f32 {
    let k = min(idx, len - 1u - idx);
    if k >= fade {
        return 1.0;
    }
    return 0.5 * (1.0 - cos(PI * f32(k) / f32(fade)));
}

// Evaluates fractional supply phase in cycles using a 24-bit step_hi split exact for k < 2^22.
fn eval_carrier_cycles_f64(k: u32, phi0: f64, step_hi: f64, step_lo: f64) -> f64 {
    let fk = f64(k);
    let hi_prod = fk * step_hi;
    let hi_frac = hi_prod - floor(hi_prod);
    let step = hi_frac + fk * step_lo;
    let cyc = phi0 + step;
    return cyc - floor(cyc);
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
    let echo = params.aux_f32 * (w_left * src0_f32[i - d] + w_right * src0_f32[i + d]);
    dst_f32[i] = dst_f32[i] + echo;
}

@compute @workgroup_size(WG_SIZE)
fn scale_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.len {
        return;
    }
    dst_f32[i] = dst_f32[i] * params.aux_f32;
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

    if mode == REDUCE_FIRST_F32 {
        if lid == 0u {
            dst_f32[out_slot] = src0_f32[start];
        }
        return;
    }

    let end_idx = start + params.len;
    var acc = 0.0lf;
    var idx = start + lid;
    while idx < end_idx {
        let x = f64(src0_f32[idx]);
        var term = x;
        if mode == REDUCE_RMS_F32 {
            term = x * x;
        }
        acc = acc + term;
        idx = idx + WG_SIZE;
    }

    tile_f64[lid] = acc;
    workgroupBarrier();

    var stride: u32 = WG_SIZE / 2u;
    while stride > 0u {
        if lid < stride {
            tile_f64[lid] = tile_f64[lid] + tile_f64[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if lid == 0u {
        let mean = tile_f64[0u] / f64(params.len);
        if mode == REDUCE_RMS_F32 {
            dst_f32[out_slot] = f32(sqrt(max(mean, 0.0lf)));
        } else {
            dst_f32[out_slot] = f32(mean);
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
    let end_idx = params.aux_u0 + params.len;
    let chunk0 = params.aux_u0 + wg_v.x * REDUCE_CHUNK;
    let chunk_end = min(chunk0 + REDUCE_CHUNK, end_idx);

    var acc = 0.0lf;
    var idx = chunk0 + lid;
    while idx < chunk_end {
        let x = f64(src0_f32[idx]);
        var term = x;
        if mode == REDUCE_RMS_F32 {
            term = x * x;
        }
        acc = acc + term;
        idx = idx + WG_SIZE;
    }

    tile_f64[lid] = acc;
    workgroupBarrier();

    var stride: u32 = WG_SIZE / 2u;
    while stride > 0u {
        if lid < stride {
            tile_f64[lid] = tile_f64[lid] + tile_f64[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if lid == 0u {
        let sum = tile_f64[0u];
        let hi = f32(sum);
        let r1 = sum - f64(hi);
        let mid = f32(r1);
        let lo = f32(r1 - f64(mid));
        let w = REDUCE_WORDS * wg_v.x;
        dst_f32[w] = hi;
        dst_f32[w + 1u] = mid;
        dst_f32[w + 2u] = lo;
    }
}

@compute @workgroup_size(WG_SIZE)
fn reduce_final_f32(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let start = params.aux_u0;
    let mode = params.aux_u1;
    let out_slot = params.aux_u2;

    if mode == REDUCE_FIRST_F32 {
        if lid == 0u {
            dst_f32[out_slot] = src0_f32[start];
        }
        return;
    }

    var acc = 0.0lf;
    if lid < start {
        let w = REDUCE_WORDS * lid;
        acc = f64(src0_f32[w]) + f64(src0_f32[w + 1u]) + f64(src0_f32[w + 2u]);
    }

    tile_f64[lid] = acc;
    workgroupBarrier();

    var stride: u32 = WG_SIZE / 2u;
    while stride > 0u {
        if lid < stride {
            tile_f64[lid] = tile_f64[lid] + tile_f64[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if lid == 0u {
        let mean = tile_f64[0u] / f64(params.len);
        if mode == REDUCE_RMS_F32 {
            dst_f32[out_slot] = f32(sqrt(max(mean, 0.0lf)));
        } else {
            dst_f32[out_slot] = f32(mean);
        }
    }
}

@compute @workgroup_size(WG_SIZE)
fn reduce_stats_u32(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let start = params.aux_u0;
    let out_slot = params.aux_u2;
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
        dst_f32[out_slot] = f32(f64(tile_u32[0u]) / f64(params.len));
    }
}

@compute @workgroup_size(WG_SIZE)
fn prod_to_ire(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.len {
        return;
    }
    dst_f32[i] = f32(f64(src0_f32[i]) * params.aux_f64_0 + params.aux_f64_1);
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
    var add = 0.0lf;
    var gm = 0.0lf;

    if params.aux_u0 != 0u {
        let cyc = eval_carrier_cycles_f64(k, params.hum_phi0, params.hum_step_hi, params.hum_step_lo);
        let s1 = sin_2pi_f64(cyc);
        let s2 = sin_2pi_f64(2.0lf * cyc);
        let s3 = sin_2pi_f64(3.0lf * cyc);
        let saw = s1 + params.hum_c2 * s2 + params.hum_c3 * s3;
        add = add + params.hum_add_scale * saw;
        gm = gm + params.hum_gm_scale * saw;
    }

    if params.aux_u1 != 0u {
        let cyc = eval_carrier_cycles_f64(k, params.smps_phi0, params.smps_step_hi, params.smps_step_lo);
        add = add + params.smps_add_scale * sin_2pi_f64(cyc);
    }

    let v = f64(dst_f32[k]) * (1.0lf + gm) + add;
    dst_f32[k] = f32(v + params.dc_error_ire);
}

// Lanes on the mains sag and frequency leave no closed form to evaluate here, so the host hands over the core's own
// supply per sample: offset in src0_f32, gain modulation in src1_f32.
@compute @workgroup_size(WG_SIZE)
fn supply_table(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= params.len {
        return;
    }
    let v = f64(dst_f32[k]) * (1.0lf + f64(src1_f32[k])) + f64(src0_f32[k]);
    dst_f32[k] = f32(v + params.dc_error_ire);
}

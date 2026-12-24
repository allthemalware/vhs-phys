// Continuous-baseband television decoding and composite Y/C separation kernels
// matching vhsphys_core::{decode, composite}.
//
// Invariants: zero f64, zero decoupled look-back, <= 8 storage buffers per stage,
// <= 16,384 B workgroup storage, and runtime zero_mask XOR guards on two_sum/two_prod.

const WG_1D: u32 = 256u;
const SYNC_WG_SIZE: u32 = 128u;
const MAX_BB_PER_LINE: u32 = 910u;
const OS_FACTOR: u32 = 3u;

// Values of `outside_en`: the outside world's terms are evaluated here, or are the host's (one pair per pixel).
const OUTSIDE_OWN: u32 = 1u;
const OUTSIDE_HOST: u32 = 2u;

const PI_F32: f32 = 3.14159265358979323846;
const TWO_PI_F32: f32 = 6.28318530717958647693;

const GSM_RAMP_S: f32 = 28.0e-6;
const LTE_RAMP_MS: f32 = 0.01;
const MAINS_H3: f32 = 0.2;
const MAINS_H5: f32 = 0.1;

struct DecodeUniforms {
    clen: u32,
    cstart_rel: u32,
    stream_len: u32,
    bb_per_line: u32,

    field_rf: u32,
    g_rem_0: u32,
    field_idx0_mod2: u32,
    cstart_col0: u32,

    cstart_line0_mod8: u32,
    active_w: u32,
    active_start: u32,
    field_active_lines: u32,

    field0_first_line: u32,
    field1_first_line: u32,
    field0_line0_local: i32,
    field1_line0_local: i32,

    frame0_local: i32,
    cstart_offset_from_bb0: i32,
    field0_mod2: u32,
    field1_mod2: u32,

    burst_measure_start: u32,
    burst_measure_len: u32,
    is_pal_std: u32,
    tv_is_pal: u32,

    clamp_en: u32,
    comb_en: u32,
    comb_lines: u32,
    chroma_pll_en: u32,

    delay_line_en: u32,
    pal60_en: u32,
    outside_en: u32,
    zero_mask: u32,

    frame_bb: u32,
    phone_on: u32,
    phone_mode: u32,
    am_on: u32,

    ground_on: u32,
    dimmer_on: u32,
    lte_mask_lo: u32,
    lte_mask_hi: u32,

    sync_ire: f32,
    afc_alpha: f32,
    apc_alpha: f32,
    acc_alpha: f32,

    pll_kp: f32,
    pll_ki: f32,
    acc_max_gain: f32,
    kill_thresh_abs: f32,

    burst_nominal: f32,
    scale_const: f32,
    chroma_delay: f32,
    chroma_delay_frac: f32,

    chroma_delay_int: i32,
    tv_rot_c: f32,
    tv_rot_s: f32,
    inv_fs_rf_hi: f32,

    inv_fs_rf_lo: f32,
    approach_s: f32,
    t_rem_approach_hi: f32,
    t_rem_approach_lo: f32,

    phone_const_e2: f32,
    phone_k_field: f32,
    phone_dist_m: f32,
    phone_kd_factor: f32,

    phone_ire_scale: f32,
    phone_mean_env: f32,
    gsm_t0_hi: f32,
    gsm_t0_lo: f32,

    gsm_frame_s_hi: f32,
    gsm_frame_s_lo: f32,
    gsm_slot_s: f32,
    lte_t0_hi: f32,

    lte_t0_lo: f32,
    am_scale: f32,
    am_depth: f32,
    ground_add_scale: f32,

    ground_gain_scale: f32,
    mains_phi0_hi: f32,
    mains_phi0_lo: f32,
    mains_step_hi: f32,

    mains_step_lo: f32,
    dimmer_scale: f32,
    dimmer_k_frac_hi: f32,
    dimmer_k_frac_lo: f32,

    dimmer_k_base_mod2: u32,
    dimmer_two_freq: f32,
    dimmer_two_freq_step_hi: f32,
    dimmer_two_freq_step_lo: f32,

    dimmer_inv_tau: f32,
    dimmer_window_s: f32,
    dimmer_ring_hz: f32,
    _pad0: f32,

    // (pi.hi, pi.lo, two_pi.hi, two_pi.lo)
    pi_two_pi_df: vec4<f32>,
    // line_rot[parity * 8 + line_mod8] = (rc, rs, 0, 0)
    line_rot: array<vec4<f32>, 16>,
    // am_partials[k] = (phi0_hi, phi0_lo, amp_k, 0)
    am_partials: array<vec4<f32>, 10>,
    // am_steps[k] = (step_hi, step_lo, 0, 0)
    am_steps: array<vec4<f32>, 10>,
}

struct CompositeUniforms {
    active_h: u32,
    bb_per_line: u32,
    active_start: u32,
    active_w: u32,

    field_active_lines: u32,
    field0_first_line: u32,
    field1_first_line: u32,
    is_pal: u32,

    decoder: u32,
    comb_step: u32,
    ntsc_frame_mod2: u32,
    frame_line0_mod2: u32,

    bp_len: u32,
    bp_half: u32,
    lpf_i_len: u32,
    lpf_i_half: u32,

    lpf_q_len: u32,
    lpf_q_half: u32,
    zero_mask: u32,
    _pad0: u32,

    iq_sin: f32,
    iq_cos: f32,
    pal_phi0_hi: f32,
    pal_phi0_lo: f32,

    pal_s10_q: f32,
    pal_s10_lo: f32,
    pal_s1_q: f32,
    pal_s1_lo: f32,
}

struct LineState {
    s_est_int: i32,
    s_est_frac: f32,
    s_cstart_int: i32,
    off: f32,
    cr: f32,
    sr: f32,
    scale: f32,
    killed: u32,
}

// Uniform bindings
@group(0) @binding(0) var<uniform> params: DecodeUniforms;
@group(0) @binding(10) var<uniform> comp_params: CompositeUniforms;

// Storage bindings for decode passes (each pass uses <= 7 storage buffers)
@group(0) @binding(1) var<storage, read> src_f32_a: array<f32>;
@group(0) @binding(2) var<storage, read> src_f32_b: array<f32>;
@group(0) @binding(3) var<storage, read> src_f32_c: array<f32>;
@group(0) @binding(4) var<storage, read> src_vec2_a: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> src_lines: array<LineState>;
@group(0) @binding(6) var<storage, read_write> dst_f32_a: array<f32>;
@group(0) @binding(7) var<storage, read_write> dst_f32_b: array<f32>;
@group(0) @binding(8) var<storage, read_write> dst_f32_c: array<f32>;
@group(0) @binding(9) var<storage, read_write> dst_vec2_a: array<vec2<f32>>;
@group(0) @binding(11) var<storage, read_write> dst_lines: array<LineState>;
// (gain, offset) of the outside world for every pixel of the locked lines, evaluated by the host while a lane moves them.
@group(0) @binding(12) var<storage, read> outside_terms: array<vec2<f32>>;

// Combined workgroup storage across the module is 3 * 910 * 4 = 10,920 bytes (<= 16,384 B).
var<workgroup> smem_a: array<f32, MAX_BB_PER_LINE>;
var<workgroup> smem_b: array<f32, MAX_BB_PER_LINE>;
var<workgroup> smem_c: array<f32, MAX_BB_PER_LINE>;

// ---- Error-free compensated df32 helpers (Mesa NIR XOR guarded) ----

fn two_sum(a: f32, b: f32, zm: u32) -> vec2<f32> {
    let s = a + b;
    let s_op = bitcast<f32>(bitcast<u32>(s) ^ zm);
    let v = s_op - a;
    let v_op = bitcast<f32>(bitcast<u32>(v) ^ zm);
    let e = (a - (s_op - v_op)) + (b - v_op);
    return vec2<f32>(s, e);
}

fn split_f32(a: f32, zm: u32) -> vec2<f32> {
    let c = 4097.0 * a;
    let c_op = bitcast<f32>(bitcast<u32>(c) ^ zm);
    let a_big = c_op - a;
    let a_big_op = bitcast<f32>(bitcast<u32>(a_big) ^ zm);
    let a_hi = c_op - a_big_op;
    let a_lo = a - a_hi;
    return vec2<f32>(a_hi, a_lo);
}

fn two_prod(a: f32, b: f32, zm: u32) -> vec2<f32> {
    let p = a * b;
    let p_op = bitcast<f32>(bitcast<u32>(p) ^ zm);
    let sa = split_f32(a, zm);
    let sb = split_f32(b, zm);
    let e1 = bitcast<f32>(bitcast<u32>(sa.x * sb.x - p_op) ^ zm) + sa.x * sb.y + sa.y * sb.x;
    let err = e1 + sa.y * sb.y;
    return vec2<f32>(p, err);
}

fn df_add(a: vec2<f32>, b: vec2<f32>, zm: u32) -> vec2<f32> {
    let s = two_sum(a.x, b.x, zm);
    let t = two_sum(a.y, b.y, zm);
    let c = s.y + t.x;
    let v = two_sum(s.x, c, zm);
    let w = v.y + t.y;
    return two_sum(v.x, w, zm);
}

fn df_sub(a: vec2<f32>, b: vec2<f32>, zm: u32) -> vec2<f32> {
    return df_add(a, vec2<f32>(-b.x, -b.y), zm);
}

fn df_add_f32(a: vec2<f32>, b: f32, zm: u32) -> vec2<f32> {
    let s = two_sum(a.x, b, zm);
    let lo = s.y + a.y;
    return two_sum(s.x, lo, zm);
}

fn df_mul_f32(a: vec2<f32>, b: f32, zm: u32) -> vec2<f32> {
    let tp = two_prod(a.x, b, zm);
    return two_sum(tp.x, a.y * b + tp.y, zm);
}

fn df_floor(a: vec2<f32>) -> f32 {
    var f = floor(a.x);
    if f == a.x && a.y < 0.0 {
        f = f - 1.0;
    }
    return f;
}

fn df_fract(a: vec2<f32>, zm: u32) -> f32 {
    let fl = df_floor(a);
    let r = df_add_f32(a, -fl, zm);
    let v = r.x + r.y;
    return v - floor(v);
}

fn sin_2pi(u_in: f32) -> f32 {
    let u = fract(u_in);
    let q = u * 4.0;
    let i = i32(floor(q));
    var f = q - f32(i);
    if (i & 1) == 1 {
        f = 1.0 - f;
    }
    if (i & 2) != 0 {
        f = -f;
    }
    let f2 = f * f;
    return f * (1.5707963267948966 + f2 * (-0.64596371106 + f2 * (0.07968967928 + f2 * (-0.00467376557 + f2 * 0.00015148419))));
}

fn cos_2pi(u_in: f32) -> f32 {
    return sin_2pi(u_in + 0.25);
}

fn wrap_pi_df(a: vec2<f32>, zm: u32) -> vec2<f32> {
    let pi_df = params.pi_two_pi_df.xy;
    let two_pi_df = params.pi_two_pi_df.zw;
    let t = df_add(a, pi_df, zm);
    let k = floor((t.x + t.y) / TWO_PI_F32);
    var r = df_sub(t, df_mul_f32(two_pi_df, k, zm), zm);
    if (r.x + r.y) < 0.0 {
        r = df_add(r, two_pi_df, zm);
    } else {
        let over = df_sub(r, two_pi_df, zm);
        if (over.x + over.y) >= 0.0 {
            r = over;
        }
    }
    return df_sub(r, pi_df, zm);
}

fn round_away_zero_i32(x: f32) -> i32 {
    return select(i32(floor(x + 0.5)), i32(ceil(x - 0.5)), x < 0.0);
}

fn eval_cubic(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
    let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
    let c = -0.5 * p0 + 0.5 * p2;
    return ((a * t + b) * t + c) * t + p1;
}

// ---- Stage 0: Initialize output Baseband planes with sync structure and burst ----

@compute @workgroup_size(256, 1, 1)
fn init_planes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.frame_bb {
        return;
    }
    dst_f32_a[i] = src_f32_a[i];
    dst_f32_b[i] = src_f32_b[i];
    dst_f32_c[i] = src_f32_c[i];
}

// ---- Stage 1: Colour-under carrier demodulation ----

@compute @workgroup_size(256, 1, 1)
fn demod_chroma(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= params.clen {
        return;
    }
    let idx = params.cstart_rel + k;
    if idx >= params.stream_len {
        dst_f32_a[k] = 0.0;
        dst_f32_b[k] = 0.0;
        return;
    }

    let g_off = params.g_rem_0 + k * OS_FACTOR;
    let parity = (params.field_idx0_mod2 + (g_off / params.field_rf)) & 1u;

    let col_sum = params.cstart_col0 + k;
    let line_off = col_sum / params.bb_per_line;
    let col = col_sum - line_off * params.bb_per_line;
    let line_mod8 = (params.cstart_line0_mod8 + line_off) & 7u;

    let rot = params.line_rot[parity * 8u + line_mod8];
    let cs = src_vec2_a[col];
    let pc = cs.x * rot.x - cs.y * rot.y;
    let ps = cs.x * rot.y + cs.y * rot.x;

    let u = 2.0 * src_f32_a[idx];
    dst_f32_a[k] = u * pc;
    dst_f32_b[k] = -u * ps;
}

// ---- Stage 2: Per-field sync separator, AFC, clamp, burst, APC/PLL, ACC ----

@compute @workgroup_size(128, 1, 1)
fn line_sync_and_lock(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let field = wg_id.x;
    let lid = local_id.x;
    let zm = params.zero_mask;

    let field_line0_local = select(params.field0_line0_local, params.field1_line0_local, field == 1u);
    let field_mod2 = select(params.field0_mod2, params.field1_mod2, field == 1u);

    if lid == 0u {
        smem_b[0] = 0.0;
        smem_b[1] = 0.0;
    }
    workgroupBarrier();

    var phi_s = vec2<f32>(0.0, 0.0);
    var freq_s = vec2<f32>(0.0, 0.0);
    var g_s = vec2<f32>(0.0, 0.0);

    for (var j = 0u; j < params.field_active_lines; j = j + 1u) {
        let n0_local = field_line0_local + i32(j * params.bb_per_line);
        let pred_err = select(vec2<f32>(smem_b[0], smem_b[1]), vec2<f32>(0.0, 0.0), j == 0u);

        let c = n0_local + round_away_zero_i32(pred_err.x + pred_err.y);
        let lo = max(c - 45, 10);
        let hi = min(c + 45, i32(params.stream_len) - 60);
        let count = max(hi - lo, 0);

        if i32(lid) < count {
            let idx = lo + i32(lid);
            let d = src_f32_a[u32(idx - 2)] - src_f32_a[u32(idx + 2)];
            let d_prev = src_f32_a[u32(idx - 3)] - src_f32_a[u32(idx + 1)];
            let d_next = src_f32_a[u32(idx - 1)] - src_f32_a[u32(idx + 3)];
            let is_max = (d >= 14.0) && (d >= d_prev) && (d >= d_next);
            smem_a[lid] = select(-1.0, d, is_max);
        } else {
            smem_a[lid] = -1.0;
        }

        workgroupBarrier();

        if lid == 0u {
            var has_meas = false;
            var meas_j_idx = 0;
            var meas_frac = 0.0;

            for (var attempt = 0u; attempt < 6u; attempt = attempt + 1u) {
                var best_k = -1;
                var best_d = 0.0;
                for (var k = 0; k < count; k = k + 1) {
                    let d = smem_a[u32(k)];
                    if d >= 14.0 && (best_k < 0 || d > best_d) {
                        best_d = d;
                        best_k = k;
                    }
                }
                if best_k < 0 {
                    break;
                }
                smem_a[u32(best_k)] = -1.0;

                let i = lo + best_k;
                var tip_sum = 0.0;
                for (var t = 8; t < 24; t = t + 1) {
                    tip_sum += src_f32_a[u32(i + t)];
                }
                let tip = tip_sum / 16.0;
                // within 25 IRE of the raster's sync level, and flat for the 32 samples after
                if tip < params.sync_ire - 25.0 || tip > params.sync_ire + 25.0 {
                    continue;
                }
                var rest_sum = 0.0;
                for (var t = 24; t < 56; t = t + 1) {
                    rest_sum += src_f32_a[u32(i + t)];
                }
                if rest_sum / 32.0 < tip + 0.25 * params.sync_ire {
                    continue;
                }
                let mid = tip - 0.5 * params.sync_ire;
                if src_f32_a[u32(i - 6)] < mid + 5.0 {
                    continue;
                }
                var jj = i - 6;
                while (jj < i + 6) && !(src_f32_a[u32(jj)] >= mid && src_f32_a[u32(jj + 1)] < mid) {
                    jj = jj + 1;
                }
                if !(src_f32_a[u32(jj)] >= mid && src_f32_a[u32(jj + 1)] < mid) {
                    continue;
                }
                var low_cnt = 0u;
                for (var k = 1; k <= 50; k = k + 1) {
                    if src_f32_a[u32(jj + k)] < mid + 10.0 {
                        low_cnt = low_cnt + 1u;
                    }
                }
                if low_cnt < 44u {
                    continue;
                }
                meas_j_idx = jj;
                meas_frac = (src_f32_a[u32(jj)] - mid) / (src_f32_a[u32(jj)] - src_f32_a[u32(jj + 1)]);
                has_meas = true;
                break;
            }

            var err_s_est = pred_err;
            var s_blank_ref_err = pred_err;
            if has_meas {
                let meas_err = df_add_f32(vec2<f32>(f32(meas_j_idx - n0_local), 0.0), meas_frac, zm);
                if j == 0u {
                    err_s_est = meas_err;
                } else {
                    let diff = df_sub(meas_err, pred_err, zm);
                    err_s_est = df_add(pred_err, df_mul_f32(diff, params.afc_alpha, zm), zm);
                }
                s_blank_ref_err = meas_err;
            }
            smem_b[0] = err_s_est.x;
            smem_b[1] = err_s_est.y;

            // Back-porch clamp
            var off = 0.0;
            if params.clamp_en != 0u {
                let b0 = n0_local + round_away_zero_i32(s_blank_ref_err.x + s_blank_ref_err.y + 120.0);
                if b0 >= 0 && (b0 + 14) < i32(params.stream_len) {
                    var sum_bp = 0.0;
                    for (var k = 0; k < 14; k = k + 1) {
                        sum_bp += src_f32_a[u32(b0 + k)];
                    }
                    off = sum_bp / 14.0;
                }
            }

            // Burst measurement
            let b0_cstart = (n0_local - params.cstart_offset_from_bb0)
                + round_away_zero_i32(s_blank_ref_err.x + s_blank_ref_err.y + f32(params.burst_measure_start) + params.chroma_delay);
            var br_sum = 0.0;
            var bi_sum = 0.0;
            let max_cidx = i32(params.clen) - 1;
            for (var i = 0u; i < params.burst_measure_len; i = i + 1u) {
                let cidx = u32(clamp(b0_cstart + i32(i), 0, max_cidx));
                br_sum += src_f32_b[cidx];
                bi_sum += src_f32_c[cidx];
            }
            let br = br_sum / f32(params.burst_measure_len);
            let bi = bi_sum / f32(params.burst_measure_len);
            let bmag = sqrt(br * br + bi * bi);
            let b_ang = select(atan2(bi, br), 0.0, br == 0.0 && bi == 0.0);

            let is_v_sw = ((field_mod2 + j) & 1u) == 1u;
            var ref_ang_df = params.pi_two_pi_df.xy;
            if params.is_pal_std != 0u {
                let mult = select(0.75, -0.75, is_v_sw);
                ref_ang_df = df_mul_f32(params.pi_two_pi_df.xy, mult, zm);
            }
            let phi_df = df_sub(vec2<f32>(b_ang, 0.0), ref_ang_df, zm);
            let killed = bmag < params.kill_thresh_abs;

            if j == 0u {
                // no burst on the field's first line: the loop starts at its reference phase, as the host decoder
                phi_s = select(wrap_pi_df(phi_df, zm), vec2<f32>(0.0, 0.0), killed);
                freq_s = vec2<f32>(0.0, 0.0);
                // the ACC stops at its amplifier's largest gain
                g_s = vec2<f32>(min(log(params.burst_nominal / max(bmag, 1.0e-9)), log(params.acc_max_gain)), 0.0);
            } else {
                if params.chroma_pll_en != 0u {
                    if !killed {
                        let err = wrap_pi_df(df_sub(wrap_pi_df(phi_df, zm), phi_s, zm), zm);
                        freq_s = df_add(freq_s, df_mul_f32(err, params.pll_ki, zm), zm);
                        phi_s = wrap_pi_df(df_add(df_add(phi_s, freq_s, zm), df_mul_f32(err, params.pll_kp, zm), zm), zm);
                    } else {
                        phi_s = wrap_pi_df(df_add(phi_s, freq_s, zm), zm);
                    }
                } else if !killed {
                    // the APC holds its phase through a burst dropout
                    let err = wrap_pi_df(df_sub(wrap_pi_df(phi_df, zm), phi_s, zm), zm);
                    phi_s = df_add(phi_s, df_mul_f32(err, params.apc_alpha, zm), zm);
                }
                let g = min(log(params.burst_nominal / max(bmag, 1.0e-9)), log(params.acc_max_gain));
                let g_diff = df_add_f32(vec2<f32>(-g_s.x, -g_s.y), g, zm);
                g_s = df_add(g_s, df_mul_f32(g_diff, params.acc_alpha, zm), zm);
            }

            let exp_gs = exp(g_s.x) * (1.0 + g_s.y);
            let gain = min(exp_gs, params.acc_max_gain);
            let scale = gain * params.scale_const;

            let a = -phi_s.x;
            let da = -phi_s.y;
            let u_ang = a / TWO_PI_F32;
            let ca = cos_2pi(u_ang);
            let sa = sin_2pi(u_ang);
            let cr = ca - da * sa;
            let sr = sa + da * ca;

            var e_floor = floor(err_s_est.x);
            var rem = df_add_f32(err_s_est, -e_floor, zm);
            var frac = rem.x + rem.y;
            if frac >= 1.0 {
                e_floor = e_floor + 1.0;
                rem = df_add_f32(rem, -1.0, zm);
                frac = rem.x + rem.y;
            } else if frac < 0.0 {
                e_floor = e_floor - 1.0;
                rem = df_add_f32(rem, 1.0, zm);
                frac = rem.x + rem.y;
            }
            frac = clamp(frac, 0.0, 0.99999994);
            let int_off = i32(e_floor);

            dst_lines[field * params.field_active_lines + j] = LineState(
                n0_local + int_off,
                frac,
                (n0_local - params.cstart_offset_from_bb0) + int_off,
                off,
                cr,
                sr,
                scale,
                select(0u, 1u, killed),
            );
        }

        workgroupBarrier();
    }
}

// ---- Stage 3a: Video-stage interference helper & active-line resampling ----

fn lte_subframe_active(s_off: i32) -> bool {
    let bit = s_off + 2;
    if bit < 0 || bit >= 64 {
        return false;
    }
    let b = u32(bit);
    let word = select(params.lte_mask_lo, params.lte_mask_hi, b >= 32u);
    return ((word >> (b & 31u)) & 1u) != 0u;
}

fn eval_outside_luma(g_rel: i32, y_in: f32) -> f32 {
    let zm = params.zero_mask;
    let inv_fs = vec2<f32>(params.inv_fs_rf_hi, params.inv_fs_rf_lo);
    let g_f = f32(g_rel);
    let t_rel = df_mul_f32(inv_fs, g_f, zm);

    var ire = 0.0;
    var gn = 0.0;

    if params.phone_on != 0u {
        var e2_ire = params.phone_const_e2;
        if params.approach_s > 0.0 {
            let t_rem = df_sub(vec2<f32>(params.t_rem_approach_hi, params.t_rem_approach_lo), t_rel, zm);
            let t_rem_s = t_rem.x + t_rem.y;
            if t_rem_s > 0.0 {
                let app = 1.0 + 3.0 * (t_rem_s / params.approach_s);
                let d = params.phone_dist_m * app;
                let kd = params.phone_kd_factor * d;
                let kd2 = kd * kd;
                let near_sq = 1.0 - 1.0 / kd2 + 1.0 / (kd2 * kd2);
                e2_ire = (params.phone_k_field * params.phone_k_field) / (d * d) * near_sq * params.phone_ire_scale;
            }
        }

        var env = 0.0;
        if params.phone_mode == 1u || params.phone_mode == 2u {
            let gsm_frame = vec2<f32>(params.gsm_frame_s_hi, params.gsm_frame_s_lo);
            let t_sum = df_add(vec2<f32>(params.gsm_t0_hi, params.gsm_t0_lo), t_rel, zm);
            let k_w = floor((t_sum.x + t_sum.y) / params.gsm_frame_s_hi);
            var u_df = df_sub(t_sum, df_mul_f32(gsm_frame, k_w, zm), zm);
            if (u_df.x + u_df.y) < 0.0 {
                u_df = df_add(u_df, gsm_frame, zm);
            } else if (u_df.x + u_df.y) >= params.gsm_frame_s_hi {
                u_df = df_sub(u_df, gsm_frame, zm);
            }
            let u = u_df.x + u_df.y;
            if u >= 0.0 && u < params.gsm_slot_s {
                let rise = select(0.5 * (1.0 - cos_2pi(0.5 * u / GSM_RAMP_S)), 1.0, u >= GSM_RAMP_S);
                let left = params.gsm_slot_s - u;
                let fall = select(0.5 * (1.0 - cos_2pi(0.5 * left / GSM_RAMP_S)), 1.0, left >= GSM_RAMP_S);
                env = rise * fall;
            }
        } else if params.phone_mode == 3u {
            let t_loc = df_add(vec2<f32>(params.lte_t0_hi, params.lte_t0_lo), t_rel, zm);
            let t_ms = df_mul_f32(t_loc, 1000.0, zm);
            let s_f = df_floor(t_ms);
            let s_off = i32(s_f);
            if lte_subframe_active(s_off) {
                let u_ms_df = df_add_f32(t_ms, -s_f, zm);
                let u_ms = u_ms_df.x + u_ms_df.y;
                var rise = 1.0;
                if u_ms < LTE_RAMP_MS && !lte_subframe_active(s_off - 1) {
                    rise = 0.5 * (1.0 - cos_2pi(0.5 * u_ms / LTE_RAMP_MS));
                }
                let left_ms_df = df_add_f32(vec2<f32>(-u_ms_df.x, -u_ms_df.y), 1.0, zm);
                let left_ms = left_ms_df.x + left_ms_df.y;
                var fall = 1.0;
                if left_ms < LTE_RAMP_MS && !lte_subframe_active(s_off + 1) {
                    fall = 0.5 * (1.0 - cos_2pi(0.5 * left_ms / LTE_RAMP_MS));
                }
                env = rise * fall;
            }
        }
        ire += e2_ire * (env - params.phone_mean_env);
    }

    if params.am_on != 0u {
        var prog = 0.0;
        for (var k = 0u; k < 10u; k = k + 1u) {
            let p = params.am_partials[k];
            let st = params.am_steps[k];
            let cyc_step = df_mul_f32(st.xy, g_f, zm);
            let ph_df = df_add(p.xy, cyc_step, zm);
            let frac = df_fract(ph_df, zm);
            prog += p.z * sin_2pi(frac);
        }
        let env = 1.0 + params.am_depth * prog;
        ire += params.am_scale * (env * env - 1.0);
    }

    if params.ground_on != 0u {
        let m_step = vec2<f32>(params.mains_step_hi, params.mains_step_lo);
        let m_phi0 = vec2<f32>(params.mains_phi0_hi, params.mains_phi0_lo);
        let ph_df = df_add(m_phi0, df_mul_f32(m_step, g_f, zm), zm);
        let s = sin_2pi(df_fract(ph_df, zm));
        let s3 = s * s * s;
        let sin3 = 3.0 * s - 4.0 * s3;
        let sin5 = 5.0 * s - 20.0 * s3 + 16.0 * s3 * s * s;
        let hum_unnorm = s + MAINS_H3 * sin3 + MAINS_H5 * sin5;
        ire += params.ground_add_scale * hum_unnorm;
        gn = params.ground_gain_scale * hum_unnorm;
    }

    if params.dimmer_on != 0u {
        let k_frac_df = vec2<f32>(params.dimmer_k_frac_hi, params.dimmer_k_frac_lo);
        let k_step_df = vec2<f32>(params.dimmer_two_freq_step_hi, params.dimmer_two_freq_step_lo);
        let idx_rel_df = df_add(k_frac_df, df_mul_f32(k_step_df, g_f, zm), zm);
        let idx_rel_s = idx_rel_df.x + idx_rel_df.y;
        let first_k = i32(ceil(idx_rel_s - params.dimmer_window_s * params.dimmer_two_freq));
        let last_k = i32(floor(idx_rel_s));
        var d_sum = 0.0;
        if first_k <= last_k {
            for (var k_off = first_k; k_off <= last_k; k_off = k_off + 1) {
                let age_df = df_add_f32(idx_rel_df, -f32(k_off), zm);
                let age = (age_df.x / params.dimmer_two_freq) + (age_df.y / params.dimmer_two_freq);
                if age >= 0.0 && age <= params.dimmer_window_s {
                    let par = (i32(params.dimmer_k_base_mod2) + k_off) & 1;
                    let sign_k = select(1.0, -1.0, par == 1);
                    let ring_cyc = df_fract(df_mul_f32(age_df, params.dimmer_ring_hz / params.dimmer_two_freq, zm), zm);
                    d_sum += sign_k * params.dimmer_scale * exp(-age * params.dimmer_inv_tau)
                        * sin_2pi(ring_cyc);
                }
            }
        }
        ire += d_sum;
    }

    return y_in * (1.0 + gn) + ire;
}

@compute @workgroup_size(256, 1, 1)
fn resample_and_luma(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let total = 2u * params.field_active_lines * params.active_w;
    if tid >= total {
        return;
    }
    let line_idx = tid / params.active_w;
    let x = tid - line_idx * params.active_w;
    let field = line_idx / params.field_active_lines;
    let j = line_idx - field * params.field_active_lines;
    let frame_line = select(params.field0_first_line, params.field1_first_line, field == 1u) + j;

    let ls = src_lines[line_idx];

    // Resample luma via Catmull-Rom cubic
    let max_lidx = i32(params.stream_len) - 1;
    let y_i = ls.s_est_int + i32(params.active_start + x);
    let yp0 = src_f32_a[u32(clamp(y_i - 1, 0, max_lidx))];
    let yp1 = src_f32_a[u32(clamp(y_i, 0, max_lidx))];
    let yp2 = src_f32_a[u32(clamp(y_i + 1, 0, max_lidx))];
    let yp3 = src_f32_a[u32(clamp(y_i + 2, 0, max_lidx))];
    var y = eval_cubic(yp0, yp1, yp2, yp3, ls.s_est_frac) - ls.off;

    if params.outside_en == OUTSIDE_OWN {
        let g_rel = (y_i - params.frame0_local) * i32(OS_FACTOR) + round_away_zero_i32(ls.s_est_frac * 3.0);
        y = eval_outside_luma(g_rel, y);
    } else if params.outside_en == OUTSIDE_HOST {
        let term = outside_terms[tid];
        y = y * (1.0 + term.x) + term.y;
    }

    let out_idx = frame_line * params.bb_per_line + params.active_start + x;
    dst_f32_a[out_idx] = y;

    if ls.killed != 0u {
        dst_vec2_a[tid] = vec2<f32>(0.0, 0.0);
        return;
    }

    var c_frac = ls.s_est_frac + params.chroma_delay_frac;
    var c_carry = 0;
    if c_frac >= 1.0 {
        c_frac = c_frac - 1.0;
        c_carry = 1;
    }
    let c_i = ls.s_cstart_int + i32(params.active_start + x) + params.chroma_delay_int + c_carry;
    let max_cidx = i32(params.clen) - 1;
    let ci0 = u32(clamp(c_i - 1, 0, max_cidx));
    let ci1 = u32(clamp(c_i, 0, max_cidx));
    let ci2 = u32(clamp(c_i + 1, 0, max_cidx));
    let ci3 = u32(clamp(c_i + 2, 0, max_cidx));

    let r = eval_cubic(src_f32_b[ci0], src_f32_b[ci1], src_f32_b[ci2], src_f32_b[ci3], c_frac);
    let im = eval_cubic(src_f32_c[ci0], src_f32_c[ci1], src_f32_c[ci2], src_f32_c[ci3], c_frac);

    let rr = r * ls.cr - im * ls.sr;
    let ii = r * ls.sr + im * ls.cr;
    dst_vec2_a[tid] = vec2<f32>(rr * ls.scale, ii * ls.scale);
}

// ---- Stage 3b: Deck comb, PAL-60 V switch, and TV colour decoder ----

fn eval_deck_out(field: u32, j: u32, x: u32) -> vec2<f32> {
    let line_idx = field * params.field_active_lines + j;
    let cur = src_vec2_a[line_idx * params.active_w + x];
    var c = cur;
    if params.comb_en != 0u && j >= params.comb_lines {
        let old = src_vec2_a[(line_idx - params.comb_lines) * params.active_w + x];
        c = 0.5 * (cur + old);
    }
    if params.pal60_en != 0u {
        let mod2 = select(params.field0_mod2, params.field1_mod2, field == 1u);
        if ((mod2 + j) & 1u) == 1u {
            c.y = -c.y;
        }
    }
    return c;
}

fn tv_rotate(a: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        a.x * params.tv_rot_c - a.y * params.tv_rot_s,
        a.x * params.tv_rot_s + a.y * params.tv_rot_c,
    );
}

@compute @workgroup_size(256, 1, 1)
fn chroma_comb_tv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let total = 2u * params.field_active_lines * params.active_w;
    if tid >= total {
        return;
    }
    let line_idx = tid / params.active_w;
    let x = tid - line_idx * params.active_w;
    let field = line_idx / params.field_active_lines;
    let j = line_idx - field * params.field_active_lines;
    let frame_line = select(params.field0_first_line, params.field1_first_line, field == 1u) + j;

    let cur_deck = eval_deck_out(field, j, x);
    var out_c = cur_deck;
    if params.tv_is_pal == 0u {
        out_c = tv_rotate(cur_deck);
    } else {
        let cur_rot = tv_rotate(cur_deck);
        let mod2 = select(params.field0_mod2, params.field1_mod2, field == 1u);
        let switched = ((mod2 + j) & 1u) == 1u;
        let sv = select(1.0, -1.0, switched);
        if params.delay_line_en != 0u && j > 0u {
            let prev_rot = tv_rotate(eval_deck_out(field, j - 1u, x));
            out_c = vec2<f32>(0.5 * (cur_rot.x + prev_rot.x), sv * 0.5 * (cur_rot.y - prev_rot.y));
        } else {
            out_c = vec2<f32>(cur_rot.x, sv * cur_rot.y);
        }
    }

    let out_idx = frame_line * params.bb_per_line + params.active_start + x;
    dst_f32_a[out_idx] = out_c.x;
    dst_f32_b[out_idx] = out_c.y;
}

// ---- Stage 4: Optional composite Y/C modulate and separation ----

fn comp_subcarrier(frame_line: u32, x: u32) -> vec2<f32> {
    if comp_params.is_pal == 0u {
        let q = (2u * comp_params.ntsc_frame_mod2 + 2u * frame_line + x) & 3u;
        let s = select(select(0.0, 1.0, q == 1u), -1.0, q == 3u);
        let c = select(select(0.0, 1.0, q == 0u), -1.0, q == 2u);
        return vec2<f32>(s, c);
    }
    let sample_idx = frame_line * comp_params.bb_per_line + x;
    let k_hi = sample_idx >> 10u;
    let k_lo = sample_idx & 1023u;
    let c_hi = fract(f32(k_hi) * comp_params.pal_s10_q) + fract(f32(k_lo) * comp_params.pal_s1_q);
    let c_lo = f32(k_hi) * comp_params.pal_s10_lo + f32(k_lo) * comp_params.pal_s1_lo;
    let frac = fract(comp_params.pal_phi0_hi + (comp_params.pal_phi0_lo + c_hi + c_lo));
    return vec2<f32>(sin_2pi(frac), cos_2pi(frac));
}

@compute @workgroup_size(256, 1, 1)
fn composite_modulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let total = comp_params.active_h * comp_params.bb_per_line;
    if tid >= total {
        return;
    }
    let line_idx = tid / comp_params.bb_per_line;
    let x = tid - line_idx * comp_params.bb_per_line;
    let field = line_idx / comp_params.field_active_lines;
    let j = line_idx - field * comp_params.field_active_lines;
    let frame_line = select(comp_params.field0_first_line, comp_params.field1_first_line, field == 1u) + j;

    let base_idx = frame_line * comp_params.bb_per_line + x;
    let y_val = src_f32_a[base_idx];

    var chroma = 0.0;
    if x >= comp_params.active_start && x < comp_params.active_start + comp_params.active_w {
        let sc = comp_subcarrier(frame_line, x);
        let cu = src_f32_b[base_idx];
        let cv = src_f32_c[base_idx];
        if comp_params.is_pal != 0u {
            let switched = ((comp_params.frame_line0_mod2 + frame_line) & 1u) == 1u;
            let s_v = select(1.0, -1.0, switched);
            chroma = cu * sc.x + s_v * cv * sc.y;
        } else {
            chroma = cu * sc.x + cv * sc.y;
        }
    }
    dst_f32_a[tid] = y_val + chroma;
}

@compute @workgroup_size(256, 1, 1)
fn composite_sep_demod(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let line_idx = wg_id.x;
    let tid = local_id.x;
    let field = line_idx / comp_params.field_active_lines;
    let j = line_idx - field * comp_params.field_active_lines;
    let frame_line = select(comp_params.field0_first_line, comp_params.field1_first_line, field == 1u) + j;

    let comp_row = line_idx * comp_params.bb_per_line;
    let out_row = frame_line * comp_params.bb_per_line;
    let bpl = comp_params.bb_per_line;
    let max_x = i32(bpl) - 1;

    // 1. Load composite line into smem_a
    for (var x = tid; x < bpl; x = x + WG_1D) {
        smem_a[x] = src_f32_a[comp_row + x];
    }
    workgroupBarrier();

    // 2. Separate chroma into smem_b and update active luma
    let step = comp_params.comb_step;
    let use_comb1 = (comp_params.decoder == 1u) && (j >= step);
    let use_comb2 = (comp_params.decoder == 2u) && (j >= step) && (j + step < comp_params.field_active_lines);

    for (var x = tid; x < bpl; x = x + WG_1D) {
        var chroma = 0.0;
        if use_comb1 {
            let prev = src_f32_a[(line_idx - step) * bpl + x];
            chroma = 0.5 * (smem_a[x] - prev);
        } else if use_comb2 {
            let prev = src_f32_a[(line_idx - step) * bpl + x];
            let next = src_f32_a[(line_idx + step) * bpl + x];
            chroma = 0.25 * (2.0 * smem_a[x] - prev - next);
        } else {
            var acc = 0.0;
            for (var t = 0u; t < comp_params.bp_len; t = t + 1u) {
                let sx = clamp(i32(x) + i32(t) - i32(comp_params.bp_half), 0, max_x);
                acc += src_f32_b[t] * smem_a[u32(sx)];
            }
            chroma = acc;
        }
        smem_b[x] = chroma;
        if x >= comp_params.active_start && x < comp_params.active_start + comp_params.active_w {
            dst_f32_a[out_row + x] = smem_a[x] - chroma;
        }
    }
    workgroupBarrier();

    // 3. Synchronous demodulation into (smem_a, smem_c)
    let switched = ((comp_params.frame_line0_mod2 + frame_line) & 1u) == 1u;
    let s_v = select(1.0, -1.0, switched);

    for (var x = tid; x < bpl; x = x + WG_1D) {
        let sc = comp_subcarrier(frame_line, x);
        let c_val = smem_b[x];
        let u = 2.0 * c_val * sc.x;
        let v = 2.0 * c_val * sc.y;
        if comp_params.is_pal != 0u {
            smem_a[x] = u;
            smem_c[x] = v * s_v;
        } else {
            smem_a[x] = -u * comp_params.iq_sin + v * comp_params.iq_cos;
            smem_c[x] = u * comp_params.iq_cos + v * comp_params.iq_sin;
        }
    }
    workgroupBarrier();

    // 4. Low-pass filter both components and write active chroma
    let act_end = comp_params.active_start + comp_params.active_w;
    for (var x = tid; x < bpl; x = x + WG_1D) {
        if x >= comp_params.active_start && x < act_end {
            var fa = 0.0;
            for (var t = 0u; t < comp_params.lpf_i_len; t = t + 1u) {
                let sx = clamp(i32(x) + i32(t) - i32(comp_params.lpf_i_half), 0, max_x);
                fa += src_f32_c[t] * smem_a[u32(sx)];
            }
            var fc = 0.0;
            for (var t = 0u; t < comp_params.lpf_q_len; t = t + 1u) {
                let sx = clamp(i32(x) + i32(t) - i32(comp_params.lpf_q_half), 0, max_x);
                fc += src_f32_c[comp_params.lpf_i_len + t] * smem_c[u32(sx)];
            }
            if comp_params.is_pal != 0u {
                dst_f32_b[out_row + x] = fa;
                dst_f32_c[out_row + x] = fc;
            } else {
                dst_f32_b[out_row + x] = -fa * comp_params.iq_sin + fc * comp_params.iq_cos;
                dst_f32_c[out_row + x] = fa * comp_params.iq_cos + fc * comp_params.iq_sin;
            }
        }
    }
}

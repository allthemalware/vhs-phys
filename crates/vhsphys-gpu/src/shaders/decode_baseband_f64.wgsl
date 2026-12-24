// Continuous-baseband television decoding and composite Y/C separation kernels
// using native IEEE-754 binary64 arithmetic when SHADER_F64 is available.
// Expects `math_f64.wgsl` to be prepended ahead of this module.
//
// Invariants: zero decoupled look-back, <= 8 storage buffers per stage,
// <= 16,384 B workgroup storage.

const WG_1D: u32 = 256u;
const SYNC_WG_SIZE: u32 = 128u;
const MAX_BB_PER_LINE: u32 = 910u;
const OS_FACTOR: u32 = 3u;

// Values of `outside_en`: the outside world's terms are evaluated here, or are the host's (one pair per pixel).
const OUTSIDE_OWN: u32 = 1u;
const OUTSIDE_HOST: u32 = 2u;

const DECODE_PI_F64: f64 = 3.14159265358979323846lf;
const DECODE_TWO_PI_F64: f64 = 6.28318530717958647693lf;

const GSM_RAMP_S_F64: f64 = 28.0e-6lf;
const LTE_RAMP_MS_F64: f64 = 0.01lf;
const MAINS_H3_F64: f64 = 0.2lf;
const MAINS_H5_F64: f64 = 0.1lf;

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
    frame_bb: u32,

    phone_on: u32,
    phone_mode: u32,
    am_on: u32,
    ground_on: u32,

    dimmer_on: u32,
    lte_mask_lo: u32,
    lte_mask_hi: u32,
    chroma_delay_int: i32,

    dimmer_k_base_mod2: u32,
    _pad_u0: u32,
    _pad_u1: u32,
    _pad_u2: u32,

    sync_ire: f64,
    afc_alpha: f64,
    apc_alpha: f64,
    acc_alpha: f64,

    pll_kp: f64,
    pll_ki: f64,
    acc_max_gain: f64,
    kill_thresh_abs: f64,

    burst_nominal: f64,
    scale_const: f64,
    chroma_delay: f64,
    chroma_delay_frac: f64,

    tv_rot_c: f64,
    tv_rot_s: f64,
    inv_fs_rf: f64,
    approach_s: f64,

    t_rem_approach: f64,
    phone_const_e2: f64,
    phone_k_field: f64,
    phone_dist_m: f64,

    phone_kd_factor: f64,
    phone_ire_scale: f64,
    phone_mean_env: f64,
    gsm_t0: f64,

    gsm_frame_s: f64,
    gsm_slot_s: f64,
    lte_t0: f64,
    am_scale: f64,

    am_depth: f64,
    ground_add_scale: f64,
    ground_gain_scale: f64,
    mains_phi0: f64,

    mains_step: f64,
    dimmer_scale: f64,
    dimmer_k_frac: f64,
    dimmer_two_freq: f64,

    dimmer_two_freq_step: f64,
    dimmer_inv_tau: f64,
    dimmer_window_s: f64,
    dimmer_ring_hz: f64,

    // line_rot[parity * 8 + line_mod8] = (rc, rs, 0, 0)
    line_rot: array<vec4<f32>, 16>,
    // am_partials[k] = (phi0, amp_k)
    am_partials: array<vec2<f64>, 10>,
    // am_steps[k] = (step_cycles_per_rf, 0)
    am_steps: array<vec2<f64>, 10>,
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
    _pad0: u32,
    _pad1: u32,

    iq_sin: f64,
    iq_cos: f64,
    pal_phi0: f64,
    pal_step: f64,
}

struct LineState {
    s_est_int: i32,
    s_cstart_int: i32,
    killed: u32,
    _pad0: u32,

    s_est_frac: f64,
    off: f64,
    cr: f64,
    sr: f64,

    scale: f64,
    _pad1: f64,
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

// Combined workgroup storage across the module is 3 * 910 * 4 + 8 = 10,928 bytes (<= 16,384 B).
var<workgroup> smem_a: array<f32, MAX_BB_PER_LINE>;
var<workgroup> smem_b: array<f32, MAX_BB_PER_LINE>;
var<workgroup> smem_c: array<f32, MAX_BB_PER_LINE>;
var<workgroup> smem_pred_err_f64: f64;

fn fract_f64(x: f64) -> f64 {
    return x - floor(x);
}

fn wrap_pi_f64(a: f64) -> f64 {
    let t = a + DECODE_PI_F64;
    let k = floor(t / DECODE_TWO_PI_F64);
    var r = t - k * DECODE_TWO_PI_F64;
    if r < 0.0lf {
        r = r + DECODE_TWO_PI_F64;
    } else if r >= DECODE_TWO_PI_F64 {
        r = r - DECODE_TWO_PI_F64;
    }
    return r - DECODE_PI_F64;
}

fn round_away_zero_i32_f64(x: f64) -> i32 {
    return select(i32(floor(x + 0.5lf)), i32(ceil(x - 0.5lf)), x < 0.0lf);
}

fn eval_cubic_f64(p0: f64, p1: f64, p2: f64, p3: f64, t: f64) -> f64 {
    let a = -0.5lf * p0 + 1.5lf * p1 - 1.5lf * p2 + 0.5lf * p3;
    let b = p0 - 2.5lf * p1 + 2.0lf * p2 - 0.5lf * p3;
    let c = -0.5lf * p0 + 0.5lf * p2;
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
    let pc = f64(cs.x) * f64(rot.x) - f64(cs.y) * f64(rot.y);
    let ps = f64(cs.x) * f64(rot.y) + f64(cs.y) * f64(rot.x);

    let u = 2.0lf * f64(src_f32_a[idx]);
    dst_f32_a[k] = f32(u * pc);
    dst_f32_b[k] = f32(-u * ps);
}

// ---- Stage 2: Per-field sync separator, AFC, clamp, burst, APC/PLL, ACC ----

@compute @workgroup_size(128, 1, 1)
fn line_sync_and_lock(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let field = wg_id.x;
    let lid = local_id.x;

    let field_line0_local = select(params.field0_line0_local, params.field1_line0_local, field == 1u);
    let field_mod2 = select(params.field0_mod2, params.field1_mod2, field == 1u);

    if lid == 0u {
        smem_pred_err_f64 = 0.0lf;
    }
    workgroupBarrier();

    var phi_s = 0.0lf;
    var freq_s = 0.0lf;
    var g_s = 0.0lf;

    for (var j = 0u; j < params.field_active_lines; j = j + 1u) {
        let n0_local = field_line0_local + i32(j * params.bb_per_line);
        let pred_err = select(smem_pred_err_f64, 0.0lf, j == 0u);

        let c = n0_local + round_away_zero_i32_f64(pred_err);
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
            var meas_frac = 0.0lf;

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
                var tip_sum = 0.0lf;
                for (var t = 8; t < 24; t = t + 1) {
                    tip_sum += f64(src_f32_a[u32(i + t)]);
                }
                let tip = tip_sum / 16.0lf;
                // within 25 IRE of the raster's sync level, and flat for the 32 samples after
                if tip < params.sync_ire - 25.0lf || tip > params.sync_ire + 25.0lf {
                    continue;
                }
                var rest_sum = 0.0lf;
                for (var t = 24; t < 56; t = t + 1) {
                    rest_sum += f64(src_f32_a[u32(i + t)]);
                }
                if rest_sum / 32.0lf < tip + 0.25lf * params.sync_ire {
                    continue;
                }
                let mid = tip - 0.5lf * params.sync_ire;
                if f64(src_f32_a[u32(i - 6)]) < mid + 5.0lf {
                    continue;
                }
                var jj = i - 6;
                while (jj < i + 6)
                    && !(f64(src_f32_a[u32(jj)]) >= mid && f64(src_f32_a[u32(jj + 1)]) < mid)
                {
                    jj = jj + 1;
                }
                if !(f64(src_f32_a[u32(jj)]) >= mid && f64(src_f32_a[u32(jj + 1)]) < mid) {
                    continue;
                }
                var low_cnt = 0u;
                for (var k = 1; k <= 50; k = k + 1) {
                    if f64(src_f32_a[u32(jj + k)]) < mid + 10.0lf {
                        low_cnt = low_cnt + 1u;
                    }
                }
                if low_cnt < 44u {
                    continue;
                }
                meas_j_idx = jj;
                let s0 = f64(src_f32_a[u32(jj)]);
                let s1 = f64(src_f32_a[u32(jj + 1)]);
                meas_frac = (s0 - mid) / (s0 - s1);
                has_meas = true;
                break;
            }

            var err_s_est = pred_err;
            var s_blank_ref_err = pred_err;
            if has_meas {
                let meas_err = f64(meas_j_idx - n0_local) + meas_frac;
                if j == 0u {
                    err_s_est = meas_err;
                } else {
                    err_s_est = pred_err + (meas_err - pred_err) * params.afc_alpha;
                }
                s_blank_ref_err = meas_err;
            }
            smem_pred_err_f64 = err_s_est;

            // Back-porch clamp
            var off = 0.0lf;
            if params.clamp_en != 0u {
                let b0 = n0_local + round_away_zero_i32_f64(s_blank_ref_err + 120.0lf);
                if b0 >= 0 && (b0 + 14) < i32(params.stream_len) {
                    var sum_bp = 0.0lf;
                    for (var k = 0; k < 14; k = k + 1) {
                        sum_bp += f64(src_f32_a[u32(b0 + k)]);
                    }
                    off = sum_bp / 14.0lf;
                }
            }

            // Burst measurement
            let b0_cstart = (n0_local - params.cstart_offset_from_bb0)
                + round_away_zero_i32_f64(
                    s_blank_ref_err + f64(params.burst_measure_start) + params.chroma_delay,
                );
            var br_sum = 0.0lf;
            var bi_sum = 0.0lf;
            let max_cidx = i32(params.clen) - 1;
            for (var i = 0u; i < params.burst_measure_len; i = i + 1u) {
                let cidx = u32(clamp(b0_cstart + i32(i), 0, max_cidx));
                br_sum += f64(src_f32_b[cidx]);
                bi_sum += f64(src_f32_c[cidx]);
            }
            let b_len_f = f64(params.burst_measure_len);
            let br = br_sum / b_len_f;
            let bi = bi_sum / b_len_f;
            let bmag = sqrt(br * br + bi * bi);
            let b_ang = select(atan2_f64(bi, br), 0.0lf, br == 0.0lf && bi == 0.0lf);

            let is_v_sw = ((field_mod2 + j) & 1u) == 1u;
            var ref_ang = DECODE_PI_F64;
            if params.is_pal_std != 0u {
                ref_ang = select(0.75lf * DECODE_PI_F64, -0.75lf * DECODE_PI_F64, is_v_sw);
            }
            let phi_meas = b_ang - ref_ang;
            let killed = bmag < params.kill_thresh_abs;

            if j == 0u {
                // no burst on the field's first line: the loop starts at its reference phase, as the host decoder
                phi_s = select(wrap_pi_f64(phi_meas), 0.0lf, killed);
                freq_s = 0.0lf;
                // the ACC stops at its amplifier's largest gain
                g_s = min(log_f64(params.burst_nominal / max(bmag, 1.0e-9lf)), log_f64(params.acc_max_gain));
            } else {
                if params.chroma_pll_en != 0u {
                    if !killed {
                        let err = wrap_pi_f64(wrap_pi_f64(phi_meas) - phi_s);
                        freq_s = freq_s + err * params.pll_ki;
                        phi_s = wrap_pi_f64(phi_s + freq_s + err * params.pll_kp);
                    } else {
                        phi_s = wrap_pi_f64(phi_s + freq_s);
                    }
                } else if !killed {
                    // the APC holds its phase through a burst dropout
                    let err = wrap_pi_f64(wrap_pi_f64(phi_meas) - phi_s);
                    phi_s = phi_s + err * params.apc_alpha;
                }
                let g = min(log_f64(params.burst_nominal / max(bmag, 1.0e-9lf)), log_f64(params.acc_max_gain));
                g_s = g_s + (g - g_s) * params.acc_alpha;
            }

            let exp_gs = exp_f64(g_s);
            let gain = min(exp_gs, params.acc_max_gain);
            let scale = gain * params.scale_const;

            let sc_rot = sincos_f64(-phi_s);
            let sr = sc_rot.x;
            let cr = sc_rot.y;

            var e_floor = floor(err_s_est);
            var frac = err_s_est - e_floor;
            if frac >= 1.0lf {
                e_floor = e_floor + 1.0lf;
                frac = frac - 1.0lf;
            } else if frac < 0.0lf {
                e_floor = e_floor - 1.0lf;
                frac = frac + 1.0lf;
            }
            frac = clamp(frac, 0.0lf, 0.9999999999999999lf);
            let int_off = i32(e_floor);

            dst_lines[field * params.field_active_lines + j] = LineState(
                n0_local + int_off,
                (n0_local - params.cstart_offset_from_bb0) + int_off,
                select(0u, 1u, killed),
                0u,
                frac,
                off,
                cr,
                sr,
                scale,
                0.0lf,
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

fn eval_outside_luma(g_rel: i32, y_in: f64) -> f64 {
    let g_f = f64(g_rel);
    let t_rel = g_f * params.inv_fs_rf;

    var ire = 0.0lf;
    var gn = 0.0lf;

    if params.phone_on != 0u {
        var e2_ire = params.phone_const_e2;
        if params.approach_s > 0.0lf {
            let t_rem_s = params.t_rem_approach - t_rel;
            if t_rem_s > 0.0lf {
                let app = 1.0lf + 3.0lf * (t_rem_s / params.approach_s);
                let d = params.phone_dist_m * app;
                let kd = params.phone_kd_factor * d;
                let kd2 = kd * kd;
                let near_sq = 1.0lf - 1.0lf / kd2 + 1.0lf / (kd2 * kd2);
                e2_ire = (params.phone_k_field * params.phone_k_field)
                    / (d * d)
                    * near_sq
                    * params.phone_ire_scale;
            }
        }

        var env = 0.0lf;
        if params.phone_mode == 1u || params.phone_mode == 2u {
            let t_sum = params.gsm_t0 + t_rel;
            let k_w = floor(t_sum / params.gsm_frame_s);
            var u = t_sum - k_w * params.gsm_frame_s;
            if u < 0.0lf {
                u = u + params.gsm_frame_s;
            } else if u >= params.gsm_frame_s {
                u = u - params.gsm_frame_s;
            }
            if u >= 0.0lf && u < params.gsm_slot_s {
                let rise = select(
                    0.5lf * (1.0lf - cos_2pi_f64(0.5lf * u / GSM_RAMP_S_F64)),
                    1.0lf,
                    u >= GSM_RAMP_S_F64,
                );
                let left = params.gsm_slot_s - u;
                let fall = select(
                    0.5lf * (1.0lf - cos_2pi_f64(0.5lf * left / GSM_RAMP_S_F64)),
                    1.0lf,
                    left >= GSM_RAMP_S_F64,
                );
                env = rise * fall;
            }
        } else if params.phone_mode == 3u {
            let t_loc = params.lte_t0 + t_rel;
            let t_ms = t_loc * 1000.0lf;
            let s_f = floor(t_ms);
            let s_off = i32(s_f);
            if lte_subframe_active(s_off) {
                let u_ms = t_ms - s_f;
                var rise = 1.0lf;
                if u_ms < LTE_RAMP_MS_F64 && !lte_subframe_active(s_off - 1) {
                    rise = 0.5lf * (1.0lf - cos_2pi_f64(0.5lf * u_ms / LTE_RAMP_MS_F64));
                }
                let left_ms = 1.0lf - u_ms;
                var fall = 1.0lf;
                if left_ms < LTE_RAMP_MS_F64 && !lte_subframe_active(s_off + 1) {
                    fall = 0.5lf * (1.0lf - cos_2pi_f64(0.5lf * left_ms / LTE_RAMP_MS_F64));
                }
                env = rise * fall;
            }
        }
        ire += e2_ire * (env - params.phone_mean_env);
    }

    if params.am_on != 0u {
        var prog = 0.0lf;
        for (var k = 0u; k < 10u; k = k + 1u) {
            let p = params.am_partials[k];
            let st = params.am_steps[k].x;
            let frac = fract_f64(p.x + g_f * st);
            prog += p.y * sin_2pi_f64(frac);
        }
        let env = 1.0lf + params.am_depth * prog;
        ire += params.am_scale * (env * env - 1.0lf);
    }

    if params.ground_on != 0u {
        let frac = fract_f64(params.mains_phi0 + g_f * params.mains_step);
        let s = sin_2pi_f64(frac);
        let s3 = s * s * s;
        let sin3 = 3.0lf * s - 4.0lf * s3;
        let sin5 = 5.0lf * s - 20.0lf * s3 + 16.0lf * s3 * s * s;
        let hum_unnorm = s + MAINS_H3_F64 * sin3 + MAINS_H5_F64 * sin5;
        ire += params.ground_add_scale * hum_unnorm;
        gn = params.ground_gain_scale * hum_unnorm;
    }

    if params.dimmer_on != 0u {
        let idx_rel = params.dimmer_k_frac + g_f * params.dimmer_two_freq_step;
        let first_k = i32(ceil(idx_rel - params.dimmer_window_s * params.dimmer_two_freq));
        let last_k = i32(floor(idx_rel));
        var d_sum = 0.0lf;
        if first_k <= last_k {
            for (var k_off = first_k; k_off <= last_k; k_off = k_off + 1) {
                let age_cyc = idx_rel - f64(k_off);
                let age = age_cyc / params.dimmer_two_freq;
                if age >= 0.0lf && age <= params.dimmer_window_s {
                    let par = (i32(params.dimmer_k_base_mod2) + k_off) & 1;
                    let sign_k = select(1.0lf, -1.0lf, par == 1);
                    let ring_cyc = fract_f64(
                        age_cyc * (params.dimmer_ring_hz / params.dimmer_two_freq),
                    );
                    d_sum += sign_k
                        * params.dimmer_scale
                        * exp_f64(-age * params.dimmer_inv_tau)
                        * sin_2pi_f64(ring_cyc);
                }
            }
        }
        ire += d_sum;
    }

    return y_in * (1.0lf + gn) + ire;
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

    // Resample luma via Catmull-Rom cubic in f64
    let max_lidx = i32(params.stream_len) - 1;
    let y_i = ls.s_est_int + i32(params.active_start + x);
    let yp0 = f64(src_f32_a[u32(clamp(y_i - 1, 0, max_lidx))]);
    let yp1 = f64(src_f32_a[u32(clamp(y_i, 0, max_lidx))]);
    let yp2 = f64(src_f32_a[u32(clamp(y_i + 1, 0, max_lidx))]);
    let yp3 = f64(src_f32_a[u32(clamp(y_i + 2, 0, max_lidx))]);
    var y = eval_cubic_f64(yp0, yp1, yp2, yp3, ls.s_est_frac) - ls.off;

    if params.outside_en == OUTSIDE_OWN {
        let g_rel = (y_i - params.frame0_local) * i32(OS_FACTOR)
            + round_away_zero_i32_f64(ls.s_est_frac * 3.0lf);
        y = eval_outside_luma(g_rel, y);
    } else if params.outside_en == OUTSIDE_HOST {
        let term = outside_terms[tid];
        y = y * (1.0lf + f64(term.x)) + f64(term.y);
    }

    let out_idx = frame_line * params.bb_per_line + params.active_start + x;
    dst_f32_a[out_idx] = f32(y);

    if ls.killed != 0u {
        dst_vec2_a[tid] = vec2<f32>(0.0, 0.0);
        return;
    }

    var c_frac = ls.s_est_frac + params.chroma_delay_frac;
    var c_carry = 0;
    if c_frac >= 1.0lf {
        c_frac = c_frac - 1.0lf;
        c_carry = 1;
    }
    let c_i = ls.s_cstart_int + i32(params.active_start + x) + params.chroma_delay_int + c_carry;
    let max_cidx = i32(params.clen) - 1;
    let ci0 = u32(clamp(c_i - 1, 0, max_cidx));
    let ci1 = u32(clamp(c_i, 0, max_cidx));
    let ci2 = u32(clamp(c_i + 1, 0, max_cidx));
    let ci3 = u32(clamp(c_i + 2, 0, max_cidx));

    let r = eval_cubic_f64(
        f64(src_f32_b[ci0]),
        f64(src_f32_b[ci1]),
        f64(src_f32_b[ci2]),
        f64(src_f32_b[ci3]),
        c_frac,
    );
    let im = eval_cubic_f64(
        f64(src_f32_c[ci0]),
        f64(src_f32_c[ci1]),
        f64(src_f32_c[ci2]),
        f64(src_f32_c[ci3]),
        c_frac,
    );

    let rr = r * ls.cr - im * ls.sr;
    let ii = r * ls.sr + im * ls.cr;
    dst_vec2_a[tid] = vec2<f32>(f32(rr * ls.scale), f32(ii * ls.scale));
}

// ---- Stage 3b: Deck comb, PAL-60 V switch, and TV colour decoder ----

fn eval_deck_out(field: u32, j: u32, x: u32) -> vec2<f64> {
    let line_idx = field * params.field_active_lines + j;
    let cur = vec2<f64>(src_vec2_a[line_idx * params.active_w + x]);
    var c = cur;
    if params.comb_en != 0u && j >= params.comb_lines {
        let old = vec2<f64>(src_vec2_a[(line_idx - params.comb_lines) * params.active_w + x]);
        c = 0.5lf * (cur + old);
    }
    if params.pal60_en != 0u {
        let mod2 = select(params.field0_mod2, params.field1_mod2, field == 1u);
        if ((mod2 + j) & 1u) == 1u {
            c.y = -c.y;
        }
    }
    return c;
}

fn tv_rotate(a: vec2<f64>) -> vec2<f64> {
    return vec2<f64>(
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
        let sv = select(1.0lf, -1.0lf, switched);
        if params.delay_line_en != 0u && j > 0u {
            let prev_rot = tv_rotate(eval_deck_out(field, j - 1u, x));
            out_c = vec2<f64>(
                0.5lf * (cur_rot.x + prev_rot.x),
                sv * 0.5lf * (cur_rot.y - prev_rot.y),
            );
        } else {
            out_c = vec2<f64>(cur_rot.x, sv * cur_rot.y);
        }
    }

    let out_idx = frame_line * params.bb_per_line + params.active_start + x;
    dst_f32_a[out_idx] = f32(out_c.x);
    dst_f32_b[out_idx] = f32(out_c.y);
}

// ---- Stage 4: Optional composite Y/C modulate and separation ----

fn comp_subcarrier(frame_line: u32, x: u32) -> vec2<f64> {
    if comp_params.is_pal == 0u {
        let q = (2u * comp_params.ntsc_frame_mod2 + 2u * frame_line + x) & 3u;
        let s = select(select(0.0lf, 1.0lf, q == 1u), -1.0lf, q == 3u);
        let c = select(select(0.0lf, 1.0lf, q == 0u), -1.0lf, q == 2u);
        return vec2<f64>(s, c);
    }
    let sample_idx = frame_line * comp_params.bb_per_line + x;
    let frac = fract_f64(comp_params.pal_phi0 + f64(sample_idx) * comp_params.pal_step);
    return sincos_2pi_f64(frac);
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
    let y_val = f64(src_f32_a[base_idx]);

    var chroma = 0.0lf;
    if x >= comp_params.active_start && x < comp_params.active_start + comp_params.active_w {
        let sc = comp_subcarrier(frame_line, x);
        let cu = f64(src_f32_b[base_idx]);
        let cv = f64(src_f32_c[base_idx]);
        if comp_params.is_pal != 0u {
            let switched = ((comp_params.frame_line0_mod2 + frame_line) & 1u) == 1u;
            let s_v = select(1.0lf, -1.0lf, switched);
            chroma = cu * sc.x + s_v * cv * sc.y;
        } else {
            chroma = cu * sc.x + cv * sc.y;
        }
    }
    dst_f32_a[tid] = f32(y_val + chroma);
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
        var chroma = 0.0lf;
        let cur_x = f64(smem_a[x]);
        if use_comb1 {
            let prev = f64(src_f32_a[(line_idx - step) * bpl + x]);
            chroma = 0.5lf * (cur_x - prev);
        } else if use_comb2 {
            let prev = f64(src_f32_a[(line_idx - step) * bpl + x]);
            let next = f64(src_f32_a[(line_idx + step) * bpl + x]);
            chroma = 0.25lf * (2.0lf * cur_x - prev - next);
        } else {
            var acc = 0.0lf;
            for (var t = 0u; t < comp_params.bp_len; t = t + 1u) {
                let sx = clamp(i32(x) + i32(t) - i32(comp_params.bp_half), 0, max_x);
                acc += f64(src_f32_b[t]) * f64(smem_a[u32(sx)]);
            }
            chroma = acc;
        }
        smem_b[x] = f32(chroma);
        if x >= comp_params.active_start && x < comp_params.active_start + comp_params.active_w {
            dst_f32_a[out_row + x] = f32(cur_x - chroma);
        }
    }
    workgroupBarrier();

    // 3. Synchronous demodulation into (smem_a, smem_c)
    let switched = ((comp_params.frame_line0_mod2 + frame_line) & 1u) == 1u;
    let s_v = select(1.0lf, -1.0lf, switched);

    for (var x = tid; x < bpl; x = x + WG_1D) {
        let sc = comp_subcarrier(frame_line, x);
        let c_val = f64(smem_b[x]);
        let u = 2.0lf * c_val * sc.x;
        let v = 2.0lf * c_val * sc.y;
        if comp_params.is_pal != 0u {
            smem_a[x] = f32(u);
            smem_c[x] = f32(v * s_v);
        } else {
            smem_a[x] = f32(-u * comp_params.iq_sin + v * comp_params.iq_cos);
            smem_c[x] = f32(u * comp_params.iq_cos + v * comp_params.iq_sin);
        }
    }
    workgroupBarrier();

    // 4. Low-pass filter both components and write active chroma
    let act_end = comp_params.active_start + comp_params.active_w;
    for (var x = tid; x < bpl; x = x + WG_1D) {
        if x >= comp_params.active_start && x < act_end {
            var fa = 0.0lf;
            for (var t = 0u; t < comp_params.lpf_i_len; t = t + 1u) {
                let sx = clamp(i32(x) + i32(t) - i32(comp_params.lpf_i_half), 0, max_x);
                fa += f64(src_f32_c[t]) * f64(smem_a[u32(sx)]);
            }
            var fc = 0.0lf;
            for (var t = 0u; t < comp_params.lpf_q_len; t = t + 1u) {
                let sx = clamp(i32(x) + i32(t) - i32(comp_params.lpf_q_half), 0, max_x);
                fc += f64(src_f32_c[comp_params.lpf_i_len + t]) * f64(smem_c[u32(sx)]);
            }
            if comp_params.is_pal != 0u {
                dst_f32_b[out_row + x] = f32(fa);
                dst_f32_c[out_row + x] = f32(fc);
            } else {
                dst_f32_b[out_row + x] = f32(-fa * comp_params.iq_sin + fc * comp_params.iq_cos);
                dst_f32_c[out_row + x] = f32(fa * comp_params.iq_cos + fc * comp_params.iq_sin);
            }
        }
    }
}

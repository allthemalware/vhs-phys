// Camera pickup tube target scan, optics, geometry, stripe filter/decoder,
// head amplifier (host or Philox-4x32-10 noise + FIR), and processing amplifier -> Baseband.

const WG_SIZE: u32 = 256u;
const SUB_ROWS: u32 = 4u;
const OPTICS_CW: u32 = 171u;
const OPTICS_CH: u32 = 128u;
const OPTICS_NX: u32 = 512u;
const OPTICS_NY: u32 = 256u;

const DIFF_HALF: u32 = 20u;
const BAND_FIR_TAPS: u32 = 21u;
const LUMA_LP_TAPS: u32 = 25u;
const COLOUR_LP_TAPS: u32 = 65u;
const BANDPASS_TAPS: u32 = 65u;
const HILBERT_TAPS: u32 = 63u;

const RETENTION_STEP_S: f32 = 0.0005;
const HELD_STEP_V: f32 = 0.5;
const STRIPE_CARRIER_HZ: f32 = 3.58e6;
const STRIPE_WHITE_LIGHT: f32 = 2.0;
const GAMMA_BREAK_L: f32 = 0.018;
const X_EDGE_PH: f32 = 2.0 / 3.0;
const RHO_CORNER_PH: f32 = 0.8333333333333334; // sqrt((2/3)^2 + 0.5^2) = 5/6
const TARGET_ASPECT: f32 = 4.0 / 3.0;

// Guard rows the beam scans above and below the picture (GUARD_ROWS in camera.rs), and their
// sub-rows. The guard rows are read, pass the electronics and are then dropped.
const GUARD_ROWS: u32 = 8u;
const GUARD_SUB: u32 = 32u;

// 2 * Q_E * 1e-9 * 1e18 for shot noise variance (nA^2 / Hz per nA).
const SHOT_COEFF: f32 = 3.204353268e-10;

// Philox-4x32-10 constants matching deck_philox.wgsl.
const PHILOX_MUL0: u32 = 0xD2511F53u;
const PHILOX_MUL1: u32 = 0xCD9E8D57u;
const PHILOX_WEYL0: u32 = 0x9E3779B9u;
const PHILOX_WEYL1: u32 = 0xBB67AE85u;
const PHILOX_ROUNDS: u32 = 10u;
const INV_2_32: f32 = 2.3283064e-10;
const INV_2_24: f32 = 5.9604645e-8;
const PI_F32: f32 = 3.1415927;
const TAU_F32: f32 = 6.2831855;

// TubeChannelGpu flag bits.
const CH_FLAG_ACT: u32 = 1u;
const CH_FLAG_DBC: u32 = 2u;
const CH_FLAG_TRAPS: u32 = 4u;
const CH_FLAG_COLLECTION: u32 = 8u;
const CH_FLAG_BURN: u32 = 16u;
const CH_FLAG_WARM_UP: u32 = 32u;
const CH_FLAG_LINEARISE: u32 = 64u;
const CH_FLAG_NEEDS_STATE: u32 = 128u;

struct TubeChannelGpu {
    p0: vec4<f32>,  // peak_signal_na, beam_na, k_nas, plate_nas
    p1: vec4<f32>,  // dark_na, bias_na, capacitance_nf, target_voltage_v
    p2: vec4<f32>,  // gamma, sigma_h_samples, act_level_nas, bending
    p3: vec4<f32>,  // dark_doubling_c, cold_offset_c, inv_gamma, coll_zero_v
    p4: vec4<f32>,  // coll_scale_v, coll_knee_v, coll_capacity_nas, coll_release_s
    p5: vec4<f32>,  // burn_rate_per_s, burn_recovery_s, burn_dark_gain, dbc_headroom
    p6: vec4<f32>,  // dbc_max_ratio, w_tgt_f32, pad_x_f32, pad_y_f32
    p7: vec4<f32>,  // reg_size, reg_pincushion, white_fall, corner_focus
    p8: vec4<f32>,  // trap0_capture, trap0_cap_nas, trap0_rel_s, trap1_capture
    p9: vec4<f32>,  // trap1_cap_nas, trap1_rel_s, veil_frac, hal_share
    p10: vec4<u32>, // flags, w_tgt, h_sub_tgt, q_offset
    p11: vec4<u32>, // raw_offset, spans_offset, shares_offset, settled_offset
    p12: vec4<u32>, // pad_x, pad_y, bend_col_extra, uni_shares_offset
    p13: vec4<f32>, // retention_step_s, coll_inv_den, 0, 0
}

struct CameraUniforms {
    dims: vec4<u32>,       // active_w, active_h, h_sub, active_slots
    bb_dims: vec4<u32>,    // active_start, bb_per_line, field0_first_line, field1_first_line
    flags: vec4<u32>,      // is_stripe, is_geom, spectral, zero_mask
    proc_flags: vec4<u32>, // use_matrix, has_knee, black_shade (bit0=target, bit1=proc), white_shade (bit0=optics, bit1=proc)
    bend_dims: vec4<u32>,  // bend_pad, dx_max, dk_max, settle_frames
    stripe_cfg: vec4<u32>, // stripe_slot, align_frames, seed_lo, seed_hi
    timing_f: vec4<f32>,   // frame_s, field_s, inv_fs_bb, fs_bb
    timing2_f: vec4<f32>,  // b_fb_nas, p_h_lines, quarter_delay, stripe_white_over_peak
    proc_f: vec4<f32>,     // knee_slope, d_samples, k_h, k_v
    proc2_f: vec4<f32>,    // coring, black_clip, white_clip, setup_ire
    proc3_f: vec4<f32>,    // video_span_ire, s_fb_na2_hz, sigma_u_nc, carrier_gain
    defl_f: vec4<f32>,     // linearity, pincushion, flare_coeff0, flare_coeff1
    shade_f: vec4<f32>,    // h_saw, h_par, v_saw, v_par
    geom_extra_f: vec4<f32>, // flare_coeff2, stripe_scale_black_ref, v_bend_onset_v, bend_radius_max_lines
    black_ref_na: vec4<f32>, // r0, r1, r2, warm_up_s
    black_na: vec4<f32>,     // b0, b1, b2, 0
    proc_peak_na: vec4<f32>,
    proc_black_na: vec4<f32>,
    stripe_floor: vec4<f32>,
    stripe_white: vec4<f32>,
    taking0: vec4<f32>,
    taking1: vec4<f32>,
    taking2: vec4<f32>,
    matrix0: vec4<f32>,
    matrix1: vec4<f32>,
    matrix2: vec4<f32>,
    channels: array<TubeChannelGpu, 3>,
    linear_light: array<vec4<f32>, 64>,
    band_taps: array<vec4<f32>, 6>,
    diff_taps: array<vec4<f32>, 5>,
    bp_taps: array<vec4<f32>, 17>,
    luma_lp_taps: array<vec4<f32>, 7>,
    colour_lp_taps: array<vec4<f32>, 17>,
    hilbert_taps: array<vec4<f32>, 16>,
}

struct FrameUniforms {
    u0: vec4<u32>, // frame_lo, frame_hi, noise_frame_lo, noise_frame_hi
    u1: vec4<u32>, // has_prev_f1, beam_on, same_f0_f1, encode_bb
    u2: vec4<u32>, // dst_limit, do_flare, settle_frame_idx, flare_wg_count
    u3: vec4<u32>, // idle_has_burn_or_warm, stripe_mean_mode, 0, 0
    f0: vec4<f32>, // frame_t0_hi, frame_t0_lo, noise_scale, idle_dt_s
    f1: vec4<f32>, // dark_settle_s, field_s_hi, field_s_lo, 0
}

struct StepUniforms {
    su: vec4<u32>, // ch_idx / plane_offset / kernel_offset / row_r / fft_dir
    sf: vec4<f32>, // direct_w, conv_w, fft_scale, extra
}

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<uniform> frame_u: FrameUniforms;
@group(0) @binding(2) var<uniform> step_u: StepUniforms;

@group(0) @binding(3) var<storage, read_write> q_buf: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> t_buf: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> state_buf: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> raw_cols_buf: array<f32>;
@group(0) @binding(7) var<storage, read> scan_table_buf: array<u32>;
@group(0) @binding(8) var<storage, read> photo_prev_f1: array<f32>;
@group(0) @binding(9) var<storage, read> photo_cur_f0: array<f32>;
@group(0) @binding(10) var<storage, read> photo_cur_f1: array<f32>;
@group(0) @binding(11) var<storage, read> rgb_in_u32: array<u32>;
@group(0) @binding(12) var<storage, read_write> planes_buf: array<f32>;
@group(0) @binding(13) var<storage, read_write> fft_buf: array<vec2<f32>>;
@group(0) @binding(14) var<storage, read> optics_kernels: array<vec2<f32>>;
@group(0) @binding(15) var<storage, read_write> photo_write: array<f32>;
@group(0) @binding(16) var<storage, read_write> sig_buf: array<f32>;
@group(0) @binding(17) var<storage, read_write> stripe_c0_buf: array<f32>;
@group(0) @binding(18) var<storage, read_write> stripe_y_buf: array<f32>;
@group(0) @binding(19) var<storage, read_write> gamma_buf: array<f32>;
@group(0) @binding(20) var<storage, read_write> video_out_buf: array<f32>;
@group(0) @binding(21) var<storage, read_write> bb_y_buf: array<f32>;
@group(0) @binding(22) var<storage, read_write> bb_cu_buf: array<f32>;
@group(0) @binding(23) var<storage, read_write> bb_cv_buf: array<f32>;
@group(0) @binding(24) var<storage, read_write> bend_col_buf: array<vec2<f32>>;
@group(0) @binding(25) var<storage, read_write> bend_captors_buf: array<u32>;
@group(0) @binding(26) var<storage, read_write> bend_landed_buf: array<vec2<f32>>;
@group(0) @binding(27) var<storage, read> bend_row_bounds_buf: array<vec4<u32>>;
@group(0) @binding(28) var<storage, read_write> proc_scratch_buf: array<f32>;
@group(0) @binding(29) var<storage, read_write> settled_buf: array<vec4<f32>>;
// The host's head-amplifier draws, N(0,1) as the host's generator gives them: for scan row e and channel ch
// at word (e * 3 + ch) * (2 * w + 2 * DIFF_HALF), the w + 2 * DIFF_HALF draws of the charge noise, then one
// draw per sample for the white current noise.
@group(0) @binding(30) var<storage, read> host_noise_buf: array<f32>;

// Rows the beam reads in a frame: the guard rows above, the picture, the guard rows below. Scan
// row e is frame row e - GUARD_ROWS.
fn scan_rows() -> u32 {
    return cam.dims.y + 2u * GUARD_ROWS;
}

// Sub-rows of the target without geometry, guard rows included.
fn scan_sub_rows() -> u32 {
    return cam.dims.z + 2u * GUARD_SUB;
}

// Whether scan row e is a picture row.
fn is_picture_row(e: u32) -> bool {
    return e >= GUARD_ROWS && e < GUARD_ROWS + cam.dims.y;
}

// Sub-row of the settled target without geometry that stands for sub-row ks of a target whose picture
// starts pad_y sub-rows down: the same height, or the nearest end.
fn settled_sub_row(ks: u32, pad_y: i32) -> u32 {
    let k = i32(ks) - pad_y + i32(GUARD_SUB);
    return u32(clamp(k, 0, i32(scan_sub_rows()) - 1));
}

// Shared workgroup tile (12,288 B <= 16,384 B).
var<workgroup> shared_f32: array<f32, 3072u>;

// ---------- Arithmetic, Double-Float (df32) & Common Math Helpers ----------

fn no_fma(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ cam.flags.w);
}

fn df_from(x: f32) -> vec2<f32> {
    return vec2<f32>(x, 0.0);
}

fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = no_fma(a.x + b.x);
    let v = no_fma(s - a.x);
    let e = no_fma(no_fma(a.x - no_fma(s - v)) + no_fma(b.x - v));
    let t = no_fma(e + no_fma(a.y + b.y));
    let hi = no_fma(s + t);
    let lo = no_fma(t - no_fma(hi - s));
    return vec2<f32>(hi, lo);
}

fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df_add(a, vec2<f32>(-b.x, -b.y));
}

fn df_to_f32(a: vec2<f32>) -> f32 {
    return a.x + a.y;
}

fn read_rgb_byte(byte_idx: u32) -> u32 {
    let word = rgb_in_u32[byte_idx >> 2u];
    let shift = (byte_idx & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn get_linear_light(v: u32) -> f32 {
    return cam.linear_light[v >> 2u][v & 3u];
}

fn get_band_tap(i: u32) -> f32 {
    return cam.band_taps[i >> 2u][i & 3u];
}

fn get_diff_tap(i: u32) -> f32 {
    return cam.diff_taps[i >> 2u][i & 3u];
}

fn get_bp_tap(i: u32) -> f32 {
    return cam.bp_taps[i >> 2u][i & 3u];
}

fn get_luma_lp_tap(i: u32) -> f32 {
    return cam.luma_lp_taps[i >> 2u][i & 3u];
}

fn get_colour_lp_tap(i: u32) -> f32 {
    return cam.colour_lp_taps[i >> 2u][i & 3u];
}

fn get_hilbert_tap(i: u32) -> f32 {
    return cam.hilbert_taps[i >> 2u][i & 3u];
}

fn picture_position_ph(r: u32, s: f32) -> vec2<f32> {
    let px = ((s + 0.5) / f32(cam.dims.x) - 0.5) * TARGET_ASPECT;
    let py = (f32(r) + 0.5) / f32(cam.dims.y) - 0.5;
    return vec2<f32>(px, py);
}

// Position in PH from the picture centre of sample s of scan row e, which lies outside the picture
// for a guard row.
fn scan_position_ph(e: u32, s: f32) -> vec2<f32> {
    let px = ((s + 0.5) / f32(cam.dims.x) - 0.5) * TARGET_ASPECT;
    let py = (f32(i32(e) - i32(GUARD_ROWS)) + 0.5) / f32(cam.dims.y) - 0.5;
    return vec2<f32>(px, py);
}

fn displacement_ph(ch: u32, x: f32, y: f32) -> vec2<f32> {
    let rho2 = x * x + y * y;
    let k = cam.defl_f.x;
    let p = cam.defl_f.y;
    let s = cam.channels[ch].p7.x;
    let q = cam.channels[ch].p7.y;
    let dx = k * (x * x - X_EDGE_PH * X_EDGE_PH) / (2.0 * X_EDGE_PH) + (p + q) * x * rho2 + s * x;
    let dy = (p + q) * y * rho2 + s * y;
    return vec2<f32>(dx, dy);
}

fn displacement_deriv_x(ch: u32, x: f32, y: f32) -> f32 {
    let k = cam.defl_f.x;
    let p = cam.defl_f.y;
    let s = cam.channels[ch].p7.x;
    let q = cam.channels[ch].p7.y;
    return k * x / X_EDGE_PH + (p + q) * (3.0 * x * x + y * y) + s;
}

fn scan_gain_geom(ch: u32, x: f32, y: f32) -> f32 {
    let p = cam.defl_f.y;
    let s = cam.channels[ch].p7.x;
    let q = cam.channels[ch].p7.y;
    let d_dx = displacement_deriv_x(ch, x, y);
    let d_dy = (p + q) * (x * x + 3.0 * y * y) + s;
    return (1.0 + d_dx) * (1.0 + d_dy);
}

fn black_shading_factor(x: f32, y: f32) -> f32 {
    let u = x / X_EDGE_PH;
    let v = 2.0 * y;
    return cam.shade_f.x * u
        + cam.shade_f.y * (u * u - 1.0 / 3.0)
        + cam.shade_f.z * v
        + cam.shade_f.w * (v * v - 1.0 / 3.0);
}

fn white_shading_factor(fall: f32, x: f32, y: f32) -> f32 {
    let rho2 = x * x + y * y;
    return 1.0 - fall * (rho2 / (RHO_CORNER_PH * RHO_CORNER_PH));
}

fn focus_factor(focus: f32, x: f32, y: f32) -> f32 {
    let rho2 = x * x + y * y;
    return 1.0 + focus * (rho2 / (RHO_CORNER_PH * RHO_CORNER_PH));
}

fn photo_current(ch: u32, light: f32) -> f32 {
    let l = max(light, 0.0);
    let peak = cam.channels[ch].p0.x;
    let g = cam.channels[ch].p2.x;
    if (l == 0.0) {
        return 0.0;
    }
    return peak * pow(l, g);
}

fn gamma_correct(l: f32) -> f32 {
    if (l < GAMMA_BREAK_L) {
        return 4.5 * l;
    }
    return 1.099 * pow(l, 0.45) - 0.099;
}

fn sample_cubic_lds(base: u32, len: u32, pos: f32) -> f32 {
    if (len == 0u) {
        return 0.0;
    }
    if (pos <= 0.0) {
        return shared_f32[base];
    }
    let last = f32(len - 1u);
    if (pos >= last) {
        return shared_f32[base + len - 1u];
    }
    let i = i32(floor(pos));
    let t = pos - f32(i);
    let max_idx = i32(len - 1u);
    let p0 = shared_f32[base + u32(clamp(i - 1, 0, max_idx))];
    let p1 = shared_f32[base + u32(clamp(i, 0, max_idx))];
    let p2 = shared_f32[base + u32(clamp(i + 1, 0, max_idx))];
    let p3 = shared_f32[base + u32(clamp(i + 2, 0, max_idx))];
    let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
    let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
    let c = -0.5 * p0 + 0.5 * p2;
    return ((a * t + b) * t + c) * t + p1;
}

fn sample_cubic_gamma(row_base: u32, len: u32, pos: f32) -> f32 {
    if (len == 0u) {
        return 0.0;
    }
    if (pos <= 0.0) {
        return gamma_buf[row_base];
    }
    let last = f32(len - 1u);
    if (pos >= last) {
        return gamma_buf[row_base + len - 1u];
    }
    let i = i32(floor(pos));
    let t = pos - f32(i);
    let max_idx = i32(len - 1u);
    let p0 = gamma_buf[row_base + u32(clamp(i - 1, 0, max_idx))];
    let p1 = gamma_buf[row_base + u32(clamp(i, 0, max_idx))];
    let p2 = gamma_buf[row_base + u32(clamp(i + 1, 0, max_idx))];
    let p3 = gamma_buf[row_base + u32(clamp(i + 2, 0, max_idx))];
    let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
    let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
    let c = -0.5 * p0 + 0.5 * p2;
    return ((a * t + b) * t + c) * t + p1;
}

// ---------- Philox-4x32-10 & Box-Muller ----------

fn mul_hi_lo(a: u32, b: u32) -> vec2<u32> {
    let a_lo = a & 0xFFFFu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xFFFFu;
    let b_hi = b >> 16u;
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let cy = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    let lo = (p0 & 0xFFFFu) | (cy << 16u);
    let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (cy >> 16u);
    return vec2<u32>(hi, lo);
}

fn philox4x32_10(ctr_in: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
    var ctr = ctr_in;
    var key = key_in;
    for (var r: u32 = 0u; r < PHILOX_ROUNDS; r = r + 1u) {
        let m0 = mul_hi_lo(PHILOX_MUL0, ctr.x);
        let m1 = mul_hi_lo(PHILOX_MUL1, ctr.z);
        ctr = vec4<u32>(
            m1.x ^ ctr.y ^ key.x,
            m1.y,
            m0.x ^ ctr.w ^ key.y,
            m0.y,
        );
        key = vec2<u32>(key.x + PHILOX_WEYL0, key.y + PHILOX_WEYL1);
    }
    return ctr;
}

fn box_muller(w0: u32, w1: u32) -> vec2<f32> {
    let lo = (f32(w0 & 255u) + 0.5) * INV_2_32;
    let hi = f32(w0 >> 8u) * INV_2_24;
    let u1 = lo + hi;
    let u2 = f32(w1 >> 8u) * INV_2_24;
    let radius = sqrt(max(-2.0 * log(u1), 0.0));
    let angle = TAU_F32 * u2;
    return vec2<f32>(radius * cos(angle), radius * sin(angle));
}

// ---------- Stage 1: Frame RGB8 -> Linear Light, Coarse Optics, Stripe & Photo ----------

@compute @workgroup_size(256)
fn frame_to_linear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let n_px = cam.dims.x * cam.dims.y;
    if (p >= n_px) {
        return;
    }
    let base = p * 3u;
    let l0 = get_linear_light(read_rgb_byte(base));
    let l1 = get_linear_light(read_rgb_byte(base + 1u));
    let l2 = get_linear_light(read_rgb_byte(base + 2u));

    if (cam.flags.z != 0u && cam.flags.x == 0u) {
        planes_buf[p] = cam.taking0.x * l0 + cam.taking0.y * l1 + cam.taking0.z * l2;
        planes_buf[n_px + p] = cam.taking1.x * l0 + cam.taking1.y * l1 + cam.taking1.z * l2;
        planes_buf[2u * n_px + p] = cam.taking2.x * l0 + cam.taking2.y * l1 + cam.taking2.z * l2;
    } else {
        planes_buf[p] = l0;
        planes_buf[n_px + p] = l1;
        planes_buf[2u * n_px + p] = l2;
    }
}

fn bilinear_index_info(pos: f32, n: u32) -> vec3<f32> {
    let fl = floor(pos);
    let t = pos - fl;
    let max_i = i32(n) - 1;
    let i0 = clamp(i32(fl), 0, max_i);
    let i1 = clamp(i32(fl) + 1, 0, max_i);
    return vec3<f32>(f32(i0), f32(i1), t);
}

@compute @workgroup_size(256)
fn optics_splat(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= OPTICS_NX * OPTICS_NY) {
        return;
    }
    let iy = idx / OPTICS_NX;
    let ix = idx - iy * OPTICS_NX;
    if (ix >= OPTICS_CW || iy >= OPTICS_CH) {
        fft_buf[idx] = vec2<f32>(0.0, 0.0);
        return;
    }

    let w = cam.dims.x;
    let h = cam.dims.y;
    let plane_off = step_u.su.x * w * h;
    let sx = f32(OPTICS_CW) / f32(w);
    let sy = f32(OPTICS_CH) / f32(h);
    let pixel_area = (TARGET_ASPECT / f32(w)) * (1.0 / f32(h));

    // Only pixels whose floor((c + 0.5) * scale - 0.5) is cx/cy or cx-1/cy-1 hit (ix, iy).
    let s_lo = max(i32(floor((f32(ix) - 0.5) / sx - 0.5)) - 1, 0);
    let s_hi = min(i32(ceil((f32(ix) + 1.5) / sx - 0.5)) + 1, i32(w) - 1);
    let r_lo = max(i32(floor((f32(iy) - 0.5) / sy - 0.5)) - 1, 0);
    let r_hi = min(i32(ceil((f32(iy) + 1.5) / sy - 0.5)) + 1, i32(h) - 1);

    var sum: f32 = 0.0;
    for (var r: i32 = r_lo; r <= r_hi; r = r + 1) {
        let bi_y = bilinear_index_info((f32(r) + 0.5) * sy - 0.5, OPTICS_CH);
        let iy0 = i32(bi_y.x);
        let iy1 = i32(bi_y.y);
        let ty = bi_y.z;
        var wy: f32 = 0.0;
        if (iy0 == i32(iy)) {
            wy = wy + (1.0 - ty);
        }
        if (iy1 == i32(iy)) {
            wy = wy + ty;
        }
        if (wy == 0.0) {
            continue;
        }
        let row_base = plane_off + u32(r) * w;
        for (var s: i32 = s_lo; s <= s_hi; s = s + 1) {
            let bi_x = bilinear_index_info((f32(s) + 0.5) * sx - 0.5, OPTICS_CW);
            let ix0 = i32(bi_x.x);
            let ix1 = i32(bi_x.y);
            let tx = bi_x.z;
            var wx: f32 = 0.0;
            if (ix0 == i32(ix)) {
                wx = wx + (1.0 - tx);
            }
            if (ix1 == i32(ix)) {
                wx = wx + tx;
            }
            if (wx != 0.0) {
                sum = sum + planes_buf[row_base + u32(s)] * (wy * wx * pixel_area);
            }
        }
    }
    fft_buf[idx] = vec2<f32>(sum, 0.0);
}

fn bitrev9(x: u32) -> u32 {
    return reverseBits(x) >> 23u;
}

fn bitrev8(x: u32) -> u32 {
    return reverseBits(x) >> 24u;
}

@compute @workgroup_size(256)
fn optics_fft_rows(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let y = wid.x;
    if (y >= OPTICS_NY) {
        return;
    }
    let lid = lid_v.x;
    let row_base = y * OPTICS_NX;

    let br0 = bitrev9(lid);
    let br1 = bitrev9(lid + 256u);
    let v0 = fft_buf[row_base + lid];
    let v1 = fft_buf[row_base + lid + 256u];
    shared_f32[br0 * 2u] = v0.x;
    shared_f32[br0 * 2u + 1u] = v0.y;
    shared_f32[br1 * 2u] = v1.x;
    shared_f32[br1 * 2u + 1u] = v1.y;
    workgroupBarrier();

    let sign_dir = step_u.sf.x; // -1.0 forward, +1.0 inverse
    for (var s: u32 = 0u; s < 9u; s = s + 1u) {
        let half = 1u << s;
        let len = half << 1u;
        let block = lid >> s;
        let k = lid & (half - 1u);
        let idx0 = block * len + k;
        let idx1 = idx0 + half;
        let ang = sign_dir * TAU_F32 * f32(k) / f32(len);
        let w = vec2<f32>(cos(ang), sin(ang));
        let ux = shared_f32[idx0 * 2u];
        let uy = shared_f32[idx0 * 2u + 1u];
        let vx = shared_f32[idx1 * 2u];
        let vy = shared_f32[idx1 * 2u + 1u];
        let tx = vx * w.x - vy * w.y;
        let ty = vx * w.y + vy * w.x;
        shared_f32[idx0 * 2u] = ux + tx;
        shared_f32[idx0 * 2u + 1u] = uy + ty;
        shared_f32[idx1 * 2u] = ux - tx;
        shared_f32[idx1 * 2u + 1u] = uy - ty;
        workgroupBarrier();
    }

    let scale = step_u.sf.y; // 1.0 forward, 1/512 inverse
    let i0 = lid;
    let i1 = lid + 256u;
    fft_buf[row_base + i0] = vec2<f32>(shared_f32[i0 * 2u], shared_f32[i0 * 2u + 1u]) * scale;
    fft_buf[row_base + i1] = vec2<f32>(shared_f32[i1 * 2u], shared_f32[i1 * 2u + 1u]) * scale;
}

@compute @workgroup_size(128)
fn optics_fft_cols(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let x = wid.x;
    if (x >= OPTICS_NX) {
        return;
    }
    let lid = lid_v.x;
    let br0 = bitrev8(lid);
    let br1 = bitrev8(lid + 128u);
    let v0 = fft_buf[lid * OPTICS_NX + x];
    let v1 = fft_buf[(lid + 128u) * OPTICS_NX + x];
    shared_f32[br0 * 2u] = v0.x;
    shared_f32[br0 * 2u + 1u] = v0.y;
    shared_f32[br1 * 2u] = v1.x;
    shared_f32[br1 * 2u + 1u] = v1.y;
    workgroupBarrier();

    let sign_dir = step_u.sf.x;
    for (var s: u32 = 0u; s < 8u; s = s + 1u) {
        let half = 1u << s;
        let len = half << 1u;
        let block = lid >> s;
        let k = lid & (half - 1u);
        let idx0 = block * len + k;
        let idx1 = idx0 + half;
        let ang = sign_dir * TAU_F32 * f32(k) / f32(len);
        let w = vec2<f32>(cos(ang), sin(ang));
        let ux = shared_f32[idx0 * 2u];
        let uy = shared_f32[idx0 * 2u + 1u];
        let vx = shared_f32[idx1 * 2u];
        let vy = shared_f32[idx1 * 2u + 1u];
        let tx = vx * w.x - vy * w.y;
        let ty = vx * w.y + vy * w.x;
        shared_f32[idx0 * 2u] = ux + tx;
        shared_f32[idx0 * 2u + 1u] = uy + ty;
        shared_f32[idx1 * 2u] = ux - tx;
        shared_f32[idx1 * 2u + 1u] = uy - ty;
        workgroupBarrier();
    }

    let scale = step_u.sf.y; // 1.0 forward, 1/256 inverse
    let i0 = lid;
    let i1 = lid + 128u;
    fft_buf[i0 * OPTICS_NX + x] = vec2<f32>(shared_f32[i0 * 2u], shared_f32[i0 * 2u + 1u]) * scale;
    fft_buf[i1 * OPTICS_NX + x] = vec2<f32>(shared_f32[i1 * 2u], shared_f32[i1 * 2u + 1u]) * scale;
}

@compute @workgroup_size(256)
fn optics_mul_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= OPTICS_NX * OPTICS_NY) {
        return;
    }
    let kern_off = step_u.su.y * OPTICS_NX * OPTICS_NY;
    let a = fft_buf[idx];
    let b = optics_kernels[kern_off + idx];
    fft_buf[idx] = vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

@compute @workgroup_size(256)
fn optics_mix(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let w = cam.dims.x;
    let h = cam.dims.y;
    if (p >= w * h) {
        return;
    }
    let r = p / w;
    let s = p - r * w;
    let plane_off = step_u.su.x * w * h;
    let sx = f32(OPTICS_CW) / f32(w);
    let sy = f32(OPTICS_CH) / f32(h);
    let bi_x = bilinear_index_info((f32(s) + 0.5) * sx - 0.5, OPTICS_CW);
    let bi_y = bilinear_index_info((f32(r) + 0.5) * sy - 0.5, OPTICS_CH);
    let ix0 = u32(bi_x.x);
    let ix1 = u32(bi_x.y);
    let tx = bi_x.z;
    let iy0 = u32(bi_y.x);
    let iy1 = u32(bi_y.y);
    let ty = bi_y.z;

    let c00 = max(fft_buf[iy0 * OPTICS_NX + ix0].x, 0.0);
    let c01 = max(fft_buf[iy0 * OPTICS_NX + ix1].x, 0.0);
    let c10 = max(fft_buf[iy1 * OPTICS_NX + ix0].x, 0.0);
    let c11 = max(fft_buf[iy1 * OPTICS_NX + ix1].x, 0.0);
    let v0 = c00 + tx * (c01 - c00);
    let v1 = c10 + tx * (c11 - c10);
    let conv = v0 + ty * (v1 - v0);

    let direct_w = step_u.sf.x;
    let conv_w = step_u.sf.y;
    let dst_idx = plane_off + p;
    planes_buf[dst_idx] = direct_w * planes_buf[dst_idx] + conv_w * conv;
}

@compute @workgroup_size(256)
fn three_tube_planes_to_photo(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let w = cam.dims.x;
    let h = cam.dims.y;
    let n_px = w * h;
    if (p >= n_px) {
        return;
    }
    let r = p / w;
    let x = p - r * w;
    let has_white = (cam.proc_flags.w & 1u) != 0u;
    var pos = vec2<f32>(0.0, 0.0);
    if (has_white) {
        pos = picture_position_ph(r, f32(x));
    }
    for (var ch: u32 = 0u; ch < 3u; ch = ch + 1u) {
        var l = planes_buf[ch * n_px + p];
        let fall = cam.channels[ch].p7.z;
        if (has_white && fall != 0.0) {
            l = l * white_shading_factor(fall, pos.x, pos.y);
        }
        photo_write[p * 3u + ch] = photo_current(ch, l);
    }
}

// Light of the stripe target at row r (the phase of the filter) from the low-passed planes at sample x.
fn stripe_light_at(r: u32, phase: f32, lp: vec3<f32>) -> f32 {
    let phi = PI_F32 * f32(r & 7u) / 4.0;
    let t_r = 0.5 * (1.0 + cos(phase + phi));
    let t_b = 0.5 * (1.0 + cos(phase - phi));
    return (t_r * lp.x + lp.y + t_b * lp.z) / STRIPE_WHITE_LIGHT;
}

// The stripe filter covers the target beyond the picture, so a guard row takes the nearest picture
// row's light through the filter at its own phase: the guard rows' light is kept beside the planes
// (the top guard rows, then the bottom ones), then the light of the first and of the last picture row
// before halation, from which the guard rows take their halo.
@compute @workgroup_size(256)
fn stripe_planes_to_light(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let r = wid.x;
    let w = cam.dims.x;
    let h = cam.dims.y;
    if (r >= h) {
        return;
    }
    let lid = lid_v.x;
    let n_px = w * h;
    let row_off = r * w;
    let edge_base = 3u * n_px;

    for (var x: u32 = lid; x < w; x = x + 256u) {
        shared_f32[x] = planes_buf[row_off + x];
        shared_f32[768u + x] = planes_buf[n_px + row_off + x];
        shared_f32[1536u + x] = planes_buf[2u * n_px + row_off + x];
    }
    workgroupBarrier();

    let fs_bb = cam.timing_f.w;
    let half_d = fs_bb / (4.0 * STRIPE_CARRIER_HZ);
    let cyc_per_sample = STRIPE_CARRIER_HZ / fs_bb;

    for (var x: u32 = lid; x < w; x = x + 256u) {
        let xf = f32(x);
        let lp_r = 0.5 * (sample_cubic_lds(0u, w, xf - half_d) + sample_cubic_lds(0u, w, xf + half_d));
        let lp_g = 0.5 * (sample_cubic_lds(768u, w, xf - half_d) + sample_cubic_lds(768u, w, xf + half_d));
        let lp_b = 0.5 * (sample_cubic_lds(1536u, w, xf - half_d) + sample_cubic_lds(1536u, w, xf + half_d));
        let lp = vec3<f32>(lp_r, lp_g, lp_b);
        let cyc = fract(cyc_per_sample * xf);
        let phase = TAU_F32 * cyc;
        let light = stripe_light_at(r, phase, lp);
        if (r == 0u) {
            for (var g: u32 = 0u; g < GUARD_ROWS; g = g + 1u) {
                // frame row g - GUARD_ROWS; the filter's phase repeats every eight rows
                let r_filter = u32((i32(g) - i32(GUARD_ROWS)) & 7);
                planes_buf[edge_base + g * w + x] = stripe_light_at(r_filter, phase, lp);
            }
            planes_buf[edge_base + 2u * GUARD_ROWS * w + x] = light;
        }
        if (r == h - 1u) {
            for (var g: u32 = 0u; g < GUARD_ROWS; g = g + 1u) {
                let r_filter = (h + g) & 7u;
                planes_buf[edge_base + (GUARD_ROWS + g) * w + x] = stripe_light_at(r_filter, phase, lp);
            }
            planes_buf[edge_base + (2u * GUARD_ROWS + 1u) * w + x] = light;
        }
        planes_buf[row_off + x] = light;
    }
}

@compute @workgroup_size(256)
fn stripe_light_to_photo(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let w = cam.dims.x;
    let h = cam.dims.y;
    if (p >= w * scan_rows()) {
        return;
    }
    let e = p / w;
    let x = p - e * w;
    let ch = cam.stripe_cfg.x;
    let fall = cam.channels[ch].p7.z;
    var l: f32;
    if (is_picture_row(e)) {
        l = planes_buf[(e - GUARD_ROWS) * w + x];
    } else {
        // a guard row: its filtered light, and the halation of the picture row beside it
        let top = e < GUARD_ROWS;
        let g = select(e - h, e, top);
        let edge_row = select(h - 1u, 0u, top);
        let edge_base = 3u * w * h;
        let before = planes_buf[edge_base + (2u * GUARD_ROWS + select(1u, 0u, top)) * w + x];
        let halo = planes_buf[edge_row * w + x] - before;
        l = planes_buf[edge_base + g * w + x] + halo;
    }
    if ((cam.proc_flags.w & 1u) != 0u && fall != 0.0) {
        let pos = scan_position_ph(e, f32(x));
        l = l * white_shading_factor(fall, pos.x, pos.y);
    }
    photo_write[p] = photo_current(ch, l);
}

// ---------- Target Physics Helpers (Retention, ACT, DBC, Scan, Bending) ----------

fn ch_layer_voltage_v(ch: u32, q_nas: f32) -> f32 {
    return cam.channels[ch].p1.w - q_nas / cam.channels[ch].p1.z;
}

fn ch_potential_v(ch: u32, q_nas: f32) -> f32 {
    return q_nas / cam.channels[ch].p1.z;
}

fn ch_dark_na_at(ch: u32, t_s: f32) -> f32 {
    let flags = cam.channels[ch].p10.x;
    let dark_na = cam.channels[ch].p1.x;
    if ((flags & CH_FLAG_WARM_UP) == 0u) {
        return dark_na;
    }
    let cold_offset = cam.channels[ch].p3.y;
    let doubling = cam.channels[ch].p3.x;
    let warm_up_s = cam.black_ref_na.w;
    let dt = cold_offset * exp(-max(t_s, 0.0) / warm_up_s);
    return dark_na * exp2(dt / doubling);
}

fn collection_efficiency(ch: u32, layer_v: f32) -> f32 {
    let flags = cam.channels[ch].p10.x;
    if ((flags & CH_FLAG_COLLECTION) == 0u) {
        return 1.0;
    }
    let zero_v = cam.channels[ch].p3.w;
    let scale_v = cam.channels[ch].p4.x;
    let knee_v = cam.channels[ch].p4.y;
    if (layer_v >= knee_v) {
        return 1.0;
    }
    if (layer_v <= zero_v) {
        return 0.0;
    }
    let num = 1.0 - exp(-(layer_v - zero_v) / scale_v);
    return num * cam.channels[ch].p13.y;
}

fn bend_radius_lines(ch: u32, potential_v: f32) -> f32 {
    let bending = cam.channels[ch].p2.w;
    let onset = cam.geom_extra_f.z;
    if (bending <= 0.0 || potential_v <= onset) {
        return 0.0;
    }
    return min(bending * (potential_v - onset) / onset, cam.geom_extra_f.w);
}

fn log1p_exact(r: f32) -> f32 {
    if (r < 1.0e-3) {
        return r * (1.0 - r * (0.5 - r * (1.0 / 3.0 - 0.25 * r)));
    }
    return log(1.0 + r);
}

// Returns vec4(after_hi, after_lo, landed_amount, 0.0) with overflow-safe log1p tail.
fn scan_element(beam: f32, scale: f32, q_df: vec2<f32>) -> vec3<f32> {
    if (beam <= 0.0) {
        return vec3<f32>(q_df.x, q_df.y, 0.0);
    }
    let q_val = df_to_f32(q_df);
    let landed = clamp(q_val, 0.0, beam);
    let q_rem_df = df_sub(q_df, df_from(landed));
    let q_rem = df_to_f32(q_rem_df);
    let left = beam - landed;
    if (left <= 0.0) {
        return vec3<f32>(q_rem_df.x, q_rem_df.y, landed);
    }
    let x = max(-q_rem / scale, 0.0);
    // -scale * ln(exp(x) + left/scale) == q_rem - scale * log1p((left/scale) * exp(-x))
    let r = (left / scale) * exp(-x);
    let tail = scale * log1p_exact(r);
    let after_df = df_sub(q_rem_df, df_from(tail));
    return vec3<f32>(after_df.x, after_df.y, landed + tail);
}

// Photocurrent of scan row e_row at column x_pic. A guard row of three tubes takes the nearest
// picture row's light; the stripe target has a photocurrent of its own for every scan row.
fn eval_photo(ch: u32, e_row: u32, x_pic: u32, t_mid_rel: f32) -> f32 {
    let w = cam.dims.x;
    let is_stripe = cam.flags.x != 0u;
    let r_pic = u32(clamp(i32(e_row) - i32(GUARD_ROWS), 0, i32(cam.dims.y) - 1));
    let idx = select((r_pic * w + x_pic) * 3u + ch, e_row * w + x_pic, is_stripe);
    if (t_mid_rel < 0.0 && frame_u.u1.x != 0u) {
        return max(photo_prev_f1[idx], 0.0);
    }
    if (t_mid_rel < cam.timing_f.y) {
        return max(photo_cur_f0[idx], 0.0);
    }
    if (frame_u.u1.z != 0u) {
        return max(photo_cur_f0[idx], 0.0);
    }
    return max(photo_cur_f1[idx], 0.0);
}

fn read_row_time_df(r: u32) -> vec2<f32> {
    let base = r * 4u;
    return vec2<f32>(bitcast<f32>(scan_table_buf[base]), bitcast<f32>(scan_table_buf[base + 1u]));
}

fn flyback_row_time_df(r: u32) -> vec2<f32> {
    let base = r * 4u;
    return vec2<f32>(bitcast<f32>(scan_table_buf[base + 2u]), bitcast<f32>(scan_table_buf[base + 3u]));
}

fn compute_black_shade(ch: u32, x_elem: f32, k: u32, pad_y: u32) -> f32 {
    if ((cam.proc_flags.z & 1u) == 0u || cam.flags.y == 0u) {
        return 1.0;
    }
    let k_signed = i32(k) - i32(pad_y);
    let y_elem = (f32(k_signed) + 0.5) / f32(cam.dims.z) - 0.5;
    return 1.0 + black_shading_factor(x_elem, y_elem);
}

fn integrate_trap_piece(ch: u32, j_light: f32, dt: f32, st_xy: vec2<f32>) -> vec4<f32> {
    var n0 = st_xy.x;
    var n1 = st_xy.y;
    var trap_dn: f32 = 0.0;
    var trap_dn_half: f32 = 0.0;
    let c0 = cam.channels[ch].p8.x;
    if (c0 > 0.0) {
        let b = c0 * j_light / cam.channels[ch].p8.y + 1.0 / cam.channels[ch].p8.z;
        let n_inf = c0 * j_light / b;
        let e_half = exp(-0.5 * b * dt);
        trap_dn_half = trap_dn_half + (n_inf - n0) * (1.0 - e_half);
        let n_next = n_inf + (n0 - n_inf) * (e_half * e_half);
        trap_dn = trap_dn + (n_next - n0);
        n0 = n_next;
    }
    let c1 = cam.channels[ch].p8.w;
    if (c1 > 0.0) {
        let b = c1 * j_light / cam.channels[ch].p9.x + 1.0 / cam.channels[ch].p9.y;
        let n_inf = c1 * j_light / b;
        let e_half = exp(-0.5 * b * dt);
        trap_dn_half = trap_dn_half + (n_inf - n1) * (1.0 - e_half);
        let n_next = n_inf + (n1 - n_inf) * (e_half * e_half);
        trap_dn = trap_dn + (n_next - n1);
        n1 = n_next;
    }
    return vec4<f32>(n0, n1, trap_dn, trap_dn_half);
}

fn held_midpoint(
    ch: u32,
    q: f32,
    h_0: f32,
    j: f32,
    d: f32,
    trap_dn_half: f32,
    ds: f32,
) -> f32 {
    if (j == 0.0) {
        return h_0 * exp(-ds / cam.channels[ch].p4.w);
    }
    let col_cap = cam.channels[ch].p4.z;
    let col_rel = cam.channels[ch].p4.w;
    let plate_nas = cam.channels[ch].p0.w;
    let eta_0 = collection_efficiency(ch, ch_layer_voltage_v(ch, q));
    let a_0 = (1.0 - eta_0) * j;
    let beta_0 = a_0 / col_cap + 1.0 / col_rel;
    let h_inf_0 = a_0 / beta_0;
    let h_half = h_inf_0 + (h_0 - h_inf_0) * exp(-0.5 * beta_0 * ds);
    let q_half = min(q + (j + d) * (0.5 * ds) - trap_dn_half - (h_half - h_0), plate_nas);
    let eta = collection_efficiency(ch, ch_layer_voltage_v(ch, q_half));
    let a = (1.0 - eta) * j;
    let beta = a / col_cap + 1.0 / col_rel;
    let h_inf = a / beta;
    return h_inf + (h_0 - h_inf) * exp(-beta * ds);
}

fn next_field_piece_end(t0_rel: f32, t_now_rel: f32, m_rel: i32, field_s: f32) -> f32 {
    var t_end_rel = min(f32(m_rel + 1) * field_s, t_now_rel);
    if (t_end_rel <= t0_rel) {
        t_end_rel = t_now_rel;
    }
    return t_end_rel;
}

fn init_rel_field_idx(t0_rel: f32, field_s: f32) -> i32 {
    var m_rel = i32(floor(t0_rel / field_s));
    if (f32(m_rel + 1) * field_s <= t0_rel) {
        m_rel = m_rel + 1;
    }
    return m_rel;
}

fn ch_q_knee(ch: u32, has_collection: bool) -> f32 {
    if (!has_collection) {
        return 1.0e30;
    }
    return cam.channels[ch].p1.z * (cam.channels[ch].p1.w - cam.channels[ch].p4.y);
}

fn integrate_piece_slow(
    ch: u32,
    shade: f32,
    base_t0_f32: f32,
    t0_rel: f32,
    t_mid_rel: f32,
    dt_piece: f32,
    p_na: f32,
    bias_na: f32,
    plate_nas: f32,
    q_knee: f32,
    flags: u32,
    q_ptr: ptr<function, vec2<f32>>,
    st_ptr: ptr<function, vec4<f32>>,
) {
    let has_traps = (flags & CH_FLAG_TRAPS) != 0u;
    let has_collection = (flags & CH_FLAG_COLLECTION) != 0u;
    let has_burn = (flags & CH_FLAG_BURN) != 0u;
    let peak_na = cam.channels[ch].p0.x;

    var q_cur = *q_ptr;
    var st = *st_ptr;
    let s_est = select(1.0, 1.0 - st.w, has_burn);
    let j_est = (p_na + bias_na) * s_est;
    let burn_dark_est = select(1.0, 1.0 + cam.channels[ch].p5.z * st.w, has_burn);
    let dark_est = ch_dark_na_at(ch, base_t0_f32 + t_mid_rel) * shade * burn_dark_est;
    let c_nas_per_v = cam.channels[ch].p1.z;
    let retention_step_s = cam.channels[ch].p13.x;
    var n_sub: u32 = 1u;
    if (retention_step_s > 0.0) {
        n_sub = u32(max(ceil(dt_piece / retention_step_s), 1.0));
    } else if (has_collection && (st.z > 0.0 || df_to_f32(q_cur) + (j_est + dark_est) * dt_piece > q_knee)) {
        let per_swing = ceil((j_est + dark_est) * dt_piece / (c_nas_per_v * HELD_STEP_V));
        let grid = ceil(dt_piece / RETENTION_STEP_S);
        n_sub = u32(max(min(per_swing, grid), 1.0));
    }
    let ds = dt_piece / f32(n_sub);
    for (var sub: u32 = 0u; sub < n_sub; sub = sub + 1u) {
        let t_sub_mid = base_t0_f32 + t0_rel + (f32(sub) + 0.5) * ds;
        var s_val: f32 = 1.0;
        var dark_burn: f32 = 1.0;
        if (has_burn) {
            let drive = cam.channels[ch].p5.x * (p_na / peak_na);
            let beta = drive + 1.0 / cam.channels[ch].p5.y;
            let b_inf = drive / beta;
            let b_0 = st.w;
            let b_1 = b_inf + (b_0 - b_inf) * exp(-beta * ds);
            st.w = b_1;
            let b_m = 0.5 * (b_0 + b_1);
            s_val = 1.0 - b_m;
            dark_burn = 1.0 + cam.channels[ch].p5.z * b_m;
        }
        let j_light = (p_na + bias_na) * s_val;
        let dark_na = ch_dark_na_at(ch, t_sub_mid) * shade * dark_burn;
        var trap_dn: f32 = 0.0;
        var trap_dn_half: f32 = 0.0;
        if (has_traps) {
            let tr = integrate_trap_piece(ch, j_light, ds, st.xy);
            st.x = tr.x;
            st.y = tr.y;
            trap_dn = tr.z;
            trap_dn_half = tr.w;
        }
        var held_dn: f32 = 0.0;
        if (has_collection) {
            let h_0 = st.z;
            let h_1 = held_midpoint(ch, df_to_f32(q_cur), h_0, j_light, dark_na, trap_dn_half, ds);
            st.z = h_1;
            held_dn = h_1 - h_0;
        }
        q_cur = df_add(q_cur, df_from(j_light * ds - trap_dn - held_dn + dark_na * ds));
        if (df_to_f32(q_cur) > plate_nas) {
            q_cur = df_from(plate_nas);
        }
    }
    *q_ptr = q_cur;
    *st_ptr = st;
}

fn integrate_sub_row_mut(
    ch: u32,
    x_pic: u32,
    k: u32,
    pad_y: u32,
    shade: f32,
    t_now_df: vec2<f32>,
    base_t0_df: vec2<f32>,
    q_ptr: ptr<function, vec2<f32>>,
    t_ptr: ptr<function, vec2<f32>>,
    st_ptr: ptr<function, vec4<f32>>,
) -> vec2<f32> {
    let t_prev_df = *t_ptr;
    let dt_total_df = df_sub(t_now_df, t_prev_df);
    if (df_to_f32(dt_total_df) <= 0.0) {
        return *q_ptr;
    }

    // the scan row of the sub-row; the unscanned border of the geometry path takes the outermost
    let r_pic_raw = ((i32(k) - i32(pad_y)) >> 2) + i32(GUARD_ROWS);
    let r_pic = u32(clamp(r_pic_raw, 0, i32(scan_rows()) - 1));
    let flags = cam.channels[ch].p10.x;
    let bias_na = cam.channels[ch].p1.y * shade;
    let plate_nas = cam.channels[ch].p0.w;
    let field_s = cam.timing_f.y;

    let has_traps = (flags & CH_FLAG_TRAPS) != 0u;
    let has_collection = (flags & CH_FLAG_COLLECTION) != 0u;
    let has_burn = (flags & CH_FLAG_BURN) != 0u;
    let has_warm_up = (flags & CH_FLAG_WARM_UP) != 0u;

    let t0_rel_df = df_sub(t_prev_df, base_t0_df);
    let t_now_rel_df = df_sub(t_now_df, base_t0_df);
    var t0_rel = df_to_f32(t0_rel_df);
    let t_now_rel = df_to_f32(t_now_rel_df);
    let base_t0_f32 = df_to_f32(base_t0_df);
    var m_rel = init_rel_field_idx(t0_rel, field_s);

    var q_cur = *q_ptr;
    var st = *st_ptr;

    if (!has_collection && !has_burn && !has_warm_up) {
        let dark_plus_bias = (cam.channels[ch].p1.x + cam.channels[ch].p1.y) * shade;
        var photo_nas: f32 = 0.0;
        var trap_dn: f32 = 0.0;
        for (var guard: u32 = 0u; guard < 4096u; guard = guard + 1u) {
            if (t0_rel >= t_now_rel) {
                break;
            }
            let t_end_rel = next_field_piece_end(t0_rel, t_now_rel, m_rel, field_s);
            let dt_piece = t_end_rel - t0_rel;
            if (dt_piece > 0.0) {
                let t_mid_rel = 0.5 * (t0_rel + t_end_rel);
                let p_na = eval_photo(ch, r_pic, x_pic, t_mid_rel);
                photo_nas = photo_nas + p_na * dt_piece;
                if (has_traps) {
                    let tr = integrate_trap_piece(ch, p_na + bias_na, dt_piece, st.xy);
                    st.x = tr.x;
                    st.y = tr.y;
                    trap_dn = trap_dn + tr.z;
                }
            }
            t0_rel = t_end_rel;
            m_rel = m_rel + 1;
        }
        let dt_total = df_to_f32(dt_total_df);
        var before_df = df_add(q_cur, df_from(photo_nas + dark_plus_bias * dt_total - trap_dn));
        if (df_to_f32(before_df) > plate_nas) {
            before_df = df_from(plate_nas);
        }
        *q_ptr = before_df;
        *t_ptr = t_now_df;
        *st_ptr = st;
        return before_df;
    }

    let q_knee = ch_q_knee(ch, has_collection);
    for (var guard: u32 = 0u; guard < 4096u; guard = guard + 1u) {
        if (t0_rel >= t_now_rel) {
            break;
        }
        let t_end_rel = next_field_piece_end(t0_rel, t_now_rel, m_rel, field_s);
        let dt_piece = t_end_rel - t0_rel;
        if (dt_piece > 0.0) {
            let t_mid_rel = 0.5 * (t0_rel + t_end_rel);
            let p_na = eval_photo(ch, r_pic, x_pic, t_mid_rel);
            integrate_piece_slow(
                ch, shade, base_t0_f32, t0_rel, t_mid_rel, dt_piece, p_na, bias_na, plate_nas, q_knee, flags, &q_cur, &st,
            );
        }
        t0_rel = t_end_rel;
        m_rel = m_rel + 1;
    }

    *q_ptr = q_cur;
    *t_ptr = t_now_df;
    *st_ptr = st;
    return q_cur;
}

fn dbc_eval_g(
    ch: u32,
    beam_i: f32,
    q_base: u32,
    k_start: u32,
    share_off: u32,
    band_len: u32,
    frame_s: f32,
) -> f32 {
    let k_nas = cam.channels[ch].p0.z;
    let denom = f32(SUB_ROWS) * frame_s;
    let head = cam.channels[ch].p5.w * cam.channels[ch].p0.y;
    let b_frame = beam_i * frame_s;
    var landed: f32 = 0.0;
    for (var j: u32 = 0u; j < band_len; j = j + 1u) {
        let share = bitcast<f32>(scan_table_buf[share_off + j]);
        let q_k = q_buf[q_base + k_start + j];
        let res = scan_element(b_frame * share, k_nas, q_k);
        landed = landed + res.z;
    }
    return beam_i - head - landed / denom;
}

fn dbc_beam_col(
    ch: u32,
    q_base: u32,
    k_start: u32,
    share_off: u32,
    band_len: u32,
) -> f32 {
    let frame_s = cam.timing_f.x;
    var lo = cam.channels[ch].p0.y;
    if (dbc_eval_g(ch, lo, q_base, k_start, share_off, band_len, frame_s) >= 0.0) {
        return lo;
    }
    var hi = max(cam.channels[ch].p6.x * cam.channels[ch].p0.x, lo);
    if (dbc_eval_g(ch, hi, q_base, k_start, share_off, band_len, frame_s) <= 0.0) {
        return hi;
    }
    for (var iter: u32 = 0u; iter < 24u; iter = iter + 1u) {
        if (hi - lo <= 0.01) {
            break;
        }
        let mid = 0.5 * (lo + hi);
        if (dbc_eval_g(ch, mid, q_base, k_start, share_off, band_len, frame_s) >= 0.0) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

// ---------- Stage 2: Init & Idle ----------

fn reset_geom_col(ch: u32, jx: u32, q_col_base: u32, base_t0_df: vec2<f32>, f_prev_t0_df: vec2<f32>) {
    let h_sub_tgt = cam.channels[ch].p10.z;
    let pad_y = i32(cam.channels[ch].p12.y);
    let settled_base = cam.channels[ch].p11.w;
    let n_rows = scan_rows();
    let flags = cam.channels[ch].p10.x;
    let is_act = (flags & CH_FLAG_ACT) != 0u;
    let has_bend = cam.channels[ch].p2.w > 0.0;
    let bend_pad = select(0u, cam.bend_dims.x + 2u, has_bend);
    let sp_col_base = cam.channels[ch].p11.y + jx * n_rows * 4u;

    let t_init = df_add(df_from(-frame_u.f1.x), base_t0_df);
    for (var ks: u32 = 0u; ks < h_sub_tgt; ks = ks + 1u) {
        let k_pic = settled_sub_row(ks, pad_y);
        let sq = settled_buf[settled_base + 2u * k_pic];
        q_buf[q_col_base + ks] = sq.xy;
        t_buf[q_col_base + ks] = t_init;
    }
    for (var field: u32 = 0u; field < 2u; field = field + 1u) {
        // scan row r belongs to field r mod 2, since GUARD_ROWS is even
        for (var r: u32 = field; r < n_rows; r = r + 2u) {
            let sp_base = sp_col_base + r * 4u;
            let w0 = scan_table_buf[sp_base];
            let k_start = w0 & 0xFFFFu;
            let band_len = w0 >> 16u;
            let w2 = scan_table_buf[sp_base + 2u];
            let fb_start = w2 & 0xFFFFu;
            let fb_end = w2 >> 16u;
            let s_sample = select(f32(jx), bitcast<f32>(scan_table_buf[sp_base + 3u]), cam.flags.y != 0u);

            if (is_act && is_picture_row(r)) {
                let t_fb = df_add(f_prev_t0_df, flyback_row_time_df(r));
                for (var k: u32 = fb_start; k < fb_end; k = k + 1u) {
                    t_buf[q_col_base + k] = t_fb;
                }
            }
            if (band_len > 0u) {
                let t_now = df_add(df_add(f_prev_t0_df, read_row_time_df(r)), df_from(s_sample * cam.timing_f.z));
                let int_start = select(0u, k_start - bend_pad, k_start >= bend_pad);
                let int_end = min(k_start + band_len + bend_pad, h_sub_tgt);
                for (var k: u32 = int_start; k < int_end; k = k + 1u) {
                    t_buf[q_col_base + k] = t_now;
                }
            }
        }
    }
}

@compute @workgroup_size(256)
fn init_from_settled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch_slot = gid.y;
    if (ch_slot >= cam.dims.w) {
        return;
    }
    let ch = select(ch_slot, cam.stripe_cfg.x, cam.flags.x != 0u);
    let w_tgt = cam.channels[ch].p10.y;
    let jx = gid.x;
    if (jx >= w_tgt) {
        return;
    }
    let h_sub_tgt = cam.channels[ch].p10.z;
    let pad_y = i32(cam.channels[ch].p12.y);
    let q_col_base = cam.channels[ch].p10.w + jx * h_sub_tgt;
    let settled_base = cam.channels[ch].p11.w;

    for (var ks: u32 = 0u; ks < h_sub_tgt; ks = ks + 1u) {
        let k_pic = settled_sub_row(ks, pad_y);
        state_buf[q_col_base + ks] = settled_buf[settled_base + 2u * k_pic + 1u];
    }

    if (cam.flags.y == 0u) {
        let x_half = i32(cam.dims.x >> 1u);
        let dx_s = df_from(f32(i32(jx) - x_half) * cam.timing_f.z);
        for (var k: u32 = 0u; k < h_sub_tgt; k = k + 1u) {
            let sq = settled_buf[settled_base + 2u * k];
            q_buf[q_col_base + k] = sq.xy;
            t_buf[q_col_base + k] = df_add(sq.zw, dx_s);
        }
    } else {
        let f_prev_t0 = df_sub(vec2<f32>(frame_u.f0.x, frame_u.f0.y), df_from(cam.timing_f.x));
        reset_geom_col(ch, jx, q_col_base, vec2<f32>(frame_u.f0.x, frame_u.f0.y), f_prev_t0);
    }
}

@compute @workgroup_size(256)
fn idle_beam_on(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch_slot = gid.y;
    if (ch_slot >= cam.dims.w) {
        return;
    }
    let ch = select(ch_slot, cam.stripe_cfg.x, cam.flags.x != 0u);
    let w_tgt = cam.channels[ch].p10.y;
    let jx = gid.x;
    if (jx >= w_tgt) {
        return;
    }
    let h_sub_tgt = cam.channels[ch].p10.z;
    let pad_x = cam.channels[ch].p12.x;
    let pad_y = cam.channels[ch].p12.y;
    let q_col_base = cam.channels[ch].p10.w + jx * h_sub_tgt;
    let settled_base = cam.channels[ch].p11.w;
    let flags = cam.channels[ch].p10.x;
    let dt = frame_u.f0.w;
    let t_shift_df = vec2<f32>(frame_u.f0.x, frame_u.f0.y);

    if ((flags & CH_FLAG_NEEDS_STATE) != 0u) {
        let has_traps = (flags & CH_FLAG_TRAPS) != 0u;
        let has_collection = (flags & CH_FLAG_COLLECTION) != 0u;
        let has_burn = (flags & CH_FLAG_BURN) != 0u;
        let h_decay = select(1.0, exp(-dt / cam.channels[ch].p4.w), has_collection);
        let b_decay = select(1.0, exp(-dt / cam.channels[ch].p5.y), has_burn);
        let x_elem = ((f32(i32(jx) - i32(pad_x)) + 0.5) / f32(cam.dims.x) - 0.5) * TARGET_ASPECT;

        for (var k: u32 = 0u; k < h_sub_tgt; k = k + 1u) {
            var st = state_buf[q_col_base + k];
            let shade = compute_black_shade(ch, x_elem, k, pad_y);
            let bias_na = cam.channels[ch].p1.y * shade;
            if (has_traps) {
                let c0 = cam.channels[ch].p8.x;
                if (c0 > 0.0) {
                    if (bias_na == 0.0) {
                        st.x = st.x * exp(-dt / cam.channels[ch].p8.z);
                    } else {
                        let b = c0 * bias_na / cam.channels[ch].p8.y + 1.0 / cam.channels[ch].p8.z;
                        let n_inf = c0 * bias_na / b;
                        st.x = n_inf + (st.x - n_inf) * exp(-b * dt);
                    }
                }
                let c1 = cam.channels[ch].p8.w;
                if (c1 > 0.0) {
                    if (bias_na == 0.0) {
                        st.y = st.y * exp(-dt / cam.channels[ch].p9.y);
                    } else {
                        let b = c1 * bias_na / cam.channels[ch].p9.x + 1.0 / cam.channels[ch].p9.y;
                        let n_inf = c1 * bias_na / b;
                        st.y = n_inf + (st.y - n_inf) * exp(-b * dt);
                    }
                }
            }
            if (has_collection) {
                st.z = st.z * h_decay;
            }
            if (has_burn) {
                st.w = st.w * b_decay;
            }
            state_buf[q_col_base + k] = st;
        }
    }

    if (cam.flags.y == 0u) {
        let x_half = i32(cam.dims.x >> 1u);
        let dx_s = df_from(f32(i32(jx) - x_half) * cam.timing_f.z);
        let shift_dx = df_add(dx_s, t_shift_df);
        for (var k: u32 = 0u; k < h_sub_tgt; k = k + 1u) {
            let sq = settled_buf[settled_base + 2u * k];
            q_buf[q_col_base + k] = sq.xy;
            t_buf[q_col_base + k] = df_add(sq.zw, shift_dx);
        }
    } else {
        let f_prev_t0 = df_sub(t_shift_df, df_from(cam.timing_f.x));
        reset_geom_col(ch, jx, q_col_base, t_shift_df, f_prev_t0);
    }
}

@compute @workgroup_size(256)
fn idle_beam_off(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch_slot = gid.y;
    if (ch_slot >= cam.dims.w) {
        return;
    }
    let ch = select(ch_slot, cam.stripe_cfg.x, cam.flags.x != 0u);
    let w_tgt = cam.channels[ch].p10.y;
    let jx = gid.x;
    if (jx >= w_tgt) {
        return;
    }
    let h_sub_tgt = cam.channels[ch].p10.z;
    let pad_x = cam.channels[ch].p12.x;
    let pad_y = cam.channels[ch].p12.y;
    let q_col_base = cam.channels[ch].p10.w + jx * h_sub_tgt;
    let flags = cam.channels[ch].p10.x;
    let dt = frame_u.f0.w;
    if (dt <= 0.0) {
        return;
    }

    let has_traps = (flags & CH_FLAG_TRAPS) != 0u;
    let has_collection = (flags & CH_FLAG_COLLECTION) != 0u;
    let has_burn = (flags & CH_FLAG_BURN) != 0u;
    let warming = (flags & CH_FLAG_WARM_UP) != 0u;
    let plate_nas = cam.channels[ch].p0.w;
    let cap_nf = cam.channels[ch].p1.z;
    let target_v = cam.channels[ch].p1.w;
    let knee_v = cam.channels[ch].p4.y;
    let q_knee = select(1.0e30, cap_nf * (target_v - knee_v), has_collection);
    let x_elem = ((f32(i32(jx) - i32(pad_x)) + 0.5) / f32(cam.dims.x) - 0.5) * TARGET_ASPECT;

    for (var k: u32 = 0u; k < h_sub_tgt; k = k + 1u) {
        let shade = compute_black_shade(ch, x_elem, k, pad_y);
        let bias_na = cam.channels[ch].p1.y * shade;
        var q_cur = q_buf[q_col_base + k];
        let t_prev_df = t_buf[q_col_base + k];
        let t_prev_f32 = df_to_f32(t_prev_df);
        var st = state_buf[q_col_base + k];

        let held_regime = has_collection
            && bias_na > 0.0
            && (st.z > 0.0 || df_to_f32(q_cur) + (bias_na + ch_dark_na_at(ch, t_prev_f32) * shade) * dt > q_knee);
        let retention_step_s = cam.channels[ch].p13.x;
        var n_steps: u32 = 1u;
        if (retention_step_s > 0.0) {
            n_steps = u32(max(ceil(dt / retention_step_s), 1.0));
        } else {
            var n_held: f32 = 1.0;
            if (held_regime) {
                let swing_curr = bias_na + ch_dark_na_at(ch, t_prev_f32) * shade;
                let per_swing = ceil(swing_curr * dt / (cap_nf * HELD_STEP_V));
                let grid = ceil(dt / RETENTION_STEP_S);
                n_held = min(per_swing, grid);
            }
            let n_slow = select(1.0, ceil(dt), warming || (has_burn && st.w > 0.0));
            n_steps = u32(max(max(n_held, n_slow), 1.0));
        }
        let ds = dt / f32(n_steps);
        for (var step: u32 = 0u; step < n_steps; step = step + 1u) {
            if (!warming && !has_burn && df_to_f32(q_cur) >= plate_nas) {
                let rem_dt = f32(n_steps - step) * ds;
                if (has_traps) {
                    let c0 = cam.channels[ch].p8.x;
                    if (c0 > 0.0) {
                        if (bias_na == 0.0) {
                            st.x = st.x * exp(-rem_dt / cam.channels[ch].p8.z);
                        } else {
                            let b = c0 * bias_na / cam.channels[ch].p8.y + 1.0 / cam.channels[ch].p8.z;
                            let n_inf = c0 * bias_na / b;
                            st.x = n_inf + (st.x - n_inf) * exp(-b * rem_dt);
                        }
                    }
                    let c1 = cam.channels[ch].p8.w;
                    if (c1 > 0.0) {
                        if (bias_na == 0.0) {
                            st.y = st.y * exp(-rem_dt / cam.channels[ch].p9.y);
                        } else {
                            let b = c1 * bias_na / cam.channels[ch].p9.x + 1.0 / cam.channels[ch].p9.y;
                            let n_inf = c1 * bias_na / b;
                            st.y = n_inf + (st.y - n_inf) * exp(-b * rem_dt);
                        }
                    }
                }
                if (has_collection) {
                    let eta = collection_efficiency(ch, ch_layer_voltage_v(ch, plate_nas));
                    let a = (1.0 - eta) * bias_na;
                    if (a == 0.0) {
                        st.z = st.z * exp(-rem_dt / cam.channels[ch].p4.w);
                    } else {
                        let beta = a / cam.channels[ch].p4.z + 1.0 / cam.channels[ch].p4.w;
                        let h_inf = a / beta;
                        st.z = h_inf + (st.z - h_inf) * exp(-beta * rem_dt);
                    }
                }
                break;
            }

            let t_mid = t_prev_f32 + (f32(step) + 0.5) * ds;
            var s_val: f32 = 1.0;
            var dark_burn: f32 = 1.0;
            if (has_burn) {
                let b0 = st.w;
                let b1 = b0 * exp(-ds / cam.channels[ch].p5.y);
                st.w = b1;
                let b_m = 0.5 * (b0 + b1);
                s_val = 1.0 - b_m;
                dark_burn = 1.0 + cam.channels[ch].p5.z * b_m;
            }
            let j_light = bias_na * s_val;
            let dark_na = ch_dark_na_at(ch, t_mid) * shade * dark_burn;
            var trap_dn: f32 = 0.0;
            var trap_dn_half: f32 = 0.0;
            if (has_traps) {
                let c0 = cam.channels[ch].p8.x;
                if (c0 > 0.0) {
                    let n_0 = st.x;
                    var n_1 = n_0;
                    if (j_light == 0.0) {
                        let e_half = exp(-0.5 * ds / cam.channels[ch].p8.z);
                        trap_dn_half = trap_dn_half - n_0 * (1.0 - e_half);
                        n_1 = n_0 * (e_half * e_half);
                    } else {
                        let b = c0 * j_light / cam.channels[ch].p8.y + 1.0 / cam.channels[ch].p8.z;
                        let n_inf = c0 * j_light / b;
                        let e_half = exp(-0.5 * b * ds);
                        trap_dn_half = trap_dn_half + (n_inf - n_0) * (1.0 - e_half);
                        n_1 = n_inf + (n_0 - n_inf) * (e_half * e_half);
                    }
                    trap_dn = trap_dn + (n_1 - n_0);
                    st.x = n_1;
                }
                let c1 = cam.channels[ch].p8.w;
                if (c1 > 0.0) {
                    let n_0 = st.y;
                    var n_1 = n_0;
                    if (j_light == 0.0) {
                        let e_half = exp(-0.5 * ds / cam.channels[ch].p9.y);
                        trap_dn_half = trap_dn_half - n_0 * (1.0 - e_half);
                        n_1 = n_0 * (e_half * e_half);
                    } else {
                        let b = c1 * j_light / cam.channels[ch].p9.x + 1.0 / cam.channels[ch].p9.y;
                        let n_inf = c1 * j_light / b;
                        let e_half = exp(-0.5 * b * ds);
                        trap_dn_half = trap_dn_half + (n_inf - n_0) * (1.0 - e_half);
                        n_1 = n_inf + (n_0 - n_inf) * (e_half * e_half);
                    }
                    trap_dn = trap_dn + (n_1 - n_0);
                    st.y = n_1;
                }
            }
            var held_dn: f32 = 0.0;
            if (has_collection) {
                let h_cur = st.z;
                let h_1 = held_midpoint(ch, df_to_f32(q_cur), h_cur, j_light, dark_na, trap_dn_half, ds);
                st.z = h_1;
                held_dn = h_1 - h_cur;
            }
            q_cur = df_add(q_cur, df_from(j_light * ds - trap_dn - held_dn + dark_na * ds));
            if (df_to_f32(q_cur) > plate_nas) {
                q_cur = df_from(plate_nas);
            }
        }
        q_buf[q_col_base + k] = q_cur;
        t_buf[q_col_base + k] = df_add(t_prev_df, df_from(dt));
        state_buf[q_col_base + k] = st;
    }
}

// ---------- Stage 3A: No-Bending Column Scan ----------

@compute @workgroup_size(64)
fn scan_no_bend(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch_slot = gid.y;
    if (ch_slot >= cam.dims.w) {
        return;
    }
    let ch = select(ch_slot, cam.stripe_cfg.x, cam.flags.x != 0u);
    let w_tgt = cam.channels[ch].p10.y;
    let jx = gid.x;
    if (jx >= w_tgt) {
        return;
    }

    let n_rows = scan_rows();
    let pad_x = cam.channels[ch].p12.x;
    let pad_y = cam.channels[ch].p12.y;
    let h_sub_tgt = cam.channels[ch].p10.z;
    let j_signed = i32(jx) - i32(pad_x);
    let x_pic = u32(clamp(j_signed, 0, i32(cam.dims.x) - 1));
    let x_elem = ((f32(j_signed) + 0.5) / f32(cam.dims.x) - 0.5) * TARGET_ASPECT;

    let q_col_base = cam.channels[ch].p10.w + jx * h_sub_tgt;
    let raw_col_base = cam.channels[ch].p11.x + jx * n_rows;
    let spans_col_base = cam.channels[ch].p11.y + select(0u, jx * n_rows * 4u, cam.flags.y != 0u);
    let shares_base = cam.channels[ch].p11.z;

    let frame_s = cam.timing_f.x;
    let k_nas = cam.channels[ch].p0.z;
    let b_fb = cam.timing2_f.x;
    let q_act = cam.channels[ch].p2.z;
    let flags = cam.channels[ch].p10.x;
    let is_act = (flags & CH_FLAG_ACT) != 0u;
    let has_dbc = (flags & CH_FLAG_DBC) != 0u;
    let beam_on = frame_u.u1.y != 0u;
    let base_t0_df = vec2<f32>(frame_u.f0.x, frame_u.f0.y);

    let r_start = step_u.su.x;
    let r_end = step_u.su.y;
    for (var r: u32 = r_start; r < r_end; r = r + 2u) {
            let sp_base = spans_col_base + r * 4u;
            let w0 = scan_table_buf[sp_base];
            let k_start = w0 & 0xFFFFu;
            let band_len = w0 >> 16u;
            let sh_off = shares_base + scan_table_buf[sp_base + 1u];
            let w2 = scan_table_buf[sp_base + 2u];
            let fb_start = w2 & 0xFFFFu;
            let fb_end = w2 >> 16u;
            let s_sample = select(f32(jx), bitcast<f32>(scan_table_buf[sp_base + 3u]), cam.flags.y != 0u);

            if (band_len == 0u) {
                raw_cols_buf[raw_col_base + r] = 0.0;
                continue;
            }
            if (is_act && beam_on && is_picture_row(r)) {
                let t_fb = df_add(base_t0_df, flyback_row_time_df(r));
                for (var k: u32 = fb_start; k < fb_end; k = k + 1u) {
                    let shade = compute_black_shade(ch, x_elem, k, pad_y);
                    var qv = q_buf[q_col_base + k];
                    var tv = t_buf[q_col_base + k];
                    var stv = state_buf[q_col_base + k];
                    let q_after = integrate_sub_row_mut(ch, x_pic, k, pad_y, shade, t_fb, base_t0_df, &qv, &tv, &stv);
                    if (df_to_f32(q_after) > q_act) {
                        let rem = df_sub(q_after, df_from(q_act));
                        let sc = scan_element(b_fb, k_nas, rem);
                        qv = df_add(df_from(q_act), sc.xy);
                    }
                    q_buf[q_col_base + k] = qv;
                    t_buf[q_col_base + k] = tv;
                    state_buf[q_col_base + k] = stv;
                }
            }
            let t_now = df_add(df_add(base_t0_df, read_row_time_df(r)), df_from(s_sample * cam.timing_f.z));
            for (var j: u32 = 0u; j < band_len; j = j + 1u) {
                let k = k_start + j;
                let shade = compute_black_shade(ch, x_elem, k, pad_y);
                var qv = q_buf[q_col_base + k];
                var tv = t_buf[q_col_base + k];
                var stv = state_buf[q_col_base + k];
                _ = integrate_sub_row_mut(ch, x_pic, k, pad_y, shade, t_now, base_t0_df, &qv, &tv, &stv);
                q_buf[q_col_base + k] = qv;
                t_buf[q_col_base + k] = tv;
                state_buf[q_col_base + k] = stv;
            }
            if (!beam_on) {
                raw_cols_buf[raw_col_base + r] = 0.0;
                continue;
            }
            var i_b = cam.channels[ch].p0.y;
            if (has_dbc) {
                i_b = dbc_beam_col(ch, q_col_base, k_start, sh_off, band_len);
            }
            let b_frame = i_b * frame_s;
            var landed_sum: f32 = 0.0;
            for (var j: u32 = 0u; j < band_len; j = j + 1u) {
                let k = k_start + j;
                let share = bitcast<f32>(scan_table_buf[sh_off + j]);
                let res = scan_element(b_frame * share, k_nas, q_buf[q_col_base + k]);
                q_buf[q_col_base + k] = res.xy;
                landed_sum = landed_sum + res.z;
            }
            raw_cols_buf[raw_col_base + r] = landed_sum / (f32(SUB_ROWS) * frame_s);
    }
}

// ---------- Stage 3B: Beam-Bending Row-by-Row Scan ----------

@compute @workgroup_size(64)
fn bend_prepare_row(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch_slot = gid.y;
    if (ch_slot >= cam.dims.w) {
        return;
    }
    let ch = select(ch_slot, cam.stripe_cfg.x, cam.flags.x != 0u);
    let w_tgt = cam.channels[ch].p10.y;
    let jx = gid.x;
    if (jx >= w_tgt) {
        return;
    }
    let r = step_u.su.w;
    let n_rows = scan_rows();
    let h_sub_tgt = cam.channels[ch].p10.z;
    let pad_x = cam.channels[ch].p12.x;
    let pad_y = cam.channels[ch].p12.y;
    let col_extra = cam.channels[ch].p12.z;
    let j_signed = i32(jx) - i32(pad_x);
    let x_pic = u32(clamp(j_signed, 0, i32(cam.dims.x) - 1));
    let x_elem = ((f32(j_signed) + 0.5) / f32(cam.dims.x) - 0.5) * TARGET_ASPECT;

    let q_col_base = cam.channels[ch].p10.w + jx * h_sub_tgt;
    let spans_col_base = cam.channels[ch].p11.y + select(0u, jx * n_rows * 4u, cam.flags.y != 0u);
    let sp_base = spans_col_base + r * 4u;
    let w0 = scan_table_buf[sp_base];
    let k_start = w0 & 0xFFFFu;
    let band_len = w0 >> 16u;
    let sh_off = cam.channels[ch].p11.z + scan_table_buf[sp_base + 1u];
    let w2 = scan_table_buf[sp_base + 2u];
    let fb_start = w2 & 0xFFFFu;
    let fb_end = w2 >> 16u;
    let s_sample = select(f32(jx), bitcast<f32>(scan_table_buf[sp_base + 3u]), cam.flags.y != 0u);

    let flags = cam.channels[ch].p10.x;
    let is_act = (flags & CH_FLAG_ACT) != 0u;
    let has_dbc = (flags & CH_FLAG_DBC) != 0u;
    let k_nas = cam.channels[ch].p0.z;
    let b_fb = cam.timing2_f.x;
    let q_act = cam.channels[ch].p2.z;
    let onset = cam.geom_extra_f.z;
    let base_t0_df = vec2<f32>(frame_u.f0.x, frame_u.f0.y);

    if (is_act && is_picture_row(r)) {
        let t_fb = df_add(base_t0_df, flyback_row_time_df(r));
        for (var k: u32 = fb_start; k < fb_end; k = k + 1u) {
            let shade = compute_black_shade(ch, x_elem, k, pad_y);
            var qv = q_buf[q_col_base + k];
            var tv = t_buf[q_col_base + k];
            var stv = state_buf[q_col_base + k];
            let q_after = integrate_sub_row_mut(ch, x_pic, k, pad_y, shade, t_fb, base_t0_df, &qv, &tv, &stv);
            if (df_to_f32(q_after) > q_act) {
                let rem = df_sub(q_after, df_from(q_act));
                let sc = scan_element(b_fb, k_nas, rem);
                qv = df_add(df_from(q_act), sc.xy);
            }
            q_buf[q_col_base + k] = qv;
            t_buf[q_col_base + k] = tv;
            state_buf[q_col_base + k] = stv;
        }
    }

    let c_int_start = select(0u, k_start - col_extra, k_start >= col_extra);
    let c_int_end = min(k_start + band_len + col_extra, h_sub_tgt);
    let t_now = df_add(df_add(base_t0_df, read_row_time_df(r)), df_from(s_sample * cam.timing_f.z));
    var hot: f32 = 0.0;
    for (var k: u32 = c_int_start; k < c_int_end; k = k + 1u) {
        let shade = compute_black_shade(ch, x_elem, k, pad_y);
        var qv = q_buf[q_col_base + k];
        var tv = t_buf[q_col_base + k];
        var stv = state_buf[q_col_base + k];
        let q_after = integrate_sub_row_mut(ch, x_pic, k, pad_y, shade, t_now, base_t0_df, &qv, &tv, &stv);
        q_buf[q_col_base + k] = qv;
        t_buf[q_col_base + k] = tv;
        state_buf[q_col_base + k] = stv;
        if (ch_potential_v(ch, df_to_f32(q_after)) > onset) {
            hot = 1.0;
        }
    }

    var i_b = cam.channels[ch].p0.y;
    if (has_dbc) {
        i_b = dbc_beam_col(ch, q_col_base, k_start, sh_off, band_len);
    }
    // Pack into bend_col_buf[ch_slot * max_w_tgt + jx]: use fixed stride cam.bend_dims... actually w_tgt * ch_slot.
    // Let's index bend_col_buf as [ch_slot * 1024u + jx] (since w_tgt < 900 always!).
    bend_col_buf[ch_slot * 1024u + jx] = vec2<f32>(i_b, hot);
}

@compute @workgroup_size(256)
fn bend_capture_row(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch_slot = gid.y;
    if (ch_slot >= cam.dims.w) {
        return;
    }
    let ch = select(ch_slot, cam.stripe_cfg.x, cam.flags.x != 0u);
    let r = step_u.su.w;
    let bounds = bend_row_bounds_buf[ch * scan_rows() + r];
    let r_int_start = bounds.x;
    let r_int_end = bounds.y;
    let r_band_len = bounds.z;
    if (r_band_len == 0u) {
        return;
    }
    let w_tgt = cam.channels[ch].p10.y;
    let total_aims = w_tgt * r_band_len;
    let aim_idx = gid.x;
    if (aim_idx >= total_aims) {
        return;
    }
    let jx = aim_idx / r_band_len;
    let j = aim_idx - jx * r_band_len;

    let n_rows = scan_rows();
    let h_sub_tgt = cam.channels[ch].p10.z;
    let spans_col_base = cam.channels[ch].p11.y + select(0u, jx * n_rows * 4u, cam.flags.y != 0u);
    let w0 = scan_table_buf[spans_col_base + r * 4u];
    let k_start = w0 & 0xFFFFu;
    let band_len = w0 >> 16u;
    if (j >= band_len) {
        return;
    }
    let k = k_start + j;
    let q_base = cam.channels[ch].p10.w;
    let onset = cam.geom_extra_f.z;
    let cap_out_idx = ch_slot * 65536u + aim_idx;

    let v_aim = ch_potential_v(ch, df_to_f32(q_buf[q_base + jx * h_sub_tgt + k]));
    if (v_aim > onset) {
        bend_captors_buf[cap_out_idx] = (jx << 16u) | k;
        return;
    }

    let dx_max = cam.bend_dims.y;
    let dk_max = cam.bend_dims.z;
    let x_lo = select(0u, jx - dx_max, jx >= dx_max);
    let x_hi = min(jx + dx_max, w_tgt - 1u);

    var any_hot = false;
    for (var xp: u32 = x_lo; xp <= x_hi; xp = xp + 1u) {
        if (bend_col_buf[ch_slot * 1024u + xp].y > 0.5) {
            any_hot = true;
            break;
        }
    }
    if (!any_hot) {
        bend_captors_buf[cap_out_idx] = (jx << 16u) | k;
        return;
    }

    let k_lo = max(select(0u, k - dk_max, k >= dk_max), r_int_start);
    let k_hi = min(k + dk_max, r_int_end - 1u);
    let p_h = cam.timing2_f.y;

    var found = false;
    var best_d: f32 = 1.0e30;
    var best_v: f32 = -1.0e30;
    var best_x: u32 = jx;
    var best_k: u32 = k;

    for (var xp: u32 = x_lo; xp <= x_hi; xp = xp + 1u) {
        if (bend_col_buf[ch_slot * 1024u + xp].y < 0.5) {
            continue;
        }
        let dx = f32(i32(xp) - i32(jx)) * p_h;
        let dx2 = dx * dx;
        let col_q = q_base + xp * h_sub_tgt;
        for (var kp: u32 = k_lo; kp <= k_hi; kp = kp + 1u) {
            let v = ch_potential_v(ch, df_to_f32(q_buf[col_q + kp]));
            if (v <= onset) {
                continue;
            }
            let rho = bend_radius_lines(ch, v);
            let dk = f32(i32(kp) - i32(k)) / f32(SUB_ROWS);
            let d = sqrt(dx2 + dk * dk);
            if (d <= rho) {
                var better = !found;
                if (found) {
                    if (d < best_d || (d == best_d && (v > best_v || (v == best_v && (xp < best_x || (xp == best_x && kp < best_k)))))) {
                        better = true;
                    }
                }
                if (better) {
                    found = true;
                    best_d = d;
                    best_v = v;
                    best_x = xp;
                    best_k = kp;
                }
            }
        }
    }
    bend_captors_buf[cap_out_idx] = (best_x << 16u) | best_k;
}

@compute @workgroup_size(256)
fn bend_land_row(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch_slot = gid.y;
    if (ch_slot >= cam.dims.w) {
        return;
    }
    let ch = select(ch_slot, cam.stripe_cfg.x, cam.flags.x != 0u);
    let r = step_u.su.w;
    let bounds = bend_row_bounds_buf[ch * scan_rows() + r];
    let r_int_start = bounds.x;
    let r_int_end = bounds.y;
    let r_band_len = bounds.z;
    if (r_band_len == 0u || r_int_end <= r_int_start) {
        return;
    }
    let int_len = r_int_end - r_int_start;
    let w_tgt = cam.channels[ch].p10.y;
    let elem_idx = gid.x;
    if (elem_idx >= w_tgt * int_len) {
        return;
    }
    let cx = elem_idx / int_len;
    let offset = elem_idx - cx * int_len;
    let ck = r_int_start + offset;

    let n_rows = scan_rows();
    let h_sub_tgt = cam.channels[ch].p10.z;
    let shares_base = cam.channels[ch].p11.z;
    let frame_s = cam.timing_f.x;
    let k_nas = cam.channels[ch].p0.z;
    let dx_max = cam.bend_dims.y;

    let x_lo = select(0u, cx - dx_max, cx >= dx_max);
    let x_hi = min(cx + dx_max, w_tgt - 1u);

    var any_hot = false;
    for (var xp: u32 = x_lo; xp <= x_hi; xp = xp + 1u) {
        if (bend_col_buf[ch_slot * 1024u + xp].y > 0.5) {
            any_hot = true;
            break;
        }
    }

    let target_packed = (cx << 16u) | ck;
    var b_e: f32 = 0.0;
    if (!any_hot) {
        let sp_base = cam.channels[ch].p11.y + select(0u, cx * n_rows * 4u, cam.flags.y != 0u) + r * 4u;
        let w0 = scan_table_buf[sp_base];
        let k_start = w0 & 0xFFFFu;
        let band_len = w0 >> 16u;
        if (ck >= k_start && ck < k_start + band_len) {
            let j = ck - k_start;
            let sh_off = shares_base + scan_table_buf[sp_base + 1u];
            let share = bitcast<f32>(scan_table_buf[sh_off + j]);
            let i_b = bend_col_buf[ch_slot * 1024u + cx].x;
            b_e = i_b * frame_s * share;
        }
    } else {
        for (var jx: u32 = x_lo; jx <= x_hi; jx = jx + 1u) {
            let sp_base = cam.channels[ch].p11.y + select(0u, jx * n_rows * 4u, cam.flags.y != 0u) + r * 4u;
            let w0 = scan_table_buf[sp_base];
            let band_len = w0 >> 16u;
            let sh_off = shares_base + scan_table_buf[sp_base + 1u];
            let beam_frame_nas = bend_col_buf[ch_slot * 1024u + jx].x * frame_s;
            let cap_col_base = ch_slot * 65536u + jx * r_band_len;
            for (var j: u32 = 0u; j < band_len; j = j + 1u) {
                if (bend_captors_buf[cap_col_base + j] == target_packed) {
                    let share = bitcast<f32>(scan_table_buf[sh_off + j]);
                    b_e = b_e + beam_frame_nas * share;
                }
            }
        }
    }

    var landed: f32 = 0.0;
    if (b_e > 0.0) {
        let q_idx = cam.channels[ch].p10.w + cx * h_sub_tgt + ck;
        let res = scan_element(b_e, k_nas, q_buf[q_idx]);
        q_buf[q_idx] = res.xy;
        landed = res.z;
    }
    bend_landed_buf[ch_slot * 262144u + elem_idx] = vec2<f32>(b_e, landed);
}

@compute @workgroup_size(64)
fn bend_share_row(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch_slot = gid.y;
    if (ch_slot >= cam.dims.w) {
        return;
    }
    let ch = select(ch_slot, cam.stripe_cfg.x, cam.flags.x != 0u);
    let w_tgt = cam.channels[ch].p10.y;
    let jx = gid.x;
    if (jx >= w_tgt) {
        return;
    }
    let r = step_u.su.w;
    let n_rows = scan_rows();
    let raw_idx = cam.channels[ch].p11.x + jx * n_rows + r;
    let bounds = bend_row_bounds_buf[ch * n_rows + r];
    let r_int_start = bounds.x;
    let r_int_end = bounds.y;
    let r_band_len = bounds.z;
    if (r_band_len == 0u || r_int_end <= r_int_start) {
        raw_cols_buf[raw_idx] = 0.0;
        return;
    }
    let int_len = r_int_end - r_int_start;
    let sp_base = cam.channels[ch].p11.y + select(0u, jx * n_rows * 4u, cam.flags.y != 0u) + r * 4u;
    let w0 = scan_table_buf[sp_base];
    let band_len = w0 >> 16u;
    if (band_len == 0u) {
        raw_cols_buf[raw_idx] = 0.0;
        return;
    }
    let sh_off = cam.channels[ch].p11.z + scan_table_buf[sp_base + 1u];
    let frame_s = cam.timing_f.x;
    let beam_frame_nas = bend_col_buf[ch_slot * 1024u + jx].x * frame_s;
    let cap_col_base = ch_slot * 65536u + jx * r_band_len;

    var landed_sum: f32 = 0.0;
    for (var j: u32 = 0u; j < band_len; j = j + 1u) {
        let packed = bend_captors_buf[cap_col_base + j];
        let cx = packed >> 16u;
        let ck = packed & 0xFFFFu;
        let bl = bend_landed_buf[ch_slot * 262144u + cx * int_len + (ck - r_int_start)];
        let b_e = bl.x;
        if (b_e > 0.0) {
            let share = bitcast<f32>(scan_table_buf[sh_off + j]);
            let b = beam_frame_nas * share;
            landed_sum = landed_sum + bl.y * (b / b_e);
        }
    }
    raw_cols_buf[raw_idx] = landed_sum / (f32(SUB_ROWS) * frame_s);
}

// ---------- Stage 4: Horizontal Beam Spot Aperture -> TargetSignal ----------

@compute @workgroup_size(256)
fn convolve_horizontal_spot(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch_slot = gid.z;
    if (ch_slot >= cam.dims.w) {
        return;
    }
    let ch = select(ch_slot, cam.stripe_cfg.x, cam.flags.x != 0u);
    let w = cam.dims.x;
    // every scan row, guard rows included
    let h = scan_rows();
    let p = gid.x;
    if (p >= w * h) {
        return;
    }
    let sig_idx = ch * (w * h) + p;
    if (frame_u.u1.y == 0u) {
        sig_buf[sig_idx] = 0.0;
        return;
    }

    let r = p / w;
    let s = p - r * w;
    let raw_off = cam.channels[ch].p11.x;
    let sigma_base = cam.channels[ch].p2.y;

    if (cam.flags.y == 0u) {
        // Uniform horizontal Gaussian spot centered at sample s inside [0, w).
        if (sigma_base <= 0.0) {
            sig_buf[sig_idx] = raw_cols_buf[raw_off + s * h + r];
            return;
        }
        let radius = i32(ceil(4.0 * sigma_base));
        let j_lo = max(i32(s) - radius, 0);
        let j_hi = min(i32(s) + radius, i32(w) - 1);
        var num: f32 = 0.0;
        var den: f32 = 0.0;
        for (var jx: i32 = j_lo; jx <= j_hi; jx = jx + 1) {
            let d = f32(jx - i32(s)) / sigma_base;
            let wt = exp(-0.5 * d * d);
            num = num + wt * raw_cols_buf[raw_off + u32(jx) * h + r];
            den = den + wt;
        }
        sig_buf[sig_idx] = num / den;
        return;
    }

    let w_tgt = cam.channels[ch].p10.y;
    let pad_x = cam.channels[ch].p12.x;
    let focus = cam.channels[ch].p7.w;
    let pos = scan_position_ph(r, f32(s));
    let dx = displacement_ph(ch, pos.x, pos.y).x;
    let scale = f32(w) / TARGET_ASPECT;
    let x_pos = f32(s) + dx * scale;
    let x_prime = 1.0 + displacement_deriv_x(ch, pos.x, pos.y);
    let sigma_x = sigma_base * focus_factor(focus, pos.x, pos.y);

    if (sigma_x <= 0.0) {
        let jx = u32(clamp(i32(round(x_pos)) + i32(pad_x), 0, i32(w_tgt) - 1));
        sig_buf[sig_idx] = x_prime * raw_cols_buf[raw_off + jx * h + r];
        return;
    }
    let cutoff = 4.0 * sigma_x;
    let j_lo = max(i32(ceil(x_pos - cutoff)) + i32(pad_x), 0);
    let j_hi = min(i32(floor(x_pos + cutoff)) + i32(pad_x), i32(w_tgt) - 1);
    if (j_hi < j_lo) {
        let jx = u32(clamp(i32(round(x_pos)) + i32(pad_x), 0, i32(w_tgt) - 1));
        sig_buf[sig_idx] = x_prime * raw_cols_buf[raw_off + jx * h + r];
        return;
    }
    var num: f32 = 0.0;
    var den: f32 = 0.0;
    for (var jx: i32 = j_lo; jx <= j_hi; jx = jx + 1) {
        let d = x_pos - f32(jx - i32(pad_x));
        let wt = exp(-0.5 * (d / sigma_x) * (d / sigma_x));
        num = num + wt * raw_cols_buf[raw_off + u32(jx) * h + r];
        den = den + wt;
    }
    sig_buf[sig_idx] = x_prime * num / den;
}

// ---------- Stage 5: Head Amplifier (Host or Philox-4x32-10 Noise + 21-tap FIR Band) ----------

@compute @workgroup_size(256)
fn head_amp_amplify(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let ch_slot = wid.y;
    if (ch_slot >= cam.dims.w) {
        return;
    }
    let ch = select(ch_slot, cam.stripe_cfg.x, cam.flags.x != 0u);
    // The scan rows to amplify start at step_u.su.y and run for step_u.su.z rows.
    if (wid.x >= step_u.su.z) {
        return;
    }
    let e = step_u.su.y + wid.x;
    let w = cam.dims.x;
    let h = cam.dims.y;
    let lid = lid_v.x;
    let row_off = ch * (w * scan_rows()) + e * w;
    // A picture row keeps its row number in the noise; the guard rows, top then bottom, are numbered
    // after the picture's, so every picture row's noise is the same with or without them.
    var r: u32 = e - GUARD_ROWS;
    if (e < GUARD_ROWS) {
        r = h + e;
    } else if (e >= GUARD_ROWS + h) {
        r = e - h;
    }

    // LDS layout: [0..800) = u charge noise (w + 40 <= 794), [800..1600) = noisy signal (<= 754).
    let n_u = w + 2u * DIFF_HALF;
    let noise_scale = frame_u.f0.z;
    let s_fb = cam.proc3_f.y;
    let sigma_u = cam.proc3_f.z;
    let fs_bb = cam.timing_f.w;
    let key = vec2<u32>(cam.stripe_cfg.z, cam.stripe_cfg.w);
    let row_ch = r * 3u + ch;
    // The step says whether the host's draws were uploaded for this frame; without them the draws are made here.
    let use_host = step_u.su.x != 0u;
    let host_base = (e * 3u + ch) * (n_u + w);

    if (noise_scale > 0.0) {
        for (var c: u32 = lid; c < n_u; c = c + 256u) {
            var g: f32;
            if (use_host) {
                g = host_noise_buf[host_base + c];
            } else {
                let ctr = vec4<u32>(c, row_ch, frame_u.u0.z, frame_u.u0.w);
                let rnd = philox4x32_10(ctr, key);
                g = box_muller(rnd.x, rnd.y).x;
            }
            shared_f32[c] = g * sigma_u * noise_scale;
        }
    } else {
        for (var c: u32 = lid; c < n_u; c = c + 256u) {
            shared_f32[c] = 0.0;
        }
    }
    workgroupBarrier();

    for (var x: u32 = lid; x < w; x = x + 256u) {
        let sample = sig_buf[row_off + x];
        var val = sample;
        if (noise_scale > 0.0) {
            let i_na = max(sample, 0.0);
            let s_shot = SHOT_COEFF * i_na;
            let sigma_white = sqrt((s_shot + s_fb) * 0.5 * fs_bb);
            var g: f32;
            if (use_host) {
                g = host_noise_buf[host_base + n_u + x];
            } else {
                let ctr = vec4<u32>(x, row_ch, frame_u.u0.z, frame_u.u0.w);
                let rnd = philox4x32_10(ctr, key);
                g = box_muller(rnd.x, rnd.y).y;
            }
            let i_white = g * sigma_white * noise_scale;

            let c_idx = DIFF_HALF + x;
            var i_fet: f32 = 0.0;
            for (var k: u32 = 1u; k <= DIFF_HALF; k = k + 1u) {
                i_fet = i_fet + get_diff_tap(k - 1u) * (shared_f32[c_idx - k] - shared_f32[c_idx + k]);
            }
            val = sample + i_white + i_fet;
        }
        shared_f32[800u + x] = val;
    }
    workgroupBarrier();

    let half = BAND_FIR_TAPS >> 1u;
    let last = i32(w) - 1;
    for (var x: u32 = lid; x < w; x = x + 256u) {
        var acc: f32 = 0.0;
        for (var k: u32 = 0u; k < BAND_FIR_TAPS; k = k + 1u) {
            let j = u32(clamp(i32(x) + i32(k) - i32(half), 0, last));
            acc = acc + get_band_tap(k) * shared_f32[800u + j];
        }
        sig_buf[row_off + x] = acc;
    }
}

// ---------- Stage 6: Stripe Frequency-Separation Decoder ----------

@compute @workgroup_size(256)
fn stripe_decode_pass1(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    // The scan rows to decode start at step_u.su.y and run for step_u.su.z rows.
    if (wid.x >= step_u.su.z) {
        return;
    }
    let e = step_u.su.y + wid.x;
    let w = cam.dims.x;
    let lid = lid_v.x;
    let slot = cam.stripe_cfg.x;
    let black = cam.black_na[slot];
    let scale = cam.timing2_f.w; // STRIPE_WHITE_LIGHT / peak_na
    let src_row_off = slot * (w * scan_rows()) + e * w;
    let dst_row_off = e * w;

    for (var x: u32 = lid; x < w; x = x + 256u) {
        shared_f32[x] = (sig_buf[src_row_off + x] - black) * scale;
    }
    workgroupBarrier();

    let last = i32(w) - 1;
    let half_bp = i32(BANDPASS_TAPS >> 1u);
    for (var x: u32 = lid; x < w; x = x + 256u) {
        var c: f32 = 0.0;
        for (var k: u32 = 0u; k < BANDPASS_TAPS; k = k + 1u) {
            let j = u32(clamp(i32(x) + i32(k) - half_bp, 0, last));
            c = c + get_bp_tap(k) * shared_f32[j];
        }
        stripe_c0_buf[dst_row_off + x] = c;
        shared_f32[768u + x] = shared_f32[x] - c;
    }
    workgroupBarrier();

    let half_lp = i32(LUMA_LP_TAPS >> 1u);
    for (var x: u32 = lid; x < w; x = x + 256u) {
        var y: f32 = 0.0;
        for (var k: u32 = 0u; k < LUMA_LP_TAPS; k = k + 1u) {
            let j = u32(clamp(i32(x) + i32(k) - half_lp, 0, last));
            y = y + get_luma_lp_tap(k) * shared_f32[768u + j];
        }
        stripe_y_buf[dst_row_off + x] = y;
    }
}

@compute @workgroup_size(256)
fn stripe_decode_pass2(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    if (wid.x >= step_u.su.z) {
        return;
    }
    // r counts from the first row decoded: the 1 H separation has no line before that one
    let r = wid.x;
    let e = step_u.su.y + r;
    let w = cam.dims.x;
    let lid = lid_v.x;
    let plane_px = w * scan_rows();
    let row_off = e * w;
    let quarter_delay = cam.timing2_f.z;
    let carrier_gain = cam.proc3_f.w * step_u.sf.x; // allows gain override = 1.0 during cal step 1!

    // LDS tiles: [0..768)=c0, [768..1536)=red_carrier, [1536..2304)=blue_carrier, [2304..3072)=mag_b
    for (var x: u32 = lid; x < w; x = x + 256u) {
        shared_f32[x] = stripe_c0_buf[row_off + x];
    }
    workgroupBarrier();

    for (var x: u32 = lid; x < w; x = x + 256u) {
        let dc0 = sample_cubic_lds(0u, w, f32(x) - quarter_delay);
        let r_prev2 = select(0u, e - 2u, r >= 2u);
        let c1 = select(0.0, stripe_c0_buf[r_prev2 * w + x], r >= 2u);
        shared_f32[768u + x] = dc0 + c1;
        shared_f32[1536u + x] = dc0 - c1;
    }
    workgroupBarrier();

    let last = i32(w) - 1;
    let half_h = i32(HILBERT_TAPS >> 1u);
    for (var x: u32 = lid; x < w; x = x + 256u) {
        var hr: f32 = 0.0;
        var hb: f32 = 0.0;
        for (var k: u32 = 0u; k < HILBERT_TAPS; k = k + 1u) {
            let j = u32(clamp(i32(x) + i32(k) - half_h, 0, last));
            let tap = get_hilbert_tap(k);
            hr = hr + tap * shared_f32[768u + j];
            hb = hb + tap * shared_f32[1536u + j];
        }
        let rr = shared_f32[768u + x];
        let bb = shared_f32[1536u + x];
        shared_f32[x] = sqrt(rr * rr + hr * hr) * carrier_gain;
        shared_f32[2304u + x] = sqrt(bb * bb + hb * hb) * carrier_gain;
    }
    workgroupBarrier();

    // Load y into [768..1536) now that carriers are consumed.
    for (var x: u32 = lid; x < w; x = x + 256u) {
        shared_f32[768u + x] = stripe_y_buf[row_off + x];
    }
    workgroupBarrier();

    let half_c = i32(COLOUR_LP_TAPS >> 1u);
    for (var x: u32 = lid; x < w; x = x + 256u) {
        var r_c: f32 = 0.0;
        var b_c: f32 = 0.0;
        var y_c: f32 = 0.0;
        for (var k: u32 = 0u; k < COLOUR_LP_TAPS; k = k + 1u) {
            let j = u32(clamp(i32(x) + i32(k) - half_c, 0, last));
            let tap = get_colour_lp_tap(k);
            r_c = r_c + tap * shared_f32[j];
            b_c = b_c + tap * shared_f32[2304u + j];
            y_c = y_c + tap * shared_f32[768u + j];
        }
        let g_c = y_c - 0.5 * (r_c + b_c);
        let h_hi = 0.5 * (shared_f32[768u + x] - y_c);
        let out_idx = row_off + x;
        sig_buf[out_idx] = r_c + h_hi;
        sig_buf[plane_px + out_idx] = g_c + h_hi;
        sig_buf[2u * plane_px + out_idx] = b_c + h_hi;
    }
}

@compute @workgroup_size(1)
fn stripe_centre_mean_eval(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Runs on 1 workgroup of 1 thread at alignment init: mean over middle quarter rows & cols.
    if (gid.x != 0u) {
        return;
    }
    let w = cam.dims.x;
    let h = cam.dims.y;
    let plane_px = w * scan_rows();
    let r0 = GUARD_ROWS + h / 4u;
    let r1 = GUARD_ROWS + (3u * h) / 4u;
    let x0 = w / 4u;
    let x1 = (3u * w) / 4u;
    let n = f32((r1 - r0) * (x1 - x0));
    let slot_off = step_u.su.x; // 0 for white, 3 for capped

    var sums = vec3<f32>(0.0, 0.0, 0.0);
    for (var r: u32 = r0; r < r1; r = r + 1u) {
        let row_off = r * w;
        for (var x: u32 = x0; x < x1; x = x + 1u) {
            let idx = row_off + x;
            sums.x = sums.x + sig_buf[idx];
            sums.y = sums.y + sig_buf[plane_px + idx];
            sums.z = sums.z + sig_buf[2u * plane_px + idx];
        }
    }
    proc_scratch_buf[slot_off] = sums.x / n;
    proc_scratch_buf[slot_off + 1u] = sums.y / n;
    proc_scratch_buf[slot_off + 2u] = sums.z / n;
}

@compute @workgroup_size(256)
fn stripe_apply_alignment(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let n_px = cam.dims.x * scan_rows();
    if (p >= n_px) {
        return;
    }
    for (var k: u32 = 0u; k < 3u; k = k + 1u) {
        let idx = k * n_px + p;
        sig_buf[idx] = (sig_buf[idx] - cam.stripe_floor[k]) / cam.stripe_white[k];
    }
}

// ---------- Stage 7: Processing Amplifier & Direct Baseband Encoding ----------

@compute @workgroup_size(256)
fn proc_flare_reduce_pass1(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lid = lid_v.x;
    let n_px = cam.dims.x * cam.dims.y;
    // the flare reading is taken over the picture rows, which follow the top guard rows
    let plane_px = cam.dims.x * scan_rows();
    let pic_off = GUARD_ROWS * cam.dims.x;
    let p = gid.x;
    var v = vec3<f32>(0.0, 0.0, 0.0);
    if (p < n_px) {
        v.x = (sig_buf[pic_off + p] - cam.proc_black_na.x) / cam.proc_peak_na.x;
        v.y = (sig_buf[plane_px + pic_off + p] - cam.proc_black_na.y) / cam.proc_peak_na.y;
        v.z = (sig_buf[2u * plane_px + pic_off + p] - cam.proc_black_na.z) / cam.proc_peak_na.z;
    }
    shared_f32[lid * 3u] = v.x;
    shared_f32[lid * 3u + 1u] = v.y;
    shared_f32[lid * 3u + 2u] = v.z;
    workgroupBarrier();

    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            shared_f32[lid * 3u] = shared_f32[lid * 3u] + shared_f32[(lid + s) * 3u];
            shared_f32[lid * 3u + 1u] = shared_f32[lid * 3u + 1u] + shared_f32[(lid + s) * 3u + 1u];
            shared_f32[lid * 3u + 2u] = shared_f32[lid * 3u + 2u] + shared_f32[(lid + s) * 3u + 2u];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let out_base = 16u + wid.x * 3u;
        proc_scratch_buf[out_base] = shared_f32[0];
        proc_scratch_buf[out_base + 1u] = shared_f32[1];
        proc_scratch_buf[out_base + 2u] = shared_f32[2];
    }
}

@compute @workgroup_size(256)
fn proc_flare_reduce_pass2(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let wg_cnt = frame_u.u2.w;
    var acc = vec3<f32>(0.0, 0.0, 0.0);
    for (var i: u32 = lid; i < wg_cnt; i = i + 256u) {
        let base = 16u + i * 3u;
        acc.x = acc.x + proc_scratch_buf[base];
        acc.y = acc.y + proc_scratch_buf[base + 1u];
        acc.z = acc.z + proc_scratch_buf[base + 2u];
    }
    shared_f32[lid * 3u] = acc.x;
    shared_f32[lid * 3u + 1u] = acc.y;
    shared_f32[lid * 3u + 2u] = acc.z;
    workgroupBarrier();

    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            shared_f32[lid * 3u] = shared_f32[lid * 3u] + shared_f32[(lid + s) * 3u];
            shared_f32[lid * 3u + 1u] = shared_f32[lid * 3u + 1u] + shared_f32[(lid + s) * 3u + 1u];
            shared_f32[lid * 3u + 2u] = shared_f32[lid * 3u + 2u] + shared_f32[(lid + s) * 3u + 2u];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let n_px = f32(cam.dims.x * cam.dims.y);
        proc_scratch_buf[0] = cam.defl_f.z * shared_f32[0] / n_px;
        proc_scratch_buf[1] = cam.defl_f.w * shared_f32[1] / n_px;
        proc_scratch_buf[2] = cam.geom_extra_f.x * shared_f32[2] / n_px;
    }
}

fn proc_linear_sample(ch: u32, i_na: f32, flare_off: f32, pos: vec2<f32>, need_pos: bool, do_black: bool, do_white: bool) -> f32 {
    var l = (i_na - cam.proc_black_na[ch]) / cam.proc_peak_na[ch];
    if (flare_off != 0.0) {
        l = l - flare_off;
    }
    if (need_pos) {
        let j = scan_gain_geom(ch, pos.x, pos.y);
        if (do_black) {
            let b = black_shading_factor(pos.x, pos.y);
            let ref_na = cam.black_ref_na[ch] * cam.geom_extra_f.y;
            let beta = ref_na * (j * (1.0 + b) - 1.0) / cam.proc_peak_na[ch];
            l = l - beta;
        }
        if (do_white) {
            let wf = white_shading_factor(cam.channels[ch].p7.z, pos.x, pos.y);
            l = l / (j * pow(wf, cam.channels[ch].p2.x));
        }
    }
    let flags = cam.channels[ch].p10.x;
    if ((flags & CH_FLAG_LINEARISE) != 0u) {
        let exp_v = cam.channels[ch].p3.z;
        if (l == 0.0) {
            return 0.0;
        }
        return sign(l) * pow(abs(l), exp_v);
    }
    return l;
}

@compute @workgroup_size(256)
fn proc_gamma_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let w = cam.dims.x;
    // every scan row, guard rows included
    let n_px = w * scan_rows();
    if (p >= n_px) {
        return;
    }
    let r = p / w;
    let x = p - r * w;
    let has_geom = cam.flags.y != 0u;
    let do_black = ((cam.proc_flags.z & 2u) != 0u) && has_geom;
    let do_white = ((cam.proc_flags.w & 2u) != 0u) && has_geom;
    let need_pos = do_black || do_white;
    var pos = vec2<f32>(0.0, 0.0);
    if (need_pos) {
        pos = scan_position_ph(r, f32(x));
    }

    var flare = vec3<f32>(0.0, 0.0, 0.0);
    if (frame_u.u2.y != 0u) {
        flare = vec3<f32>(proc_scratch_buf[0], proc_scratch_buf[1], proc_scratch_buf[2]);
    }

    let l0 = proc_linear_sample(0u, sig_buf[p], flare.x, pos, need_pos, do_black, do_white);
    let l1 = proc_linear_sample(1u, sig_buf[n_px + p], flare.y, pos, need_pos, do_black, do_white);
    let l2 = proc_linear_sample(2u, sig_buf[2u * n_px + p], flare.z, pos, need_pos, do_black, do_white);

    var m0 = l0;
    var m1 = l1;
    var m2 = l2;
    if (cam.proc_flags.x != 0u) {
        m0 = cam.matrix0.x * l0 + cam.matrix0.y * l1 + cam.matrix0.z * l2;
        m1 = cam.matrix1.x * l0 + cam.matrix1.y * l1 + cam.matrix1.z * l2;
        m2 = cam.matrix2.x * l0 + cam.matrix2.y * l1 + cam.matrix2.z * l2;
    }

    if (cam.proc_flags.y != 0u) {
        let s = cam.proc_f.x;
        if (m0 > 1.0) { m0 = 1.0 + (m0 - 1.0) * s; }
        if (m1 > 1.0) { m1 = 1.0 + (m1 - 1.0) * s; }
        if (m2 > 1.0) { m2 = 1.0 + (m2 - 1.0) * s; }
    }

    gamma_buf[p] = gamma_correct(m0);
    gamma_buf[n_px + p] = gamma_correct(m1);
    gamma_buf[2u * n_px + p] = gamma_correct(m2);
}

fn core_detail(d: f32, c: f32) -> f32 {
    let a = abs(d);
    if (a <= c) {
        return 0.0;
    }
    return sign(d) * (a - c);
}

@compute @workgroup_size(256)
fn proc_aperture_and_encode(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let w = cam.dims.x;
    let h = cam.dims.y;
    let n_px = w * h;
    if (p >= n_px) {
        return;
    }
    let r = p / w;
    let x = p - r * w;

    // The gamma-corrected rows include the guard rows, which are the vertical aperture corrector's
    // neighbours of the edge rows; only the picture rows are written out.
    let n_rows = scan_rows();
    let g_plane = w * n_rows;
    let e = r + GUARD_ROWS;
    let g_row_base = g_plane + e * w;
    let up_row_base = g_plane + select(e, e - 2u, e >= 2u) * w;
    let dn_row_base = g_plane + select(e, e + 2u, e + 2u < n_rows) * w;

    let d_samples = cam.proc_f.y;
    let s_minus = sample_cubic_gamma(g_row_base, w, f32(x) - d_samples);
    let s_plus = sample_cubic_gamma(g_row_base, w, f32(x) + d_samples);
    let g_c = gamma_buf[g_row_base + x];
    let d_h = g_c - 0.5 * (s_minus + s_plus);
    let d_v = g_c - 0.5 * (gamma_buf[up_row_base + x] + gamma_buf[dn_row_base + x]);

    let coring = cam.proc2_f.x;
    let detail = cam.proc_f.z * core_detail(d_h, coring) + cam.proc_f.w * core_detail(d_v, coring);

    let lo = cam.proc2_f.y;
    let hi = cam.proc2_f.z;
    let r_out = clamp(gamma_buf[e * w + x] + detail, lo, hi);
    let g_out = clamp(g_c + detail, lo, hi);
    let b_out = clamp(gamma_buf[2u * g_plane + e * w + x] + detail, lo, hi);

    video_out_buf[p] = r_out;
    video_out_buf[n_px + p] = g_out;
    video_out_buf[2u * n_px + p] = b_out;

    if (frame_u.u1.w != 0u) {
        let line = select(cam.bb_dims.z, cam.bb_dims.w, (r & 1u) != 0u) + (r >> 1u);
        let dst = line * cam.bb_dims.y + cam.bb_dims.x + x;
        if (dst < frame_u.u2.x) {
            let y = 0.299 * r_out + 0.587 * g_out + 0.114 * b_out;
            let u = 0.492 * (b_out - y);
            let v = 0.877 * (r_out - y);
            let span = cam.proc3_f.x;
            bb_y_buf[dst] = cam.proc2_f.w + span * y;
            bb_cu_buf[dst] = span * u;
            bb_cv_buf[dst] = span * v;
        }
    }
}

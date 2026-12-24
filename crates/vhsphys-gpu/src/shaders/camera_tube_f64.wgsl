// Camera pickup tube target scan, optics, geometry, stripe filter/decoder,
// head amplifier (host or Philox-4x32-10 noise + FIR), and processing amplifier -> Baseband
// using native IEEE-754 binary64 arithmetic when SHADER_F64 is available.
// Expects `math_f64.wgsl` to be prepended ahead of this module.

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

const RETENTION_STEP_S: f64 = 0.0005lf;
const HELD_STEP_V: f64 = 0.5lf;
const STRIPE_CARRIER_HZ: f64 = 3.58e6lf;
const STRIPE_WHITE_LIGHT: f64 = 2.0lf;
const GAMMA_BREAK_L: f64 = 0.018lf;
const X_EDGE_PH: f64 = 0.6666666666666666lf;
const RHO_CORNER_PH: f64 = 0.8333333333333334lf;
const TARGET_ASPECT: f64 = 1.3333333333333333lf;

// Guard rows the beam scans above and below the picture (GUARD_ROWS in camera.rs), and their
// sub-rows. The guard rows are read, pass the electronics and are then dropped.
const GUARD_ROWS: u32 = 8u;
const GUARD_SUB: u32 = 32u;

// 2 * Q_E * 1e-9 * 1e18 for shot noise variance (nA^2 / Hz per nA).
const SHOT_COEFF: f64 = 3.204353268e-10lf;

// Philox-4x32-10 constants matching deck_philox.wgsl.
const PHILOX_MUL0: u32 = 0xD2511F53u;
const PHILOX_MUL1: u32 = 0xCD9E8D57u;
const PHILOX_WEYL0: u32 = 0x9E3779B9u;
const PHILOX_WEYL1: u32 = 0xBB67AE85u;
const PHILOX_ROUNDS: u32 = 10u;
const INV_2_32_F64: f64 = 2.3283064365386963e-10lf;
const INV_2_24_F64: f64 = 5.960464477539063e-8lf;
const PI_F64: f64 = 3.141592653589793lf;

// TubeChannel flag bits.
const CH_FLAG_ACT: u32 = 1u;
const CH_FLAG_DBC: u32 = 2u;
const CH_FLAG_TRAPS: u32 = 4u;
const CH_FLAG_COLLECTION: u32 = 8u;
const CH_FLAG_BURN: u32 = 16u;
const CH_FLAG_WARM_UP: u32 = 32u;
const CH_FLAG_LINEARISE: u32 = 64u;
const CH_FLAG_NEEDS_STATE: u32 = 128u;

struct TubeChannelF64 {
    peak_signal_na: f64,
    beam_na: f64,
    k_nas: f64,
    plate_nas: f64,

    dark_na: f64,
    bias_na: f64,
    capacitance_nf: f64,
    target_voltage_v: f64,

    gamma: f64,
    sigma_h_samples: f64,
    act_level_nas: f64,
    bending: f64,

    dark_doubling_c: f64,
    cold_offset_c: f64,
    inv_gamma: f64,
    coll_zero_v: f64,

    coll_scale_v: f64,
    coll_knee_v: f64,
    coll_capacity_nas: f64,
    coll_release_s: f64,

    burn_rate_per_s: f64,
    burn_recovery_s: f64,
    burn_dark_gain: f64,
    dbc_headroom: f64,

    dbc_max_ratio: f64,
    w_tgt_f: f64,
    pad_x_f: f64,
    pad_y_f: f64,

    reg_size: f64,
    reg_pincushion: f64,
    white_fall: f64,
    corner_focus: f64,

    trap0_capture: f64,
    trap0_cap_nas: f64,
    trap0_rel_s: f64,
    trap1_capture: f64,

    trap1_cap_nas: f64,
    trap1_rel_s: f64,
    veil_frac: f64,
    hal_share: f64,

    retention_step_s: f64,
    coll_inv_den: f64,
    _fpad1: f64,
    _fpad2: f64,

    u10: vec4<u32>, // flags, w_tgt, h_sub_tgt, q_offset
    u11: vec4<u32>, // raw_offset, spans_offset, shares_offset, settled_offset
    u12: vec4<u32>, // pad_x, pad_y, bend_col_extra, uni_shares_offset
}

struct CameraUniformsF64 {
    dims: vec4<u32>,       // active_w, active_h, h_sub, active_slots
    bb_dims: vec4<u32>,    // active_start, bb_per_line, field0_first_line, field1_first_line
    flags: vec4<u32>,      // is_stripe, is_geom, spectral, zero_mask
    proc_flags: vec4<u32>, // use_matrix, has_knee, black_shade (bit0=target, bit1=proc), white_shade (bit0=optics, bit1=proc)
    bend_dims: vec4<u32>,  // bend_pad, dx_max, dk_max, settle_frames
    stripe_cfg: vec4<u32>, // stripe_slot, align_frames, seed_lo, seed_hi

    frame_s: f64,
    field_s: f64,
    inv_fs_bb: f64,
    fs_bb: f64,

    b_fb_nas: f64,
    p_h_lines: f64,
    quarter_delay: f64,
    stripe_white_over_peak: f64,

    knee_slope: f64,
    d_samples: f64,
    k_h: f64,
    k_v: f64,

    coring: f64,
    black_clip: f64,
    white_clip: f64,
    setup_ire: f64,

    video_span_ire: f64,
    s_fb_na2_hz: f64,
    sigma_u_nc: f64,
    carrier_gain: f64,

    defl_linearity: f64,
    defl_pincushion: f64,
    flare_c0: f64,
    flare_c1: f64,

    shade_h_saw: f64,
    shade_h_par: f64,
    shade_v_saw: f64,
    shade_v_par: f64,

    flare_c2: f64,
    stripe_scale_black_ref: f64,
    v_bend_onset_v: f64,
    bend_radius_max_lines: f64,

    black_ref_na: array<vec2<f64>, 2>, // r0, r1, r2, warm_up_s
    black_na: array<vec2<f64>, 2>,     // b0, b1, b2, 0
    proc_peak_na: array<vec2<f64>, 2>,
    proc_black_na: array<vec2<f64>, 2>,
    stripe_floor: array<vec2<f64>, 2>,
    stripe_white: array<vec2<f64>, 2>,
    taking0: array<vec2<f64>, 2>,
    taking1: array<vec2<f64>, 2>,
    taking2: array<vec2<f64>, 2>,
    matrix0: array<vec2<f64>, 2>,
    matrix1: array<vec2<f64>, 2>,
    matrix2: array<vec2<f64>, 2>,

    channels: array<TubeChannelF64, 3>,
    linear_light: array<vec2<f64>, 128>,
    band_taps: array<vec2<f64>, 11>,
    diff_taps: array<vec2<f64>, 10>,
    bp_taps: array<vec2<f64>, 33>,
    luma_lp_taps: array<vec2<f64>, 13>,
    colour_lp_taps: array<vec2<f64>, 33>,
    hilbert_taps: array<vec2<f64>, 32>,
}

struct FrameUniformsF64 {
    u0: vec4<u32>, // frame_lo, frame_hi, noise_frame_lo, noise_frame_hi
    u1: vec4<u32>, // has_prev_f1, beam_on, same_f0_f1, encode_bb
    u2: vec4<u32>, // dst_limit, do_flare, settle_frame_idx, flare_wg_count
    u3: vec4<u32>, // idle_has_burn_or_warm, stripe_mean_mode, 0, 0

    frame_t0_s: f64,
    noise_scale: f64,
    idle_dt_s: f64,
    dark_settle_s: f64,
    field_s: f64,
    _pad0: f64,
}

struct StepUniformsF64 {
    su: vec4<u32>, // ch_idx / plane_offset / kernel_offset / row_r / fft_dir
    sf0: f64,
    sf1: f64,
    sf2: f64,
    sf3: f64,
}

@group(0) @binding(0) var<uniform> cam: CameraUniformsF64;
@group(0) @binding(1) var<uniform> frame_u: FrameUniformsF64;
@group(0) @binding(2) var<uniform> step_u: StepUniformsF64;

@group(0) @binding(3) var<storage, read_write> q_buf: array<f64>;
@group(0) @binding(4) var<storage, read_write> t_buf: array<f64>;
@group(0) @binding(5) var<storage, read_write> state_buf: array<f64>; // 4 x f64 per sub-row
@group(0) @binding(6) var<storage, read_write> raw_cols_buf: array<f64>;
@group(0) @binding(7) var<storage, read> scan_table_buf: array<u32>;
@group(0) @binding(8) var<storage, read> photo_prev_f1: array<f64>;
@group(0) @binding(9) var<storage, read> photo_cur_f0: array<f64>;
@group(0) @binding(10) var<storage, read> photo_cur_f1: array<f64>;
@group(0) @binding(11) var<storage, read> rgb_in_u32: array<u32>;
@group(0) @binding(12) var<storage, read_write> planes_buf: array<f64>;
@group(0) @binding(13) var<storage, read_write> fft_buf: array<vec2<f64>>;
@group(0) @binding(14) var<storage, read> optics_kernels: array<vec2<f64>>;
@group(0) @binding(15) var<storage, read_write> photo_write: array<f64>;
@group(0) @binding(16) var<storage, read_write> sig_buf: array<f64>;
@group(0) @binding(17) var<storage, read_write> stripe_c0_buf: array<f64>;
@group(0) @binding(18) var<storage, read_write> stripe_y_buf: array<f64>;
@group(0) @binding(19) var<storage, read_write> gamma_buf: array<f64>;
@group(0) @binding(20) var<storage, read_write> video_out_buf: array<f64>;
@group(0) @binding(21) var<storage, read_write> bb_y_buf: array<f32>;
@group(0) @binding(22) var<storage, read_write> bb_cu_buf: array<f32>;
@group(0) @binding(23) var<storage, read_write> bb_cv_buf: array<f32>;
@group(0) @binding(24) var<storage, read_write> bend_col_buf: array<vec2<f64>>;
@group(0) @binding(25) var<storage, read_write> bend_captors_buf: array<u32>;
@group(0) @binding(26) var<storage, read_write> bend_landed_buf: array<vec2<f64>>;
@group(0) @binding(27) var<storage, read> bend_row_bounds_buf: array<vec4<u32>>;
@group(0) @binding(28) var<storage, read_write> proc_scratch_buf: array<f64>;
@group(0) @binding(29) var<storage, read_write> settled_buf: array<f64>; // 6 x f64 per settled sub-row: q, t, st0..st3
// The host's head-amplifier draws, N(0,1) as the host's generator gives them (f32, widened where used): for
// scan row e and channel ch at word (e * 3 + ch) * (2 * w + 2 * DIFF_HALF), the w + 2 * DIFF_HALF draws of the
// charge noise, then one draw per sample for the white current noise.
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

// Shared workgroup tile (12,800 B <= 16,384 B).
var<workgroup> shared_f64: array<f64, 1600u>;

// ---------- Helpers & Common Math ----------

fn sign_f64(x: f64) -> f64 {
    return select(select(1.0lf, -1.0lf, x < 0.0lf), 0.0lf, x == 0.0lf);
}

fn round_away_f64(x: f64) -> f64 {
    return select(floor(x + 0.5lf), ceil(x - 0.5lf), x < 0.0lf);
}

fn read_table_f64(word_idx: u32) -> f64 {
    let hi = bitcast<f32>(scan_table_buf[word_idx]);
    let lo = bitcast<f32>(scan_table_buf[word_idx + 1u]);
    return f64(hi) + f64(lo);
}

fn read_state(idx: u32) -> vec4<f64> {
    let base = idx * 4u;
    return vec4<f64>(
        state_buf[base],
        state_buf[base + 1u],
        state_buf[base + 2u],
        state_buf[base + 3u],
    );
}

fn write_state(idx: u32, st: vec4<f64>) {
    let base = idx * 4u;
    state_buf[base] = st.x;
    state_buf[base + 1u] = st.y;
    state_buf[base + 2u] = st.z;
    state_buf[base + 3u] = st.w;
}

fn read_rgb_byte(byte_idx: u32) -> u32 {
    let word = rgb_in_u32[byte_idx >> 2u];
    let shift = (byte_idx & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn get_linear_light(v: u32) -> f64 {
    return cam.linear_light[v >> 1u][v & 1u];
}

fn get_band_tap(i: u32) -> f64 {
    return cam.band_taps[i >> 1u][i & 1u];
}

fn get_diff_tap(i: u32) -> f64 {
    return cam.diff_taps[i >> 1u][i & 1u];
}

fn get_bp_tap(i: u32) -> f64 {
    return cam.bp_taps[i >> 1u][i & 1u];
}

fn get_luma_lp_tap(i: u32) -> f64 {
    return cam.luma_lp_taps[i >> 1u][i & 1u];
}

fn get_colour_lp_tap(i: u32) -> f64 {
    return cam.colour_lp_taps[i >> 1u][i & 1u];
}

fn get_hilbert_tap(i: u32) -> f64 {
    return cam.hilbert_taps[i >> 1u][i & 1u];
}

fn picture_position_ph(r: u32, s: f64) -> vec2<f64> {
    let px = ((s + 0.5lf) / f64(cam.dims.x) - 0.5lf) * TARGET_ASPECT;
    let py = (f64(r) + 0.5lf) / f64(cam.dims.y) - 0.5lf;
    return vec2<f64>(px, py);
}

// Position in PH from the picture centre of sample s of scan row e, which lies outside the picture
// for a guard row.
fn scan_position_ph(e: u32, s: f64) -> vec2<f64> {
    let px = ((s + 0.5lf) / f64(cam.dims.x) - 0.5lf) * TARGET_ASPECT;
    let py = (f64(i32(e) - i32(GUARD_ROWS)) + 0.5lf) / f64(cam.dims.y) - 0.5lf;
    return vec2<f64>(px, py);
}

fn displacement_ph(ch: u32, x: f64, y: f64) -> vec2<f64> {
    let rho2 = x * x + y * y;
    let k = cam.defl_linearity;
    let p = cam.defl_pincushion;
    let s = cam.channels[ch].reg_size;
    let q = cam.channels[ch].reg_pincushion;
    let dx = k * (x * x - X_EDGE_PH * X_EDGE_PH) / (2.0lf * X_EDGE_PH) + (p + q) * x * rho2 + s * x;
    let dy = (p + q) * y * rho2 + s * y;
    return vec2<f64>(dx, dy);
}

fn displacement_deriv_x(ch: u32, x: f64, y: f64) -> f64 {
    let k = cam.defl_linearity;
    let p = cam.defl_pincushion;
    let s = cam.channels[ch].reg_size;
    let q = cam.channels[ch].reg_pincushion;
    return k * x / X_EDGE_PH + (p + q) * (3.0lf * x * x + y * y) + s;
}

fn scan_gain_geom(ch: u32, x: f64, y: f64) -> f64 {
    let p = cam.defl_pincushion;
    let s = cam.channels[ch].reg_size;
    let q = cam.channels[ch].reg_pincushion;
    let d_dx = displacement_deriv_x(ch, x, y);
    let d_dy = (p + q) * (x * x + 3.0lf * y * y) + s;
    return (1.0lf + d_dx) * (1.0lf + d_dy);
}

fn black_shading_factor(x: f64, y: f64) -> f64 {
    let u = x / X_EDGE_PH;
    let v = 2.0lf * y;
    return cam.shade_h_saw * u
        + cam.shade_h_par * (u * u - 1.0lf / 3.0lf)
        + cam.shade_v_saw * v
        + cam.shade_v_par * (v * v - 1.0lf / 3.0lf);
}

fn white_shading_factor(fall: f64, x: f64, y: f64) -> f64 {
    let rho2 = x * x + y * y;
    return 1.0lf - fall * (rho2 / (RHO_CORNER_PH * RHO_CORNER_PH));
}

fn focus_factor(focus: f64, x: f64, y: f64) -> f64 {
    let rho2 = x * x + y * y;
    return 1.0lf + focus * (rho2 / (RHO_CORNER_PH * RHO_CORNER_PH));
}

fn photo_current(ch: u32, light: f64) -> f64 {
    let l = max(light, 0.0lf);
    let peak = cam.channels[ch].peak_signal_na;
    let g = cam.channels[ch].gamma;
    if (l == 0.0lf) {
        return 0.0lf;
    }
    return peak * pow_f64(l, g);
}

fn gamma_correct(l: f64) -> f64 {
    if (l < GAMMA_BREAK_L) {
        return 4.5lf * l;
    }
    return 1.099lf * pow_f64(l, 0.45lf) - 0.099lf;
}

fn sample_cubic_lds(base: u32, len: u32, pos: f64) -> f64 {
    if (len == 0u) {
        return 0.0lf;
    }
    if (pos <= 0.0lf) {
        return shared_f64[base];
    }
    let last = f64(len - 1u);
    if (pos >= last) {
        return shared_f64[base + len - 1u];
    }
    let i = i32(floor(pos));
    let t = pos - f64(i);
    let max_idx = i32(len - 1u);
    let p0 = shared_f64[base + u32(clamp(i - 1, 0, max_idx))];
    let p1 = shared_f64[base + u32(clamp(i, 0, max_idx))];
    let p2 = shared_f64[base + u32(clamp(i + 1, 0, max_idx))];
    let p3 = shared_f64[base + u32(clamp(i + 2, 0, max_idx))];
    let a = -0.5lf * p0 + 1.5lf * p1 - 1.5lf * p2 + 0.5lf * p3;
    let b = p0 - 2.5lf * p1 + 2.0lf * p2 - 0.5lf * p3;
    let c = -0.5lf * p0 + 0.5lf * p2;
    return ((a * t + b) * t + c) * t + p1;
}

fn sample_cubic_planes(row_base: u32, len: u32, pos: f64) -> f64 {
    if (len == 0u) {
        return 0.0lf;
    }
    if (pos <= 0.0lf) {
        return planes_buf[row_base];
    }
    let last = f64(len - 1u);
    if (pos >= last) {
        return planes_buf[row_base + len - 1u];
    }
    let i = i32(floor(pos));
    let t = pos - f64(i);
    let max_idx = i32(len - 1u);
    let p0 = planes_buf[row_base + u32(clamp(i - 1, 0, max_idx))];
    let p1 = planes_buf[row_base + u32(clamp(i, 0, max_idx))];
    let p2 = planes_buf[row_base + u32(clamp(i + 1, 0, max_idx))];
    let p3 = planes_buf[row_base + u32(clamp(i + 2, 0, max_idx))];
    let a = -0.5lf * p0 + 1.5lf * p1 - 1.5lf * p2 + 0.5lf * p3;
    let b = p0 - 2.5lf * p1 + 2.0lf * p2 - 0.5lf * p3;
    let c = -0.5lf * p0 + 0.5lf * p2;
    return ((a * t + b) * t + c) * t + p1;
}

fn sample_cubic_gamma(row_base: u32, len: u32, pos: f64) -> f64 {
    if (len == 0u) {
        return 0.0lf;
    }
    if (pos <= 0.0lf) {
        return gamma_buf[row_base];
    }
    let last = f64(len - 1u);
    if (pos >= last) {
        return gamma_buf[row_base + len - 1u];
    }
    let i = i32(floor(pos));
    let t = pos - f64(i);
    let max_idx = i32(len - 1u);
    let p0 = gamma_buf[row_base + u32(clamp(i - 1, 0, max_idx))];
    let p1 = gamma_buf[row_base + u32(clamp(i, 0, max_idx))];
    let p2 = gamma_buf[row_base + u32(clamp(i + 1, 0, max_idx))];
    let p3 = gamma_buf[row_base + u32(clamp(i + 2, 0, max_idx))];
    let a = -0.5lf * p0 + 1.5lf * p1 - 1.5lf * p2 + 0.5lf * p3;
    let b = p0 - 2.5lf * p1 + 2.0lf * p2 - 0.5lf * p3;
    let c = -0.5lf * p0 + 0.5lf * p2;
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

fn box_muller(w0: u32, w1: u32) -> vec2<f64> {
    let lo = (f64(w0 & 255u) + 0.5lf) * INV_2_32_F64;
    let hi = f64(w0 >> 8u) * INV_2_24_F64;
    let u1 = lo + hi;
    let u2 = f64(w1 >> 8u) * INV_2_24_F64;
    let radius = sqrt(max(-2.0lf * log_f64(u1), 0.0lf));
    return vec2<f64>(radius * cos_2pi_f64(u2), radius * sin_2pi_f64(u2));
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
        planes_buf[p] = cam.taking0[0].x * l0 + cam.taking0[0].y * l1 + cam.taking0[1].x * l2;
        planes_buf[n_px + p] = cam.taking1[0].x * l0 + cam.taking1[0].y * l1 + cam.taking1[1].x * l2;
        planes_buf[2u * n_px + p] = cam.taking2[0].x * l0 + cam.taking2[0].y * l1 + cam.taking2[1].x * l2;
    } else {
        planes_buf[p] = l0;
        planes_buf[n_px + p] = l1;
        planes_buf[2u * n_px + p] = l2;
    }
}

fn bilinear_index_info(pos: f64, n: u32) -> vec3<f64> {
    let fl = floor(pos);
    let t = pos - fl;
    let max_i = i32(n) - 1;
    let i0 = clamp(i32(fl), 0, max_i);
    let i1 = clamp(i32(fl) + 1, 0, max_i);
    return vec3<f64>(f64(i0), f64(i1), t);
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
        fft_buf[idx] = vec2<f64>(0.0lf, 0.0lf);
        return;
    }

    let w = cam.dims.x;
    let h = cam.dims.y;
    let plane_off = step_u.su.x * w * h;
    let sx = f64(OPTICS_CW) / f64(w);
    let sy = f64(OPTICS_CH) / f64(h);
    let pixel_area = (TARGET_ASPECT / f64(w)) * (1.0lf / f64(h));

    let s_lo = max(i32(floor((f64(ix) - 0.5lf) / sx - 0.5lf)) - 1, 0);
    let s_hi = min(i32(ceil((f64(ix) + 1.5lf) / sx - 0.5lf)) + 1, i32(w) - 1);
    let r_lo = max(i32(floor((f64(iy) - 0.5lf) / sy - 0.5lf)) - 1, 0);
    let r_hi = min(i32(ceil((f64(iy) + 1.5lf) / sy - 0.5lf)) + 1, i32(h) - 1);

    var sum: f64 = 0.0lf;
    for (var r: i32 = r_lo; r <= r_hi; r = r + 1) {
        let bi_y = bilinear_index_info((f64(r) + 0.5lf) * sy - 0.5lf, OPTICS_CH);
        let iy0 = i32(bi_y.x);
        let iy1 = i32(bi_y.y);
        let ty = bi_y.z;
        var wy: f64 = 0.0lf;
        if (iy0 == i32(iy)) {
            wy = wy + (1.0lf - ty);
        }
        if (iy1 == i32(iy)) {
            wy = wy + ty;
        }
        if (wy == 0.0lf) {
            continue;
        }
        let row_base = plane_off + u32(r) * w;
        for (var s: i32 = s_lo; s <= s_hi; s = s + 1) {
            let bi_x = bilinear_index_info((f64(s) + 0.5lf) * sx - 0.5lf, OPTICS_CW);
            let ix0 = i32(bi_x.x);
            let ix1 = i32(bi_x.y);
            let tx = bi_x.z;
            var wx: f64 = 0.0lf;
            if (ix0 == i32(ix)) {
                wx = wx + (1.0lf - tx);
            }
            if (ix1 == i32(ix)) {
                wx = wx + tx;
            }
            if (wx != 0.0lf) {
                sum = sum + planes_buf[row_base + u32(s)] * (wy * wx * pixel_area);
            }
        }
    }
    fft_buf[idx] = vec2<f64>(sum, 0.0lf);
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
    shared_f64[br0 * 2u] = v0.x;
    shared_f64[br0 * 2u + 1u] = v0.y;
    shared_f64[br1 * 2u] = v1.x;
    shared_f64[br1 * 2u + 1u] = v1.y;
    workgroupBarrier();

    let sign_dir = step_u.sf0; // -1.0 forward, +1.0 inverse
    for (var s: u32 = 0u; s < 9u; s = s + 1u) {
        let half = 1u << s;
        let len = half << 1u;
        let block = lid >> s;
        let k = lid & (half - 1u);
        let idx0 = block * len + k;
        let idx1 = idx0 + half;
        let cyc = sign_dir * f64(k) / f64(len);
        let wx = cos_2pi_f64(cyc);
        let wy = sin_2pi_f64(cyc);
        let ux = shared_f64[idx0 * 2u];
        let uy = shared_f64[idx0 * 2u + 1u];
        let vx = shared_f64[idx1 * 2u];
        let vy = shared_f64[idx1 * 2u + 1u];
        let tx = vx * wx - vy * wy;
        let ty = vx * wy + vy * wx;
        shared_f64[idx0 * 2u] = ux + tx;
        shared_f64[idx0 * 2u + 1u] = uy + ty;
        shared_f64[idx1 * 2u] = ux - tx;
        shared_f64[idx1 * 2u + 1u] = uy - ty;
        workgroupBarrier();
    }

    let scale = step_u.sf1;
    let i0 = lid;
    let i1 = lid + 256u;
    fft_buf[row_base + i0] = vec2<f64>(shared_f64[i0 * 2u], shared_f64[i0 * 2u + 1u]) * scale;
    fft_buf[row_base + i1] = vec2<f64>(shared_f64[i1 * 2u], shared_f64[i1 * 2u + 1u]) * scale;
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
    shared_f64[br0 * 2u] = v0.x;
    shared_f64[br0 * 2u + 1u] = v0.y;
    shared_f64[br1 * 2u] = v1.x;
    shared_f64[br1 * 2u + 1u] = v1.y;
    workgroupBarrier();

    let sign_dir = step_u.sf0;
    for (var s: u32 = 0u; s < 8u; s = s + 1u) {
        let half = 1u << s;
        let len = half << 1u;
        let block = lid >> s;
        let k = lid & (half - 1u);
        let idx0 = block * len + k;
        let idx1 = idx0 + half;
        let cyc = sign_dir * f64(k) / f64(len);
        let wx = cos_2pi_f64(cyc);
        let wy = sin_2pi_f64(cyc);
        let ux = shared_f64[idx0 * 2u];
        let uy = shared_f64[idx0 * 2u + 1u];
        let vx = shared_f64[idx1 * 2u];
        let vy = shared_f64[idx1 * 2u + 1u];
        let tx = vx * wx - vy * wy;
        let ty = vx * wy + vy * wx;
        shared_f64[idx0 * 2u] = ux + tx;
        shared_f64[idx0 * 2u + 1u] = uy + ty;
        shared_f64[idx1 * 2u] = ux - tx;
        shared_f64[idx1 * 2u + 1u] = uy - ty;
        workgroupBarrier();
    }

    let scale = step_u.sf1;
    let i0 = lid;
    let i1 = lid + 128u;
    fft_buf[i0 * OPTICS_NX + x] = vec2<f64>(shared_f64[i0 * 2u], shared_f64[i0 * 2u + 1u]) * scale;
    fft_buf[i1 * OPTICS_NX + x] = vec2<f64>(shared_f64[i1 * 2u], shared_f64[i1 * 2u + 1u]) * scale;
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
    fft_buf[idx] = vec2<f64>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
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
    let sx = f64(OPTICS_CW) / f64(w);
    let sy = f64(OPTICS_CH) / f64(h);
    let bi_x = bilinear_index_info((f64(s) + 0.5lf) * sx - 0.5lf, OPTICS_CW);
    let bi_y = bilinear_index_info((f64(r) + 0.5lf) * sy - 0.5lf, OPTICS_CH);
    let ix0 = u32(bi_x.x);
    let ix1 = u32(bi_x.y);
    let tx = bi_x.z;
    let iy0 = u32(bi_y.x);
    let iy1 = u32(bi_y.y);
    let ty = bi_y.z;

    let c00 = max(fft_buf[iy0 * OPTICS_NX + ix0].x, 0.0lf);
    let c01 = max(fft_buf[iy0 * OPTICS_NX + ix1].x, 0.0lf);
    let c10 = max(fft_buf[iy1 * OPTICS_NX + ix0].x, 0.0lf);
    let c11 = max(fft_buf[iy1 * OPTICS_NX + ix1].x, 0.0lf);
    let v0 = c00 + tx * (c01 - c00);
    let v1 = c10 + tx * (c11 - c10);
    let conv = v0 + ty * (v1 - v0);

    let direct_w = step_u.sf0;
    let conv_w = step_u.sf1;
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
    var pos = vec2<f64>(0.0lf, 0.0lf);
    if (has_white) {
        pos = picture_position_ph(r, f64(x));
    }
    for (var ch: u32 = 0u; ch < 3u; ch = ch + 1u) {
        var l = planes_buf[ch * n_px + p];
        let fall = cam.channels[ch].white_fall;
        if (has_white && fall != 0.0lf) {
            l = l * white_shading_factor(fall, pos.x, pos.y);
        }
        photo_write[p * 3u + ch] = photo_current(ch, l);
    }
}

// Light of the stripe target at row r (the phase of the filter) from the low-passed planes at one sample.
fn stripe_light_at(r: u32, phase: f64, lp: vec3<f64>) -> f64 {
    let phi = PI_F64 * f64(r & 7u) / 4.0lf;
    let t_r = 0.5lf * (1.0lf + cos_f64(phase + phi));
    let t_b = 0.5lf * (1.0lf + cos_f64(phase - phi));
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

    // Cache R and G in LDS; B plane stays intact in planes_buf throughout this pass.
    for (var x: u32 = lid; x < w; x = x + 256u) {
        shared_f64[x] = planes_buf[row_off + x];
        shared_f64[768u + x] = planes_buf[n_px + row_off + x];
    }
    workgroupBarrier();

    let fs_bb = cam.fs_bb;
    let half_d = fs_bb / (4.0lf * STRIPE_CARRIER_HZ);
    let cyc_per_sample = STRIPE_CARRIER_HZ / fs_bb;
    let b_row_base = 2u * n_px + row_off;

    for (var x: u32 = lid; x < w; x = x + 256u) {
        let xf = f64(x);
        let lp_r = 0.5lf * (sample_cubic_lds(0u, w, xf - half_d) + sample_cubic_lds(0u, w, xf + half_d));
        let lp_g = 0.5lf * (sample_cubic_lds(768u, w, xf - half_d) + sample_cubic_lds(768u, w, xf + half_d));
        let lp_b = 0.5lf * (sample_cubic_planes(b_row_base, w, xf - half_d) + sample_cubic_planes(b_row_base, w, xf + half_d));
        let lp = vec3<f64>(lp_r, lp_g, lp_b);
        let cyc = cyc_per_sample * xf - floor(cyc_per_sample * xf);
        let phase = 2.0lf * PI_F64 * cyc;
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
    let fall = cam.channels[ch].white_fall;
    var l: f64;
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
    if ((cam.proc_flags.w & 1u) != 0u && fall != 0.0lf) {
        let pos = scan_position_ph(e, f64(x));
        l = l * white_shading_factor(fall, pos.x, pos.y);
    }
    photo_write[p] = photo_current(ch, l);
}

// ---------- Target Physics Helpers (Retention, ACT, DBC, Scan, Bending) ----------

fn ch_layer_voltage_v(ch: u32, q_nas: f64) -> f64 {
    return cam.channels[ch].target_voltage_v - q_nas / cam.channels[ch].capacitance_nf;
}

fn ch_potential_v(ch: u32, q_nas: f64) -> f64 {
    return q_nas / cam.channels[ch].capacitance_nf;
}

fn ch_dark_na_at(ch: u32, t_s: f64) -> f64 {
    let flags = cam.channels[ch].u10.x;
    let dark_na = cam.channels[ch].dark_na;
    if ((flags & CH_FLAG_WARM_UP) == 0u) {
        return dark_na;
    }
    let cold_offset = cam.channels[ch].cold_offset_c;
    let doubling = cam.channels[ch].dark_doubling_c;
    let warm_up_s = cam.black_ref_na[1].y;
    let dt = cold_offset * exp_f64(-max(t_s, 0.0lf) / warm_up_s);
    return dark_na * exp2_f64(dt / doubling);
}

fn collection_efficiency(ch: u32, layer_v: f64) -> f64 {
    let flags = cam.channels[ch].u10.x;
    if ((flags & CH_FLAG_COLLECTION) == 0u) {
        return 1.0lf;
    }
    let zero_v = cam.channels[ch].coll_zero_v;
    let scale_v = cam.channels[ch].coll_scale_v;
    let knee_v = cam.channels[ch].coll_knee_v;
    if (layer_v >= knee_v) {
        return 1.0lf;
    }
    if (layer_v <= zero_v) {
        return 0.0lf;
    }
    let num = 1.0lf - exp_f64(-(layer_v - zero_v) / scale_v);
    return num * cam.channels[ch].coll_inv_den;
}

fn bend_radius_lines(ch: u32, potential_v: f64) -> f64 {
    let bending = cam.channels[ch].bending;
    let onset = cam.v_bend_onset_v;
    if (bending <= 0.0lf || potential_v <= onset) {
        return 0.0lf;
    }
    return min(bending * (potential_v - onset) / onset, cam.bend_radius_max_lines);
}

// Returns vec2(after_q, landed_amount) with overflow-safe log1p tail.
fn scan_element(beam: f64, scale: f64, q_val: f64) -> vec2<f64> {
    if (beam <= 0.0lf) {
        return vec2<f64>(q_val, 0.0lf);
    }
    let landed = clamp(q_val, 0.0lf, beam);
    let q_rem = q_val - landed;
    let left = beam - landed;
    if (left <= 0.0lf) {
        return vec2<f64>(q_rem, landed);
    }
    let x = max(-q_rem / scale, 0.0lf);
    let r = (left / scale) * exp_f64(-x);
    let tail = scale * log1p_f64(r);
    return vec2<f64>(q_rem - tail, landed + tail);
}

// Photocurrent of scan row e_row at column x_pic. A guard row of three tubes takes the nearest
// picture row's light; the stripe target has a photocurrent of its own for every scan row.
fn eval_photo(ch: u32, e_row: u32, x_pic: u32, t_mid_rel: f64) -> f64 {
    let w = cam.dims.x;
    let is_stripe = cam.flags.x != 0u;
    let r_pic = u32(clamp(i32(e_row) - i32(GUARD_ROWS), 0, i32(cam.dims.y) - 1));
    let idx = select((r_pic * w + x_pic) * 3u + ch, e_row * w + x_pic, is_stripe);
    if (t_mid_rel < 0.0lf && frame_u.u1.x != 0u) {
        return max(photo_prev_f1[idx], 0.0lf);
    }
    if (t_mid_rel < cam.field_s) {
        return max(photo_cur_f0[idx], 0.0lf);
    }
    if (frame_u.u1.z != 0u) {
        return max(photo_cur_f0[idx], 0.0lf);
    }
    return max(photo_cur_f1[idx], 0.0lf);
}

fn read_row_time_f64(r: u32) -> f64 {
    return read_table_f64(r * 4u);
}

fn flyback_row_time_f64(r: u32) -> f64 {
    return read_table_f64(r * 4u + 2u);
}

fn compute_black_shade(x_elem: f64, k: u32, pad_y: u32) -> f64 {
    if ((cam.proc_flags.z & 1u) == 0u || cam.flags.y == 0u) {
        return 1.0lf;
    }
    let k_signed = i32(k) - i32(pad_y);
    let y_elem = (f64(k_signed) + 0.5lf) / f64(cam.dims.z) - 0.5lf;
    return 1.0lf + black_shading_factor(x_elem, y_elem);
}

fn integrate_trap_piece(ch: u32, j_light: f64, dt: f64, st_xy: vec2<f64>) -> vec4<f64> {
    var n0 = st_xy.x;
    var n1 = st_xy.y;
    var trap_dn: f64 = 0.0lf;
    var trap_dn_half: f64 = 0.0lf;
    let c0 = cam.channels[ch].trap0_capture;
    if (c0 > 0.0lf) {
        let b = c0 * j_light / cam.channels[ch].trap0_cap_nas + 1.0lf / cam.channels[ch].trap0_rel_s;
        let n_inf = c0 * j_light / b;
        let e_half = exp_f64(-0.5lf * b * dt);
        trap_dn_half = trap_dn_half + (n_inf - n0) * (1.0lf - e_half);
        let n_next = n_inf + (n0 - n_inf) * (e_half * e_half);
        trap_dn = trap_dn + (n_next - n0);
        n0 = n_next;
    }
    let c1 = cam.channels[ch].trap1_capture;
    if (c1 > 0.0lf) {
        let b = c1 * j_light / cam.channels[ch].trap1_cap_nas + 1.0lf / cam.channels[ch].trap1_rel_s;
        let n_inf = c1 * j_light / b;
        let e_half = exp_f64(-0.5lf * b * dt);
        trap_dn_half = trap_dn_half + (n_inf - n1) * (1.0lf - e_half);
        let n_next = n_inf + (n1 - n_inf) * (e_half * e_half);
        trap_dn = trap_dn + (n_next - n1);
        n1 = n_next;
    }
    return vec4<f64>(n0, n1, trap_dn, trap_dn_half);
}

fn held_midpoint(
    ch: u32,
    q: f64,
    h_0: f64,
    j: f64,
    d: f64,
    trap_dn_half: f64,
    ds: f64,
) -> f64 {
    if (j == 0.0lf) {
        return h_0 * exp_f64(-ds / cam.channels[ch].coll_release_s);
    }
    let col_cap = cam.channels[ch].coll_capacity_nas;
    let col_rel = cam.channels[ch].coll_release_s;
    let plate_nas = cam.channels[ch].plate_nas;
    let eta_0 = collection_efficiency(ch, ch_layer_voltage_v(ch, q));
    let a_0 = (1.0lf - eta_0) * j;
    let beta_0 = a_0 / col_cap + 1.0lf / col_rel;
    let h_inf_0 = a_0 / beta_0;
    let h_half = h_inf_0 + (h_0 - h_inf_0) * exp_f64(-0.5lf * beta_0 * ds);
    let q_half = min(q + (j + d) * (0.5lf * ds) - trap_dn_half - (h_half - h_0), plate_nas);
    let eta = collection_efficiency(ch, ch_layer_voltage_v(ch, q_half));
    let a = (1.0lf - eta) * j;
    let beta = a / col_cap + 1.0lf / col_rel;
    let h_inf = a / beta;
    return h_inf + (h_0 - h_inf) * exp_f64(-beta * ds);
}

fn next_field_piece_end(t0_rel: f64, t_now_rel: f64, m_rel: i32, field_s: f64) -> f64 {
    var t_end_rel = min(f64(m_rel + 1) * field_s, t_now_rel);
    if (t_end_rel <= t0_rel) {
        t_end_rel = t_now_rel;
    }
    return t_end_rel;
}

fn init_rel_field_idx(t0_rel: f64, field_s: f64) -> i32 {
    var m_rel = i32(floor(t0_rel / field_s));
    if (f64(m_rel + 1) * field_s <= t0_rel) {
        m_rel = m_rel + 1;
    }
    return m_rel;
}

fn ch_q_knee(ch: u32, has_collection: bool) -> f64 {
    if (!has_collection) {
        return 1.0e30lf;
    }
    return cam.channels[ch].capacitance_nf * (cam.channels[ch].target_voltage_v - cam.channels[ch].coll_knee_v);
}

fn integrate_piece_slow(
    ch: u32,
    shade: f64,
    base_t0: f64,
    t0_rel: f64,
    t_mid_rel: f64,
    dt_piece: f64,
    p_na: f64,
    bias_na: f64,
    plate_nas: f64,
    q_knee: f64,
    flags: u32,
    q_ptr: ptr<function, f64>,
    st_ptr: ptr<function, vec4<f64>>,
) {
    let has_traps = (flags & CH_FLAG_TRAPS) != 0u;
    let has_collection = (flags & CH_FLAG_COLLECTION) != 0u;
    let has_burn = (flags & CH_FLAG_BURN) != 0u;
    let peak_na = cam.channels[ch].peak_signal_na;

    var q_cur = *q_ptr;
    var st = *st_ptr;
    let s_est = select(1.0lf, 1.0lf - st.w, has_burn);
    let j_est = (p_na + bias_na) * s_est;
    let burn_dark_est = select(1.0lf, 1.0lf + cam.channels[ch].burn_dark_gain * st.w, has_burn);
    let dark_est = ch_dark_na_at(ch, base_t0 + t_mid_rel) * shade * burn_dark_est;
    let c_nas_per_v = cam.channels[ch].capacitance_nf;
    let retention_step_s = cam.channels[ch].retention_step_s;
    var n_sub: u32 = 1u;
    if (retention_step_s > 0.0lf) {
        n_sub = u32(max(ceil(dt_piece / retention_step_s), 1.0lf));
    } else if (has_collection && (st.z > 0.0lf || q_cur + (j_est + dark_est) * dt_piece > q_knee)) {
        let per_swing = ceil((j_est + dark_est) * dt_piece / (c_nas_per_v * HELD_STEP_V));
        let grid = ceil(dt_piece / RETENTION_STEP_S);
        n_sub = u32(max(min(per_swing, grid), 1.0lf));
    }
    let ds = dt_piece / f64(n_sub);
    for (var sub: u32 = 0u; sub < n_sub; sub = sub + 1u) {
        let t_sub_mid = base_t0 + t0_rel + (f64(sub) + 0.5lf) * ds;
        var s_val: f64 = 1.0lf;
        var dark_burn: f64 = 1.0lf;
        if (has_burn) {
            let drive = cam.channels[ch].burn_rate_per_s * (p_na / peak_na);
            let beta = drive + 1.0lf / cam.channels[ch].burn_recovery_s;
            let b_inf = drive / beta;
            let b_0 = st.w;
            let b_1 = b_inf + (b_0 - b_inf) * exp_f64(-beta * ds);
            st.w = b_1;
            let b_m = 0.5lf * (b_0 + b_1);
            s_val = 1.0lf - b_m;
            dark_burn = 1.0lf + cam.channels[ch].burn_dark_gain * b_m;
        }
        let j_light = (p_na + bias_na) * s_val;
        let dark_na = ch_dark_na_at(ch, t_sub_mid) * shade * dark_burn;
        var trap_dn: f64 = 0.0lf;
        var trap_dn_half: f64 = 0.0lf;
        if (has_traps) {
            let tr = integrate_trap_piece(ch, j_light, ds, st.xy);
            st.x = tr.x;
            st.y = tr.y;
            trap_dn = tr.z;
            trap_dn_half = tr.w;
        }
        var held_dn: f64 = 0.0lf;
        if (has_collection) {
            let h_0 = st.z;
            let h_1 = held_midpoint(ch, q_cur, h_0, j_light, dark_na, trap_dn_half, ds);
            st.z = h_1;
            held_dn = h_1 - h_0;
        }
        q_cur = min(q_cur + j_light * ds - trap_dn - held_dn + dark_na * ds, plate_nas);
    }
    *q_ptr = q_cur;
    *st_ptr = st;
}

fn integrate_sub_row_mut(
    ch: u32,
    x_pic: u32,
    k: u32,
    pad_y: u32,
    shade: f64,
    t_now: f64,
    base_t0: f64,
    q_ptr: ptr<function, f64>,
    t_ptr: ptr<function, f64>,
    st_ptr: ptr<function, vec4<f64>>,
) -> f64 {
    let t_prev = *t_ptr;
    let dt_total = t_now - t_prev;
    if (dt_total <= 0.0lf) {
        return *q_ptr;
    }

    // the scan row of the sub-row; the unscanned border of the geometry path takes the outermost
    let r_pic_raw = ((i32(k) - i32(pad_y)) >> 2) + i32(GUARD_ROWS);
    let r_pic = u32(clamp(r_pic_raw, 0, i32(scan_rows()) - 1));
    let flags = cam.channels[ch].u10.x;
    let bias_na = cam.channels[ch].bias_na * shade;
    let plate_nas = cam.channels[ch].plate_nas;
    let field_s = cam.field_s;

    let has_traps = (flags & CH_FLAG_TRAPS) != 0u;
    let has_collection = (flags & CH_FLAG_COLLECTION) != 0u;
    let has_burn = (flags & CH_FLAG_BURN) != 0u;
    let has_warm_up = (flags & CH_FLAG_WARM_UP) != 0u;

    var t0_rel = t_prev - base_t0;
    let t_now_rel = t_now - base_t0;
    var m_rel = init_rel_field_idx(t0_rel, field_s);

    var q_cur = *q_ptr;
    var st = *st_ptr;

    if (!has_collection && !has_burn && !has_warm_up) {
        let dark_plus_bias = (cam.channels[ch].dark_na + cam.channels[ch].bias_na) * shade;
        var photo_nas: f64 = 0.0lf;
        var trap_dn: f64 = 0.0lf;
        for (var guard: u32 = 0u; guard < 4096u; guard = guard + 1u) {
            if (t0_rel >= t_now_rel) {
                break;
            }
            let t_end_rel = next_field_piece_end(t0_rel, t_now_rel, m_rel, field_s);
            let dt_piece = t_end_rel - t0_rel;
            if (dt_piece > 0.0lf) {
                let t_mid_rel = 0.5lf * (t0_rel + t_end_rel);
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
        let before = min(q_cur + photo_nas + dark_plus_bias * dt_total - trap_dn, plate_nas);
        *q_ptr = before;
        *t_ptr = t_now;
        *st_ptr = st;
        return before;
    }

    let q_knee = ch_q_knee(ch, has_collection);
    for (var guard: u32 = 0u; guard < 4096u; guard = guard + 1u) {
        if (t0_rel >= t_now_rel) {
            break;
        }
        let t_end_rel = next_field_piece_end(t0_rel, t_now_rel, m_rel, field_s);
        let dt_piece = t_end_rel - t0_rel;
        if (dt_piece > 0.0lf) {
            let t_mid_rel = 0.5lf * (t0_rel + t_end_rel);
            let p_na = eval_photo(ch, r_pic, x_pic, t_mid_rel);
            integrate_piece_slow(
                ch, shade, base_t0, t0_rel, t_mid_rel, dt_piece, p_na, bias_na, plate_nas, q_knee, flags, &q_cur, &st,
            );
        }
        t0_rel = t_end_rel;
        m_rel = m_rel + 1;
    }

    *q_ptr = q_cur;
    *t_ptr = t_now;
    *st_ptr = st;
    return q_cur;
}

fn dbc_eval_g(
    ch: u32,
    beam_i: f64,
    q_base: u32,
    k_start: u32,
    share_off: u32,
    band_len: u32,
    frame_s: f64,
) -> f64 {
    let k_nas = cam.channels[ch].k_nas;
    let denom = f64(SUB_ROWS) * frame_s;
    let head = cam.channels[ch].dbc_headroom * cam.channels[ch].beam_na;
    let b_frame = beam_i * frame_s;
    var landed: f64 = 0.0lf;
    for (var j: u32 = 0u; j < band_len; j = j + 1u) {
        let share = read_table_f64(share_off + 2u * j);
        let q_k = q_buf[q_base + k_start + j];
        let res = scan_element(b_frame * share, k_nas, q_k);
        landed = landed + res.y;
    }
    return beam_i - head - landed / denom;
}

fn dbc_beam_col(
    ch: u32,
    q_base: u32,
    k_start: u32,
    share_off: u32,
    band_len: u32,
) -> f64 {
    let frame_s = cam.frame_s;
    var lo = cam.channels[ch].beam_na;
    if (dbc_eval_g(ch, lo, q_base, k_start, share_off, band_len, frame_s) >= 0.0lf) {
        return lo;
    }
    var hi = max(cam.channels[ch].dbc_max_ratio * cam.channels[ch].peak_signal_na, lo);
    if (dbc_eval_g(ch, hi, q_base, k_start, share_off, band_len, frame_s) <= 0.0lf) {
        return hi;
    }
    for (var iter: u32 = 0u; iter < 40u; iter = iter + 1u) {
        if (hi - lo <= 1.0e-5lf) {
            break;
        }
        let mid = 0.5lf * (lo + hi);
        if (dbc_eval_g(ch, mid, q_base, k_start, share_off, band_len, frame_s) >= 0.0lf) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

// ---------- Stage 2: Init & Idle ----------

fn reset_geom_col(ch: u32, jx: u32, q_col_base: u32, base_t0: f64, f_prev_t0: f64) {
    let h_sub_tgt = cam.channels[ch].u10.z;
    let pad_y = i32(cam.channels[ch].u12.y);
    let settled_base = cam.channels[ch].u11.w;
    let n_rows = scan_rows();
    let flags = cam.channels[ch].u10.x;
    let is_act = (flags & CH_FLAG_ACT) != 0u;
    let has_bend = cam.channels[ch].bending > 0.0lf;
    let bend_pad = select(0u, cam.bend_dims.x + 2u, has_bend);
    let sp_col_base = cam.channels[ch].u11.y + jx * n_rows * 5u;

    let t_init = -frame_u.dark_settle_s + base_t0;
    for (var ks: u32 = 0u; ks < h_sub_tgt; ks = ks + 1u) {
        let k_pic = settled_sub_row(ks, pad_y);
        q_buf[q_col_base + ks] = settled_buf[settled_base + 6u * k_pic];
        t_buf[q_col_base + ks] = t_init;
    }
    for (var field: u32 = 0u; field < 2u; field = field + 1u) {
        // scan row r belongs to field r mod 2, since GUARD_ROWS is even
        for (var r: u32 = field; r < n_rows; r = r + 2u) {
            let sp_base = sp_col_base + r * 5u;
            let w0 = scan_table_buf[sp_base];
            let k_start = w0 & 0xFFFFu;
            let band_len = w0 >> 16u;
            let w2 = scan_table_buf[sp_base + 2u];
            let fb_start = w2 & 0xFFFFu;
            let fb_end = w2 >> 16u;
            let s_sample = select(f64(jx), read_table_f64(sp_base + 3u), cam.flags.y != 0u);

            if (is_act && is_picture_row(r)) {
                let t_fb = f_prev_t0 + flyback_row_time_f64(r);
                for (var k: u32 = fb_start; k < fb_end; k = k + 1u) {
                    t_buf[q_col_base + k] = t_fb;
                }
            }
            if (band_len > 0u) {
                let t_now = f_prev_t0 + read_row_time_f64(r) + s_sample * cam.inv_fs_bb;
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
    let w_tgt = cam.channels[ch].u10.y;
    let jx = gid.x;
    if (jx >= w_tgt) {
        return;
    }
    let h_sub_tgt = cam.channels[ch].u10.z;
    let pad_y = i32(cam.channels[ch].u12.y);
    let q_col_base = cam.channels[ch].u10.w + jx * h_sub_tgt;
    let settled_base = cam.channels[ch].u11.w;

    for (var ks: u32 = 0u; ks < h_sub_tgt; ks = ks + 1u) {
        let k_pic = settled_sub_row(ks, pad_y);
        let sb = settled_base + 6u * k_pic;
        write_state(
            q_col_base + ks,
            vec4<f64>(
                settled_buf[sb + 2u],
                settled_buf[sb + 3u],
                settled_buf[sb + 4u],
                settled_buf[sb + 5u],
            ),
        );
    }

    if (cam.flags.y == 0u) {
        let x_half = i32(cam.dims.x >> 1u);
        let dx_s = f64(i32(jx) - x_half) * cam.inv_fs_bb;
        for (var k: u32 = 0u; k < h_sub_tgt; k = k + 1u) {
            let sb = settled_base + 6u * k;
            q_buf[q_col_base + k] = settled_buf[sb];
            t_buf[q_col_base + k] = settled_buf[sb + 1u] + dx_s;
        }
    } else {
        let f_prev_t0 = frame_u.frame_t0_s - cam.frame_s;
        reset_geom_col(ch, jx, q_col_base, frame_u.frame_t0_s, f_prev_t0);
    }
}

@compute @workgroup_size(256)
fn idle_beam_on(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch_slot = gid.y;
    if (ch_slot >= cam.dims.w) {
        return;
    }
    let ch = select(ch_slot, cam.stripe_cfg.x, cam.flags.x != 0u);
    let w_tgt = cam.channels[ch].u10.y;
    let jx = gid.x;
    if (jx >= w_tgt) {
        return;
    }
    let h_sub_tgt = cam.channels[ch].u10.z;
    let pad_x = cam.channels[ch].u12.x;
    let pad_y = cam.channels[ch].u12.y;
    let q_col_base = cam.channels[ch].u10.w + jx * h_sub_tgt;
    let settled_base = cam.channels[ch].u11.w;
    let flags = cam.channels[ch].u10.x;
    let dt = frame_u.idle_dt_s;
    let t_shift = frame_u.frame_t0_s;

    if ((flags & CH_FLAG_NEEDS_STATE) != 0u) {
        let has_traps = (flags & CH_FLAG_TRAPS) != 0u;
        let has_collection = (flags & CH_FLAG_COLLECTION) != 0u;
        let has_burn = (flags & CH_FLAG_BURN) != 0u;
        let h_decay = select(1.0lf, exp_f64(-dt / cam.channels[ch].coll_release_s), has_collection);
        let b_decay = select(1.0lf, exp_f64(-dt / cam.channels[ch].burn_recovery_s), has_burn);
        let x_elem = ((f64(i32(jx) - i32(pad_x)) + 0.5lf) / f64(cam.dims.x) - 0.5lf) * TARGET_ASPECT;

        for (var k: u32 = 0u; k < h_sub_tgt; k = k + 1u) {
            var st = read_state(q_col_base + k);
            let shade = compute_black_shade(x_elem, k, pad_y);
            let bias_na = cam.channels[ch].bias_na * shade;
            if (has_traps) {
                let c0 = cam.channels[ch].trap0_capture;
                if (c0 > 0.0lf) {
                    if (bias_na == 0.0lf) {
                        st.x = st.x * exp_f64(-dt / cam.channels[ch].trap0_rel_s);
                    } else {
                        let b = c0 * bias_na / cam.channels[ch].trap0_cap_nas + 1.0lf / cam.channels[ch].trap0_rel_s;
                        let n_inf = c0 * bias_na / b;
                        st.x = n_inf + (st.x - n_inf) * exp_f64(-b * dt);
                    }
                }
                let c1 = cam.channels[ch].trap1_capture;
                if (c1 > 0.0lf) {
                    if (bias_na == 0.0lf) {
                        st.y = st.y * exp_f64(-dt / cam.channels[ch].trap1_rel_s);
                    } else {
                        let b = c1 * bias_na / cam.channels[ch].trap1_cap_nas + 1.0lf / cam.channels[ch].trap1_rel_s;
                        let n_inf = c1 * bias_na / b;
                        st.y = n_inf + (st.y - n_inf) * exp_f64(-b * dt);
                    }
                }
            }
            if (has_collection) {
                st.z = st.z * h_decay;
            }
            if (has_burn) {
                st.w = st.w * b_decay;
            }
            write_state(q_col_base + k, st);
        }
    }

    if (cam.flags.y == 0u) {
        let x_half = i32(cam.dims.x >> 1u);
        let dx_s = f64(i32(jx) - x_half) * cam.inv_fs_bb;
        let shift_dx = dx_s + t_shift;
        for (var k: u32 = 0u; k < h_sub_tgt; k = k + 1u) {
            let sb = settled_base + 6u * k;
            q_buf[q_col_base + k] = settled_buf[sb];
            t_buf[q_col_base + k] = settled_buf[sb + 1u] + shift_dx;
        }
    } else {
        let f_prev_t0 = t_shift - cam.frame_s;
        reset_geom_col(ch, jx, q_col_base, t_shift, f_prev_t0);
    }
}

@compute @workgroup_size(256)
fn idle_beam_off(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch_slot = gid.y;
    if (ch_slot >= cam.dims.w) {
        return;
    }
    let ch = select(ch_slot, cam.stripe_cfg.x, cam.flags.x != 0u);
    let w_tgt = cam.channels[ch].u10.y;
    let jx = gid.x;
    if (jx >= w_tgt) {
        return;
    }
    let h_sub_tgt = cam.channels[ch].u10.z;
    let pad_x = cam.channels[ch].u12.x;
    let pad_y = cam.channels[ch].u12.y;
    let q_col_base = cam.channels[ch].u10.w + jx * h_sub_tgt;
    let flags = cam.channels[ch].u10.x;
    let dt = frame_u.idle_dt_s;
    if (dt <= 0.0lf) {
        return;
    }

    let has_traps = (flags & CH_FLAG_TRAPS) != 0u;
    let has_collection = (flags & CH_FLAG_COLLECTION) != 0u;
    let has_burn = (flags & CH_FLAG_BURN) != 0u;
    let warming = (flags & CH_FLAG_WARM_UP) != 0u;
    let plate_nas = cam.channels[ch].plate_nas;
    let cap_nf = cam.channels[ch].capacitance_nf;
    let target_v = cam.channels[ch].target_voltage_v;
    let knee_v = cam.channels[ch].coll_knee_v;
    let q_knee = select(1.0e30lf, cap_nf * (target_v - knee_v), has_collection);
    let x_elem = ((f64(i32(jx) - i32(pad_x)) + 0.5lf) / f64(cam.dims.x) - 0.5lf) * TARGET_ASPECT;
    let retention_step_s = cam.channels[ch].retention_step_s;

    for (var k: u32 = 0u; k < h_sub_tgt; k = k + 1u) {
        let shade = compute_black_shade(x_elem, k, pad_y);
        let bias_na = cam.channels[ch].bias_na * shade;
        var q_cur = q_buf[q_col_base + k];
        let t_prev = t_buf[q_col_base + k];
        var st = read_state(q_col_base + k);

        let held_regime = has_collection
            && bias_na > 0.0lf
            && (st.z > 0.0lf || q_cur + (bias_na + ch_dark_na_at(ch, t_prev) * shade) * dt > q_knee);
        var n_steps: u32 = 1u;
        if (retention_step_s > 0.0lf) {
            n_steps = u32(max(ceil(dt / retention_step_s), 1.0lf));
        } else {
            var n_held: f64 = 1.0lf;
            if (held_regime) {
                let swing_curr = bias_na + ch_dark_na_at(ch, t_prev) * shade;
                let per_swing = ceil(swing_curr * dt / (cap_nf * HELD_STEP_V));
                let grid = ceil(dt / RETENTION_STEP_S);
                n_held = min(per_swing, grid);
            }
            let n_slow = select(1.0lf, ceil(dt), warming || (has_burn && st.w > 0.0lf));
            n_steps = u32(max(max(n_held, n_slow), 1.0lf));
        }

        let ds = dt / f64(n_steps);
        for (var step: u32 = 0u; step < n_steps; step = step + 1u) {
            if (!warming && !has_burn && q_cur >= plate_nas) {
                let rem_dt = f64(n_steps - step) * ds;
                if (has_traps) {
                    let c0 = cam.channels[ch].trap0_capture;
                    if (c0 > 0.0lf) {
                        if (bias_na == 0.0lf) {
                            st.x = st.x * exp_f64(-rem_dt / cam.channels[ch].trap0_rel_s);
                        } else {
                            let b = c0 * bias_na / cam.channels[ch].trap0_cap_nas + 1.0lf / cam.channels[ch].trap0_rel_s;
                            let n_inf = c0 * bias_na / b;
                            st.x = n_inf + (st.x - n_inf) * exp_f64(-b * rem_dt);
                        }
                    }
                    let c1 = cam.channels[ch].trap1_capture;
                    if (c1 > 0.0lf) {
                        if (bias_na == 0.0lf) {
                            st.y = st.y * exp_f64(-rem_dt / cam.channels[ch].trap1_rel_s);
                        } else {
                            let b = c1 * bias_na / cam.channels[ch].trap1_cap_nas + 1.0lf / cam.channels[ch].trap1_rel_s;
                            let n_inf = c1 * bias_na / b;
                            st.y = n_inf + (st.y - n_inf) * exp_f64(-b * rem_dt);
                        }
                    }
                }
                if (has_collection) {
                    let eta = collection_efficiency(ch, ch_layer_voltage_v(ch, plate_nas));
                    let a = (1.0lf - eta) * bias_na;
                    if (a == 0.0lf) {
                        st.z = st.z * exp_f64(-rem_dt / cam.channels[ch].coll_release_s);
                    } else {
                        let beta = a / cam.channels[ch].coll_capacity_nas + 1.0lf / cam.channels[ch].coll_release_s;
                        let h_inf = a / beta;
                        st.z = h_inf + (st.z - h_inf) * exp_f64(-beta * rem_dt);
                    }
                }
                break;
            }

            let t_mid = t_prev + (f64(step) + 0.5lf) * ds;
            var s_val: f64 = 1.0lf;
            var dark_burn: f64 = 1.0lf;
            if (has_burn) {
                let b0 = st.w;
                let b1 = b0 * exp_f64(-ds / cam.channels[ch].burn_recovery_s);
                st.w = b1;
                let b_m = 0.5lf * (b0 + b1);
                s_val = 1.0lf - b_m;
                dark_burn = 1.0lf + cam.channels[ch].burn_dark_gain * b_m;
            }
            let j_light = bias_na * s_val;
            let dark_na = ch_dark_na_at(ch, t_mid) * shade * dark_burn;
            var trap_dn: f64 = 0.0lf;
            var trap_dn_half: f64 = 0.0lf;
            if (has_traps) {
                let c0 = cam.channels[ch].trap0_capture;
                if (c0 > 0.0lf) {
                    let n_0 = st.x;
                    var n_1 = n_0;
                    if (j_light == 0.0lf) {
                        let e_half = exp_f64(-0.5lf * ds / cam.channels[ch].trap0_rel_s);
                        trap_dn_half = trap_dn_half - n_0 * (1.0lf - e_half);
                        n_1 = n_0 * (e_half * e_half);
                    } else {
                        let b = c0 * j_light / cam.channels[ch].trap0_cap_nas + 1.0lf / cam.channels[ch].trap0_rel_s;
                        let n_inf = c0 * j_light / b;
                        let e_half = exp_f64(-0.5lf * b * ds);
                        trap_dn_half = trap_dn_half + (n_inf - n_0) * (1.0lf - e_half);
                        n_1 = n_inf + (n_0 - n_inf) * (e_half * e_half);
                    }
                    trap_dn = trap_dn + (n_1 - n_0);
                    st.x = n_1;
                }
                let c1 = cam.channels[ch].trap1_capture;
                if (c1 > 0.0lf) {
                    let n_0 = st.y;
                    var n_1 = n_0;
                    if (j_light == 0.0lf) {
                        let e_half = exp_f64(-0.5lf * ds / cam.channels[ch].trap1_rel_s);
                        trap_dn_half = trap_dn_half - n_0 * (1.0lf - e_half);
                        n_1 = n_0 * (e_half * e_half);
                    } else {
                        let b = c1 * j_light / cam.channels[ch].trap1_cap_nas + 1.0lf / cam.channels[ch].trap1_rel_s;
                        let n_inf = c1 * j_light / b;
                        let e_half = exp_f64(-0.5lf * b * ds);
                        trap_dn_half = trap_dn_half + (n_inf - n_0) * (1.0lf - e_half);
                        n_1 = n_inf + (n_0 - n_inf) * (e_half * e_half);
                    }
                    trap_dn = trap_dn + (n_1 - n_0);
                    st.y = n_1;
                }
            }
            var held_dn: f64 = 0.0lf;
            if (has_collection) {
                let h_cur = st.z;
                let h_1 = held_midpoint(ch, q_cur, h_cur, j_light, dark_na, trap_dn_half, ds);
                st.z = h_1;
                held_dn = h_1 - h_cur;
            }
            q_cur = min(q_cur + j_light * ds - trap_dn - held_dn + dark_na * ds, plate_nas);
        }
        q_buf[q_col_base + k] = q_cur;
        t_buf[q_col_base + k] = t_prev + dt;
        write_state(q_col_base + k, st);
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
    let w_tgt = cam.channels[ch].u10.y;
    let jx = gid.x;
    if (jx >= w_tgt) {
        return;
    }

    let n_rows = scan_rows();
    let pad_x = cam.channels[ch].u12.x;
    let pad_y = cam.channels[ch].u12.y;
    let h_sub_tgt = cam.channels[ch].u10.z;
    let j_signed = i32(jx) - i32(pad_x);
    let x_pic = u32(clamp(j_signed, 0, i32(cam.dims.x) - 1));
    let x_elem = ((f64(j_signed) + 0.5lf) / f64(cam.dims.x) - 0.5lf) * TARGET_ASPECT;

    let q_col_base = cam.channels[ch].u10.w + jx * h_sub_tgt;
    let raw_col_base = cam.channels[ch].u11.x + jx * n_rows;
    let spans_col_base = cam.channels[ch].u11.y + select(0u, jx * n_rows * 5u, cam.flags.y != 0u);
    let shares_base = cam.channels[ch].u11.z;

    let frame_s = cam.frame_s;
    let k_nas = cam.channels[ch].k_nas;
    let b_fb = cam.b_fb_nas;
    let q_act = cam.channels[ch].act_level_nas;
    let flags = cam.channels[ch].u10.x;
    let is_act = (flags & CH_FLAG_ACT) != 0u;
    let has_dbc = (flags & CH_FLAG_DBC) != 0u;
    let beam_on = frame_u.u1.y != 0u;
    let base_t0 = frame_u.frame_t0_s;

    let r_start = step_u.su.x;
    let r_end = step_u.su.y;
    for (var r: u32 = r_start; r < r_end; r = r + 2u) {
            let sp_base = spans_col_base + r * 5u;
            let w0 = scan_table_buf[sp_base];
            let k_start = w0 & 0xFFFFu;
            let band_len = w0 >> 16u;
            let sh_off = shares_base + scan_table_buf[sp_base + 1u];
            let w2 = scan_table_buf[sp_base + 2u];
            let fb_start = w2 & 0xFFFFu;
            let fb_end = w2 >> 16u;
            let s_sample = select(f64(jx), read_table_f64(sp_base + 3u), cam.flags.y != 0u);

            if (band_len == 0u) {
                raw_cols_buf[raw_col_base + r] = 0.0lf;
                continue;
            }
            if (is_act && beam_on && is_picture_row(r)) {
                let t_fb = base_t0 + flyback_row_time_f64(r);
                for (var k: u32 = fb_start; k < fb_end; k = k + 1u) {
                    let shade = compute_black_shade(x_elem, k, pad_y);
                    var qv = q_buf[q_col_base + k];
                    var tv = t_buf[q_col_base + k];
                    var stv = read_state(q_col_base + k);
                    let q_after = integrate_sub_row_mut(ch, x_pic, k, pad_y, shade, t_fb, base_t0, &qv, &tv, &stv);
                    if (q_after > q_act) {
                        let sc = scan_element(b_fb, k_nas, q_after - q_act);
                        qv = q_act + sc.x;
                    }
                    q_buf[q_col_base + k] = qv;
                    t_buf[q_col_base + k] = tv;
                    write_state(q_col_base + k, stv);
                }
            }
            let t_now = base_t0 + read_row_time_f64(r) + s_sample * cam.inv_fs_bb;
            for (var j: u32 = 0u; j < band_len; j = j + 1u) {
                let k = k_start + j;
                let shade = compute_black_shade(x_elem, k, pad_y);
                var qv = q_buf[q_col_base + k];
                var tv = t_buf[q_col_base + k];
                var stv = read_state(q_col_base + k);
                _ = integrate_sub_row_mut(ch, x_pic, k, pad_y, shade, t_now, base_t0, &qv, &tv, &stv);
                q_buf[q_col_base + k] = qv;
                t_buf[q_col_base + k] = tv;
                write_state(q_col_base + k, stv);
            }
            if (!beam_on) {
                raw_cols_buf[raw_col_base + r] = 0.0lf;
                continue;
            }
            var i_b = cam.channels[ch].beam_na;
            if (has_dbc) {
                i_b = dbc_beam_col(ch, q_col_base, k_start, sh_off, band_len);
            }
            let b_frame = i_b * frame_s;
            var landed_sum: f64 = 0.0lf;
            for (var j: u32 = 0u; j < band_len; j = j + 1u) {
                let k = k_start + j;
                let share = read_table_f64(sh_off + 2u * j);
                let res = scan_element(b_frame * share, k_nas, q_buf[q_col_base + k]);
                q_buf[q_col_base + k] = res.x;
                landed_sum = landed_sum + res.y;
            }
            raw_cols_buf[raw_col_base + r] = landed_sum / (f64(SUB_ROWS) * frame_s);
    }
}

// ---------- Stage 3B: Beam-Bending Row-Parallel Kernels ----------

@compute @workgroup_size(64)
fn bend_prepare_row(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch_slot = gid.y;
    if (ch_slot >= cam.dims.w) {
        return;
    }
    let ch = select(ch_slot, cam.stripe_cfg.x, cam.flags.x != 0u);
    let w_tgt = cam.channels[ch].u10.y;
    let jx = gid.x;
    if (jx >= w_tgt) {
        return;
    }
    let r = step_u.su.w;
    let n_rows = scan_rows();
    let h_sub_tgt = cam.channels[ch].u10.z;
    let pad_x = cam.channels[ch].u12.x;
    let pad_y = cam.channels[ch].u12.y;
    let col_extra = cam.channels[ch].u12.z;
    let j_signed = i32(jx) - i32(pad_x);
    let x_pic = u32(clamp(j_signed, 0, i32(cam.dims.x) - 1));
    let x_elem = ((f64(j_signed) + 0.5lf) / f64(cam.dims.x) - 0.5lf) * TARGET_ASPECT;

    let q_col_base = cam.channels[ch].u10.w + jx * h_sub_tgt;
    let spans_col_base = cam.channels[ch].u11.y + select(0u, jx * n_rows * 5u, cam.flags.y != 0u);
    let sp_base = spans_col_base + r * 5u;
    let w0 = scan_table_buf[sp_base];
    let k_start = w0 & 0xFFFFu;
    let band_len = w0 >> 16u;
    let sh_off = cam.channels[ch].u11.z + scan_table_buf[sp_base + 1u];
    let w2 = scan_table_buf[sp_base + 2u];
    let fb_start = w2 & 0xFFFFu;
    let fb_end = w2 >> 16u;
    let s_sample = select(f64(jx), read_table_f64(sp_base + 3u), cam.flags.y != 0u);

    let flags = cam.channels[ch].u10.x;
    let is_act = (flags & CH_FLAG_ACT) != 0u;
    let has_dbc = (flags & CH_FLAG_DBC) != 0u;
    let k_nas = cam.channels[ch].k_nas;
    let b_fb = cam.b_fb_nas;
    let q_act = cam.channels[ch].act_level_nas;
    let onset = cam.v_bend_onset_v;
    let base_t0 = frame_u.frame_t0_s;

    if (is_act && is_picture_row(r)) {
        let t_fb = base_t0 + flyback_row_time_f64(r);
        for (var k: u32 = fb_start; k < fb_end; k = k + 1u) {
            let shade = compute_black_shade(x_elem, k, pad_y);
            var qv = q_buf[q_col_base + k];
            var tv = t_buf[q_col_base + k];
            var stv = read_state(q_col_base + k);
            let q_after = integrate_sub_row_mut(ch, x_pic, k, pad_y, shade, t_fb, base_t0, &qv, &tv, &stv);
            if (q_after > q_act) {
                let sc = scan_element(b_fb, k_nas, q_after - q_act);
                qv = q_act + sc.x;
            }
            q_buf[q_col_base + k] = qv;
            t_buf[q_col_base + k] = tv;
            write_state(q_col_base + k, stv);
        }
    }

    let c_int_start = select(0u, k_start - col_extra, k_start >= col_extra);
    let c_int_end = min(k_start + band_len + col_extra, h_sub_tgt);
    let t_now = base_t0 + read_row_time_f64(r) + s_sample * cam.inv_fs_bb;
    var hot: f64 = 0.0lf;
    for (var k: u32 = c_int_start; k < c_int_end; k = k + 1u) {
        let shade = compute_black_shade(x_elem, k, pad_y);
        var qv = q_buf[q_col_base + k];
        var tv = t_buf[q_col_base + k];
        var stv = read_state(q_col_base + k);
        let q_after = integrate_sub_row_mut(ch, x_pic, k, pad_y, shade, t_now, base_t0, &qv, &tv, &stv);
        q_buf[q_col_base + k] = qv;
        t_buf[q_col_base + k] = tv;
        write_state(q_col_base + k, stv);
        if (ch_potential_v(ch, q_after) > onset) {
            hot = 1.0lf;
        }
    }

    var i_b = cam.channels[ch].beam_na;
    if (has_dbc) {
        i_b = dbc_beam_col(ch, q_col_base, k_start, sh_off, band_len);
    }
    bend_col_buf[ch_slot * 1024u + jx] = vec2<f64>(i_b, hot);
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
    let w_tgt = cam.channels[ch].u10.y;
    let total_aims = w_tgt * r_band_len;
    let aim_idx = gid.x;
    if (aim_idx >= total_aims) {
        return;
    }
    let jx = aim_idx / r_band_len;
    let j = aim_idx - jx * r_band_len;

    let n_rows = scan_rows();
    let h_sub_tgt = cam.channels[ch].u10.z;
    let spans_col_base = cam.channels[ch].u11.y + select(0u, jx * n_rows * 5u, cam.flags.y != 0u);
    let w0 = scan_table_buf[spans_col_base + r * 5u];
    let k_start = w0 & 0xFFFFu;
    let band_len = w0 >> 16u;
    if (j >= band_len) {
        return;
    }
    let k = k_start + j;
    let q_base = cam.channels[ch].u10.w;
    let onset = cam.v_bend_onset_v;
    let cap_out_idx = ch_slot * 65536u + aim_idx;

    let v_aim = ch_potential_v(ch, q_buf[q_base + jx * h_sub_tgt + k]);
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
        if (bend_col_buf[ch_slot * 1024u + xp].y > 0.5lf) {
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
    let p_h = cam.p_h_lines;

    var found = false;
    var best_d: f64 = 1.0e30lf;
    var best_v: f64 = -1.0e30lf;
    var best_x: u32 = jx;
    var best_k: u32 = k;

    for (var xp: u32 = x_lo; xp <= x_hi; xp = xp + 1u) {
        if (bend_col_buf[ch_slot * 1024u + xp].y < 0.5lf) {
            continue;
        }
        let dx = f64(i32(xp) - i32(jx)) * p_h;
        let dx2 = dx * dx;
        let col_q = q_base + xp * h_sub_tgt;
        for (var kp: u32 = k_lo; kp <= k_hi; kp = kp + 1u) {
            let v = ch_potential_v(ch, q_buf[col_q + kp]);
            if (v <= onset) {
                continue;
            }
            let rho = bend_radius_lines(ch, v);
            let dk = f64(i32(kp) - i32(k)) / f64(SUB_ROWS);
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
    let w_tgt = cam.channels[ch].u10.y;
    let elem_idx = gid.x;
    if (elem_idx >= w_tgt * int_len) {
        return;
    }
    let cx = elem_idx / int_len;
    let offset = elem_idx - cx * int_len;
    let ck = r_int_start + offset;

    let n_rows = scan_rows();
    let h_sub_tgt = cam.channels[ch].u10.z;
    let shares_base = cam.channels[ch].u11.z;
    let frame_s = cam.frame_s;
    let k_nas = cam.channels[ch].k_nas;
    let dx_max = cam.bend_dims.y;

    let x_lo = select(0u, cx - dx_max, cx >= dx_max);
    let x_hi = min(cx + dx_max, w_tgt - 1u);

    var any_hot = false;
    for (var xp: u32 = x_lo; xp <= x_hi; xp = xp + 1u) {
        if (bend_col_buf[ch_slot * 1024u + xp].y > 0.5lf) {
            any_hot = true;
            break;
        }
    }

    let target_packed = (cx << 16u) | ck;
    var b_e: f64 = 0.0lf;
    if (!any_hot) {
        let sp_base = cam.channels[ch].u11.y + select(0u, cx * n_rows * 5u, cam.flags.y != 0u) + r * 5u;
        let w0 = scan_table_buf[sp_base];
        let k_start = w0 & 0xFFFFu;
        let band_len = w0 >> 16u;
        if (ck >= k_start && ck < k_start + band_len) {
            let j = ck - k_start;
            let sh_off = shares_base + scan_table_buf[sp_base + 1u];
            let share = read_table_f64(sh_off + 2u * j);
            let i_b = bend_col_buf[ch_slot * 1024u + cx].x;
            b_e = i_b * frame_s * share;
        }
    } else {
        for (var jx: u32 = x_lo; jx <= x_hi; jx = jx + 1u) {
            let sp_base = cam.channels[ch].u11.y + select(0u, jx * n_rows * 5u, cam.flags.y != 0u) + r * 5u;
            let w0 = scan_table_buf[sp_base];
            let band_len = w0 >> 16u;
            let sh_off = shares_base + scan_table_buf[sp_base + 1u];
            let beam_frame_nas = bend_col_buf[ch_slot * 1024u + jx].x * frame_s;
            let cap_col_base = ch_slot * 65536u + jx * r_band_len;
            for (var j: u32 = 0u; j < band_len; j = j + 1u) {
                if (bend_captors_buf[cap_col_base + j] == target_packed) {
                    let share = read_table_f64(sh_off + 2u * j);
                    b_e = b_e + beam_frame_nas * share;
                }
            }
        }
    }

    var landed: f64 = 0.0lf;
    if (b_e > 0.0lf) {
        let q_idx = cam.channels[ch].u10.w + cx * h_sub_tgt + ck;
        let res = scan_element(b_e, k_nas, q_buf[q_idx]);
        q_buf[q_idx] = res.x;
        landed = res.y;
    }
    bend_landed_buf[ch_slot * 262144u + elem_idx] = vec2<f64>(b_e, landed);
}

@compute @workgroup_size(64)
fn bend_share_row(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch_slot = gid.y;
    if (ch_slot >= cam.dims.w) {
        return;
    }
    let ch = select(ch_slot, cam.stripe_cfg.x, cam.flags.x != 0u);
    let w_tgt = cam.channels[ch].u10.y;
    let jx = gid.x;
    if (jx >= w_tgt) {
        return;
    }
    let r = step_u.su.w;
    let n_rows = scan_rows();
    let raw_idx = cam.channels[ch].u11.x + jx * n_rows + r;
    let bounds = bend_row_bounds_buf[ch * n_rows + r];
    let r_int_start = bounds.x;
    let r_int_end = bounds.y;
    let r_band_len = bounds.z;
    if (r_band_len == 0u || r_int_end <= r_int_start) {
        raw_cols_buf[raw_idx] = 0.0lf;
        return;
    }
    let int_len = r_int_end - r_int_start;
    let sp_base = cam.channels[ch].u11.y + select(0u, jx * n_rows * 5u, cam.flags.y != 0u) + r * 5u;
    let w0 = scan_table_buf[sp_base];
    let band_len = w0 >> 16u;
    if (band_len == 0u) {
        raw_cols_buf[raw_idx] = 0.0lf;
        return;
    }
    let sh_off = cam.channels[ch].u11.z + scan_table_buf[sp_base + 1u];
    let frame_s = cam.frame_s;
    let beam_frame_nas = bend_col_buf[ch_slot * 1024u + jx].x * frame_s;
    let cap_col_base = ch_slot * 65536u + jx * r_band_len;

    var landed_sum: f64 = 0.0lf;
    for (var j: u32 = 0u; j < band_len; j = j + 1u) {
        let packed = bend_captors_buf[cap_col_base + j];
        let cx = packed >> 16u;
        let ck = packed & 0xFFFFu;
        let bl = bend_landed_buf[ch_slot * 262144u + cx * int_len + (ck - r_int_start)];
        let b_e = bl.x;
        if (b_e > 0.0lf) {
            let share = read_table_f64(sh_off + 2u * j);
            let b = beam_frame_nas * share;
            landed_sum = landed_sum + bl.y * (b / b_e);
        }
    }
    raw_cols_buf[raw_idx] = landed_sum / (f64(SUB_ROWS) * frame_s);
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
        sig_buf[sig_idx] = 0.0lf;
        return;
    }

    let r = p / w;
    let s = p - r * w;
    let raw_off = cam.channels[ch].u11.x;
    let sigma_base = cam.channels[ch].sigma_h_samples;

    if (cam.flags.y == 0u) {
        if (sigma_base <= 0.0lf) {
            sig_buf[sig_idx] = raw_cols_buf[raw_off + s * h + r];
            return;
        }
        let radius = i32(ceil(4.0lf * sigma_base));
        let j_lo = max(i32(s) - radius, 0);
        let j_hi = min(i32(s) + radius, i32(w) - 1);
        var num: f64 = 0.0lf;
        var den: f64 = 0.0lf;
        for (var jx: i32 = j_lo; jx <= j_hi; jx = jx + 1) {
            let d = f64(jx - i32(s)) / sigma_base;
            let wt = exp_f64(-0.5lf * d * d);
            num = num + wt * raw_cols_buf[raw_off + u32(jx) * h + r];
            den = den + wt;
        }
        sig_buf[sig_idx] = num / den;
        return;
    }

    let w_tgt = cam.channels[ch].u10.y;
    let pad_x = cam.channels[ch].u12.x;
    let focus = cam.channels[ch].corner_focus;
    let pos = scan_position_ph(r, f64(s));
    let dx = displacement_ph(ch, pos.x, pos.y).x;
    let scale = f64(w) / TARGET_ASPECT;
    let x_pos = f64(s) + dx * scale;
    let x_prime = 1.0lf + displacement_deriv_x(ch, pos.x, pos.y);
    let sigma_x = sigma_base * focus_factor(focus, pos.x, pos.y);

    if (sigma_x <= 0.0lf) {
        let jx = u32(clamp(i32(round_away_f64(x_pos)) + i32(pad_x), 0, i32(w_tgt) - 1));
        sig_buf[sig_idx] = x_prime * raw_cols_buf[raw_off + jx * h + r];
        return;
    }
    let cutoff = 4.0lf * sigma_x;
    let j_lo = max(i32(ceil(x_pos - cutoff)) + i32(pad_x), 0);
    let j_hi = min(i32(floor(x_pos + cutoff)) + i32(pad_x), i32(w_tgt) - 1);
    if (j_hi < j_lo) {
        let jx = u32(clamp(i32(round_away_f64(x_pos)) + i32(pad_x), 0, i32(w_tgt) - 1));
        sig_buf[sig_idx] = x_prime * raw_cols_buf[raw_off + jx * h + r];
        return;
    }
    var num: f64 = 0.0lf;
    var den: f64 = 0.0lf;
    for (var jx: i32 = j_lo; jx <= j_hi; jx = jx + 1) {
        let d = x_pos - f64(jx - i32(pad_x));
        let wt = exp_f64(-0.5lf * (d / sigma_x) * (d / sigma_x));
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
    let noise_scale = frame_u.noise_scale;
    let s_fb = cam.s_fb_na2_hz;
    let sigma_u = cam.sigma_u_nc;
    let fs_bb = cam.fs_bb;
    let key = vec2<u32>(cam.stripe_cfg.z, cam.stripe_cfg.w);
    let row_ch = r * 3u + ch;
    // The step says whether the host's draws were uploaded for this frame; without them the draws are made here.
    let use_host = step_u.su.x != 0u;
    let host_base = (e * 3u + ch) * (n_u + w);

    if (noise_scale > 0.0lf) {
        for (var c: u32 = lid; c < n_u; c = c + 256u) {
            var g: f64;
            if (use_host) {
                g = f64(host_noise_buf[host_base + c]);
            } else {
                let ctr = vec4<u32>(c, row_ch, frame_u.u0.z, frame_u.u0.w);
                let rnd = philox4x32_10(ctr, key);
                g = box_muller(rnd.x, rnd.y).x;
            }
            shared_f64[c] = g * sigma_u * noise_scale;
        }
    } else {
        for (var c: u32 = lid; c < n_u; c = c + 256u) {
            shared_f64[c] = 0.0lf;
        }
    }
    workgroupBarrier();

    for (var x: u32 = lid; x < w; x = x + 256u) {
        let sample = sig_buf[row_off + x];
        var val = sample;
        if (noise_scale > 0.0lf) {
            let i_na = max(sample, 0.0lf);
            let s_shot = SHOT_COEFF * i_na;
            let sigma_white = sqrt((s_shot + s_fb) * 0.5lf * fs_bb);
            var g: f64;
            if (use_host) {
                g = f64(host_noise_buf[host_base + n_u + x]);
            } else {
                let ctr = vec4<u32>(x, row_ch, frame_u.u0.z, frame_u.u0.w);
                let rnd = philox4x32_10(ctr, key);
                g = box_muller(rnd.x, rnd.y).y;
            }
            let i_white = g * sigma_white * noise_scale;

            let c_idx = DIFF_HALF + x;
            var i_fet: f64 = 0.0lf;
            for (var k: u32 = 1u; k <= DIFF_HALF; k = k + 1u) {
                i_fet = i_fet + get_diff_tap(k - 1u) * (shared_f64[c_idx - k] - shared_f64[c_idx + k]);
            }
            val = sample + i_white + i_fet;
        }
        shared_f64[800u + x] = val;
    }
    workgroupBarrier();

    let half = BAND_FIR_TAPS >> 1u;
    let last = i32(w) - 1;
    for (var x: u32 = lid; x < w; x = x + 256u) {
        var acc: f64 = 0.0lf;
        for (var k: u32 = 0u; k < BAND_FIR_TAPS; k = k + 1u) {
            let j = u32(clamp(i32(x) + i32(k) - i32(half), 0, last));
            acc = acc + get_band_tap(k) * shared_f64[800u + j];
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
    let black = cam.black_na[slot >> 1u][slot & 1u];
    let scale = cam.stripe_white_over_peak;
    let src_row_off = slot * (w * scan_rows()) + e * w;
    let dst_row_off = e * w;

    for (var x: u32 = lid; x < w; x = x + 256u) {
        shared_f64[x] = (sig_buf[src_row_off + x] - black) * scale;
    }
    workgroupBarrier();

    let last = i32(w) - 1;
    let half_bp = i32(BANDPASS_TAPS >> 1u);
    for (var x: u32 = lid; x < w; x = x + 256u) {
        var c: f64 = 0.0lf;
        for (var k: u32 = 0u; k < BANDPASS_TAPS; k = k + 1u) {
            let j = u32(clamp(i32(x) + i32(k) - half_bp, 0, last));
            c = c + get_bp_tap(k) * shared_f64[j];
        }
        stripe_c0_buf[dst_row_off + x] = c;
        shared_f64[768u + x] = shared_f64[x] - c;
    }
    workgroupBarrier();

    let half_lp = i32(LUMA_LP_TAPS >> 1u);
    for (var x: u32 = lid; x < w; x = x + 256u) {
        var y: f64 = 0.0lf;
        for (var k: u32 = 0u; k < LUMA_LP_TAPS; k = k + 1u) {
            let j = u32(clamp(i32(x) + i32(k) - half_lp, 0, last));
            y = y + get_luma_lp_tap(k) * shared_f64[768u + j];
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
    let quarter_delay = cam.quarter_delay;
    let carrier_gain = cam.carrier_gain * step_u.sf0;

    // Step 1: Load c0 into [0..w).
    for (var x: u32 = lid; x < w; x = x + 256u) {
        shared_f64[x] = stripe_c0_buf[row_off + x];
    }
    workgroupBarrier();

    // Step 2: Red carrier into [768..768+w), blue carrier temporarily into sig_buf[plane_px + row_off + x].
    for (var x: u32 = lid; x < w; x = x + 256u) {
        let dc0 = sample_cubic_lds(0u, w, f64(x) - quarter_delay);
        let r_prev2 = select(0u, e - 2u, r >= 2u);
        let c1 = select(0.0lf, stripe_c0_buf[r_prev2 * w + x], r >= 2u);
        shared_f64[768u + x] = dc0 + c1;
        sig_buf[plane_px + row_off + x] = dc0 - c1;
    }
    workgroupBarrier();

    // Step 3: Hilbert on red carrier -> store mag_r into [0..w).
    let last = i32(w) - 1;
    let half_h = i32(HILBERT_TAPS >> 1u);
    for (var x: u32 = lid; x < w; x = x + 256u) {
        var hr: f64 = 0.0lf;
        for (var k: u32 = 0u; k < HILBERT_TAPS; k = k + 1u) {
            let j = u32(clamp(i32(x) + i32(k) - half_h, 0, last));
            hr = hr + get_hilbert_tap(k) * shared_f64[768u + j];
        }
        let rr = shared_f64[768u + x];
        shared_f64[x] = sqrt(rr * rr + hr * hr) * carrier_gain;
    }
    workgroupBarrier();

    // Step 4: Load blue carrier into [768..768+w).
    for (var x: u32 = lid; x < w; x = x + 256u) {
        shared_f64[768u + x] = sig_buf[plane_px + row_off + x];
    }
    workgroupBarrier();

    // Step 5: Hilbert on blue carrier -> write mag_b temporarily to sig_buf[2*plane_px + row_off + x].
    for (var x: u32 = lid; x < w; x = x + 256u) {
        var hb: f64 = 0.0lf;
        for (var k: u32 = 0u; k < HILBERT_TAPS; k = k + 1u) {
            let j = u32(clamp(i32(x) + i32(k) - half_h, 0, last));
            hb = hb + get_hilbert_tap(k) * shared_f64[768u + j];
        }
        let bb = shared_f64[768u + x];
        sig_buf[2u * plane_px + row_off + x] = sqrt(bb * bb + hb * hb) * carrier_gain;
    }
    workgroupBarrier();

    // Step 6: Load mag_b into [768..768+w) while mag_r sits in [0..w) and y sits read-only in stripe_y_buf.
    for (var x: u32 = lid; x < w; x = x + 256u) {
        shared_f64[768u + x] = sig_buf[2u * plane_px + row_off + x];
    }
    workgroupBarrier();

    let half_c = i32(COLOUR_LP_TAPS >> 1u);
    for (var x: u32 = lid; x < w; x = x + 256u) {
        var r_c: f64 = 0.0lf;
        var b_c: f64 = 0.0lf;
        var y_c: f64 = 0.0lf;
        for (var k: u32 = 0u; k < COLOUR_LP_TAPS; k = k + 1u) {
            let j = u32(clamp(i32(x) + i32(k) - half_c, 0, last));
            let tap = get_colour_lp_tap(k);
            r_c = r_c + tap * shared_f64[j];
            b_c = b_c + tap * shared_f64[768u + j];
            y_c = y_c + tap * stripe_y_buf[row_off + j];
        }
        let g_c = y_c - 0.5lf * (r_c + b_c);
        let h_hi = 0.5lf * (stripe_y_buf[row_off + x] - y_c);
        let out_idx = row_off + x;
        sig_buf[out_idx] = r_c + h_hi;
        sig_buf[plane_px + out_idx] = g_c + h_hi;
        sig_buf[2u * plane_px + out_idx] = b_c + h_hi;
    }
}

@compute @workgroup_size(1)
fn stripe_centre_mean_eval(@builtin(global_invocation_id) gid: vec3<u32>) {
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
    let n = f64((r1 - r0) * (x1 - x0));
    let slot_off = step_u.su.x;

    var sums = vec3<f64>(0.0lf, 0.0lf, 0.0lf);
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
        let floor_k = cam.stripe_floor[k >> 1u][k & 1u];
        let white_k = cam.stripe_white[k >> 1u][k & 1u];
        sig_buf[idx] = (sig_buf[idx] - floor_k) / white_k;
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
    var vx: f64 = 0.0lf;
    var vy: f64 = 0.0lf;
    var vz: f64 = 0.0lf;
    if (p < n_px) {
        vx = (sig_buf[pic_off + p] - cam.proc_black_na[0].x) / cam.proc_peak_na[0].x;
        vy = (sig_buf[plane_px + pic_off + p] - cam.proc_black_na[0].y) / cam.proc_peak_na[0].y;
        vz = (sig_buf[2u * plane_px + pic_off + p] - cam.proc_black_na[1].x) / cam.proc_peak_na[1].x;
    }
    shared_f64[lid * 3u] = vx;
    shared_f64[lid * 3u + 1u] = vy;
    shared_f64[lid * 3u + 2u] = vz;
    workgroupBarrier();

    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            shared_f64[lid * 3u] = shared_f64[lid * 3u] + shared_f64[(lid + s) * 3u];
            shared_f64[lid * 3u + 1u] = shared_f64[lid * 3u + 1u] + shared_f64[(lid + s) * 3u + 1u];
            shared_f64[lid * 3u + 2u] = shared_f64[lid * 3u + 2u] + shared_f64[(lid + s) * 3u + 2u];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let out_base = 16u + wid.x * 3u;
        proc_scratch_buf[out_base] = shared_f64[0];
        proc_scratch_buf[out_base + 1u] = shared_f64[1];
        proc_scratch_buf[out_base + 2u] = shared_f64[2];
    }
}

@compute @workgroup_size(256)
fn proc_flare_reduce_pass2(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let wg_cnt = frame_u.u2.w;
    var acc_x: f64 = 0.0lf;
    var acc_y: f64 = 0.0lf;
    var acc_z: f64 = 0.0lf;
    for (var i: u32 = lid; i < wg_cnt; i = i + 256u) {
        let base = 16u + i * 3u;
        acc_x = acc_x + proc_scratch_buf[base];
        acc_y = acc_y + proc_scratch_buf[base + 1u];
        acc_z = acc_z + proc_scratch_buf[base + 2u];
    }
    shared_f64[lid * 3u] = acc_x;
    shared_f64[lid * 3u + 1u] = acc_y;
    shared_f64[lid * 3u + 2u] = acc_z;
    workgroupBarrier();

    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            shared_f64[lid * 3u] = shared_f64[lid * 3u] + shared_f64[(lid + s) * 3u];
            shared_f64[lid * 3u + 1u] = shared_f64[lid * 3u + 1u] + shared_f64[(lid + s) * 3u + 1u];
            shared_f64[lid * 3u + 2u] = shared_f64[lid * 3u + 2u] + shared_f64[(lid + s) * 3u + 2u];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let n_px = f64(cam.dims.x * cam.dims.y);
        proc_scratch_buf[0] = cam.flare_c0 * shared_f64[0] / n_px;
        proc_scratch_buf[1] = cam.flare_c1 * shared_f64[1] / n_px;
        proc_scratch_buf[2] = cam.flare_c2 * shared_f64[2] / n_px;
    }
}

fn proc_linear_sample(
    ch: u32,
    i_na: f64,
    flare_off: f64,
    pos: vec2<f64>,
    need_pos: bool,
    do_black: bool,
    do_white: bool,
) -> f64 {
    let pb = cam.proc_black_na[ch >> 1u][ch & 1u];
    let pp = cam.proc_peak_na[ch >> 1u][ch & 1u];
    var l = (i_na - pb) / pp;
    if (flare_off != 0.0lf) {
        l = l - flare_off;
    }
    if (need_pos) {
        let j = scan_gain_geom(ch, pos.x, pos.y);
        if (do_black) {
            let b = black_shading_factor(pos.x, pos.y);
            let ref_na = cam.black_ref_na[ch >> 1u][ch & 1u] * cam.stripe_scale_black_ref;
            let beta = ref_na * (j * (1.0lf + b) - 1.0lf) / pp;
            l = l - beta;
        }
        if (do_white) {
            let wf = white_shading_factor(cam.channels[ch].white_fall, pos.x, pos.y);
            l = l / (j * pow_f64(wf, cam.channels[ch].gamma));
        }
    }
    let flags = cam.channels[ch].u10.x;
    if ((flags & CH_FLAG_LINEARISE) != 0u) {
        let exp_v = cam.channels[ch].inv_gamma;
        if (l == 0.0lf) {
            return 0.0lf;
        }
        return sign_f64(l) * pow_f64(abs(l), exp_v);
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
    var pos = vec2<f64>(0.0lf, 0.0lf);
    if (need_pos) {
        pos = scan_position_ph(r, f64(x));
    }

    var flare = vec3<f64>(0.0lf, 0.0lf, 0.0lf);
    if (frame_u.u2.y != 0u) {
        flare = vec3<f64>(proc_scratch_buf[0], proc_scratch_buf[1], proc_scratch_buf[2]);
    }

    let l0 = proc_linear_sample(0u, sig_buf[p], flare.x, pos, need_pos, do_black, do_white);
    let l1 = proc_linear_sample(1u, sig_buf[n_px + p], flare.y, pos, need_pos, do_black, do_white);
    let l2 = proc_linear_sample(2u, sig_buf[2u * n_px + p], flare.z, pos, need_pos, do_black, do_white);

    var m0 = l0;
    var m1 = l1;
    var m2 = l2;
    if (cam.proc_flags.x != 0u) {
        m0 = cam.matrix0[0].x * l0 + cam.matrix0[0].y * l1 + cam.matrix0[1].x * l2;
        m1 = cam.matrix1[0].x * l0 + cam.matrix1[0].y * l1 + cam.matrix1[1].x * l2;
        m2 = cam.matrix2[0].x * l0 + cam.matrix2[0].y * l1 + cam.matrix2[1].x * l2;
    }

    if (cam.proc_flags.y != 0u) {
        let s = cam.knee_slope;
        if (m0 > 1.0lf) { m0 = 1.0lf + (m0 - 1.0lf) * s; }
        if (m1 > 1.0lf) { m1 = 1.0lf + (m1 - 1.0lf) * s; }
        if (m2 > 1.0lf) { m2 = 1.0lf + (m2 - 1.0lf) * s; }
    }

    gamma_buf[p] = gamma_correct(m0);
    gamma_buf[n_px + p] = gamma_correct(m1);
    gamma_buf[2u * n_px + p] = gamma_correct(m2);
}

fn core_detail(d: f64, c: f64) -> f64 {
    let a = abs(d);
    if (a <= c) {
        return 0.0lf;
    }
    return sign_f64(d) * (a - c);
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

    let d_samples = cam.d_samples;
    let s_minus = sample_cubic_gamma(g_row_base, w, f64(x) - d_samples);
    let s_plus = sample_cubic_gamma(g_row_base, w, f64(x) + d_samples);
    let g_c = gamma_buf[g_row_base + x];
    let d_h = g_c - 0.5lf * (s_minus + s_plus);
    let d_v = g_c - 0.5lf * (gamma_buf[up_row_base + x] + gamma_buf[dn_row_base + x]);

    let coring = cam.coring;
    let detail = cam.k_h * core_detail(d_h, coring) + cam.k_v * core_detail(d_v, coring);

    let lo = cam.black_clip;
    let hi = cam.white_clip;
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
            let y = 0.299lf * r_out + 0.587lf * g_out + 0.114lf * b_out;
            let u = 0.492lf * (b_out - y);
            let v = 0.877lf * (r_out - y);
            let span = cam.video_span_ire;
            bb_y_buf[dst] = f32(cam.setup_ire + span * y);
            bb_cu_buf[dst] = f32(span * u);
            bb_cv_buf[dst] = f32(span * v);
        }
    }
}

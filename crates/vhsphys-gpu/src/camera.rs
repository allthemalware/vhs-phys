//! GPU pickup tube target scan, front-end optics, stripe optics/decoder,
//! head amplifier, processing amplifier, and continuous VRAM Baseband encoding.

use std::borrow::Cow;
use std::f64::consts::PI;

use bytemuck::{Pod, Zeroable};
use vhsphys_core::frame::Frame;
use vhsphys_core::geometry::{
    GeometrySpec, Halation, Registration, Shading, X_EDGE_PH, displacement_ph, focus_factor,
    halation_kernel, halation_share, veil_kernel,
};
use vhsphys_core::ntsc::camera::{GUARD_ROWS, HELD_STEP_V, RETENTION_STEP_S};
use vhsphys_core::spectral::{colour_matrix, taking_matrix};
use vhsphys_core::tube::{
    ACT_SPAN_PH, BEAM_RATIO_DEFAULT, BEND_RADIUS_MAX_LINES, DBC_TOLERANCE_NA, Dbc, TARGET_ASPECT,
    Trap, TubeChannel, TubeKind, V_BEND_ONSET_V, WARM_UP_S, oetf_inverse, scan,
};
use vhsphys_core::{ntsc, pal};
use wgpu::util::DeviceExt;

use crate::context::{Gpu, GpuError};
use crate::playback::VideoStandard;

// Workgroup widths matching shaders/camera_tube.wgsl.
const WG_256: u32 = 256;
const WG_64: u32 = 64;

// Embedded camera shader sources.
const SHADER_SRC: &str = include_str!("shaders/camera_tube.wgsl");
const SHADER_F64_SRC: &str = include_str!("shaders/camera_tube_f64.wgsl");

// Coarse 2D optics convolution grid dimensions matching vhsphys_core::geometry.
const OPTICS_CW: usize = 171;
const OPTICS_CH: usize = 128;
const OPTICS_NX: usize = 512;
const OPTICS_NY: usize = 256;
const UNIT_SQUARE_MEAN_R: f64 = 0.382_597_858_232_106_3;

// Target scan constants matching vhsphys_core::camera.
const SUB_ROWS: usize = 4;
// The beam scans `GUARD_ROWS` guard rows above and below the picture; the shaders carry the same
// count as a constant.
const _: () = assert!(GUARD_ROWS == 8);
const GUARD_SUB: usize = SUB_ROWS * GUARD_ROWS;
// Rows of the stripe light kept beside the picture's: the guard rows' light, then the light of the
// first and of the last picture row before halation, from which the guard rows take their halo.
const STRIPE_EDGE_ROWS: usize = 2 * GUARD_ROWS + 2;
const DARK_SETTLE_S: f64 = 10.0;
const STRIPE_SLOT: usize = 1;
const ALIGN_FRAMES: usize = 8;
const ALIGN_WHITE_FRAME: i64 = -1;
const ALIGN_CAPPED_FRAME: i64 = -2;

// Head amplifier and processing constants matching vhsphys_core::camera_processing.
const K_B: f64 = 1.380_649e-23;
const NA2_PER_A2: f64 = 1.0e18;
const DIFF_HALF: usize = 20;
const BAND_FIR_TAPS: usize = 21;
const BAND_FIR_GRID: usize = 4096;
const BAND_FIR_BETA: f64 = 6.0;
const WHITE_CLIP: f64 = 1.05;
const BLACK_CLIP: f64 = -0.03;

// Stripe filter/decoder FIR constants matching vhsphys_core::stripe.
const STRIPE_CARRIER_HZ: f64 = 3.58e6;
const LUMA_BAND_HZ: f64 = 2.8e6;
const COLOUR_BAND_HZ: f64 = 0.5e6;
const CHROMA_HALF_WIDTH_HZ: f64 = 0.5e6;
const STRIPE_WHITE_LIGHT: f64 = 2.0;
const STRIPE_FIR_GRID: usize = 4096;
const LUMA_LP_TAPS: usize = 25;
const COLOUR_LP_TAPS: usize = 65;
const BANDPASS_TAPS: usize = 65;
const HILBERT_TAPS: usize = 63;
const GAUSS_FIR_BETA: f64 = 4.0;
const HILBERT_FIR_BETA: f64 = 5.0;

// PAL last active line equalising half-line picture limit matching Baseband::carries_picture.
const PAL_CARRIES_PICTURE_LIMIT: u32 = 566_475;

// Fixed per-channel scratch strides in beam-bending passes.
const BEND_COL_STRIDE: usize = 1024;
const BEND_CAPTOR_STRIDE: usize = 65_536;
const BEND_LANDED_STRIDE: usize = 262_144;

// TubeChannelGpu flag bits.
const CH_FLAG_ACT: u32 = 1;
const CH_FLAG_DBC: u32 = 2;
const CH_FLAG_TRAPS: u32 = 4;
const CH_FLAG_COLLECTION: u32 = 8;
const CH_FLAG_BURN: u32 = 16;
const CH_FLAG_WARM_UP: u32 = 32;
const CH_FLAG_LINEARISE: u32 = 64;
const CH_FLAG_NEEDS_STATE: u32 = 128;

// Number of dynamic step uniform slots allocated beyond active_h row slots.
const EXTRA_STEP_SLOTS: usize = 128;
const STEP_SLOT_BYTES: usize = 256;

// Field-row batch size per submit for long target scans so single dispatches avoid GPU job timeouts.
const SCAN_CHUNK_ROWS: usize = 16;

const IDENTITY_M3: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// How the camera's pickup tubes separate colour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CameraLayout {
    #[default]
    ThreeTube,
    Stripe,
}

impl From<ntsc::camera::Layout> for CameraLayout {
    fn from(v: ntsc::camera::Layout) -> Self {
        match v {
            ntsc::camera::Layout::ThreeTube => Self::ThreeTube,
            ntsc::camera::Layout::Stripe => Self::Stripe,
        }
    }
}

impl From<pal::camera::Layout> for CameraLayout {
    fn from(v: pal::camera::Layout) -> Self {
        match v {
            pal::camera::Layout::ThreeTube => Self::ThreeTube,
            pal::camera::Layout::Stripe => Self::Stripe,
        }
    }
}

/// Camera head-amplifier and video-processing profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CameraProcessing {
    #[default]
    Studio,
    Consumer,
}

impl From<ntsc::camera_processing::Processing> for CameraProcessing {
    fn from(v: ntsc::camera_processing::Processing) -> Self {
        match v {
            ntsc::camera_processing::Processing::Studio => Self::Studio,
            ntsc::camera_processing::Processing::Consumer => Self::Consumer,
        }
    }
}

impl From<pal::camera_processing::Processing> for CameraProcessing {
    fn from(v: pal::camera_processing::Processing) -> Self {
        match v {
            pal::camera_processing::Processing::Studio => Self::Studio,
            pal::camera_processing::Processing::Consumer => Self::Consumer,
        }
    }
}

/// Calibrated alignment of a single-tube stripe camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraStripeAlignment {
    pub carrier_gain: f64,
    pub floor: [f64; 3],
    pub white: [f64; 3],
}

/// Configuration for building a [`CameraTubeGpu`] stage.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraConfig {
    pub standard: VideoStandard,
    pub tube: TubeKind,
    pub layout: CameraLayout,
    pub iris_stops: f64,
    pub beam_ratio: f64,
    pub blooming: f64,
    pub processing: CameraProcessing,
    pub temperature_c: f64,
    pub cold_start_c: Option<f64>,
    pub spectral: bool,
    pub geometry: bool,
    pub retention_step_s: f64,
    pub idle_s: f64,
    pub beam_off_s: f64,
    pub seed: u64,
    pub noise_enabled: bool,
    /// Take the head amplifier's noise from the host's generator (`scan_row_noise` of the core crate's
    /// `camera_processing`), drawn for every frame, so that it is the host's sample for sample. Without
    /// it the amplifier draws its own.
    pub host_noise: bool,
    pub geometry_override: Option<GeometrySpec>,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            standard: VideoStandard::Ntsc,
            tube: TubeKind::Off,
            layout: CameraLayout::ThreeTube,
            iris_stops: 0.0,
            beam_ratio: BEAM_RATIO_DEFAULT,
            blooming: 0.0,
            processing: CameraProcessing::Studio,
            temperature_c: 25.0,
            cold_start_c: None,
            spectral: false,
            geometry: false,
            retention_step_s: 0.0,
            idle_s: 0.0,
            beam_off_s: 0.0,
            seed: 0,
            noise_enabled: true,
            host_noise: false,
            geometry_override: None,
        }
    }
}

impl CameraConfig {
    /// Construct from NTSC `CameraParams`.
    pub fn from_ntsc(params: &ntsc::camera::CameraParams) -> Self {
        Self {
            standard: VideoStandard::Ntsc,
            tube: params.tube,
            layout: params.layout.into(),
            iris_stops: params.iris_stops,
            beam_ratio: params.beam_ratio,
            blooming: params.blooming,
            processing: params.processing.into(),
            temperature_c: params.temperature_c,
            cold_start_c: params.cold_start_c,
            spectral: params.spectral,
            geometry: params.geometry,
            retention_step_s: 0.0,
            idle_s: params.idle_s,
            beam_off_s: params.beam_off_s,
            seed: 0,
            noise_enabled: true,
            host_noise: false,
            geometry_override: None,
        }
    }

    /// Construct from PAL `CameraParams`.
    pub fn from_pal(params: &pal::camera::CameraParams) -> Self {
        Self {
            standard: VideoStandard::Pal,
            tube: params.tube,
            layout: params.layout.into(),
            iris_stops: params.iris_stops,
            beam_ratio: params.beam_ratio,
            blooming: params.blooming,
            processing: params.processing.into(),
            temperature_c: params.temperature_c,
            cold_start_c: params.cold_start_c,
            spectral: params.spectral,
            geometry: params.geometry,
            retention_step_s: 0.0,
            idle_s: params.idle_s,
            beam_off_s: params.beam_off_s,
            seed: 0,
            noise_enabled: true,
            host_noise: false,
            geometry_override: None,
        }
    }

    /// Set deterministic head-amplifier noise seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Enable or disable head-amplifier stochastic noise injection.
    pub fn with_noise_enabled(mut self, enabled: bool) -> Self {
        self.noise_enabled = enabled;
        self
    }

    /// Take the head amplifier's noise from the host's generator instead of the amplifier's own.
    pub fn with_host_noise(mut self, enabled: bool) -> Self {
        self.host_noise = enabled;
        self
    }

    /// Override target held-charge integration step size in seconds (`0.0` = adaptive).
    pub fn with_retention_step_s(mut self, step_s: f64) -> Self {
        self.retention_step_s = step_s;
        self
    }

    /// Set camera pre-roll idle time with lens capped before frame 0, in seconds.
    pub fn with_idle_s(mut self, seconds: f64) -> Self {
        self.idle_s = seconds;
        self
    }

    /// Hold the scanning beam off for `seconds` after switch-on idle before restoring it.
    pub fn with_beam_off_s(mut self, seconds: f64) -> Self {
        self.beam_off_s = seconds;
        self
    }

    /// Override the geometry specification explicitly.
    pub fn with_geometry(mut self, geom: GeometrySpec) -> Self {
        self.geometry_override = Some(geom);
        self.geometry = geom != GeometrySpec::NONE;
        self
    }
}

/// Signal currents read from camera targets (`ACTIVE_H` rows x `[R, G, B]` x `ACTIVE_W`, nA).
#[derive(Clone, Debug, PartialEq)]
pub struct CameraTargetSignal {
    pub rows: Vec<[Vec<f32>; 3]>,
}

impl CameraTargetSignal {
    /// Convert into an NTSC `TargetSignal`.
    pub fn to_ntsc(&self) -> ntsc::camera::TargetSignal {
        ntsc::camera::TargetSignal { rows: self.rows.clone() }
    }

    /// Convert into a PAL `TargetSignal`.
    pub fn to_pal(&self) -> pal::camera::TargetSignal {
        pal::camera::TargetSignal { rows: self.rows.clone() }
    }
}

/// Gamma-corrected camera output video (`ACTIVE_H` rows x `[R, G, B]` x `ACTIVE_W`, 1.0 = white).
#[derive(Clone, Debug, PartialEq)]
pub struct CameraVideoOut {
    pub rows: Vec<[Vec<f32>; 3]>,
}

impl CameraVideoOut {
    /// Convert into an NTSC `CameraVideo`.
    pub fn to_ntsc(&self) -> ntsc::camera_processing::CameraVideo {
        ntsc::camera_processing::CameraVideo { rows: self.rows.clone() }
    }

    /// Convert into a PAL `CameraVideo`.
    pub fn to_pal(&self) -> pal::camera_processing::CameraVideo {
        pal::camera_processing::CameraVideo { rows: self.rows.clone() }
    }
}

/// Host copy of continuous baseband Y / Cu / Cv buffers.
#[derive(Clone, Debug, PartialEq)]
pub struct BasebandOut {
    pub y: Vec<f32>,
    pub cu: Vec<f32>,
    pub cv: Vec<f32>,
}

impl BasebandOut {
    /// Convert into an NTSC `Baseband`.
    pub fn to_ntsc(self) -> ntsc::video::Baseband {
        ntsc::video::Baseband { y: self.y, cu: self.cu, cv: self.cv }
    }

    /// Convert into a PAL `Baseband`.
    pub fn to_pal(self) -> pal::video::Baseband {
        pal::video::Baseband { y: self.y, cu: self.cu, cv: self.cv }
    }
}

/// Continuous baseband Y / Cu / Cv buffers kept resident in VRAM for [`crate::RecordKernel`].
pub struct BasebandGpu {
    pub y: wgpu::Buffer,
    pub cu: wgpu::Buffer,
    pub cv: wgpu::Buffer,
    len: usize,
    standard: VideoStandard,
}

impl BasebandGpu {
    /// Wrap pre-allocated VRAM `(y, cu, cv)` storage buffers sized for `standard`.
    pub(crate) fn from_buffers(
        y: wgpu::Buffer,
        cu: wgpu::Buffer,
        cv: wgpu::Buffer,
        standard: VideoStandard,
    ) -> Self {
        let len = standard.frame_bb();
        let min_bytes = (len * std::mem::size_of::<f32>()) as u64;
        assert!(y.size() >= min_bytes && cu.size() >= min_bytes && cv.size() >= min_bytes);
        Self { y, cu, cv, len, standard }
    }

    pub(crate) fn size_bytes(&self) -> u64 {
        self.y.size() + self.cu.size() + self.cv.size()
    }

    /// Allocate VRAM baseband buffers sized for `standard`.
    pub fn new(gpu: &Gpu, standard: VideoStandard) -> Self {
        let len = standard.frame_bb();
        Self {
            y: gpu.storage_f32(len, "cam_bb_y"),
            cu: gpu.storage_f32(len, "cam_bb_cu"),
            cv: gpu.storage_f32(len, "cam_bb_cv"),
            len,
            standard,
        }
    }

    /// Buffer handles `(y, cu, cv)` ready for `RecordKernel::encode`.
    pub fn buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer) {
        (&self.y, &self.cu, &self.cv)
    }

    /// Sample length (`FRAME_BB`) of each buffer.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `len() == 0`.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Television standard sizing these buffers.
    pub fn standard(&self) -> VideoStandard {
        self.standard
    }

    /// Download all three baseband planes to host.
    pub fn download(&self, gpu: &Gpu) -> BasebandOut {
        BasebandOut {
            y: gpu.download_f32(&self.y, self.len),
            cu: gpu.download_f32(&self.cu, self.len),
            cv: gpu.download_f32(&self.cv, self.len),
        }
    }
}

#[derive(Clone, Copy)]
struct StdConsts {
    active_w: usize,
    active_h: usize,
    active_start: usize,
    bb_per_line: usize,
    frame_bb: usize,
    field_first_line: [usize; 2],
    fh: f64,
    fs_bb: f64,
    frame_rate: f64,
    setup_ire: f32,
    video_span_ire: f32,
    dst_limit: u32,
}

impl StdConsts {
    fn from_standard(std: VideoStandard) -> Self {
        match std {
            VideoStandard::Ntsc => Self {
                active_w: ntsc::consts::ACTIVE_W,
                active_h: ntsc::consts::ACTIVE_H,
                active_start: ntsc::consts::ACTIVE_START,
                bb_per_line: ntsc::consts::BB_PER_LINE,
                frame_bb: ntsc::consts::FRAME_BB,
                field_first_line: ntsc::consts::FIELD_FIRST_LINE,
                fh: ntsc::consts::FH,
                fs_bb: ntsc::consts::FS_BB,
                frame_rate: ntsc::consts::FRAME_RATE,
                setup_ire: ntsc::consts::SETUP_IRE,
                video_span_ire: ntsc::consts::VIDEO_SPAN_IRE,
                dst_limit: ntsc::consts::FRAME_BB as u32,
            },
            VideoStandard::Pal => Self {
                active_w: pal::consts::ACTIVE_W,
                active_h: pal::consts::ACTIVE_H,
                active_start: pal::consts::ACTIVE_START,
                bb_per_line: pal::consts::BB_PER_LINE,
                frame_bb: pal::consts::FRAME_BB,
                field_first_line: pal::consts::FIELD_FIRST_LINE,
                fh: pal::consts::FH,
                fs_bb: pal::consts::FS_BB,
                frame_rate: pal::consts::FRAME_RATE,
                setup_ire: pal::consts::SETUP_IRE,
                video_span_ire: pal::consts::VIDEO_SPAN_IRE,
                dst_limit: PAL_CARRIES_PICTURE_LIMIT,
            },
        }
    }

    /// Rows the beam reads in a frame: the guard rows above, the picture, the guard rows below.
    fn scan_rows(self) -> usize {
        self.active_h + 2 * GUARD_ROWS
    }

    /// Frame row of scan row `e`; negative above the picture.
    fn scan_row(e: usize) -> isize {
        e as isize - GUARD_ROWS as isize
    }

    /// Frame line of scan row `e`. A guard row lies in the vertical blanking interval of its field:
    /// frame row `r` of field `r mod 2` is line `field_first_line[r mod 2] + floor(r / 2)`.
    fn scan_row_line(self, e: usize) -> isize {
        let r = Self::scan_row(e);
        self.field_first_line[r.rem_euclid(2) as usize] as isize + r.div_euclid(2)
    }

    fn picture_position_ph(self, r: usize, s: f64) -> (f64, f64) {
        self.scan_position_ph(r as isize, s)
    }

    /// `(x, y)` in PH from the picture centre of fractional sample `s` of frame row `r`, which lies
    /// outside the picture for a guard row.
    fn scan_position_ph(self, r: isize, s: f64) -> (f64, f64) {
        (
            ((s + 0.5) / self.active_w as f64 - 0.5) * TARGET_ASPECT,
            (r as f64 + 0.5) / self.active_h as f64 - 0.5,
        )
    }

    fn sample_pitch_lines(self) -> f64 {
        TARGET_ASPECT * self.active_h as f64 / self.active_w as f64
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TubeChannelGpu {
    p0: [f32; 4],
    p1: [f32; 4],
    p2: [f32; 4],
    p3: [f32; 4],
    p4: [f32; 4],
    p5: [f32; 4],
    p6: [f32; 4],
    p7: [f32; 4],
    p8: [f32; 4],
    p9: [f32; 4],
    p10: [u32; 4],
    p11: [u32; 4],
    p12: [u32; 4],
    p13: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniforms {
    dims: [u32; 4],
    bb_dims: [u32; 4],
    flags: [u32; 4],
    proc_flags: [u32; 4],
    bend_dims: [u32; 4],
    stripe_cfg: [u32; 4],
    timing_f: [f32; 4],
    timing2_f: [f32; 4],
    proc_f: [f32; 4],
    proc2_f: [f32; 4],
    proc3_f: [f32; 4],
    defl_f: [f32; 4],
    shade_f: [f32; 4],
    geom_extra_f: [f32; 4],
    black_ref_na: [f32; 4],
    black_na: [f32; 4],
    proc_peak_na: [f32; 4],
    proc_black_na: [f32; 4],
    stripe_floor: [f32; 4],
    stripe_white: [f32; 4],
    taking0: [f32; 4],
    taking1: [f32; 4],
    taking2: [f32; 4],
    matrix0: [f32; 4],
    matrix1: [f32; 4],
    matrix2: [f32; 4],
    channels: [TubeChannelGpu; 3],
    linear_light: [[f32; 4]; 64],
    band_taps: [[f32; 4]; 6],
    diff_taps: [[f32; 4]; 5],
    bp_taps: [[f32; 4]; 17],
    luma_lp_taps: [[f32; 4]; 7],
    colour_lp_taps: [[f32; 4]; 17],
    hilbert_taps: [[f32; 4]; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniforms {
    u0: [u32; 4],
    u1: [u32; 4],
    u2: [u32; 4],
    u3: [u32; 4],
    f0: [f32; 4],
    f1: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StepUniformGpu {
    su: [u32; 4],
    sf: [f32; 4],
    _pad: [u32; 56],
}

impl StepUniformGpu {
    fn new(su: [u32; 4], sf: [f32; 4]) -> Self {
        Self { su, sf, _pad: [0; 56] }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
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
    u10: [u32; 4],
    u11: [u32; 4],
    u12: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniformsF64 {
    dims: [u32; 4],
    bb_dims: [u32; 4],
    flags: [u32; 4],
    proc_flags: [u32; 4],
    bend_dims: [u32; 4],
    stripe_cfg: [u32; 4],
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
    black_ref_na: [[f64; 2]; 2],
    black_na: [[f64; 2]; 2],
    proc_peak_na: [[f64; 2]; 2],
    proc_black_na: [[f64; 2]; 2],
    stripe_floor: [[f64; 2]; 2],
    stripe_white: [[f64; 2]; 2],
    taking0: [[f64; 2]; 2],
    taking1: [[f64; 2]; 2],
    taking2: [[f64; 2]; 2],
    matrix0: [[f64; 2]; 2],
    matrix1: [[f64; 2]; 2],
    matrix2: [[f64; 2]; 2],
    channels: [TubeChannelF64; 3],
    linear_light: [[f64; 2]; 128],
    band_taps: [[f64; 2]; 11],
    diff_taps: [[f64; 2]; 10],
    bp_taps: [[f64; 2]; 33],
    luma_lp_taps: [[f64; 2]; 13],
    colour_lp_taps: [[f64; 2]; 33],
    hilbert_taps: [[f64; 2]; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniformsF64 {
    u0: [u32; 4],
    u1: [u32; 4],
    u2: [u32; 4],
    u3: [u32; 4],
    frame_t0_s: f64,
    noise_scale: f64,
    idle_dt_s: f64,
    dark_settle_s: f64,
    field_s: f64,
    _pad0: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StepUniformF64 {
    su: [u32; 4],
    sf0: f64,
    sf1: f64,
    sf2: f64,
    sf3: f64,
    _pad: [u32; 52],
}

impl StepUniformF64 {
    fn new(su: [u32; 4], sf: [f64; 4]) -> Self {
        Self { su, sf0: sf[0], sf1: sf[1], sf2: sf[2], sf3: sf[3], _pad: [0; 52] }
    }
}

const _: () = assert!(std::mem::size_of::<TubeChannelF64>() == 400);
const _: () = assert!(std::mem::size_of::<CameraUniformsF64>() == 6096);
const _: () = assert!(std::mem::size_of::<FrameUniformsF64>() == 112);
const _: () = assert!(std::mem::size_of::<StepUniformF64>() == STEP_SLOT_BYTES);
const _: () = assert!(std::mem::size_of::<StepUniformGpu>() == STEP_SLOT_BYTES);

enum CamUniformState {
    F32(Box<CameraUniforms>),
    F64(Box<CameraUniformsF64>),
}

impl CamUniformState {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::F32(u) => bytemuck::bytes_of(&**u),
            Self::F64(u) => bytemuck::bytes_of(&**u),
        }
    }

    fn active_slots(&self) -> u32 {
        match self {
            Self::F32(u) => u.dims[3],
            Self::F64(u) => u.dims[3],
        }
    }

    fn set_flare_coeffs(&mut self, fc: [f64; 3]) {
        match self {
            Self::F32(u) => {
                u.defl_f[2] = fc[0] as f32;
                u.defl_f[3] = fc[1] as f32;
                u.geom_extra_f[0] = fc[2] as f32;
            }
            Self::F64(u) => {
                u.flare_c0 = fc[0];
                u.flare_c1 = fc[1];
                u.flare_c2 = fc[2];
            }
        }
    }

    fn set_carrier_gain(&mut self, gain: f64) {
        match self {
            Self::F32(u) => u.proc3_f[3] = gain as f32,
            Self::F64(u) => u.carrier_gain = gain,
        }
    }

    fn set_stripe_alignment(&mut self, floor: [f64; 3], white: [f64; 3]) {
        match self {
            Self::F32(u) => {
                u.proc_black_na = [floor[0] as f32, floor[1] as f32, floor[2] as f32, 0.0];
                u.proc_peak_na = [white[0] as f32, white[1] as f32, white[2] as f32, 0.0];
                u.stripe_floor = u.proc_black_na;
                u.stripe_white = u.proc_peak_na;
            }
            Self::F64(u) => {
                u.proc_black_na = [[floor[0], floor[1]], [floor[2], 0.0]];
                u.proc_peak_na = [[white[0], white[1]], [white[2], 0.0]];
                u.stripe_floor = u.proc_black_na;
                u.stripe_white = u.proc_peak_na;
            }
        }
    }

    fn set_linear_light(&mut self, linear_light: &[f64]) {
        match self {
            Self::F32(u) => u.linear_light = pack_f32_arrays(linear_light),
            Self::F64(u) => u.linear_light = pack_f64_arrays(linear_light),
        }
    }
}

enum FrameUniformData {
    F32(FrameUniforms),
    F64(FrameUniformsF64),
}

impl FrameUniformData {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::F32(u) => bytemuck::bytes_of(u),
            Self::F64(u) => bytemuck::bytes_of(u),
        }
    }
}

enum StepVec {
    F32(Vec<StepUniformGpu>),
    F64(Vec<StepUniformF64>),
}

impl StepVec {
    fn new(use_f64: bool) -> Self {
        if use_f64 { Self::F64(Vec::new()) } else { Self::F32(Vec::new()) }
    }

    fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn clear(&mut self) {
        match self {
            Self::F32(v) => v.clear(),
            Self::F64(v) => v.clear(),
        }
    }

    fn push(&mut self, su: [u32; 4], sf: [f64; 4]) {
        match self {
            Self::F32(v) => v.push(StepUniformGpu::new(
                su,
                [sf[0] as f32, sf[1] as f32, sf[2] as f32, sf[3] as f32],
            )),
            Self::F64(v) => v.push(StepUniformF64::new(su, sf)),
        }
    }

    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::F32(v) => bytemuck::cast_slice(v),
            Self::F64(v) => bytemuck::cast_slice(v),
        }
    }
}

fn df_split(v: f64) -> [f32; 2] {
    let hi = v as f32;
    let lo = (v - hi as f64) as f32;
    [hi, lo]
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > 1e-12 * sum {
        term *= (x / (2.0 * k)).powi(2);
        sum += term;
        k += 1.0;
    }
    sum
}

fn analog_butter2_mag(band_hz: f64, f: f64) -> f64 {
    1.0 / (1.0 + (f / band_hz).powi(4)).sqrt()
}

type HeadAmpTaps = (
    f64,
    f64,
    [f64; BAND_FIR_TAPS],
    [f64; DIFF_HALF],
    f64,
    f64,
    f64,
    Option<f64>,
);

fn build_head_amp_taps(
    proc: CameraProcessing,
    fs_bb: f64,
    sigma_h_s: f64,
) -> HeadAmpTaps {
    let spec = match proc {
        CameraProcessing::Studio => ntsc::camera_processing::Processing::Studio.spec(),
        CameraProcessing::Consumer => ntsc::camera_processing::Processing::Consumer.spec(),
    };
    let s_fb_na2_hz = (4.0 * K_B * spec.head_amp.temp_k / spec.head_amp.r_f_ohm) * NA2_PER_A2;
    let s_u_nc2_hz = (4.0
        * K_B
        * spec.head_amp.temp_k
        * spec.head_amp.r_n_ohm
        * spec.head_amp.input_c_f
        * spec.head_amp.input_c_f)
        * NA2_PER_A2;
    let sigma_u_nc = (s_u_nc2_hz * 0.5 * fs_bb).sqrt();

    let half_grid = BAND_FIR_GRID / 2;
    let h_mag: Vec<f64> = (0..=half_grid)
        .map(|k| analog_butter2_mag(spec.head_amp.band_hz, k as f64 * fs_bb / BAND_FIR_GRID as f64))
        .collect();
    let half_taps = BAND_FIR_TAPS / 2;
    let i0_beta = bessel_i0(BAND_FIR_BETA);
    let mut band_taps = [0.0; BAND_FIR_TAPS];
    for (i, tap) in band_taps.iter_mut().enumerate() {
        let m = i as isize - half_taps as isize;
        let nyq_sign = if m & 1 == 0 { 1.0 } else { -1.0 };
        let mut sum = h_mag[0] + nyq_sign * h_mag[half_grid];
        let step = 2.0 * PI * m as f64 / BAND_FIR_GRID as f64;
        for (k, &hm) in h_mag.iter().enumerate().take(half_grid).skip(1) {
            sum += 2.0 * hm * (step * k as f64).cos();
        }
        let h_ideal = sum / BAND_FIR_GRID as f64;
        let r = m as f64 / half_taps as f64;
        let w = bessel_i0(BAND_FIR_BETA * (1.0 - r * r).max(0.0).sqrt()) / i0_beta;
        *tap = h_ideal * w;
    }
    let dc_gain: f64 = band_taps.iter().sum();
    for tap in &mut band_taps {
        *tap /= dc_gain;
    }

    let diff_taps = std::array::from_fn(|idx| {
        let k = idx + 1;
        let a = PI * k as f64 / DIFF_HALF as f64;
        let w = 0.42 + 0.5 * a.cos() + 0.08 * (2.0 * a).cos();
        let sign = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
        fs_bb * sign / k as f64 * w
    });

    let f_p = 1.0 / (2.0 * spec.aperture.delay_s);
    let spot = (-2.0 * PI * PI * sigma_h_s * sigma_h_s * f_p * f_p).exp();
    let amp = analog_butter2_mag(spec.head_amp.band_hz, f_p);
    let k_h = (1.0 / (spot * amp) - 1.0) / 2.0;

    let knee_slope = spec
        .knee_range
        .map(|r| (ntsc::camera_processing::gamma_inverse(WHITE_CLIP) - 1.0) / (r - 1.0));

    (
        s_fb_na2_hz,
        sigma_u_nc,
        band_taps,
        diff_taps,
        k_h,
        spec.aperture.delay_s * fs_bb,
        spec.aperture.vertical,
        knee_slope,
    )
}

fn gaussian_mag(f: f64, f_center: f64, half_width_hz: f64) -> f64 {
    let ratio = (f - f_center) / half_width_hz;
    (-0.5 * 2.0_f64.ln() * ratio * ratio).exp()
}

fn frequency_sampled_fir(
    taps_len: usize,
    grid: usize,
    beta: f64,
    fs_bb: f64,
    mag: impl Fn(f64) -> f64,
) -> Vec<f64> {
    let half_grid = grid / 2;
    let h_mag: Vec<f64> = (0..=half_grid)
        .map(|k| mag(k as f64 * fs_bb / grid as f64))
        .collect();
    let half_taps = taps_len / 2;
    let i0_beta = bessel_i0(beta);
    let mut taps = vec![0.0; taps_len];
    for (i, tap) in taps.iter_mut().enumerate() {
        let m = i as isize - half_taps as isize;
        let nyq_sign = if m & 1 == 0 { 1.0 } else { -1.0 };
        let mut sum = h_mag[0] + nyq_sign * h_mag[half_grid];
        let step = 2.0 * PI * m as f64 / grid as f64;
        for (k, &hm) in h_mag.iter().enumerate().take(half_grid).skip(1) {
            sum += 2.0 * hm * (step * k as f64).cos();
        }
        let h_ideal = sum / grid as f64;
        let r = m as f64 / half_taps as f64;
        let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0_beta;
        *tap = h_ideal * w;
    }
    taps
}

fn symmetric_gain(taps: &[f64], f: f64, fs_bb: f64) -> f64 {
    let half = (taps.len() / 2) as isize;
    let w = 2.0 * PI * f / fs_bb;
    taps.iter()
        .enumerate()
        .map(|(k, &t)| t * (w * (k as isize - half) as f64).cos())
        .sum()
}

fn antisymmetric_gain(taps: &[f64], f: f64, fs_bb: f64) -> f64 {
    let half = (taps.len() / 2) as isize;
    let w = 2.0 * PI * f / fs_bb;
    -taps
        .iter()
        .enumerate()
        .map(|(k, &t)| t * (w * (k as isize - half) as f64).sin())
        .sum::<f64>()
}

fn build_stripe_taps(fs_bb: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut luma_lp = frequency_sampled_fir(LUMA_LP_TAPS, STRIPE_FIR_GRID, GAUSS_FIR_BETA, fs_bb, |f| {
        gaussian_mag(f, 0.0, LUMA_BAND_HZ)
    });
    let dc_l: f64 = luma_lp.iter().sum();
    for t in &mut luma_lp {
        *t /= dc_l;
    }

    let mut colour_lp = frequency_sampled_fir(COLOUR_LP_TAPS, STRIPE_FIR_GRID, GAUSS_FIR_BETA, fs_bb, |f| {
        gaussian_mag(f, 0.0, COLOUR_BAND_HZ)
    });
    let dc_c: f64 = colour_lp.iter().sum();
    for t in &mut colour_lp {
        *t /= dc_c;
    }

    let mut bp = frequency_sampled_fir(BANDPASS_TAPS, STRIPE_FIR_GRID, GAUSS_FIR_BETA, fs_bb, |f| {
        gaussian_mag(f, STRIPE_CARRIER_HZ, CHROMA_HALF_WIDTH_HZ)
            + gaussian_mag(f, -STRIPE_CARRIER_HZ, CHROMA_HALF_WIDTH_HZ)
    });
    let dc_leak: f64 = bp.iter().sum();
    for (t, &lp) in bp.iter_mut().zip(colour_lp.iter()) {
        *t -= dc_leak * lp;
    }
    let carrier_mag = symmetric_gain(&bp, STRIPE_CARRIER_HZ, fs_bb);
    for t in &mut bp {
        *t /= carrier_mag;
    }

    let half = HILBERT_TAPS / 2;
    let i0_beta = bessel_i0(HILBERT_FIR_BETA);
    let mut hilbert = vec![0.0; HILBERT_TAPS];
    for (i, tap) in hilbert.iter_mut().enumerate() {
        let d = i as isize - half as isize;
        if d != 0 && d.unsigned_abs() % 2 == 1 {
            let h_ideal = -2.0 / (PI * d as f64);
            let r = d as f64 / half as f64;
            let w = bessel_i0(HILBERT_FIR_BETA * (1.0 - r * r).max(0.0).sqrt()) / i0_beta;
            *tap = h_ideal * w;
        }
    }
    let h_gain = antisymmetric_gain(&hilbert, STRIPE_CARRIER_HZ, fs_bb);
    for tap in &mut hilbert {
        *tap /= h_gain;
    }
    (luma_lp, colour_lp, bp, hilbert)
}

fn fft_1d(buf: &mut [(f64, f64)], inverse: bool) {
    let n = buf.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2;
    while len <= n {
        let half = len >> 1;
        let ang = sign * 2.0 * PI / len as f64;
        let wlen = (ang.cos(), ang.sin());
        for i in (0..n).step_by(len) {
            let mut w = (1.0, 0.0);
            for k in 0..half {
                let u = buf[i + k];
                let v = buf[i + k + half];
                let tv = (v.0 * w.0 - v.1 * w.1, v.0 * w.1 + v.1 * w.0);
                buf[i + k] = (u.0 + tv.0, u.1 + tv.1);
                buf[i + k + half] = (u.0 - tv.0, u.1 - tv.1);
                w = (w.0 * wlen.0 - w.1 * wlen.1, w.0 * wlen.1 + w.1 * wlen.0);
            }
        }
        len <<= 1;
    }
}

fn fft_2d_forward(buf: &mut [(f64, f64)]) {
    for row in buf.as_chunks_mut::<OPTICS_NX>().0 {
        fft_1d(row, false);
    }
    let mut col = vec![(0.0, 0.0); OPTICS_NY];
    for x in 0..OPTICS_NX {
        for y in 0..OPTICS_NY {
            col[y] = buf[y * OPTICS_NX + x];
        }
        fft_1d(&mut col, false);
        for y in 0..OPTICS_NY {
            buf[y * OPTICS_NX + x] = col[y];
        }
    }
}

fn build_kernel_fft(radial: impl Fn(f64) -> f64) -> Vec<[f64; 2]> {
    let dx_c = (2.0 * X_EDGE_PH) / OPTICS_CW as f64;
    let dy_c = 1.0 / OPTICS_CH as f64;
    let d0 = UNIT_SQUARE_MEAN_R * 0.5 * (dx_c + dy_c);
    let mut buf = vec![(0.0, 0.0); OPTICS_NX * OPTICS_NY];
    let max_dy = OPTICS_CH as isize - 1;
    let max_dx = OPTICS_CW as isize - 1;
    for dy in -max_dy..=max_dy {
        let iy = dy.rem_euclid(OPTICS_NY as isize) as usize;
        let py = dy as f64 * dy_c;
        for dx in -max_dx..=max_dx {
            let ix = dx.rem_euclid(OPTICS_NX as isize) as usize;
            let d = if dx == 0 && dy == 0 { d0 } else { (dx as f64 * dx_c).hypot(py) };
            buf[iy * OPTICS_NX + ix] = (radial(d), 0.0);
        }
    }
    fft_2d_forward(&mut buf);
    buf.into_iter().map(|(re, im)| [re, im]).collect()
}

fn halation_is_zero(h: &Halation) -> bool {
    h.reflectance <= 0.0 || h.target_height_mm <= 0.0 || h.faceplate_mm + h.disc_mm <= 0.0
}

#[derive(Clone, Copy)]
struct OpticsChannelPlan {
    veil_kernel_idx: Option<usize>,
    veil_frac: f64,
    hal_kernel_idx: Option<usize>,
    hal_share: f64,
}

struct OpticsGpuTables {
    channels: [OpticsChannelPlan; 3],
    kernels_flat: Vec<[f64; 2]>,
    any_active: bool,
}

impl OpticsGpuTables {
    fn from_geom(geom: &GeometrySpec, layout: CameraLayout) -> Self {
        let mut kernels_flat = Vec::new();
        let mut kernel_tags: Vec<(u8, [u64; 4], usize)> = Vec::new();
        let mut plans = [OpticsChannelPlan {
            veil_kernel_idx: None,
            veil_frac: 0.0,
            hal_kernel_idx: None,
            hal_share: 0.0,
        }; 3];
        let mut any_active = false;

        let active_slots: &[usize] = match layout {
            CameraLayout::ThreeTube => &[0, 1, 2],
            CameraLayout::Stripe => &[STRIPE_SLOT],
        };

        for &ch in active_slots {
            let v = geom.veil[ch];
            if v.fraction > 0.0 && v.scale_ph > 0.0 {
                let key = (0u8, [v.fraction.to_bits(), v.scale_ph.to_bits(), 0, 0]);
                let idx = if let Some(found) = kernel_tags.iter().find(|k| k.0 == key.0 && k.1 == key.1) {
                    found.2
                } else {
                    let k_idx = kernels_flat.len() / (OPTICS_NX * OPTICS_NY);
                    kernels_flat.extend(build_kernel_fft(|d| veil_kernel(&v, d)));
                    kernel_tags.push((key.0, key.1, k_idx));
                    k_idx
                };
                plans[ch].veil_kernel_idx = Some(idx);
                plans[ch].veil_frac = v.fraction;
                any_active = true;
            }
            let h = geom.halation[ch];
            let hs = halation_share(&h);
            if hs > 0.0 && !halation_is_zero(&h) {
                let key = (
                    1u8,
                    [
                        h.reflectance.to_bits(),
                        h.faceplate_mm.to_bits(),
                        h.disc_mm.to_bits(),
                        h.target_height_mm.to_bits(),
                    ],
                );
                let idx = if let Some(found) = kernel_tags.iter().find(|k| k.0 == key.0 && k.1 == key.1) {
                    found.2
                } else {
                    let k_idx = kernels_flat.len() / (OPTICS_NX * OPTICS_NY);
                    kernels_flat.extend(build_kernel_fft(|d| halation_kernel(&h, d)));
                    kernel_tags.push((key.0, key.1, k_idx));
                    k_idx
                };
                plans[ch].hal_kernel_idx = Some(idx);
                plans[ch].hal_share = hs;
                any_active = true;
            }
        }
        if kernels_flat.is_empty() {
            kernels_flat.push([0.0, 0.0]);
        }
        Self { channels: plans, kernels_flat, any_active }
    }
}

fn displacement_deriv_x(g: &GeometrySpec, ch: usize, x: f64, y: f64) -> f64 {
    let (k, p) = (g.deflection.linearity, g.deflection.pincushion);
    let (s, q) = (g.registration[ch].size, g.registration[ch].pincushion);
    k * x / X_EDGE_PH + (p + q) * (3.0 * x * x + y * y) + s
}

fn act_flyback_range_at(c_r: f64, pad_y: usize, h_sub_tgt: usize, h_act: f64) -> (usize, usize) {
    let lo = (((c_r - h_act) * SUB_ROWS as f64 - 0.5).floor() as isize + pad_y as isize).max(0) as usize;
    let hi = (((c_r + h_act) * SUB_ROWS as f64 - 0.5).ceil() as isize + pad_y as isize)
        .min((h_sub_tgt - 1) as isize);
    if hi < lo as isize {
        return (0, 0);
    }
    let mut start = None;
    let mut end = 0;
    for ks in lo..=hi as usize {
        let k_signed = ks as isize - pad_y as isize;
        let y_k = (k_signed as f64 + 0.5) / SUB_ROWS as f64;
        if (y_k - c_r).abs() <= h_act {
            if start.is_none() {
                start = Some(ks);
            }
            end = ks + 1;
        }
    }
    match start {
        Some(s) => (s, end),
        None => (0, 0),
    }
}

type UniformRowWeights = (usize, Vec<f64>, (usize, usize));

fn build_uniform_weights(std: StdConsts, sigma_v: f64) -> Vec<UniformRowWeights> {
    let n_scan = std.scan_rows();
    let n_sub = SUB_ROWS * n_scan;
    let pad = GUARD_SUB as isize;
    let cutoff = 3.0 * sigma_v;
    let h_act = ACT_SPAN_PH * std.active_h as f64 / 2.0;
    let mut raw: Vec<(usize, Vec<f64>)> = Vec::with_capacity(n_scan);
    let mut s_k = vec![0.0; n_sub];
    for e in 0..n_scan {
        let c_r = StdConsts::scan_row(e) as f64 + 0.5;
        let k_min = ((((c_r - cutoff) * SUB_ROWS as f64 - 0.5).ceil() as isize) + pad).max(0) as usize;
        let k_max = ((((c_r + cutoff) * SUB_ROWS as f64 - 0.5).floor() as isize) + pad)
            .min((n_sub - 1) as isize);
        if k_max < k_min as isize {
            raw.push((0, Vec::new()));
            continue;
        }
        let k_max = k_max as usize;
        let mut gs = Vec::with_capacity(k_max - k_min + 1);
        for (k, sk) in s_k.iter_mut().enumerate().take(k_max + 1).skip(k_min) {
            let y_k = ((k as isize - pad) as f64 + 0.5) / SUB_ROWS as f64;
            let d = (y_k - c_r) / sigma_v;
            let g = (-0.5 * d * d).exp();
            *sk += g;
            gs.push(g);
        }
        raw.push((k_min, gs));
    }
    raw.into_iter()
        .enumerate()
        .map(|(e, (k_start, gs))| {
            let shares = gs
                .into_iter()
                .enumerate()
                .map(|(j, g)| g / s_k[k_start + j])
                .collect();
            let fb = act_flyback_range_at(StdConsts::scan_row(e) as f64 + 0.5, GUARD_SUB, n_sub, h_act);
            (k_start, shares, fb)
        })
        .collect()
}

/// Whether frame row `r` carries the ACT flyback before its pass. The first picture lines of an ACT
/// tube see no flyback before them, so the flyback runs on the picture lines only.
fn act_flyback_row(std: StdConsts, r: isize) -> bool {
    (0..std.active_h as isize).contains(&r)
}

fn integrate_dark_traps(traps: &[Trap], j_light: f64, dt: f64, st: &mut [f64; 4]) -> (f64, f64) {
    let mut trap_dn = 0.0;
    let mut trap_dn_half = 0.0;
    for (p, trap) in traps.iter().enumerate() {
        if trap.capture > 0.0 {
            let b = trap.capture * j_light / trap.capacity_nas + 1.0 / trap.release_s;
            let n_inf = trap.capture * j_light / b;
            let n_0 = st[p];
            let e_half = (-0.5 * b * dt).exp();
            trap_dn_half += (n_inf - n_0) * (1.0 - e_half);
            let n_1 = n_inf + (n_0 - n_inf) * (e_half * e_half);
            trap_dn += n_1 - n_0;
            st[p] = n_1;
        }
    }
    (trap_dn, trap_dn_half)
}

fn held_midpoint(
    ch: &TubeChannel,
    q: f64,
    h_0: f64,
    j: f64,
    d: f64,
    trap_dn_half: f64,
    ds: f64,
) -> f64 {
    let col = &ch.collection;
    if j == 0.0 {
        return h_0 * (-ds / col.release_s).exp();
    }
    let eta_0 = col.efficiency(ch.layer_voltage_v(q));
    let a_0 = (1.0 - eta_0) * j;
    let beta_0 = a_0 / col.capacity_nas + 1.0 / col.release_s;
    let h_inf_0 = a_0 / beta_0;
    let h_half = h_inf_0 + (h_0 - h_inf_0) * (-0.5 * beta_0 * ds).exp();
    let q_half = (q + (j + d) * (0.5 * ds) - trap_dn_half - (h_half - h_0)).min(ch.plate_nas);
    let eta = col.efficiency(ch.layer_voltage_v(q_half));
    let a = (1.0 - eta) * j;
    let beta = a / col.capacity_nas + 1.0 / col.release_s;
    let h_inf = a / beta;
    h_inf + (h_0 - h_inf) * (-beta * ds).exp()
}

fn integrate_dark_sub_row(
    ch: &TubeChannel,
    t_now: f64,
    q: &mut f64,
    t_prev_ref: &mut f64,
    st: &mut [f64; 4],
    field_s: f64,
) -> f64 {
    let t_prev = *t_prev_ref;
    if t_now <= t_prev {
        return *q;
    }
    let bias_na = ch.bias_na;
    let plate_nas = ch.plate_nas;

    if ch.collection.is_full() && ch.burn.rate_per_s <= 0.0 && ch.cold_offset_c == 0.0 {
        let dark_plus_bias = ch.dark_na + ch.bias_na;
        let mut t0 = t_prev;
        let mut m = (t0 / field_s).floor() as i64;
        let mut trap_dn = 0.0;
        while t0 < t_now {
            let t_end = ((m + 1) as f64 * field_s).min(t_now);
            let dt_piece = t_end - t0;
            if dt_piece > 0.0 {
                let (dn, _) = integrate_dark_traps(&ch.traps, bias_na, dt_piece, st);
                trap_dn += dn;
            }
            t0 = t_end;
            m += 1;
        }
        let before = (*q + dark_plus_bias * (t_now - t_prev) - trap_dn).min(plate_nas);
        *q = before;
        *t_prev_ref = t_now;
        return before;
    }

    let has_traps = ch.traps.iter().any(|t| t.capture > 0.0);
    let has_collection = !ch.collection.is_full();
    let has_burn = ch.burn.rate_per_s > 0.0;
    let c_nas_per_v = ch.capacitance_f * 1.0e9;
    let q_knee = if has_collection {
        c_nas_per_v * (ch.target_voltage_v - ch.collection.knee_v)
    } else {
        f64::INFINITY
    };

    let mut q_cur = *q;
    let mut t0 = t_prev;
    let mut m = (t0 / field_s).floor() as i64;
    while t0 < t_now {
        let t_end = ((m + 1) as f64 * field_s).min(t_now);
        let dt_piece = t_end - t0;
        if dt_piece > 0.0 {
            let t_mid = 0.5 * (t0 + t_end);
            let s_est = if has_burn { 1.0 - st[3] } else { 1.0 };
            let j_est = bias_na * s_est;
            let dark_est =
                ch.dark_na_at(t_mid) * if has_burn { 1.0 + ch.burn.dark_gain * st[3] } else { 1.0 };
            let n_sub = if ch.retention_step_s > 0.0 {
                (dt_piece / ch.retention_step_s).ceil().max(1.0) as usize
            } else if has_collection
                && (st[2] > 0.0 || q_cur + (j_est + dark_est) * dt_piece > q_knee)
            {
                let per_swing = ((j_est + dark_est) * dt_piece / (c_nas_per_v * HELD_STEP_V)).ceil();
                let grid = (dt_piece / RETENTION_STEP_S).ceil();
                per_swing.min(grid).max(1.0) as usize
            } else {
                1
            };
            let ds = dt_piece / n_sub as f64;
            for sub in 0..n_sub {
                let t_sub_mid = t0 + (sub as f64 + 0.5) * ds;
                let (s, dark_burn) = if has_burn {
                    let b_0 = st[3];
                    let b_1 = b_0 * (-ds / ch.burn.recovery_s).exp();
                    st[3] = b_1;
                    let b_m = 0.5 * (b_0 + b_1);
                    (1.0 - b_m, 1.0 + ch.burn.dark_gain * b_m)
                } else {
                    (1.0, 1.0)
                };
                let j_light = bias_na * s;
                let dark_na = ch.dark_na_at(t_sub_mid) * dark_burn;
                let (trap_dn, trap_dn_half) = if has_traps {
                    integrate_dark_traps(&ch.traps, j_light, ds, st)
                } else {
                    (0.0, 0.0)
                };
                let held_dn = if has_collection {
                    let h_0 = st[2];
                    let h_1 = held_midpoint(ch, q_cur, h_0, j_light, dark_na, trap_dn_half, ds);
                    st[2] = h_1;
                    h_1 - h_0
                } else {
                    0.0
                };
                q_cur = (q_cur + j_light * ds - trap_dn - held_dn + dark_na * ds).min(plate_nas);
            }
        }
        t0 = t_end;
        m += 1;
    }
    *q = q_cur;
    *t_prev_ref = t_now;
    q_cur
}

fn dbc_dark_beam(ch: &TubeChannel, dbc: Dbc, q_band: &[f64], shares: &[f64], frame_s: f64) -> f64 {
    let k_nas = ch.k_nas;
    let denom = SUB_ROWS as f64 * frame_s;
    let head = dbc.headroom * ch.beam_na;
    let g = |beam_i: f64| -> f64 {
        let mut landed = 0.0;
        let b_frame = beam_i * frame_s;
        for (&q_k, &share) in q_band.iter().zip(shares.iter()) {
            landed += q_k - scan(b_frame * share, k_nas, q_k);
        }
        beam_i - head - landed / denom
    };
    let mut lo = ch.beam_na;
    if g(lo) >= 0.0 {
        return lo;
    }
    let mut hi = (dbc.max_ratio * ch.peak_signal_na).max(lo);
    if g(hi) <= 0.0 {
        return hi;
    }
    while hi - lo > DBC_TOLERANCE_NA {
        let mid = 0.5 * (lo + hi);
        if g(mid) >= 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

// Pre-settle a single reference column on host: 1D column scan is strictly serial (~145k steps)
// and faster in f64 on CPU than running a 1-lane GPU loop, while `init_from_settled` fans it out in VRAM.
fn settle_dark_column(
    std: StdConsts,
    ch: &TubeChannel,
    uw: &[UniformRowWeights],
) -> (Vec<[f64; 6]>, f64) {
    let n_scan = std.scan_rows();
    let n_sub = SUB_ROWS * n_scan;
    let frame_s = 1.0 / std.frame_rate;
    let field_s = 0.5 * frame_s;
    let k_nas = ch.k_nas;
    let b_fb = ntsc::camera::act_flyback_nas();
    let q_act = ch.act_level_nas();
    let x_mid = std.active_w / 2;
    let s_time = (std.active_start as f64 + x_mid as f64) / std.fs_bb;

    let mut q = vec![0.0f64; n_sub];
    let mut last_t = vec![-DARK_SETTLE_S; n_sub];
    let mut state = vec![[0.0f64; 4]; n_sub];
    let mut raw = vec![0.0f64; n_scan];

    let settle_frames = (DARK_SETTLE_S * std.frame_rate).ceil() as i64;
    let pad = if ch.bending > 0.0 {
        (BEND_RADIUS_MAX_LINES * SUB_ROWS as f64).ceil() as usize
    } else {
        0
    };
    for frame in -settle_frames..0 {
        let f_t0 = frame as f64 / std.frame_rate;
        for field in 0..2 {
            // scan row `e` belongs to field `e mod 2`, since `GUARD_ROWS` is even
            for e in (field..n_scan).step_by(2) {
                let (k_start, shares, fb_range) = &uw[e];
                if shares.is_empty() {
                    raw[e] = 0.0;
                    continue;
                }
                let t_fb = f_t0 + std.scan_row_line(e) as f64 / std.fh;
                if ch.act && act_flyback_row(std, StdConsts::scan_row(e)) {
                    for k in fb_range.0..fb_range.1 {
                        let q_fb = integrate_dark_sub_row(
                            ch, t_fb, &mut q[k], &mut last_t[k], &mut state[k], field_s,
                        );
                        if q_fb > q_act {
                            q[k] = q_act + scan(b_fb, k_nas, q_fb - q_act);
                        }
                    }
                }
                let t_now = t_fb + s_time;
                let k_end = k_start + shares.len();
                let int_start = k_start.saturating_sub(pad);
                let int_end = (k_end + pad).min(n_sub);
                for k in int_start..int_end {
                    integrate_dark_sub_row(
                        ch, t_now, &mut q[k], &mut last_t[k], &mut state[k], field_s,
                    );
                }
                let i_b = match ch.dbc {
                    Some(dbc) => dbc_dark_beam(ch, dbc, &q[*k_start..k_end], shares, frame_s),
                    None => ch.beam_na,
                };
                let b_frame = i_b * frame_s;
                let mut landed_sum = 0.0;
                for (j, &share) in shares.iter().enumerate() {
                    let k = k_start + j;
                    let before = q[k];
                    let after = scan(b_frame * share, k_nas, before);
                    landed_sum += before - after;
                    q[k] = after;
                }
                raw[e] = landed_sum / (SUB_ROWS as f64 * frame_s);
            }
        }
    }

    let settled: Vec<[f64; 6]> = (0..n_sub)
        .map(|k| [q[k], last_t[k], state[k][0], state[k][1], state[k][2], state[k][3]])
        .collect();
    // black is set on the capped camera from the bulk of the waveform: the centre half of the
    // picture rows
    let picture = &raw[GUARD_ROWS..GUARD_ROWS + std.active_h];
    let centre = &picture[std.active_h / 4..3 * std.active_h / 4];
    let dark_mean = centre.iter().sum::<f64>() / centre.len() as f64;
    (settled, dark_mean)
}

fn solve_landing_sample(
    std: StdConsts,
    geom: &GeometrySpec,
    ch_idx: usize,
    y_r: f64,
    x_target_ph: f64,
    s_guess: f64,
) -> f64 {
    let mut s = s_guess;
    let samples_per_ph = std.active_w as f64 / TARGET_ASPECT;
    for _ in 0..16 {
        let x_s = ((s + 0.5) / std.active_w as f64 - 0.5) * TARGET_ASPECT;
        let (dx, _) = displacement_ph(geom, ch_idx, x_s, y_r);
        let err_samples = (x_s + dx - x_target_ph) * samples_per_ph;
        if err_samples.abs() < 1e-10 {
            break;
        }
        let deriv = (1.0 + displacement_deriv_x(geom, ch_idx, x_s, y_r)).max(0.1);
        s -= err_samples / deriv;
    }
    s
}

type ColRowSpan = (usize, usize, usize, (usize, usize), f64);

struct GeomScanCpu {
    pad_x: usize,
    pad_y: usize,
    w_tgt: usize,
    h_sub_tgt: usize,
    // Per column jx: Vec<(k_start, share_start, share_len, fb_range, s_sample)>
    col_spans: Vec<Vec<ColRowSpan>>,
    shares: Vec<f64>,
    row_bounds: Vec<[u32; 4]>,
}

fn build_geom_scan(std: StdConsts, ch_idx: usize, ch: &TubeChannel, geom: &GeometrySpec) -> GeomScanCpu {
    let mut max_dx = 0.0f64;
    let mut max_dy = 0.0f64;
    let mut max_f = 1.0f64;
    for iy in 0..=16 {
        let y = -0.6 + 1.2 * (iy as f64 / 16.0);
        for ix in 0..=16 {
            let x = -1.2 * X_EDGE_PH + 2.4 * X_EDGE_PH * (ix as f64 / 16.0);
            let (dx, dy) = displacement_ph(geom, ch_idx, x, y);
            max_dx = max_dx.max(dx.abs());
            max_dy = max_dy.max(dy.abs());
            max_f = max_f.max(focus_factor(geom.corner_focus[ch_idx], x, y));
        }
    }
    let pad_x = (max_dx * 1.25 * std.active_w as f64 / TARGET_ASPECT).ceil() as usize
        + (4.0 * ch.sigma_h_s * std.fs_bb * max_f).ceil() as usize
        + 4;
    // the guard lines, then the unscanned border the deflection and the beam reach into
    let pad_y_lines = GUARD_ROWS
        + (max_dy * 1.25 * std.active_h as f64).ceil() as usize
        + (3.0 * ch.sigma_v_lines * max_f).ceil() as usize
        + 2;
    let pad_y = pad_y_lines * SUB_ROWS;
    let w_tgt = std.active_w + 2 * pad_x;
    let h_sub_tgt = SUB_ROWS * std.active_h + 2 * pad_y;
    let h_act = ACT_SPAN_PH * std.active_h as f64 / 2.0;
    let focus = geom.corner_focus[ch_idx];
    let bend_pad = (BEND_RADIUS_MAX_LINES * SUB_ROWS as f64).ceil() as usize;
    let col_extra = bend_pad + 2;

    let mut all_shares = Vec::<f64>::new();
    let mut col_spans = Vec::with_capacity(w_tgt);

    for jx in 0..w_tgt {
        let j_signed = jx as isize - pad_x as isize;
        let x_target_ph = ((j_signed as f64 + 0.5) / std.active_w as f64 - 0.5) * TARGET_ASPECT;
        let mut s_k = vec![0.0f64; h_sub_tgt];
        let mut col_rows = Vec::with_capacity(std.scan_rows());
        let col_share_base = all_shares.len();
        let mut col_raw_shares = Vec::<f64>::new();
        let mut s_guess = j_signed as f64;

        for e in 0..std.scan_rows() {
            let r = StdConsts::scan_row(e);
            let y_r = (r as f64 + 0.5) / std.active_h as f64 - 0.5;
            let s_sample = solve_landing_sample(std, geom, ch_idx, y_r, x_target_ph, s_guess);
            s_guess = s_sample;
            let (x_s, _) = std.scan_position_ph(r, s_sample);
            let (_, dy) = displacement_ph(geom, ch_idx, x_s, y_r);
            let c_rj = (r as f64 + 0.5) + dy * std.active_h as f64;
            let f = focus_factor(focus, x_s, y_r);
            let sigma_v = ch.sigma_v_lines * f;
            let fb_range = act_flyback_range_at(c_rj, pad_y, h_sub_tgt, h_act);
            if sigma_v <= 0.0 {
                let cur = col_share_base + col_raw_shares.len();
                col_rows.push((0, cur, 0, fb_range, s_sample));
                continue;
            }
            let cutoff = 3.0 * sigma_v;
            let k_min = (((c_rj - cutoff) * SUB_ROWS as f64 - 0.5).ceil() as isize + pad_y as isize)
                .max(0) as usize;
            let k_max = (((c_rj + cutoff) * SUB_ROWS as f64 - 0.5).floor() as isize + pad_y as isize)
                .min(h_sub_tgt as isize - 1);
            if k_max < k_min as isize {
                let cur = col_share_base + col_raw_shares.len();
                col_rows.push((0, cur, 0, fb_range, s_sample));
                continue;
            }
            let k_max = k_max as usize;
            let share_start = col_share_base + col_raw_shares.len();
            for (ks, sk) in s_k.iter_mut().enumerate().take(k_max + 1).skip(k_min) {
                let k_signed = ks as isize - pad_y as isize;
                let y_k = (k_signed as f64 + 0.5) / SUB_ROWS as f64;
                let d = (y_k - c_rj) / sigma_v;
                let g = (-0.5 * d * d).exp();
                *sk += g;
                col_raw_shares.push(g);
            }
            let len = k_max - k_min + 1;
            col_rows.push((k_min, share_start, len, fb_range, s_sample));
        }

        for &(k_start, share_start, len, _, _) in &col_rows {
            let rel = share_start - col_share_base;
            for off in 0..len {
                all_shares.push(col_raw_shares[rel + off] / s_k[k_start + off]);
            }
        }
        col_spans.push(col_rows);
    }

    let mut row_bounds = Vec::with_capacity(std.scan_rows());
    for e in 0..std.scan_rows() {
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        let mut mb = 0usize;
        for col in &col_spans {
            let (k_start, _, len, _, _) = col[e];
            if len > 0 {
                lo = lo.min(k_start.saturating_sub(col_extra));
                hi = hi.max((k_start + len + col_extra).min(h_sub_tgt));
                mb = mb.max(len);
            }
        }
        if mb == 0 {
            row_bounds.push([0, 0, 0, col_extra as u32]);
        } else {
            row_bounds.push([lo as u32, hi as u32, mb as u32, col_extra as u32]);
        }
    }

    GeomScanCpu { pad_x, pad_y, w_tgt, h_sub_tgt, col_spans, shares: all_shares, row_bounds }
}

fn channel_flags(ch: &TubeChannel) -> u32 {
    let mut f = 0u32;
    if ch.act {
        f |= CH_FLAG_ACT;
    }
    if ch.dbc.is_some() {
        f |= CH_FLAG_DBC;
    }
    if ch.traps.iter().any(|t| t.capture > 0.0) {
        f |= CH_FLAG_TRAPS;
    }
    if !ch.collection.is_full() {
        f |= CH_FLAG_COLLECTION;
    }
    if ch.burn.rate_per_s > 0.0 {
        f |= CH_FLAG_BURN;
    }
    if ch.cold_offset_c != 0.0 && ch.dark_doubling_c.is_finite() {
        f |= CH_FLAG_WARM_UP;
    }
    if ch.linearise {
        f |= CH_FLAG_LINEARISE;
    }
    if (f & (CH_FLAG_TRAPS | CH_FLAG_COLLECTION | CH_FLAG_BURN)) != 0 {
        f |= CH_FLAG_NEEDS_STATE;
    }
    f
}

fn zero_mask_for_device(device: &wgpu::Device) -> u32 {
    // Mesa NIR can contract two_sum differences into FMA unless runtime-masked; XOR 0 is always 0
    // on runtime uniforms. Use 0 (a uniform read already inhibits compile-time FMA propagation).
    let _ = device;
    0
}

fn uniform_bgl_entry(binding: u32, has_dynamic_offset: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_bgl_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn create_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    bgl: &wgpu::BindGroupLayout,
    entry: &str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn pack_f32_arrays<const VECS: usize>(src: &[f64]) -> [[f32; 4]; VECS] {
    let mut out = [[0.0f32; 4]; VECS];
    for (i, &val) in src.iter().enumerate() {
        out[i >> 2][i & 3] = val as f32;
    }
    out
}

fn pack_f64_arrays<const VECS: usize>(src: &[f64]) -> [[f64; 2]; VECS] {
    let mut out = [[0.0f64; 2]; VECS];
    for (i, &val) in src.iter().enumerate() {
        out[i >> 1][i & 1] = val;
    }
    out
}

fn m3_to_vec4s(m: [[f64; 3]; 3]) -> [[f32; 4]; 3] {
    [
        [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32, 0.0],
        [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32, 0.0],
        [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32, 0.0],
    ]
}

fn m3_row_f64s(row: [f64; 3]) -> [[f64; 2]; 2] {
    [[row[0], row[1]], [row[2], 0.0]]
}

fn pack_rgb_u8_to_u32(rgb: &[u8]) -> Vec<u32> {
    let n_words = rgb.len().div_ceil(4);
    let mut out = vec![0u32; n_words];
    for (i, chunk) in rgb.chunks(4).enumerate() {
        let mut w = 0u32;
        for (k, &b) in chunk.iter().enumerate() {
            w |= (b as u32) << (k * 8);
        }
        out[i] = w;
    }
    out
}

/// Words of the host's head-amplifier noise kept for one channel of a scan row: the `w + 2 * DIFF_HALF`
/// draws of the charge noise, then one draw per sample for the white current noise.
fn host_noise_row_len(w: usize) -> usize {
    2 * w + 2 * DIFF_HALF
}

/// Fills `out`, the host's head-amplifier noise for the scan rows from `first_row` on, with the draws of
/// frame `n` for the channels `channels`. Each scan row holds three channels of `host_noise_row_len(w)`
/// words, in channel order; the channels the camera does not read stay zero.
fn fill_host_noise(
    standard: VideoStandard,
    seed: u64,
    n: i64,
    w: usize,
    first_row: usize,
    channels: &[usize],
    out: &mut [f32],
) {
    let row_len = host_noise_row_len(w);
    for (i, scan_row) in out.chunks_mut(3 * row_len).enumerate() {
        let e = first_row + i;
        for &ch in channels {
            let (charge, white) = match standard {
                VideoStandard::Ntsc => ntsc::camera_processing::scan_row_noise(seed, n, e, ch, w),
                VideoStandard::Pal => pal::camera_processing::scan_row_noise(seed, n, e, ch, w),
            };
            assert_eq!(charge.len() + white.len(), row_len, "the host's draw count per row");
            let dst = &mut scan_row[ch * row_len..(ch + 1) * row_len];
            dst[..charge.len()].copy_from_slice(&charge);
            dst[charge.len()..].copy_from_slice(&white);
        }
    }
}

/// GPU pickup-tube camera stage supporting Three-Tube and Stripe layouts,
/// NTSC and PAL standards, optics/geometry distortion, head/processing electronics,
/// and direct continuous VRAM [`BasebandGpu`] output.
pub struct CameraTubeGpu {
    std: StdConsts,
    use_shader_f64: bool,
    layout: CameraLayout,
    taking: [[f64; 3]; 3],
    colour_mat: [[f64; 3]; 3],
    geom: GeometrySpec,
    optics_tables: OpticsGpuTables,
    chunk_target_scan: bool,
    has_bending: bool,
    do_flare: bool,
    channels: [TubeChannel; 3],
    black: [f64; 3],
    alignment: Option<CameraStripeAlignment>,
    iris_stops: f64,
    beam_on: bool,
    beam_on_at: Option<i64>,
    noise_enabled: bool,
    // Seed of the head amplifier's noise, and whether its draws are the host's.
    seed: u64,
    host_noise: bool,
    frame: i64,
    prev_slot: usize,
    has_prev_f1: bool,
    w_tgt: [usize; 3],
    max_band: u32,
    max_int_len: u32,

    // Cached host copy of CameraUniforms for lightweight updates (iris, black, alignment).
    cam_u: CamUniformState,
    cam_u_buf: wgpu::Buffer,
    frame_u_buf: wgpu::Buffer,
    step_u_buf: wgpu::Buffer,

    // Device buffers.
    rgb_f0_buf: wgpu::Buffer,
    rgb_f1_buf: wgpu::Buffer,
    planes_buf: wgpu::Buffer,
    _fft_buf: wgpu::Buffer,
    _optics_kernels_buf: wgpu::Buffer,
    photo_bufs: [wgpu::Buffer; 3],
    _q_buf: wgpu::Buffer,
    _t_buf: wgpu::Buffer,
    _state_buf: wgpu::Buffer,
    _raw_cols_buf: wgpu::Buffer,
    _scan_table_buf: wgpu::Buffer,
    sig_buf: wgpu::Buffer,
    _stripe_c0_buf: wgpu::Buffer,
    _stripe_y_buf: wgpu::Buffer,
    gamma_buf: wgpu::Buffer,
    video_out_buf: wgpu::Buffer,
    _bend_col_buf: wgpu::Buffer,
    _bend_captors_buf: wgpu::Buffer,
    _bend_landed_buf: wgpu::Buffer,
    _bend_row_bounds_buf: wgpu::Buffer,
    proc_scratch_buf: wgpu::Buffer,
    _settled_buf: wgpu::Buffer,
    // The host's head-amplifier noise of the scan rows last uploaded (a few words without host noise).
    host_noise_buf: wgpu::Buffer,

    // Scratch baseband destination used for standalone read/video/baseband calls, plus sync template.
    bb_template_y: wgpu::Buffer,
    bb_template_cu: wgpu::Buffer,
    bb_template_cv: wgpu::Buffer,
    _internal_bb: BasebandGpu,

    // Bind groups.
    optics_f0_bg: [wgpu::BindGroup; 3],
    optics_f1_bg: [wgpu::BindGroup; 3],
    settle_idle_bg: wgpu::BindGroup,
    scan_bgs: Vec<wgpu::BindGroup>,      // 3 prev * 2 same_f0_f1
    bend_prep_bgs: Vec<wgpu::BindGroup>, // 3 prev * 2 same_f0_f1
    bend_step_bg: wgpu::BindGroup,
    post_bg: wgpu::BindGroup,
    encode_internal_bg: wgpu::BindGroup,
    encode_bgl: wgpu::BindGroupLayout,

    // Pipelines.
    p_frame_to_linear: wgpu::ComputePipeline,
    p_optics_splat: wgpu::ComputePipeline,
    p_optics_fft_rows: wgpu::ComputePipeline,
    p_optics_fft_cols: wgpu::ComputePipeline,
    p_optics_mul_kernel: wgpu::ComputePipeline,
    p_optics_mix: wgpu::ComputePipeline,
    p_three_tube_planes_to_photo: wgpu::ComputePipeline,
    p_stripe_planes_to_light: wgpu::ComputePipeline,
    p_stripe_light_to_photo: wgpu::ComputePipeline,
    p_init_from_settled: wgpu::ComputePipeline,
    p_idle_beam_on: wgpu::ComputePipeline,
    p_idle_beam_off: wgpu::ComputePipeline,
    p_scan_no_bend: wgpu::ComputePipeline,
    p_bend_prepare_row: wgpu::ComputePipeline,
    p_bend_capture_row: wgpu::ComputePipeline,
    p_bend_land_row: wgpu::ComputePipeline,
    p_bend_share_row: wgpu::ComputePipeline,
    p_convolve_horizontal_spot: wgpu::ComputePipeline,
    p_head_amp_amplify: wgpu::ComputePipeline,
    p_stripe_decode_pass1: wgpu::ComputePipeline,
    p_stripe_decode_pass2: wgpu::ComputePipeline,
    p_stripe_centre_mean_eval: wgpu::ComputePipeline,
    p_stripe_apply_alignment: wgpu::ComputePipeline,
    p_proc_flare_reduce_pass1: wgpu::ComputePipeline,
    p_proc_flare_reduce_pass2: wgpu::ComputePipeline,
    p_proc_gamma_pass: wgpu::ComputePipeline,
    p_proc_aperture_and_encode: wgpu::ComputePipeline,
}

impl CameraTubeGpu {
    /// Build a GPU camera stage from `config`, returning `Ok(None)` when `config.tube == TubeKind::Off`.
    pub fn new(gpu: &Gpu, config: &CameraConfig) -> Result<Option<Self>, GpuError> {
        let Some(mut channels) = config.tube.channels_at(config.beam_ratio, config.temperature_c) else {
            return Ok(None);
        };
        let use_f64 = gpu.has_shader_f64();
        let span_stride = if use_f64 { 5 } else { 4 };
        let materials = config.tube.materials().expect("tube materials");
        let std = StdConsts::from_standard(config.standard);
        let b_fb_nas = match config.standard {
            VideoStandard::Ntsc => ntsc::camera::act_flyback_nas(),
            VideoStandard::Pal => pal::camera::act_flyback_nas(),
        };
        let bending = config.blooming.max(0.0);
        let cold_offset_c = config.cold_start_c.map_or(0.0, |c| c - config.temperature_c);
        for ch in &mut channels {
            ch.bending = bending;
            ch.cold_offset_c = cold_offset_c;
            if config.retention_step_s.is_finite() && config.retention_step_s > 0.0 {
                ch.retention_step_s = config.retention_step_s;
            }
        }
        let chunk_target_scan = channels.iter().any(|c| {
            c.act
                || c.retention_step_s > 0.0
                || (use_f64 && (!c.collection.is_full() || c.burn.rate_per_s > 0.0))
        });
        if config.layout == CameraLayout::Stripe {
            channels = [channels[STRIPE_SLOT]; 3];
        }

        let mut geom = match config.geometry_override {
            Some(g) => g,
            None if config.geometry => {
                let proc_ntsc = match config.processing {
                    CameraProcessing::Studio => ntsc::camera_processing::Processing::Studio,
                    CameraProcessing::Consumer => ntsc::camera_processing::Processing::Consumer,
                };
                proc_ntsc.geometry(config.tube)
            }
            None => GeometrySpec::NONE,
        };
        if config.layout == CameraLayout::Stripe {
            geom.registration = [Registration::NONE; 3];
        }
        let has_geom = geom != GeometrySpec::NONE;
        let optics_tables = OpticsGpuTables::from_geom(&geom, config.layout);
        let has_white_shading = has_geom && geom.white_fall.iter().any(|&f| f != 0.0);
        let has_black_shading = has_geom && geom.black_shading != Shading::NONE;

        let spectral = config.spectral && config.layout == CameraLayout::ThreeTube;
        let taking = if spectral { taking_matrix(materials) } else { IDENTITY_M3 };
        let proc_spec = match config.processing {
            CameraProcessing::Studio => ntsc::camera_processing::Processing::Studio.spec(),
            CameraProcessing::Consumer => ntsc::camera_processing::Processing::Consumer.spec(),
        };
        let use_matrix = spectral && proc_spec.matrix;
        let colour_mat = if use_matrix { colour_matrix(materials) } else { IDENTITY_M3 };

        let (
            s_fb_na2_hz,
            sigma_u_nc,
            band_taps,
            diff_taps,
            k_h,
            d_samples,
            k_v,
            knee_slope_opt,
        ) = build_head_amp_taps(config.processing, std.fs_bb, channels[1].sigma_h_s);
        let (luma_lp_taps, colour_lp_taps, bp_taps, hilbert_taps) = build_stripe_taps(std.fs_bb);

        // Build target weights tables over every scan row, guard rows included.
        let n_scan = std.scan_rows();
        let mut scan_words: Vec<u32> = Vec::new();
        for e in 0..n_scan {
            let line = std.scan_row_line(e);
            let t_read = line as f64 / std.fh + std.active_start as f64 / std.fs_bb;
            let t_fb = line as f64 / std.fh;
            let rs = df_split(t_read);
            let fb = df_split(t_fb);
            scan_words.push(rs[0].to_bits());
            scan_words.push(rs[1].to_bits());
            scan_words.push(fb[0].to_bits());
            scan_words.push(fb[1].to_bits());
        }

        // Reserve uniform span headers immediately after row_times (3 * n_scan * span_stride words).
        let uni_spans_word_start = scan_words.len();
        scan_words.resize(uni_spans_word_start + 3 * n_scan * span_stride, 0);

        // Sub-rows of the picture, and of the whole target without geometry.
        let n_sub = SUB_ROWS * std.active_h;
        let n_sub_scan = SUB_ROWS * n_scan;
        let mut uni_shares_offset = [0u32; 3];
        let mut settled_vecs = vec![[0.0f32; 4]; if use_f64 { 0 } else { 3 * 2 * n_sub_scan }];
        let mut settled_f64 = vec![0.0f64; if use_f64 { 3 * 6 * n_sub_scan } else { 0 }];
        let mut settled_black = [0.0f64; 3];
        for (ch_idx, ch) in channels.iter().enumerate() {
            uni_shares_offset[ch_idx] = scan_words.len() as u32;
            let uw = build_uniform_weights(std, ch.sigma_v_lines);
            let base = uni_spans_word_start + ch_idx * n_scan * span_stride;
            for (e, (k_start, shares, fb)) in uw.iter().enumerate() {
                let sh_rel = scan_words.len() as u32 - uni_shares_offset[ch_idx];
                scan_words[base + e * span_stride] = (*k_start as u32) | ((shares.len() as u32) << 16);
                scan_words[base + e * span_stride + 1] = sh_rel;
                scan_words[base + e * span_stride + 2] = (fb.0 as u32) | ((fb.1 as u32) << 16);
                for &s in shares {
                    if use_f64 {
                        let sp = df_split(s);
                        scan_words.push(sp[0].to_bits());
                        scan_words.push(sp[1].to_bits());
                    } else {
                        scan_words.push((s as f32).to_bits());
                    }
                }
            }
            if config.layout == CameraLayout::Stripe && ch_idx > 0 {
                settled_black[ch_idx] = settled_black[0];
                if use_f64 {
                    let stride = 6 * n_sub_scan;
                    let (src, dst) = settled_f64.split_at_mut(ch_idx * stride);
                    dst[..stride].copy_from_slice(&src[..stride]);
                } else {
                    let (src, dst) = settled_vecs.split_at_mut(ch_idx * 2 * n_sub_scan);
                    dst[..2 * n_sub_scan].copy_from_slice(&src[..2 * n_sub_scan]);
                }
            } else {
                let (settled_rows, dark_mean) = settle_dark_column(std, ch, &uw);
                if use_f64 {
                    let off = ch_idx * 6 * n_sub_scan;
                    for (k, row) in settled_rows.iter().enumerate() {
                        settled_f64[off + 6 * k..off + 6 * (k + 1)].copy_from_slice(row);
                    }
                } else {
                    let off = ch_idx * 2 * n_sub_scan;
                    for (k, &[q_k, t_k, s0, s1, s2, s3]) in settled_rows.iter().enumerate() {
                        let qv = df_split(q_k);
                        let tv = df_split(t_k);
                        settled_vecs[off + 2 * k] = [qv[0], qv[1], tv[0], tv[1]];
                        settled_vecs[off + 2 * k + 1] = [s0 as f32, s1 as f32, s2 as f32, s3 as f32];
                    }
                }
                settled_black[ch_idx] = dark_mean;
            }
        }
        let mut geom_scans: [Option<GeomScanCpu>; 3] = [None, None, None];
        if has_geom {
            match config.layout {
                CameraLayout::ThreeTube => {
                    for (ch_idx, ch) in channels.iter().enumerate() {
                        geom_scans[ch_idx] = Some(build_geom_scan(std, ch_idx, ch, &geom));
                    }
                }
                CameraLayout::Stripe => {
                    geom_scans[STRIPE_SLOT] =
                        Some(build_geom_scan(std, STRIPE_SLOT, &channels[STRIPE_SLOT], &geom));
                }
            }
        }

        let mut spans_offset = [0u32; 3];
        let mut shares_offset = [0u32; 3];
        let mut w_tgt = [std.active_w; 3];
        let mut h_sub_tgt = [n_sub_scan; 3];
        let mut pad_x = [0u32; 3];
        // Without geometry the target starts at the outermost guard row.
        let mut pad_y = [GUARD_SUB as u32; 3];
        let mut col_extra_u = [0u32; 3];
        let mut row_bounds_all = vec![[0u32; 4]; 3 * n_scan];

        let bend_pad = (BEND_RADIUS_MAX_LINES * SUB_ROWS as f64).ceil() as usize;
        if !has_geom {
            for ch in 0..3 {
                spans_offset[ch] = (uni_spans_word_start + ch * n_scan * span_stride) as u32;
                shares_offset[ch] = uni_shares_offset[ch];
                col_extra_u[ch] = bend_pad as u32;
                for e in 0..n_scan {
                    let w0 = scan_words[spans_offset[ch] as usize + e * span_stride];
                    let k_start = (w0 & 0xFFFF) as usize;
                    let band_len = (w0 >> 16) as usize;
                    let lo = k_start.saturating_sub(bend_pad);
                    let hi = (k_start + band_len + bend_pad).min(n_sub_scan);
                    row_bounds_all[ch * n_scan + e] =
                        [lo as u32, hi as u32, band_len as u32, bend_pad as u32];
                }
            }
        } else {
            for ch in 0..3 {
                if let Some(ref gs) = geom_scans[ch] {
                    w_tgt[ch] = gs.w_tgt;
                    h_sub_tgt[ch] = gs.h_sub_tgt;
                    pad_x[ch] = gs.pad_x as u32;
                    pad_y[ch] = gs.pad_y as u32;
                    col_extra_u[ch] = (bend_pad + 2) as u32;
                    spans_offset[ch] = scan_words.len() as u32;
                    let spans_words_needed = gs.w_tgt * n_scan * span_stride;
                    scan_words.resize(scan_words.len() + spans_words_needed, 0);
                    shares_offset[ch] = scan_words.len() as u32;
                    for &s in &gs.shares {
                        if use_f64 {
                            let sp = df_split(s);
                            scan_words.push(sp[0].to_bits());
                            scan_words.push(sp[1].to_bits());
                        } else {
                            scan_words.push((s as f32).to_bits());
                        }
                    }
                    for (jx, col) in gs.col_spans.iter().enumerate() {
                        for (e, &(k_start, sh_abs, len, fb, s_sample)) in col.iter().enumerate() {
                            let idx = spans_offset[ch] as usize + (jx * n_scan + e) * span_stride;
                            scan_words[idx] = (k_start as u32) | ((len as u32) << 16);
                            scan_words[idx + 1] =
                                if use_f64 { (sh_abs * 2) as u32 } else { sh_abs as u32 };
                            scan_words[idx + 2] = (fb.0 as u32) | ((fb.1 as u32) << 16);
                            if use_f64 {
                                let sp = df_split(s_sample);
                                scan_words[idx + 3] = sp[0].to_bits();
                                scan_words[idx + 4] = sp[1].to_bits();
                            } else {
                                scan_words[idx + 3] = (s_sample as f32).to_bits();
                            }
                        }
                    }
                    row_bounds_all[ch * n_scan..(ch + 1) * n_scan].copy_from_slice(&gs.row_bounds);
                } else {
                    spans_offset[ch] = (uni_spans_word_start + ch * n_scan * span_stride) as u32;
                    shares_offset[ch] = uni_shares_offset[ch];
                    col_extra_u[ch] = bend_pad as u32;
                }
            }
        }

        // Uniform columns share column 0 spans; the shader substitutes column x for s_sample when is_geom == 0.
        let max_band = row_bounds_all.iter().map(|b| b[2]).max().unwrap_or(0).max(1);
        let max_int_len = row_bounds_all
            .iter()
            .map(|b| b[1].saturating_sub(b[0]))
            .max()
            .unwrap_or(0)
            .max(1);

        let mut q_offset = [0u32; 3];
        let mut raw_offset = [0u32; 3];
        let mut settled_offset = [0u32; 3];
        let mut total_q_elems = 0usize;
        let mut total_raw_elems = 0usize;
        for ch in 0..3 {
            q_offset[ch] = total_q_elems as u32;
            raw_offset[ch] = total_raw_elems as u32;
            settled_offset[ch] = if use_f64 { ch * 6 * n_sub_scan } else { ch * 2 * n_sub_scan } as u32;
            total_q_elems += w_tgt[ch] * h_sub_tgt[ch];
            total_raw_elems += w_tgt[ch] * n_scan;
        }

        let exposure = config.iris_stops.exp2();
        let linear_light_f64: Vec<f64> = (0..256).map(|v| oetf_inverse(v as f64 / 255.0) * exposure).collect();

        let active_slots = match config.layout {
            CameraLayout::ThreeTube => 3u32,
            CameraLayout::Stripe => 1u32,
        };
        let p_h_lines = std.sample_pitch_lines();
        let dx_max = (BEND_RADIUS_MAX_LINES / p_h_lines).floor() as u32;
        let settle_frames = (DARK_SETTLE_S * std.frame_rate).ceil() as u32;
        let device = gpu.device();
        let zero_mask = zero_mask_for_device(device);

        let z_flags = u32::from(has_black_shading)
            | (u32::from(proc_spec.corrections.black_shading && has_geom) << 1);
        let w_flags = u32::from(has_white_shading)
            | (u32::from(proc_spec.corrections.white_shading && has_geom) << 1);

        let stripe_scale_black_ref = if config.layout == CameraLayout::Stripe {
            STRIPE_WHITE_LIGHT / channels[STRIPE_SLOT].peak_signal_na
        } else {
            1.0
        };
        let dims = [std.active_w as u32, std.active_h as u32, n_sub as u32, active_slots];
        let bb_dims = [
            std.active_start as u32,
            std.bb_per_line as u32,
            std.field_first_line[0] as u32,
            std.field_first_line[1] as u32,
        ];
        let flags_u = [
            u32::from(config.layout == CameraLayout::Stripe),
            u32::from(has_geom),
            u32::from(spectral),
            zero_mask,
        ];
        let proc_flags_u = [
            u32::from(use_matrix),
            u32::from(knee_slope_opt.is_some()),
            z_flags,
            w_flags,
        ];
        let bend_dims_u = [bend_pad as u32, dx_max, bend_pad as u32, settle_frames];
        let stripe_cfg_u = [
            STRIPE_SLOT as u32,
            ALIGN_FRAMES as u32,
            config.seed as u32,
            (config.seed >> 32) as u32,
        ];

        let cam_u = if use_f64 {
            let channels_f64: [TubeChannelF64; 3] = std::array::from_fn(|i| {
                let ch = &channels[i];
                let cap_nf = ch.capacitance_f * 1.0e9;
                let dbc = ch.dbc.unwrap_or(Dbc { headroom: 0.0, max_ratio: 0.0 });
                let inv_g = if ch.linearise { 1.0 / ch.gamma } else { 0.0 };
                let coll_zero = if ch.collection.is_full() { 0.0 } else { ch.collection.zero_v };
                let coll_scale = if ch.collection.is_full() { 1.0 } else { ch.collection.scale_v };
                let coll_knee = if ch.collection.is_full() { 1.0e20 } else { ch.collection.knee_v };
                let coll_inv_den = if ch.collection.is_full() {
                    1.0
                } else {
                    let den = 1.0 - (-(coll_knee - coll_zero) / coll_scale).exp();
                    if den > 0.0 { 1.0 / den } else { 1.0 }
                };
                let op = optics_tables.channels[i];
                TubeChannelF64 {
                    peak_signal_na: ch.peak_signal_na,
                    beam_na: ch.beam_na,
                    k_nas: ch.k_nas,
                    plate_nas: ch.plate_nas,
                    dark_na: ch.dark_na,
                    bias_na: ch.bias_na,
                    capacitance_nf: cap_nf,
                    target_voltage_v: ch.target_voltage_v,
                    gamma: ch.gamma,
                    sigma_h_samples: ch.sigma_h_s * std.fs_bb,
                    act_level_nas: ch.act_level_nas(),
                    bending: ch.bending,
                    dark_doubling_c: if ch.dark_doubling_c.is_finite() { ch.dark_doubling_c } else { 1.0e30 },
                    cold_offset_c: ch.cold_offset_c,
                    inv_gamma: inv_g,
                    coll_zero_v: coll_zero,
                    coll_scale_v: coll_scale,
                    coll_knee_v: coll_knee,
                    coll_capacity_nas: ch.collection.capacity_nas,
                    coll_release_s: ch.collection.release_s,
                    burn_rate_per_s: ch.burn.rate_per_s,
                    burn_recovery_s: ch.burn.recovery_s,
                    burn_dark_gain: ch.burn.dark_gain,
                    dbc_headroom: dbc.headroom,
                    dbc_max_ratio: dbc.max_ratio,
                    w_tgt_f: w_tgt[i] as f64,
                    pad_x_f: pad_x[i] as f64,
                    pad_y_f: pad_y[i] as f64,
                    reg_size: geom.registration[i].size,
                    reg_pincushion: geom.registration[i].pincushion,
                    white_fall: geom.white_fall[i],
                    corner_focus: geom.corner_focus[i],
                    trap0_capture: ch.traps[0].capture,
                    trap0_cap_nas: ch.traps[0].capacity_nas,
                    trap0_rel_s: ch.traps[0].release_s,
                    trap1_capture: ch.traps[1].capture,
                    trap1_cap_nas: ch.traps[1].capacity_nas,
                    trap1_rel_s: ch.traps[1].release_s,
                    veil_frac: op.veil_frac,
                    hal_share: op.hal_share,
                    retention_step_s: ch.retention_step_s,
                    coll_inv_den,
                    _fpad1: 0.0,
                    _fpad2: 0.0,
                    u10: [channel_flags(ch), w_tgt[i] as u32, h_sub_tgt[i] as u32, q_offset[i]],
                    u11: [raw_offset[i], spans_offset[i], shares_offset[i], settled_offset[i]],
                    u12: [pad_x[i], pad_y[i], col_extra_u[i], uni_shares_offset[i]],
                }
            });
            CamUniformState::F64(Box::new(CameraUniformsF64 {
                dims,
                bb_dims,
                flags: flags_u,
                proc_flags: proc_flags_u,
                bend_dims: bend_dims_u,
                stripe_cfg: stripe_cfg_u,
                frame_s: 1.0 / std.frame_rate,
                field_s: 0.5 / std.frame_rate,
                inv_fs_bb: 1.0 / std.fs_bb,
                fs_bb: std.fs_bb,
                b_fb_nas,
                p_h_lines,
                quarter_delay: std.fs_bb / (4.0 * STRIPE_CARRIER_HZ),
                stripe_white_over_peak: STRIPE_WHITE_LIGHT / channels[STRIPE_SLOT].peak_signal_na,
                knee_slope: knee_slope_opt.unwrap_or(0.0),
                d_samples,
                k_h,
                k_v,
                coring: proc_spec.aperture.coring,
                black_clip: BLACK_CLIP,
                white_clip: WHITE_CLIP,
                setup_ire: std.setup_ire as f64,
                video_span_ire: std.video_span_ire as f64,
                s_fb_na2_hz,
                sigma_u_nc,
                carrier_gain: 1.0,
                defl_linearity: geom.deflection.linearity,
                defl_pincushion: geom.deflection.pincushion,
                flare_c0: 0.0,
                flare_c1: 0.0,
                shade_h_saw: geom.black_shading.h_saw,
                shade_h_par: geom.black_shading.h_par,
                shade_v_saw: geom.black_shading.v_saw,
                shade_v_par: geom.black_shading.v_par,
                flare_c2: 0.0,
                stripe_scale_black_ref,
                v_bend_onset_v: V_BEND_ONSET_V,
                bend_radius_max_lines: BEND_RADIUS_MAX_LINES,
                black_ref_na: [
                    [geom.black_reference_na[0], geom.black_reference_na[1]],
                    [geom.black_reference_na[2], WARM_UP_S],
                ],
                black_na: [[settled_black[0], settled_black[1]], [settled_black[2], 0.0]],
                proc_peak_na: [
                    [channels[0].peak_signal_na, channels[1].peak_signal_na],
                    [channels[2].peak_signal_na, 0.0],
                ],
                proc_black_na: [[settled_black[0], settled_black[1]], [settled_black[2], 0.0]],
                stripe_floor: [[0.0, 0.0], [0.0, 0.0]],
                stripe_white: [[1.0, 1.0], [1.0, 0.0]],
                taking0: m3_row_f64s(taking[0]),
                taking1: m3_row_f64s(taking[1]),
                taking2: m3_row_f64s(taking[2]),
                matrix0: m3_row_f64s(colour_mat[0]),
                matrix1: m3_row_f64s(colour_mat[1]),
                matrix2: m3_row_f64s(colour_mat[2]),
                channels: channels_f64,
                linear_light: pack_f64_arrays(&linear_light_f64),
                band_taps: pack_f64_arrays(&band_taps),
                diff_taps: pack_f64_arrays(&diff_taps),
                bp_taps: pack_f64_arrays(&bp_taps),
                luma_lp_taps: pack_f64_arrays(&luma_lp_taps),
                colour_lp_taps: pack_f64_arrays(&colour_lp_taps),
                hilbert_taps: pack_f64_arrays(&hilbert_taps),
            }))
        } else {
            let channel_gpus: [TubeChannelGpu; 3] = std::array::from_fn(|i| {
                let ch = &channels[i];
                let cap_nf = ch.capacitance_f * 1.0e9;
                let dbc = ch.dbc.unwrap_or(Dbc { headroom: 0.0, max_ratio: 0.0 });
                let inv_g = if ch.linearise { 1.0 / ch.gamma } else { 0.0 };
                let coll_zero = if ch.collection.is_full() { 0.0 } else { ch.collection.zero_v };
                let coll_scale = if ch.collection.is_full() { 1.0 } else { ch.collection.scale_v };
                let coll_knee = if ch.collection.is_full() { 1.0e20 } else { ch.collection.knee_v };
                let coll_inv_den = if ch.collection.is_full() {
                    1.0
                } else {
                    let den = 1.0 - (-(coll_knee - coll_zero) / coll_scale).exp();
                    if den > 0.0 { 1.0 / den } else { 1.0 }
                };
                let op = optics_tables.channels[i];
                TubeChannelGpu {
                    p0: [ch.peak_signal_na as f32, ch.beam_na as f32, ch.k_nas as f32, ch.plate_nas as f32],
                    p1: [ch.dark_na as f32, ch.bias_na as f32, cap_nf as f32, ch.target_voltage_v as f32],
                    p2: [
                        ch.gamma as f32,
                        (ch.sigma_h_s * std.fs_bb) as f32,
                        ch.act_level_nas() as f32,
                        ch.bending as f32,
                    ],
                    p3: [
                        if ch.dark_doubling_c.is_finite() { ch.dark_doubling_c as f32 } else { 1.0e30 },
                        ch.cold_offset_c as f32,
                        inv_g as f32,
                        coll_zero as f32,
                    ],
                    p4: [
                        coll_scale as f32,
                        coll_knee as f32,
                        ch.collection.capacity_nas as f32,
                        ch.collection.release_s as f32,
                    ],
                    p5: [
                        ch.burn.rate_per_s as f32,
                        ch.burn.recovery_s as f32,
                        ch.burn.dark_gain as f32,
                        dbc.headroom as f32,
                    ],
                    p6: [dbc.max_ratio as f32, w_tgt[i] as f32, pad_x[i] as f32, pad_y[i] as f32],
                    p7: [
                        geom.registration[i].size as f32,
                        geom.registration[i].pincushion as f32,
                        geom.white_fall[i] as f32,
                        geom.corner_focus[i] as f32,
                    ],
                    p8: [
                        ch.traps[0].capture as f32,
                        ch.traps[0].capacity_nas as f32,
                        ch.traps[0].release_s as f32,
                        ch.traps[1].capture as f32,
                    ],
                    p9: [
                        ch.traps[1].capacity_nas as f32,
                        ch.traps[1].release_s as f32,
                        op.veil_frac as f32,
                        op.hal_share as f32,
                    ],
                    p10: [channel_flags(ch), w_tgt[i] as u32, h_sub_tgt[i] as u32, q_offset[i]],
                    p11: [raw_offset[i], spans_offset[i], shares_offset[i], settled_offset[i]],
                    p12: [pad_x[i], pad_y[i], col_extra_u[i], uni_shares_offset[i]],
                    p13: [ch.retention_step_s as f32, coll_inv_den as f32, 0.0, 0.0],
                }
            });
            CamUniformState::F32(Box::new(CameraUniforms {
                dims,
                bb_dims,
                flags: flags_u,
                proc_flags: proc_flags_u,
                bend_dims: bend_dims_u,
                stripe_cfg: stripe_cfg_u,
                timing_f: [
                    (1.0 / std.frame_rate) as f32,
                    (0.5 / std.frame_rate) as f32,
                    (1.0 / std.fs_bb) as f32,
                    std.fs_bb as f32,
                ],
                timing2_f: [
                    b_fb_nas as f32,
                    p_h_lines as f32,
                    (std.fs_bb / (4.0 * STRIPE_CARRIER_HZ)) as f32,
                    (STRIPE_WHITE_LIGHT / channels[STRIPE_SLOT].peak_signal_na) as f32,
                ],
                proc_f: [knee_slope_opt.unwrap_or(0.0) as f32, d_samples as f32, k_h as f32, k_v as f32],
                proc2_f: [
                    proc_spec.aperture.coring as f32,
                    BLACK_CLIP as f32,
                    WHITE_CLIP as f32,
                    std.setup_ire,
                ],
                proc3_f: [
                    std.video_span_ire,
                    s_fb_na2_hz as f32,
                    sigma_u_nc as f32,
                    1.0,
                ],
                defl_f: [
                    geom.deflection.linearity as f32,
                    geom.deflection.pincushion as f32,
                    0.0,
                    0.0,
                ],
                shade_f: [
                    geom.black_shading.h_saw as f32,
                    geom.black_shading.h_par as f32,
                    geom.black_shading.v_saw as f32,
                    geom.black_shading.v_par as f32,
                ],
                geom_extra_f: [
                    0.0,
                    stripe_scale_black_ref as f32,
                    V_BEND_ONSET_V as f32,
                    BEND_RADIUS_MAX_LINES as f32,
                ],
                black_ref_na: [
                    geom.black_reference_na[0] as f32,
                    geom.black_reference_na[1] as f32,
                    geom.black_reference_na[2] as f32,
                    WARM_UP_S as f32,
                ],
                black_na: [
                    settled_black[0] as f32,
                    settled_black[1] as f32,
                    settled_black[2] as f32,
                    0.0,
                ],
                proc_peak_na: [
                    channels[0].peak_signal_na as f32,
                    channels[1].peak_signal_na as f32,
                    channels[2].peak_signal_na as f32,
                    0.0,
                ],
                proc_black_na: [
                    settled_black[0] as f32,
                    settled_black[1] as f32,
                    settled_black[2] as f32,
                    0.0,
                ],
                stripe_floor: [0.0; 4],
                stripe_white: [1.0; 4],
                taking0: m3_to_vec4s(taking)[0],
                taking1: m3_to_vec4s(taking)[1],
                taking2: m3_to_vec4s(taking)[2],
                matrix0: m3_to_vec4s(colour_mat)[0],
                matrix1: m3_to_vec4s(colour_mat)[1],
                matrix2: m3_to_vec4s(colour_mat)[2],
                channels: channel_gpus,
                linear_light: pack_f32_arrays(&linear_light_f64),
                band_taps: pack_f32_arrays(&band_taps),
                diff_taps: pack_f32_arrays(&diff_taps),
                bp_taps: pack_f32_arrays(&bp_taps),
                luma_lp_taps: pack_f32_arrays(&luma_lp_taps),
                colour_lp_taps: pack_f32_arrays(&colour_lp_taps),
                hilbert_taps: pack_f32_arrays(&hilbert_taps),
            }))
        };

        let cam_u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cam_uniforms"),
            contents: cam_u.as_bytes(),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let field_s_val = 0.5 / std.frame_rate;
        let field_s_df = df_split(field_s_val);
        let noise_scale_init = if config.noise_enabled { 1.0 } else { 0.0 };
        let init_frame_u = if use_f64 {
            FrameUniformData::F64(FrameUniformsF64 {
                u0: [0, 0, 0, 0],
                u1: [0, 1, 1, 0],
                u2: [std.dst_limit, 0, 0, ((std.active_w * std.active_h) as u32).div_ceil(WG_256)],
                u3: [0; 4],
                frame_t0_s: 0.0,
                noise_scale: noise_scale_init,
                idle_dt_s: 0.0,
                dark_settle_s: DARK_SETTLE_S,
                field_s: field_s_val,
                _pad0: 0.0,
            })
        } else {
            FrameUniformData::F32(FrameUniforms {
                u0: [0, 0, 0, 0],
                u1: [0, 1, 1, 0],
                u2: [std.dst_limit, 0, 0, ((std.active_w * std.active_h) as u32).div_ceil(WG_256)],
                u3: [0; 4],
                f0: [0.0, 0.0, noise_scale_init as f32, 0.0],
                f1: [DARK_SETTLE_S as f32, field_s_df[0], field_s_df[1], 0.0],
            })
        };
        let frame_u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cam_frame_uniforms"),
            contents: init_frame_u.as_bytes(),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let mut step_slots = StepVec::new(use_f64);
        let n_step_slots = (n_scan + EXTRA_STEP_SLOTS).max(1);
        for r in 0..n_step_slots {
            let row = if r < n_scan { r as u32 } else { 0 };
            step_slots.push([0, 0, 0, row], [0.0; 4]);
        }
        let step_u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cam_step_uniforms"),
            contents: step_slots.as_bytes(),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let n_px = std.active_w * std.active_h;
        // Pixels of the scan rows, guard rows included: what the beam reads.
        let n_scan_px = std.active_w * n_scan;
        let n_rgb_words = (n_px * 3).div_ceil(4);
        let rgb_f0_buf = gpu.storage_f32(n_rgb_words, "cam_rgb_f0");
        let rgb_f1_buf = gpu.storage_f32(n_rgb_words, "cam_rgb_f1");
        // The stripe camera keeps the light of its guard rows beside the picture's planes.
        let planes_len = 3 * n_px
            + if config.layout == CameraLayout::Stripe { STRIPE_EDGE_ROWS * std.active_w } else { 0 };
        let planes_buf = if use_f64 {
            gpu.storage_f64(planes_len, "cam_planes")
        } else {
            gpu.storage_f32(planes_len, "cam_planes")
        };
        let fft_elems = if optics_tables.any_active { OPTICS_NX * OPTICS_NY * 2 } else { 4 };
        let fft_buf = if use_f64 {
            gpu.storage_f64(fft_elems, "cam_optics_fft")
        } else {
            gpu.storage_f32(fft_elems, "cam_optics_fft")
        };
        let optics_kernels_buf = if use_f64 {
            gpu.upload_f64(bytemuck::cast_slice(&optics_tables.kernels_flat), "cam_optics_kernels")
        } else {
            let k32: Vec<[f32; 2]> = optics_tables
                .kernels_flat
                .iter()
                .map(|&[re, im]| [re as f32, im as f32])
                .collect();
            gpu.upload_f32(bytemuck::cast_slice(&k32), "cam_optics_kernels")
        };
        // A guard row of three tubes takes the photocurrent of the nearest picture row; the stripe
        // filter gives a guard row a photocurrent of its own.
        let photo_elems = match config.layout {
            CameraLayout::ThreeTube => n_px * 3,
            CameraLayout::Stripe => n_scan_px,
        };
        let photo_bufs = if use_f64 {
            [
                gpu.storage_f64(photo_elems, "cam_photo_0"),
                gpu.storage_f64(photo_elems, "cam_photo_1"),
                gpu.storage_f64(photo_elems, "cam_photo_2"),
            ]
        } else {
            [
                gpu.storage_f32(photo_elems, "cam_photo_0"),
                gpu.storage_f32(photo_elems, "cam_photo_1"),
                gpu.storage_f32(photo_elems, "cam_photo_2"),
            ]
        };

        let (q_buf, t_buf, state_buf, raw_cols_buf) = if use_f64 {
            (
                gpu.storage_f64(total_q_elems, "cam_q"),
                gpu.storage_f64(total_q_elems, "cam_t"),
                gpu.storage_f64(total_q_elems * 4, "cam_state"),
                gpu.storage_f64(total_raw_elems, "cam_raw_cols"),
            )
        } else {
            (
                gpu.storage_f32(total_q_elems * 2, "cam_q"),
                gpu.storage_f32(total_q_elems * 2, "cam_t"),
                gpu.storage_f32(total_q_elems * 4, "cam_state"),
                gpu.storage_f32(total_raw_elems, "cam_raw_cols"),
            )
        };
        let scan_table_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cam_scan_table"),
            contents: bytemuck::cast_slice(&scan_words),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let stripe_len = if config.layout == CameraLayout::Stripe { n_scan_px } else { 4 };
        let (sig_buf, stripe_c0_buf, stripe_y_buf, gamma_buf, video_out_buf) = if use_f64 {
            (
                gpu.storage_f64(3 * n_scan_px, "cam_sig"),
                gpu.storage_f64(stripe_len, "cam_stripe_c0"),
                gpu.storage_f64(stripe_len, "cam_stripe_y"),
                gpu.storage_f64(3 * n_scan_px, "cam_gamma"),
                gpu.storage_f64(3 * n_px, "cam_video_out"),
            )
        } else {
            (
                gpu.storage_f32(3 * n_scan_px, "cam_sig"),
                gpu.storage_f32(stripe_len, "cam_stripe_c0"),
                gpu.storage_f32(stripe_len, "cam_stripe_y"),
                gpu.storage_f32(3 * n_scan_px, "cam_gamma"),
                gpu.storage_f32(3 * n_px, "cam_video_out"),
            )
        };

        let has_bending = bending > 0.0;
        let (bend_col_buf, bend_landed_buf) = if use_f64 {
            (
                gpu.storage_f64(if has_bending { 3 * BEND_COL_STRIDE * 2 } else { 4 }, "cam_bend_col"),
                gpu.storage_f64(if has_bending { 3 * BEND_LANDED_STRIDE * 2 } else { 4 }, "cam_bend_landed"),
            )
        } else {
            (
                gpu.storage_f32(if has_bending { 3 * BEND_COL_STRIDE * 2 } else { 8 }, "cam_bend_col"),
                gpu.storage_f32(if has_bending { 3 * BEND_LANDED_STRIDE * 2 } else { 8 }, "cam_bend_landed"),
            )
        };
        let bend_captors_buf = gpu.storage_f32(
            if has_bending { 3 * BEND_CAPTOR_STRIDE } else { 4 },
            "cam_bend_captors",
        );
        let bend_row_bounds_buf = gpu.upload_f32(
            bytemuck::cast_slice(&row_bounds_all),
            "cam_bend_row_bounds",
        );
        let flare_wgs = (n_px as u32).div_ceil(WG_256) as usize;
        let (proc_scratch_buf, settled_buf) = if use_f64 {
            (
                gpu.storage_f64(16 + flare_wgs * 3, "cam_proc_scratch"),
                gpu.upload_f64(&settled_f64, "cam_settled"),
            )
        } else {
            (
                gpu.storage_f32(16 + flare_wgs * 3, "cam_proc_scratch"),
                gpu.upload_f32(bytemuck::cast_slice(&settled_vecs), "cam_settled"),
            )
        };

        // One row of the three channels per scan row, as the head-amplifier kernel indexes it.
        let host_noise_buf = gpu.storage_f32(
            if config.host_noise { n_scan * 3 * host_noise_row_len(std.active_w) } else { 4 },
            "cam_host_noise",
        );

        let mut tmpl_bb = match config.standard {
            VideoStandard::Ntsc => {
                let mut b = ntsc::video::Baseband::blank();
                ntsc::video::write_standard_burst(&mut b);
                (b.y, b.cu, b.cv)
            }
            VideoStandard::Pal => {
                let mut b = pal::video::Baseband::blank();
                pal::video::write_standard_burst(&mut b);
                (b.y, b.cu, b.cv)
            }
        };
        let bb_template_y = gpu.upload_f32(&std::mem::take(&mut tmpl_bb.0), "cam_bb_tmpl_y");
        let bb_template_cu = gpu.upload_f32(&std::mem::take(&mut tmpl_bb.1), "cam_bb_tmpl_cu");
        let bb_template_cv = gpu.upload_f32(&std::mem::take(&mut tmpl_bb.2), "cam_bb_tmpl_cv");
        let internal_bb = BasebandGpu::new(gpu, config.standard);

        let shader_src: Cow<'static, str> = if use_f64 {
            Cow::Owned(crate::math_f64::with_math_f64(SHADER_F64_SRC))
        } else {
            Cow::Borrowed(SHADER_SRC)
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(if use_f64 { "camera_tube_f64" } else { "camera_tube" }),
            source: wgpu::ShaderSource::Wgsl(shader_src),
        });

        // 6 BindGroupLayouts (every one <= 8 storage buffers).
        let optics_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cam_optics_bgl"),
            entries: &[
                uniform_bgl_entry(0, false),
                uniform_bgl_entry(2, true),
                storage_bgl_entry(11, true),
                storage_bgl_entry(12, false),
                storage_bgl_entry(13, false),
                storage_bgl_entry(14, true),
                storage_bgl_entry(15, false),
            ],
        });
        let settle_idle_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cam_settle_idle_bgl"),
            entries: &[
                uniform_bgl_entry(0, false),
                uniform_bgl_entry(1, false),
                storage_bgl_entry(3, false),
                storage_bgl_entry(4, false),
                storage_bgl_entry(5, false),
                storage_bgl_entry(7, true),
                storage_bgl_entry(29, false),
            ],
        });
        let scan_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cam_scan_bgl"),
            entries: &[
                uniform_bgl_entry(0, false),
                uniform_bgl_entry(1, false),
                uniform_bgl_entry(2, true),
                storage_bgl_entry(3, false),
                storage_bgl_entry(4, false),
                storage_bgl_entry(5, false),
                storage_bgl_entry(6, false),
                storage_bgl_entry(7, true),
                storage_bgl_entry(8, true),
                storage_bgl_entry(9, true),
                storage_bgl_entry(10, true),
            ],
        });
        let bend_prep_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cam_bend_prep_bgl"),
            entries: &[
                uniform_bgl_entry(0, false),
                uniform_bgl_entry(1, false),
                uniform_bgl_entry(2, true),
                storage_bgl_entry(3, false),
                storage_bgl_entry(4, false),
                storage_bgl_entry(5, false),
                storage_bgl_entry(7, true),
                storage_bgl_entry(8, true),
                storage_bgl_entry(9, true),
                storage_bgl_entry(10, true),
                storage_bgl_entry(24, false),
            ],
        });
        let bend_step_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cam_bend_step_bgl"),
            entries: &[
                uniform_bgl_entry(0, false),
                uniform_bgl_entry(2, true),
                storage_bgl_entry(3, false),
                storage_bgl_entry(6, false),
                storage_bgl_entry(7, true),
                storage_bgl_entry(24, false),
                storage_bgl_entry(25, false),
                storage_bgl_entry(26, false),
                storage_bgl_entry(27, true),
            ],
        });
        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cam_post_bgl"),
            entries: &[
                uniform_bgl_entry(0, false),
                uniform_bgl_entry(1, false),
                uniform_bgl_entry(2, true),
                storage_bgl_entry(6, false),
                storage_bgl_entry(16, false),
                storage_bgl_entry(17, false),
                storage_bgl_entry(18, false),
                storage_bgl_entry(19, false),
                storage_bgl_entry(28, false),
                storage_bgl_entry(30, true),
            ],
        });
        let encode_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cam_encode_bgl"),
            entries: &[
                uniform_bgl_entry(0, false),
                uniform_bgl_entry(1, false),
                storage_bgl_entry(19, false),
                storage_bgl_entry(20, false),
                storage_bgl_entry(21, false),
                storage_bgl_entry(22, false),
                storage_bgl_entry(23, false),
            ],
        });

        let make_optics_bg = |rgb: &wgpu::Buffer, photo: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cam_optics_bg"),
                layout: &optics_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cam_u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &step_u_buf,
                            offset: 0,
                            size: std::num::NonZeroU64::new(STEP_SLOT_BYTES as u64),
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 11, resource: rgb.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 12, resource: planes_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 13, resource: fft_buf.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: optics_kernels_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry { binding: 15, resource: photo.as_entire_binding() },
                ],
            })
        };
        let optics_f0_bg = std::array::from_fn(|s| make_optics_bg(&rgb_f0_buf, &photo_bufs[s]));
        let optics_f1_bg = std::array::from_fn(|s| make_optics_bg(&rgb_f1_buf, &photo_bufs[s]));

        let settle_idle_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cam_settle_idle_bg"),
            layout: &settle_idle_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: frame_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: q_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: t_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: state_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: scan_table_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 29, resource: settled_buf.as_entire_binding() },
            ],
        });

        let mut scan_bgs = Vec::with_capacity(6);
        let mut bend_prep_bgs = Vec::with_capacity(6);
        for prev in 0..3 {
            for same in [false, true] {
                let f0_slot = (prev + 1) % 3;
                let f1_slot = if same { f0_slot } else { (prev + 2) % 3 };
                scan_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("cam_scan_bg"),
                    layout: &scan_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: cam_u_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: frame_u_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &step_u_buf,
                                offset: 0,
                                size: std::num::NonZeroU64::new(STEP_SLOT_BYTES as u64),
                            }),
                        },
                        wgpu::BindGroupEntry { binding: 3, resource: q_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: t_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: state_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: raw_cols_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 7, resource: scan_table_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: photo_bufs[prev].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: photo_bufs[f0_slot].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: photo_bufs[f1_slot].as_entire_binding(),
                        },
                    ],
                }));
                bend_prep_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("cam_bend_prep_bg"),
                    layout: &bend_prep_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: cam_u_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: frame_u_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &step_u_buf,
                                offset: 0,
                                size: std::num::NonZeroU64::new(STEP_SLOT_BYTES as u64),
                            }),
                        },
                        wgpu::BindGroupEntry { binding: 3, resource: q_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: t_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: state_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 7, resource: scan_table_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: photo_bufs[prev].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: photo_bufs[f0_slot].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: photo_bufs[f1_slot].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry { binding: 24, resource: bend_col_buf.as_entire_binding() },
                    ],
                }));
            }
        }

        let bend_step_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cam_bend_step_bg"),
            layout: &bend_step_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &step_u_buf,
                        offset: 0,
                        size: std::num::NonZeroU64::new(STEP_SLOT_BYTES as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 3, resource: q_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: raw_cols_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: scan_table_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 24, resource: bend_col_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 25, resource: bend_captors_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 26, resource: bend_landed_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 27,
                    resource: bend_row_bounds_buf.as_entire_binding(),
                },
            ],
        });

        let post_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cam_post_bg"),
            layout: &post_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: frame_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &step_u_buf,
                        offset: 0,
                        size: std::num::NonZeroU64::new(STEP_SLOT_BYTES as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 6, resource: raw_cols_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 16, resource: sig_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 17, resource: stripe_c0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 18, resource: stripe_y_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 19, resource: gamma_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 28, resource: proc_scratch_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 30, resource: host_noise_buf.as_entire_binding() },
            ],
        });

        let encode_internal_bg = Self::make_encode_bg(
            device,
            &encode_bgl,
            &cam_u_buf,
            &frame_u_buf,
            &gamma_buf,
            &video_out_buf,
            &internal_bb,
        );

        let p_frame_to_linear = create_pipeline(device, &shader, &optics_bgl, "frame_to_linear");
        let p_optics_splat = create_pipeline(device, &shader, &optics_bgl, "optics_splat");
        let p_optics_fft_rows = create_pipeline(device, &shader, &optics_bgl, "optics_fft_rows");
        let p_optics_fft_cols = create_pipeline(device, &shader, &optics_bgl, "optics_fft_cols");
        let p_optics_mul_kernel = create_pipeline(device, &shader, &optics_bgl, "optics_mul_kernel");
        let p_optics_mix = create_pipeline(device, &shader, &optics_bgl, "optics_mix");
        let p_three_tube_planes_to_photo =
            create_pipeline(device, &shader, &optics_bgl, "three_tube_planes_to_photo");
        let p_stripe_planes_to_light =
            create_pipeline(device, &shader, &optics_bgl, "stripe_planes_to_light");
        let p_stripe_light_to_photo =
            create_pipeline(device, &shader, &optics_bgl, "stripe_light_to_photo");

        let p_init_from_settled =
            create_pipeline(device, &shader, &settle_idle_bgl, "init_from_settled");
        let p_idle_beam_on = create_pipeline(device, &shader, &settle_idle_bgl, "idle_beam_on");
        let p_idle_beam_off = create_pipeline(device, &shader, &settle_idle_bgl, "idle_beam_off");

        let p_scan_no_bend = create_pipeline(device, &shader, &scan_bgl, "scan_no_bend");
        let p_bend_prepare_row = create_pipeline(device, &shader, &bend_prep_bgl, "bend_prepare_row");
        let p_bend_capture_row = create_pipeline(device, &shader, &bend_step_bgl, "bend_capture_row");
        let p_bend_land_row = create_pipeline(device, &shader, &bend_step_bgl, "bend_land_row");
        let p_bend_share_row = create_pipeline(device, &shader, &bend_step_bgl, "bend_share_row");

        let p_convolve_horizontal_spot =
            create_pipeline(device, &shader, &post_bgl, "convolve_horizontal_spot");
        let p_head_amp_amplify = create_pipeline(device, &shader, &post_bgl, "head_amp_amplify");
        let p_stripe_decode_pass1 =
            create_pipeline(device, &shader, &post_bgl, "stripe_decode_pass1");
        let p_stripe_decode_pass2 =
            create_pipeline(device, &shader, &post_bgl, "stripe_decode_pass2");
        let p_stripe_centre_mean_eval =
            create_pipeline(device, &shader, &post_bgl, "stripe_centre_mean_eval");
        let p_stripe_apply_alignment =
            create_pipeline(device, &shader, &post_bgl, "stripe_apply_alignment");
        let p_proc_flare_reduce_pass1 =
            create_pipeline(device, &shader, &post_bgl, "proc_flare_reduce_pass1");
        let p_proc_flare_reduce_pass2 =
            create_pipeline(device, &shader, &post_bgl, "proc_flare_reduce_pass2");
        let p_proc_gamma_pass = create_pipeline(device, &shader, &post_bgl, "proc_gamma_pass");
        let p_proc_aperture_and_encode =
            create_pipeline(device, &shader, &encode_bgl, "proc_aperture_and_encode");

        let do_flare = proc_spec.corrections.flare && optics_tables.any_active;

        let mut cam = Self {
            std,
            use_shader_f64: use_f64,
            layout: config.layout,
            taking,
            colour_mat,
            geom,
            optics_tables,
            chunk_target_scan,
            has_bending,
            do_flare,
            channels,
            black: settled_black,
            alignment: None,
            iris_stops: config.iris_stops,
            beam_on: true,
            beam_on_at: None,
            noise_enabled: config.noise_enabled,
            seed: config.seed,
            host_noise: config.host_noise,
            frame: 0,
            prev_slot: 0,
            has_prev_f1: false,
            w_tgt,
            max_band,
            max_int_len,
            cam_u,
            cam_u_buf,
            frame_u_buf,
            step_u_buf,
            rgb_f0_buf,
            rgb_f1_buf,
            planes_buf,
            _fft_buf: fft_buf,
            _optics_kernels_buf: optics_kernels_buf,
            photo_bufs,
            _q_buf: q_buf,
            _t_buf: t_buf,
            _state_buf: state_buf,
            _raw_cols_buf: raw_cols_buf,
            _scan_table_buf: scan_table_buf,
            sig_buf,
            _stripe_c0_buf: stripe_c0_buf,
            _stripe_y_buf: stripe_y_buf,
            gamma_buf,
            video_out_buf,
            _bend_col_buf: bend_col_buf,
            _bend_captors_buf: bend_captors_buf,
            _bend_landed_buf: bend_landed_buf,
            _bend_row_bounds_buf: bend_row_bounds_buf,
            proc_scratch_buf,
            _settled_buf: settled_buf,
            host_noise_buf,
            bb_template_y,
            bb_template_cu,
            bb_template_cv,
            _internal_bb: internal_bb,
            optics_f0_bg,
            optics_f1_bg,
            settle_idle_bg,
            scan_bgs,
            bend_prep_bgs,
            bend_step_bg,
            post_bg,
            encode_internal_bg,
            encode_bgl,
            p_frame_to_linear,
            p_optics_splat,
            p_optics_fft_rows,
            p_optics_fft_cols,
            p_optics_mul_kernel,
            p_optics_mix,
            p_three_tube_planes_to_photo,
            p_stripe_planes_to_light,
            p_stripe_light_to_photo,
            p_init_from_settled,
            p_idle_beam_on,
            p_idle_beam_off,
            p_scan_no_bend,
            p_bend_prepare_row,
            p_bend_capture_row,
            p_bend_land_row,
            p_bend_share_row,
            p_convolve_horizontal_spot,
            p_head_amp_amplify,
            p_stripe_decode_pass1,
            p_stripe_decode_pass2,
            p_stripe_centre_mean_eval,
            p_stripe_apply_alignment,
            p_proc_flare_reduce_pass1,
            p_proc_flare_reduce_pass2,
            p_proc_gamma_pass,
            p_proc_aperture_and_encode,
        };

        cam.run_init_from_settled(gpu);
        cam.calibrate_flare_and_stripe(gpu);

        let idle_s = if config.idle_s.is_finite() { config.idle_s.max(0.0) } else { 0.0 };
        if idle_s > 0.0 {
            cam.idle(gpu, idle_s);
        }
        let off_s = if config.beam_off_s.is_finite() { config.beam_off_s.max(0.0) } else { 0.0 };
        let off_frames = (off_s * std.frame_rate).round() as i64;
        if off_frames > 0 {
            cam.beam_on = false;
            cam.beam_on_at = Some(cam.frame + off_frames);
        }
        Ok(Some(cam))
    }

    fn make_encode_bg(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        cam_u_buf: &wgpu::Buffer,
        frame_u_buf: &wgpu::Buffer,
        gamma_buf: &wgpu::Buffer,
        video_out_buf: &wgpu::Buffer,
        bb: &BasebandGpu,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cam_encode_bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: frame_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 19, resource: gamma_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 20, resource: video_out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 21, resource: bb.y.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 22, resource: bb.cu.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 23, resource: bb.cv.as_entire_binding() },
            ],
        })
    }

    fn run_init_from_settled(&self, gpu: &Gpu) {
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cam_init_settled"),
        });
        self.record_init_from_settled(&mut encoder);
        gpu.queue().submit(Some(encoder.finish()));
    }

    fn record_init_from_settled(&self, encoder: &mut wgpu::CommandEncoder) {
        let max_w_tgt = self.w_tgt.iter().copied().max().unwrap_or(self.std.active_w) as u32;
        let wg_x = max_w_tgt.div_ceil(WG_256);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("init_from_settled"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.p_init_from_settled);
        pass.set_bind_group(0, &self.settle_idle_bg, &[]);
        pass.dispatch_workgroups(wg_x, self.cam_u.active_slots(), 1);
    }

    fn reset_to_frame_zero(&mut self, gpu: &Gpu) {
        self.frame = 0;
        self.has_prev_f1 = false;
        self.prev_slot = 0;
        let fu = self.make_frame_uniforms(0, 0, false, true, false);
        gpu.queue().write_buffer(&self.frame_u_buf, 0, fu.as_bytes());
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cam_reset_zero"),
        });
        self.record_init_from_settled(&mut encoder);
        gpu.queue().submit(Some(encoder.finish()));
    }

    fn calibrate_flare_and_stripe(&mut self, gpu: &Gpu) {
        if self.do_flare {
            let flare = self.measure_flare_reading_gpu(gpu);
            let chart_mean_exact =
                1.0 - vhsphys_core::geometry::BLACK_SQUARE_PH * vhsphys_core::geometry::BLACK_SQUARE_PH / TARGET_ASPECT;
            let fc = [
                flare[0] / chart_mean_exact,
                flare[1] / chart_mean_exact,
                flare[2] / chart_mean_exact,
            ];
            self.cam_u.set_flare_coeffs(fc);
            gpu.queue().write_buffer(&self.cam_u_buf, 0, self.cam_u.as_bytes());
        }

        if self.layout == CameraLayout::Stripe {
            self.align_stripe_gpu(gpu);
        }
    }

    fn measure_flare_reading_gpu(&mut self, gpu: &Gpu) -> [f64; 3] {
        let w = self.std.active_w;
        let h = self.std.active_h;
        let n_px = w * h;
        let half_sq = 0.5 * vhsphys_core::geometry::BLACK_SQUARE_PH;
        if self.use_shader_f64 {
            let mut planes = vec![1.0f64; 3 * n_px];
            for r in 0..h {
                for x in 0..w {
                    let (px, py) = self.std.picture_position_ph(r, x as f64);
                    if px.abs() <= half_sq && py.abs() <= half_sq {
                        let idx = r * w + x;
                        planes[idx] = 0.0;
                        planes[n_px + idx] = 0.0;
                        planes[2 * n_px + idx] = 0.0;
                    }
                }
            }
            gpu.queue().write_buffer(&self.planes_buf, 0, bytemuck::cast_slice(&planes));
        } else {
            let mut planes = vec![1.0f32; 3 * n_px];
            for r in 0..h {
                for x in 0..w {
                    let (px, py) = self.std.picture_position_ph(r, x as f64);
                    if px.abs() <= half_sq && py.abs() <= half_sq {
                        let idx = r * w + x;
                        planes[idx] = 0.0;
                        planes[n_px + idx] = 0.0;
                        planes[2 * n_px + idx] = 0.0;
                    }
                }
            }
            gpu.queue().write_buffer(&self.planes_buf, 0, bytemuck::cast_slice(&planes));
        }

        let mut steps = StepVec::new(self.use_shader_f64);
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cam_measure_flare"),
        });
        let bg = &self.optics_f0_bg[0];
        self.record_optics_from_planes(&mut encoder, bg, &mut steps);
        self.write_extra_steps(gpu, &steps);
        gpu.queue().submit(Some(encoder.finish()));

        if self.layout == CameraLayout::Stripe {
            // the stripe photocurrent has the guard rows ahead of the picture
            let n_scan_px = w * self.std.scan_rows();
            let mean = if self.use_shader_f64 {
                let p_vec = gpu.download_f64(&self.photo_bufs[0], n_scan_px);
                let r = GUARD_ROWS + h / 2;
                let cx = w / 2;
                ((cx - 1)..=(cx + 1)).map(|x| p_vec[r * w + x]).sum::<f64>() / 3.0
            } else {
                let p_vec = gpu.download_f32(&self.photo_bufs[0], n_scan_px);
                let r = GUARD_ROWS + h / 2;
                let cx = w / 2;
                ((cx - 1)..=(cx + 1)).map(|x| p_vec[r * w + x] as f64).sum::<f64>() / 3.0
            };
            let f = mean / self.channels[STRIPE_SLOT].peak_signal_na;
            [f; 3]
        } else {
            let idx = (h / 2) * w + (w / 2);
            if self.use_shader_f64 {
                let p_vec = gpu.download_f64(&self.photo_bufs[0], n_px * 3);
                std::array::from_fn(|ch| p_vec[idx * 3 + ch] / self.channels[ch].peak_signal_na)
            } else {
                let p_vec = gpu.download_f32(&self.photo_bufs[0], n_px * 3);
                std::array::from_fn(|ch| p_vec[idx * 3 + ch] as f64 / self.channels[ch].peak_signal_na)
            }
        }
    }

    fn align_stripe_gpu(&mut self, gpu: &Gpu) {
        let saved_stops = self.iris_stops;
        let saved_beam = self.beam_on;
        self.beam_on = true;
        self.set_iris_stops(gpu, 0.0);

        let w = self.std.active_w;
        let h = self.std.active_h;
        let white_rgb = vec![255u8; w * h * 3];

        // 1. Measure white card + capped lens at carrier_gain = 1.0 to extract carrier_gain.
        self.cam_u.set_carrier_gain(1.0);
        gpu.queue().write_buffer(&self.cam_u_buf, 0, self.cam_u.as_bytes());

        for _ in 0..ALIGN_FRAMES {
            let _ = self.read_target_only_gpu(gpu, &white_rgb, &white_rgb);
        }
        let w1 = self.stripe_align_measure_sig_in_place(gpu, ALIGN_WHITE_FRAME, 0);

        let n_scan_px = w * self.std.scan_rows();
        let dark_val = self.black[STRIPE_SLOT];
        let dark_bytes: Vec<u8> = if self.use_shader_f64 {
            let mut dark_sig = vec![0.0f64; 3 * n_scan_px];
            dark_sig[STRIPE_SLOT * n_scan_px..(STRIPE_SLOT + 1) * n_scan_px].fill(dark_val);
            bytemuck::cast_slice(&dark_sig).to_vec()
        } else {
            let mut dark_sig = vec![0.0f32; 3 * n_scan_px];
            dark_sig[STRIPE_SLOT * n_scan_px..(STRIPE_SLOT + 1) * n_scan_px].fill(dark_val as f32);
            bytemuck::cast_slice(&dark_sig).to_vec()
        };
        gpu.queue().write_buffer(&self.sig_buf, 0, &dark_bytes);
        let c1 = self.stripe_align_measure_sig_in_place(gpu, ALIGN_CAPPED_FRAME, 3);

        let a = 0.5 * ((w1[0] - c1[0]) + (w1[2] - c1[2]));
        let carrier_gain = if a.abs() > 1e-12 { 1.0 / a } else { 1.0 };
        self.cam_u.set_carrier_gain(carrier_gain);
        gpu.queue().write_buffer(&self.cam_u_buf, 0, self.cam_u.as_bytes());

        // 2. Measure white card + capped lens with updated carrier_gain -> floor & white levels.
        self.reset_to_frame_zero(gpu);
        for _ in 0..ALIGN_FRAMES {
            let _ = self.read_target_only_gpu(gpu, &white_rgb, &white_rgb);
        }
        let w_lvl = self.stripe_align_measure_sig_in_place(gpu, ALIGN_WHITE_FRAME, 0);

        gpu.queue().write_buffer(&self.sig_buf, 0, &dark_bytes);
        let c_lvl = self.stripe_align_measure_sig_in_place(gpu, ALIGN_CAPPED_FRAME, 3);

        let floor = c_lvl;
        let white = [w_lvl[0] - c_lvl[0], w_lvl[1] - c_lvl[1], w_lvl[2] - c_lvl[2]];
        self.alignment = Some(CameraStripeAlignment { carrier_gain, floor, white });
        self.cam_u.set_stripe_alignment(floor, white);
        gpu.queue().write_buffer(&self.cam_u_buf, 0, self.cam_u.as_bytes());

        self.reset_to_frame_zero(gpu);
        self.beam_on = saved_beam;
        self.set_iris_stops(gpu, saved_stops);
    }

    fn stripe_align_measure_sig_in_place(
        &self,
        gpu: &Gpu,
        noise_frame: i64,
        scratch_slot: u32,
    ) -> [f64; 3] {
        // Factory stripe alignment on CPU always amplifies with seeded head-amp noise.
        let fu = self.make_frame_uniforms_with(self.frame, noise_frame, false, true, false, 1.0, 0.0);
        gpu.queue().write_buffer(&self.frame_u_buf, 0, fu.as_bytes());
        let host_noise = self.upload_host_noise(gpu, noise_frame, self.picture_scan_rows());
        let mut steps = StepVec::new(self.use_shader_f64);
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cam_stripe_align_step"),
        });
        self.record_head_amp(&mut encoder, self.picture_scan_rows(), host_noise, &mut steps);
        self.record_stripe_decode(&mut encoder, 1.0, self.picture_scan_rows(), &mut steps);
        let mean_slot = self.push_step(&mut steps, [scratch_slot, 0, 0, 0], [0.0; 4]);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stripe_centre_mean_eval"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_stripe_centre_mean_eval);
            pass.set_bind_group(0, &self.post_bg, &[mean_slot]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.write_extra_steps(gpu, &steps);
        gpu.queue().submit(Some(encoder.finish()));

        let base = scratch_slot as usize;
        if self.use_shader_f64 {
            let out = gpu.download_f64(&self.proc_scratch_buf, 6);
            [out[base], out[base + 1], out[base + 2]]
        } else {
            let out = gpu.download_f32(&self.proc_scratch_buf, 6);
            [out[base] as f64, out[base + 1] as f64, out[base + 2] as f64]
        }
    }

    fn make_frame_uniforms(
        &self,
        frame: i64,
        noise_frame: i64,
        encode_bb: bool,
        same_f0_f1: bool,
        idle_has_burn_or_warm: bool,
    ) -> FrameUniformData {
        self.make_frame_uniforms_with(
            frame,
            noise_frame,
            encode_bb,
            same_f0_f1,
            idle_has_burn_or_warm,
            if self.noise_enabled { 1.0 } else { 0.0 },
            0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn make_frame_uniforms_with(
        &self,
        frame: i64,
        noise_frame: i64,
        encode_bb: bool,
        same_f0_f1: bool,
        idle_has_burn_or_warm: bool,
        noise_scale: f64,
        idle_dt_s: f64,
    ) -> FrameUniformData {
        let f_u = frame as u64;
        let nf_u = noise_frame as u64;
        let t0 = frame as f64 / self.std.frame_rate;
        let field_s = 0.5 / self.std.frame_rate;
        let n_px = (self.std.active_w * self.std.active_h) as u32;
        let u0 = [f_u as u32, (f_u >> 32) as u32, nf_u as u32, (nf_u >> 32) as u32];
        let u1 = [
            u32::from(self.has_prev_f1),
            u32::from(self.beam_on),
            u32::from(same_f0_f1),
            u32::from(encode_bb),
        ];
        let u2 = [self.std.dst_limit, u32::from(self.do_flare), 0, n_px.div_ceil(WG_256)];
        let u3 = [u32::from(idle_has_burn_or_warm), 0, 0, 0];
        if self.use_shader_f64 {
            FrameUniformData::F64(FrameUniformsF64 {
                u0,
                u1,
                u2,
                u3,
                frame_t0_s: t0,
                noise_scale,
                idle_dt_s,
                dark_settle_s: DARK_SETTLE_S,
                field_s,
                _pad0: 0.0,
            })
        } else {
            let t0_df = df_split(t0);
            let field_df = df_split(field_s);
            FrameUniformData::F32(FrameUniforms {
                u0,
                u1,
                u2,
                u3,
                f0: [t0_df[0], t0_df[1], noise_scale as f32, idle_dt_s as f32],
                f1: [DARK_SETTLE_S as f32, field_df[0], field_df[1], 0.0],
            })
        }
    }

    fn push_step(&self, steps: &mut StepVec, su: [u32; 4], sf: [f64; 4]) -> u32 {
        let slot = self.std.scan_rows() + steps.len();
        steps.push(su, sf);
        (slot * STEP_SLOT_BYTES) as u32
    }

    fn write_extra_steps(&self, gpu: &Gpu, steps: &StepVec) {
        if steps.is_empty() {
            return;
        }
        let byte_off = (self.std.scan_rows() * STEP_SLOT_BYTES) as u64;
        gpu.queue().write_buffer(&self.step_u_buf, byte_off, steps.as_bytes());
    }

    fn record_convolve_coarse(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bg: &wgpu::BindGroup,
        plane_idx: u32,
        kernel_idx: u32,
        weights: [f64; 2],
        steps: &mut StepVec,
    ) {
        let [direct_w, conv_w] = weights;
        let wg_px = (self.std.active_w * self.std.active_h) as u32;
        let wg_fft = ((OPTICS_NX * OPTICS_NY) as u32).div_ceil(WG_256);

        let splat_off = self.push_step(steps, [plane_idx, 0, 0, 0], [0.0; 4]);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("optics_splat"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_optics_splat);
            pass.set_bind_group(0, bg, &[splat_off]);
            pass.dispatch_workgroups(wg_fft, 1, 1);
        }

        let fwd_off = self.push_step(steps, [0; 4], [-1.0, 1.0, 0.0, 0.0]);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("optics_fft_rows_fwd"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_optics_fft_rows);
            pass.set_bind_group(0, bg, &[fwd_off]);
            pass.dispatch_workgroups(OPTICS_NY as u32, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("optics_fft_cols_fwd"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_optics_fft_cols);
            pass.set_bind_group(0, bg, &[fwd_off]);
            pass.dispatch_workgroups(OPTICS_NX as u32, 1, 1);
        }

        let mul_off = self.push_step(steps, [0, kernel_idx, 0, 0], [0.0; 4]);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("optics_mul_kernel"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_optics_mul_kernel);
            pass.set_bind_group(0, bg, &[mul_off]);
            pass.dispatch_workgroups(wg_fft, 1, 1);
        }

        let inv_row_off =
            self.push_step(steps, [0; 4], [1.0, 1.0 / OPTICS_NX as f64, 0.0, 0.0]);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("optics_fft_rows_inv"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_optics_fft_rows);
            pass.set_bind_group(0, bg, &[inv_row_off]);
            pass.dispatch_workgroups(OPTICS_NY as u32, 1, 1);
        }

        let inv_col_off =
            self.push_step(steps, [0; 4], [1.0, 1.0 / OPTICS_NY as f64, 0.0, 0.0]);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("optics_fft_cols_inv"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_optics_fft_cols);
            pass.set_bind_group(0, bg, &[inv_col_off]);
            pass.dispatch_workgroups(OPTICS_NX as u32, 1, 1);
        }

        let mix_off = self.push_step(steps, [plane_idx, 0, 0, 0], [direct_w, conv_w, 0.0, 0.0]);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("optics_mix"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_optics_mix);
            pass.set_bind_group(0, bg, &[mix_off]);
            pass.dispatch_workgroups(wg_px.div_ceil(WG_256), 1, 1);
        }
    }

    fn record_optics_from_planes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bg: &wgpu::BindGroup,
        steps: &mut StepVec,
    ) {
        let wg_px = ((self.std.active_w * self.std.active_h) as u32).div_ceil(WG_256);
        let wg_scan_px = ((self.std.active_w * self.std.scan_rows()) as u32).div_ceil(WG_256);
        let dummy_off = self.push_step(steps, [0; 4], [0.0; 4]);

        if self.layout == CameraLayout::ThreeTube {
            for ch in 0..3 {
                let op = self.optics_tables.channels[ch];
                if let Some(k_idx) = op.veil_kernel_idx {
                    self.record_convolve_coarse(
                        encoder,
                        bg,
                        ch as u32,
                        k_idx as u32,
                        [1.0 - op.veil_frac, op.veil_frac],
                        steps,
                    );
                }
            }
            for ch in 0..3 {
                let op = self.optics_tables.channels[ch];
                if let Some(k_idx) = op.hal_kernel_idx {
                    self.record_convolve_coarse(
                        encoder,
                        bg,
                        ch as u32,
                        k_idx as u32,
                        [1.0, op.hal_share],
                        steps,
                    );
                }
            }
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("three_tube_planes_to_photo"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_three_tube_planes_to_photo);
            pass.set_bind_group(0, bg, &[dummy_off]);
            pass.dispatch_workgroups(wg_px, 1, 1);
        } else {
            let op = self.optics_tables.channels[STRIPE_SLOT];
            if let Some(k_idx) = op.veil_kernel_idx {
                for c in 0..3u32 {
                    self.record_convolve_coarse(
                        encoder,
                        bg,
                        c,
                        k_idx as u32,
                        [1.0 - op.veil_frac, op.veil_frac],
                        steps,
                    );
                }
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("stripe_planes_to_light"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.p_stripe_planes_to_light);
                pass.set_bind_group(0, bg, &[dummy_off]);
                pass.dispatch_workgroups(self.std.active_h as u32, 1, 1);
            }
            if let Some(k_idx) = op.hal_kernel_idx {
                self.record_convolve_coarse(
                    encoder,
                    bg,
                    0,
                    k_idx as u32,
                    [1.0, op.hal_share],
                    steps,
                );
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("stripe_light_to_photo"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.p_stripe_light_to_photo);
                pass.set_bind_group(0, bg, &[dummy_off]);
                pass.dispatch_workgroups(wg_scan_px, 1, 1);
            }
        }
    }

    fn record_frame_to_photo(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bg: &wgpu::BindGroup,
        steps: &mut StepVec,
    ) {
        let wg_px = ((self.std.active_w * self.std.active_h) as u32).div_ceil(WG_256);
        let dummy_off = self.push_step(steps, [0; 4], [0.0; 4]);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("frame_to_linear"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_frame_to_linear);
            pass.set_bind_group(0, bg, &[dummy_off]);
            pass.dispatch_workgroups(wg_px, 1, 1);
        }
        self.record_optics_from_planes(encoder, bg, steps);
    }

    fn submit_target_scan(
        &self,
        gpu: &Gpu,
        mut encoder: wgpu::CommandEncoder,
        same_f0_f1: bool,
        steps: &mut StepVec,
    ) -> wgpu::CommandEncoder {
        let pair_idx = self.prev_slot * 2 + usize::from(same_f0_f1);
        let active_slots = self.cam_u.active_slots();
        let max_w_tgt = self.w_tgt.iter().copied().max().unwrap_or(self.std.active_w) as u32;
        let split_submits = self.chunk_target_scan;

        if split_submits {
            self.write_extra_steps(gpu, steps);
            gpu.queue().submit(Some(encoder.finish()));
            steps.clear();
            encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cam_target_scan"),
            });
        }

        let n_scan = self.std.scan_rows();
        if !self.has_bending || !self.beam_on {
            let chunk_stride = if split_submits { SCAN_CHUNK_ROWS * 2 } else { n_scan.max(1) };
            let mut chunk_offs = Vec::new();
            for field in 0..2 {
                let mut r0 = field;
                while r0 < n_scan {
                    let r1 = (r0 + chunk_stride).min(n_scan);
                    chunk_offs.push(self.push_step(steps, [r0 as u32, r1 as u32, 0, 0], [0.0; 4]));
                    r0 = r1;
                }
            }
            if split_submits {
                self.write_extra_steps(gpu, steps);
                steps.clear();
            }
            for (i, &off) in chunk_offs.iter().enumerate() {
                if split_submits && i > 0 {
                    gpu.queue().submit(Some(encoder.finish()));
                    encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("cam_scan_chunk"),
                    });
                }
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("scan_no_bend"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.p_scan_no_bend);
                pass.set_bind_group(0, &self.scan_bgs[pair_idx], &[off]);
                pass.dispatch_workgroups(max_w_tgt.div_ceil(WG_64), active_slots, 1);
            }
            if split_submits {
                gpu.queue().submit(Some(encoder.finish()));
                encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("cam_post_scan"),
                });
            }
        } else {
            let prep_bg = &self.bend_prep_bgs[pair_idx];
            let max_aim_wg = (max_w_tgt * self.max_band).div_ceil(WG_256);
            let max_elem_wg = (max_w_tgt * self.max_int_len).div_ceil(WG_256);
            let mut since_submit = 0usize;
            for field in 0..2 {
                for r in (field..n_scan).step_by(2) {
                    if split_submits && since_submit >= SCAN_CHUNK_ROWS {
                        gpu.queue().submit(Some(encoder.finish()));
                        encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("cam_bend_chunk"),
                        });
                        since_submit = 0;
                    }
                    let row_off = (r * STEP_SLOT_BYTES) as u32;
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bend_prepare_row"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.p_bend_prepare_row);
                        pass.set_bind_group(0, prep_bg, &[row_off]);
                        pass.dispatch_workgroups(max_w_tgt.div_ceil(WG_64), active_slots, 1);
                    }
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bend_capture_row"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.p_bend_capture_row);
                        pass.set_bind_group(0, &self.bend_step_bg, &[row_off]);
                        pass.dispatch_workgroups(max_aim_wg, active_slots, 1);
                    }
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bend_land_row"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.p_bend_land_row);
                        pass.set_bind_group(0, &self.bend_step_bg, &[row_off]);
                        pass.dispatch_workgroups(max_elem_wg, active_slots, 1);
                    }
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bend_share_row"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.p_bend_share_row);
                        pass.set_bind_group(0, &self.bend_step_bg, &[row_off]);
                        pass.dispatch_workgroups(max_w_tgt.div_ceil(WG_64), active_slots, 1);
                    }
                    since_submit += 1;
                }
            }
            if split_submits {
                gpu.queue().submit(Some(encoder.finish()));
                encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("cam_post_scan"),
                });
            }
        }

        let wg_px = ((self.std.active_w * n_scan) as u32).div_ceil(WG_256);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("convolve_horizontal_spot"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_convolve_horizontal_spot);
            pass.set_bind_group(0, &self.post_bg, &[0]);
            pass.dispatch_workgroups(wg_px, 1, active_slots);
        }
        encoder
    }

    /// Every scan row, guard rows included: what the electronics see in a frame.
    fn all_scan_rows(&self) -> std::ops::Range<usize> {
        0..self.std.scan_rows()
    }

    /// The picture's rows alone, as the factory alignment of a stripe camera reads them.
    fn picture_scan_rows(&self) -> std::ops::Range<usize> {
        GUARD_ROWS..GUARD_ROWS + self.std.active_h
    }

    /// Draws the host's head-amplifier noise of frame `n` for the scan rows `rows` and uploads it where the
    /// kernel reads it. Returns whether it did: without host noise the kernel draws its own.
    fn upload_host_noise(&self, gpu: &Gpu, n: i64, rows: std::ops::Range<usize>) -> bool {
        if !self.host_noise {
            return false;
        }
        if rows.is_empty() {
            return true;
        }
        let w = self.std.active_w;
        let per_row = 3 * host_noise_row_len(w);
        let channels: &[usize] = match self.layout {
            CameraLayout::ThreeTube => &[0, 1, 2],
            CameraLayout::Stripe => &[STRIPE_SLOT],
        };
        let standard = self.standard_enum();
        let seed = self.seed;
        let mut noise = vec![0.0f32; rows.len() * per_row];
        // The draws of the rows are independent of each other, so the rows share the cores.
        let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
        let rows_per_thread = rows.len().div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            for (k, chunk) in noise.chunks_mut(rows_per_thread * per_row).enumerate() {
                let first_row = rows.start + k * rows_per_thread;
                scope.spawn(move || {
                    fill_host_noise(standard, seed, n, w, first_row, channels, chunk);
                });
            }
        });
        let byte_offset = (rows.start * per_row * std::mem::size_of::<f32>()) as u64;
        gpu.queue().write_buffer(&self.host_noise_buf, byte_offset, bytemuck::cast_slice(&noise));
        true
    }

    /// Head amplifier over the scan rows `rows`; `host_noise` says the host's draws are uploaded for them.
    fn record_head_amp(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        rows: std::ops::Range<usize>,
        host_noise: bool,
        steps: &mut StepVec,
    ) {
        let active_slots = self.cam_u.active_slots();
        let off = self.push_step(
            steps,
            [u32::from(host_noise), rows.start as u32, rows.len() as u32, 0],
            [0.0; 4],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("head_amp_amplify"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.p_head_amp_amplify);
        pass.set_bind_group(0, &self.post_bg, &[off]);
        pass.dispatch_workgroups(rows.len() as u32, active_slots, 1);
    }

    /// Stripe decoder over the scan rows `rows`, in order: its 1 H separation reads the line before.
    fn record_stripe_decode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        gain_mult: f64,
        rows: std::ops::Range<usize>,
        steps: &mut StepVec,
    ) {
        let dummy = self.push_step(
            steps,
            [0, rows.start as u32, rows.len() as u32, 0],
            [gain_mult, 0.0, 0.0, 0.0],
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stripe_decode_pass1"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_stripe_decode_pass1);
            pass.set_bind_group(0, &self.post_bg, &[dummy]);
            pass.dispatch_workgroups(rows.len() as u32, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stripe_decode_pass2"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_stripe_decode_pass2);
            pass.set_bind_group(0, &self.post_bg, &[dummy]);
            pass.dispatch_workgroups(rows.len() as u32, 1, 1);
        }
    }

    fn record_processor(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        encode_bg: &wgpu::BindGroup,
        steps: &mut StepVec,
    ) {
        let wg_px = ((self.std.active_w * self.std.active_h) as u32).div_ceil(WG_256);
        let wg_scan_px = ((self.std.active_w * self.std.scan_rows()) as u32).div_ceil(WG_256);
        let dummy = self.push_step(steps, [0; 4], [0.0; 4]);
        if self.do_flare {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("proc_flare_reduce_pass1"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.p_proc_flare_reduce_pass1);
                pass.set_bind_group(0, &self.post_bg, &[dummy]);
                pass.dispatch_workgroups(wg_px, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("proc_flare_reduce_pass2"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.p_proc_flare_reduce_pass2);
                pass.set_bind_group(0, &self.post_bg, &[dummy]);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("proc_gamma_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_proc_gamma_pass);
            pass.set_bind_group(0, &self.post_bg, &[dummy]);
            pass.dispatch_workgroups(wg_scan_px, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("proc_aperture_and_encode"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_proc_aperture_and_encode);
            pass.set_bind_group(0, encode_bg, &[]);
            pass.dispatch_workgroups(wg_px, 1, 1);
        }
    }

    fn validate_rgb_slice(&self, rgb: &[u8], label: &str) -> Result<(), GpuError> {
        let expected = self.std.active_w * self.std.active_h * 3;
        if rgb.len() != expected {
            return Err(GpuError::InvalidInput(format!(
                "{label} length {} != expected {expected}",
                rgb.len()
            )));
        }
        Ok(())
    }

    fn upload_frames(&self, gpu: &Gpu, f0: &[u8], f1: &[u8]) -> Result<bool, GpuError> {
        self.validate_rgb_slice(f0, "f0")?;
        let same = std::ptr::eq(f0, f1) || f0 == f1;
        let w0 = pack_rgb_u8_to_u32(f0);
        gpu.queue().write_buffer(&self.rgb_f0_buf, 0, bytemuck::cast_slice(&w0));
        if !same {
            self.validate_rgb_slice(f1, "f1")?;
            let w1 = pack_rgb_u8_to_u32(f1);
            gpu.queue().write_buffer(&self.rgb_f1_buf, 0, bytemuck::cast_slice(&w1));
        }
        Ok(same)
    }

    fn read_target_only_gpu(&mut self, gpu: &Gpu, f0: &[u8], f1: &[u8]) -> usize {
        let same = self.upload_frames(gpu, f0, f1).expect("frame size mismatch");
        let cur_frame = self.frame;
        let fu = self.make_frame_uniforms(cur_frame, cur_frame, false, same, false);
        gpu.queue().write_buffer(&self.frame_u_buf, 0, fu.as_bytes());

        let f0_slot = (self.prev_slot + 1) % 3;
        let f1_slot = if same { f0_slot } else { (self.prev_slot + 2) % 3 };
        let mut steps = StepVec::new(self.use_shader_f64);
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cam_read_target"),
        });
        self.record_frame_to_photo(&mut encoder, &self.optics_f0_bg[f0_slot], &mut steps);
        if !same {
            self.record_frame_to_photo(&mut encoder, &self.optics_f1_bg[f1_slot], &mut steps);
        }
        encoder = self.submit_target_scan(gpu, encoder, same, &mut steps);
        self.write_extra_steps(gpu, &steps);
        gpu.queue().submit(Some(encoder.finish()));

        self.frame += 1;
        self.prev_slot = f1_slot;
        self.has_prev_f1 = true;
        f1_slot
    }

    /// The picture rows of the signal buffer, which holds the guard rows ahead of and behind them.
    fn download_sig_as_rows(&self, gpu: &Gpu, include_all_channels: bool) -> Vec<[Vec<f32>; 3]> {
        let w = self.std.active_w;
        let h = self.std.active_h;
        let n_scan_px = w * self.std.scan_rows();
        let flat: Vec<f32> = if self.use_shader_f64 {
            gpu.download_f64(&self.sig_buf, 3 * n_scan_px).into_iter().map(|v| v as f32).collect()
        } else {
            gpu.download_f32(&self.sig_buf, 3 * n_scan_px)
        };
        (0..h)
            .map(|r| {
                let row_off = (GUARD_ROWS + r) * w;
                std::array::from_fn(|ch| {
                    if !include_all_channels
                        && self.layout == CameraLayout::Stripe
                        && ch != STRIPE_SLOT
                    {
                        Vec::new()
                    } else {
                        flat[ch * n_scan_px + row_off..ch * n_scan_px + row_off + w].to_vec()
                    }
                })
            })
            .collect()
    }

    fn download_video_rows(&self, gpu: &Gpu) -> Vec<[Vec<f32>; 3]> {
        let w = self.std.active_w;
        let h = self.std.active_h;
        let n_px = w * h;
        let flat: Vec<f32> = if self.use_shader_f64 {
            gpu.download_f64(&self.video_out_buf, 3 * n_px).into_iter().map(|v| v as f32).collect()
        } else {
            gpu.download_f32(&self.video_out_buf, 3 * n_px)
        };
        (0..h)
            .map(|r| {
                let row_off = r * w;
                std::array::from_fn(|ch| flat[ch * n_px + row_off..ch * n_px + row_off + w].to_vec())
            })
            .collect()
    }

    /// Returns whether this camera instance executes using native `SHADER_F64` kernels.
    pub fn uses_shader_f64(&self) -> bool {
        self.use_shader_f64
    }

    /// Active channels as configured (`[R, G, B]`).
    pub fn channels(&self) -> &[TubeChannel; 3] {
        &self.channels
    }

    /// Settled dark-equilibrium reading per channel, nA (black clamp level).
    pub fn black(&self) -> [f64; 3] {
        self.black
    }

    /// Active television standard.
    pub fn standard(&self) -> VideoStandard {
        self.standard_enum()
    }

    fn standard_enum(&self) -> VideoStandard {
        if self.std.active_h == ntsc::consts::ACTIVE_H {
            VideoStandard::Ntsc
        } else {
            VideoStandard::Pal
        }
    }

    /// Target colour layout.
    pub fn layout(&self) -> CameraLayout {
        self.layout
    }

    /// Geometry specification (`GeometrySpec::NONE` when off).
    pub fn geometry(&self) -> &GeometrySpec {
        &self.geom
    }

    /// 3x3 spectral taking matrix in use.
    pub fn taking(&self) -> [[f64; 3]; 3] {
        self.taking
    }

    /// 3x3 colour matrix applied by the processing amplifier.
    pub fn colour_matrix(&self) -> [[f64; 3]; 3] {
        self.colour_mat
    }

    /// Stripe camera calibration alignment, or `None` for three tubes.
    pub fn stripe_alignment(&self) -> Option<CameraStripeAlignment> {
        self.alignment
    }

    /// Current frame index.
    pub fn frame(&self) -> i64 {
        self.frame
    }

    /// Current lens iris setting in stops.
    pub fn iris_stops(&self) -> f64 {
        self.iris_stops
    }

    /// Total device buffer footprint in bytes owned by this camera stage.
    pub fn vram_bytes(&self) -> usize {
        let single_bufs: u64 = [
            &self.cam_u_buf,
            &self.frame_u_buf,
            &self.step_u_buf,
            &self.rgb_f0_buf,
            &self.rgb_f1_buf,
            &self.planes_buf,
            &self._fft_buf,
            &self._optics_kernels_buf,
            &self._q_buf,
            &self._t_buf,
            &self._state_buf,
            &self._raw_cols_buf,
            &self._scan_table_buf,
            &self.sig_buf,
            &self._stripe_c0_buf,
            &self._stripe_y_buf,
            &self.gamma_buf,
            &self.video_out_buf,
            &self._bend_col_buf,
            &self._bend_captors_buf,
            &self._bend_landed_buf,
            &self._bend_row_bounds_buf,
            &self.proc_scratch_buf,
            &self._settled_buf,
            &self.host_noise_buf,
            &self.bb_template_y,
            &self.bb_template_cu,
            &self.bb_template_cv,
        ]
        .iter()
        .map(|b| b.size())
        .sum();
        let photo_bytes: u64 = self.photo_bufs.iter().map(wgpu::Buffer::size).sum();
        (single_bufs + photo_bytes + self._internal_bb.size_bytes()) as usize
    }

    /// Switch the electron beam on or off, cancelling any pending switch-on from `beam_off_s`.
    pub fn set_beam_on(&mut self, on: bool) {
        self.beam_on = on;
        self.beam_on_at = None;
    }

    /// Enable or disable head-amplifier stochastic noise injection.
    pub fn set_noise_enabled(&mut self, enabled: bool) {
        self.noise_enabled = enabled;
    }

    /// Update the iris exposure setting in stops for subsequent frames.
    pub fn set_iris_stops(&mut self, gpu: &Gpu, iris_stops: f64) {
        self.iris_stops = iris_stops;
        let exposure = iris_stops.exp2();
        let linear_light: Vec<f64> =
            (0..256).map(|v| oetf_inverse(v as f64 / 255.0) * exposure).collect();
        self.cam_u.set_linear_light(&linear_light);
        gpu.queue().write_buffer(&self.cam_u_buf, 0, self.cam_u.as_bytes());
    }

    /// Advance target dark state for `seconds` (rounded to whole frames) with lens capped.
    pub fn idle(&mut self, gpu: &Gpu, seconds: f64) {
        let n = (seconds * self.std.frame_rate).round().max(0.0) as i64;
        if n <= 0 {
            return;
        }
        let dt = n as f64 / self.std.frame_rate;
        let max_w_tgt = self.w_tgt.iter().copied().max().unwrap_or(self.std.active_w) as u32;
        let wg_x = max_w_tgt.div_ceil(WG_256);
        let active_slots = self.cam_u.active_slots();
        let noise_scale = if self.noise_enabled { 1.0 } else { 0.0 };

        if self.beam_on {
            self.frame += n;
            let fu = self.make_frame_uniforms_with(
                self.frame,
                self.frame,
                false,
                true,
                false,
                noise_scale,
                dt,
            );
            gpu.queue().write_buffer(&self.frame_u_buf, 0, fu.as_bytes());
            let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cam_idle_beam_on"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("idle_beam_on"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.p_idle_beam_on);
                pass.set_bind_group(0, &self.settle_idle_bg, &[]);
                pass.dispatch_workgroups(wg_x, active_slots, 1);
            }
            if self.has_prev_f1 {
                encoder.clear_buffer(&self.photo_bufs[self.prev_slot], 0, None);
            }
            gpu.queue().submit(Some(encoder.finish()));
        } else {
            let fu = self.make_frame_uniforms_with(
                self.frame,
                self.frame,
                false,
                true,
                false,
                noise_scale,
                dt,
            );
            gpu.queue().write_buffer(&self.frame_u_buf, 0, fu.as_bytes());
            let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cam_idle_beam_off"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("idle_beam_off"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.p_idle_beam_off);
                pass.set_bind_group(0, &self.settle_idle_bg, &[]);
                pass.dispatch_workgroups(wg_x, active_slots, 1);
            }
            if self.has_prev_f1 {
                encoder.clear_buffer(&self.photo_bufs[self.prev_slot], 0, None);
            }
            gpu.queue().submit(Some(encoder.finish()));
            self.frame += n;
        }
    }

    /// Expose field 0 to `f0` and field 1 to `f1`, read raw target currents (before head amp).
    pub fn read(
        &mut self,
        gpu: &Gpu,
        f0: &[u8],
        f1: &[u8],
    ) -> Result<CameraTargetSignal, GpuError> {
        self.validate_rgb_slice(f0, "f0")?;
        self.validate_rgb_slice(f1, "f1")?;
        let _ = self.read_target_only_gpu(gpu, f0, f1);
        Ok(CameraTargetSignal { rows: self.download_sig_as_rows(gpu, false) })
    }

    /// Run read + head amp + stripe decoder (when `Stripe`) and alignment scale, returning decoded
    /// linear light with white 1.0, or `Ok(None)` in `ThreeTube` mode.
    pub fn stripe_colour(
        &mut self,
        gpu: &Gpu,
        f0: &[u8],
        f1: &[u8],
    ) -> Result<Option<Vec<[Vec<f32>; 3]>>, GpuError> {
        if self.layout != CameraLayout::Stripe {
            return Ok(None);
        }
        self.validate_rgb_slice(f0, "f0")?;
        self.validate_rgb_slice(f1, "f1")?;
        let same = self.upload_frames(gpu, f0, f1)?;
        let cur_frame = self.frame;
        let fu = self.make_frame_uniforms(cur_frame, cur_frame, false, same, false);
        gpu.queue().write_buffer(&self.frame_u_buf, 0, fu.as_bytes());
        let host_noise =
            self.noise_enabled && self.upload_host_noise(gpu, cur_frame, self.all_scan_rows());

        let f0_slot = (self.prev_slot + 1) % 3;
        let f1_slot = if same { f0_slot } else { (self.prev_slot + 2) % 3 };
        let mut steps = StepVec::new(self.use_shader_f64);
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cam_stripe_colour"),
        });
        self.record_frame_to_photo(&mut encoder, &self.optics_f0_bg[f0_slot], &mut steps);
        if !same {
            self.record_frame_to_photo(&mut encoder, &self.optics_f1_bg[f1_slot], &mut steps);
        }
        encoder = self.submit_target_scan(gpu, encoder, same, &mut steps);
        self.record_head_amp(&mut encoder, self.all_scan_rows(), host_noise, &mut steps);
        self.record_stripe_decode(&mut encoder, 1.0, self.all_scan_rows(), &mut steps);
        let wg_px = ((self.std.active_w * self.std.scan_rows()) as u32).div_ceil(WG_256);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stripe_apply_alignment"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_stripe_apply_alignment);
            pass.set_bind_group(0, &self.post_bg, &[0]);
            pass.dispatch_workgroups(wg_px, 1, 1);
        }
        self.write_extra_steps(gpu, &steps);
        gpu.queue().submit(Some(encoder.finish()));

        self.frame += 1;
        self.prev_slot = f1_slot;
        self.has_prev_f1 = true;
        Ok(Some(self.download_sig_as_rows(gpu, true)))
    }

    fn run_video_and_optional_bb(
        &mut self,
        gpu: &Gpu,
        f0: &[u8],
        f1: &[u8],
        dst: Option<&BasebandGpu>,
    ) -> Result<(), GpuError> {
        if let Some(at) = self.beam_on_at {
            if self.frame >= at {
                self.beam_on = true;
                self.beam_on_at = None;
            }
        }
        let same = self.upload_frames(gpu, f0, f1)?;
        let cur_frame = self.frame;
        let fu = self.make_frame_uniforms(cur_frame, cur_frame, dst.is_some(), same, false);
        gpu.queue().write_buffer(&self.frame_u_buf, 0, fu.as_bytes());
        let host_noise =
            self.noise_enabled && self.upload_host_noise(gpu, cur_frame, self.all_scan_rows());

        let custom_encode_bg = dst.map(|bb| {
            assert_eq!(bb.standard, self.standard_enum(), "BasebandGpu standard mismatch");
            Self::make_encode_bg(
                gpu.device(),
                &self.encode_bgl,
                &self.cam_u_buf,
                &self.frame_u_buf,
                &self.gamma_buf,
                &self.video_out_buf,
                bb,
            )
        });

        let f0_slot = (self.prev_slot + 1) % 3;
        let f1_slot = if same { f0_slot } else { (self.prev_slot + 2) % 3 };
        let mut steps = StepVec::new(self.use_shader_f64);
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cam_video_bb"),
        });

        if let Some(bb) = dst {
            let bytes = (self.std.frame_bb * std::mem::size_of::<f32>()) as u64;
            encoder.copy_buffer_to_buffer(&self.bb_template_y, 0, &bb.y, 0, bytes);
            encoder.copy_buffer_to_buffer(&self.bb_template_cu, 0, &bb.cu, 0, bytes);
            encoder.copy_buffer_to_buffer(&self.bb_template_cv, 0, &bb.cv, 0, bytes);
        }

        self.record_frame_to_photo(&mut encoder, &self.optics_f0_bg[f0_slot], &mut steps);
        if !same {
            self.record_frame_to_photo(&mut encoder, &self.optics_f1_bg[f1_slot], &mut steps);
        }
        encoder = self.submit_target_scan(gpu, encoder, same, &mut steps);
        self.record_head_amp(&mut encoder, self.all_scan_rows(), host_noise, &mut steps);
        if self.layout == CameraLayout::Stripe {
            self.record_stripe_decode(&mut encoder, 1.0, self.all_scan_rows(), &mut steps);
        }
        let enc_bg = custom_encode_bg.as_ref().unwrap_or(&self.encode_internal_bg);
        self.record_processor(&mut encoder, enc_bg, &mut steps);
        self.write_extra_steps(gpu, &steps);
        gpu.queue().submit(Some(encoder.finish()));

        self.frame += 1;
        self.prev_slot = f1_slot;
        self.has_prev_f1 = true;
        Ok(())
    }

    /// Scan `f0` and `f1` and run full camera electronics into [`CameraVideoOut`].
    pub fn video(
        &mut self,
        gpu: &Gpu,
        f0: &[u8],
        f1: &[u8],
    ) -> Result<CameraVideoOut, GpuError> {
        self.run_video_and_optional_bb(gpu, f0, f1, None)?;
        Ok(CameraVideoOut { rows: self.download_video_rows(gpu) })
    }

    /// Expose fields `f0` and `f1` and encode continuous camera output directly into VRAM `dst`
    /// (`BasebandGpu`), ready for `RecordKernel::encode` with zero intermediate `u8` quantisation.
    pub fn encode_fields_to_vram(
        &mut self,
        gpu: &Gpu,
        f0: &[u8],
        f1: &[u8],
        dst: &BasebandGpu,
    ) -> Result<(), GpuError> {
        self.run_video_and_optional_bb(gpu, f0, f1, Some(dst))
    }

    /// Expose both fields to `frame_rgb` and encode directly into VRAM `dst` (`BasebandGpu`).
    pub fn encode_baseband_to_vram(
        &mut self,
        gpu: &Gpu,
        frame_rgb: &[u8],
        dst: &BasebandGpu,
    ) -> Result<(), GpuError> {
        self.encode_fields_to_vram(gpu, frame_rgb, frame_rgb, dst)
    }

    /// Expose fields `f0` and `f1` and download encoded continuous baseband `(y, cu, cv)`.
    pub fn encode_fields(
        &mut self,
        gpu: &Gpu,
        f0: &[u8],
        f1: &[u8],
    ) -> Result<BasebandOut, GpuError> {
        let bb = BasebandGpu::new(gpu, self.standard_enum());
        self.encode_fields_to_vram(gpu, f0, f1, &bb)?;
        Ok(bb.download(gpu))
    }

    /// Expose both fields to `frame_rgb` and download encoded continuous baseband `(y, cu, cv)`.
    pub fn encode_baseband(
        &mut self,
        gpu: &Gpu,
        frame_rgb: &[u8],
    ) -> Result<BasebandOut, GpuError> {
        self.encode_fields(gpu, frame_rgb, frame_rgb)
    }

    /// Process a single RGB frame and return the quantised 8-bit `Frame`.
    pub fn process_frame(&mut self, gpu: &Gpu, frame_rgb: &[u8]) -> Result<Frame, GpuError> {
        let vid = self.video(gpu, frame_rgb, frame_rgb)?;
        let w = self.std.active_w;
        let h = self.std.active_h;
        let mut out = Frame::new(w, h);
        for (r, chans) in vid.rows.iter().enumerate() {
            for x in 0..w {
                let p = (r * w + x) * 3;
                for (k, chan) in chans.iter().enumerate() {
                    out.rgb[p + k] = (255.0f32 * chan[x]).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Ok(out)
    }
}

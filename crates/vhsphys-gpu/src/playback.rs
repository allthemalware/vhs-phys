//! Streaming VRAM playback engine with 3-slot track caching and async staging.

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{PI, SQRT_2, TAU};
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak, mpsc};

use bytemuck::{Pod, Zeroable};
use vhsphys_core::dsp::kaiser_lowpass;
use vhsphys_core::frame::Frame;
use vhsphys_core::interference_params::{InterferenceLanes, InterferenceParams};
use vhsphys_core::standard::TvStandard;
use vhsphys_core::tube::TubeKind;
use vhsphys_core::{ntsc, pal};
use wgpu::util::DeviceExt;

use crate::agc_doc::{
    AgcKernel, AgcParams, AgcWorkspace, DocKernel, DocParams, DocWorkspace, storage_u32,
};
use crate::boxcar::{Boxcar, BoxcarWorkspace, azimuth_window};
use crate::camera::{BasebandGpu, CameraConfig, CameraTubeGpu};
use crate::context::{Gpu, GpuError};
use crate::crt::{CrtConfig, CrtKernel, CrtWorkspace};
use crate::deck_ops::{
    DeckOps, HeadNoiseParams, NoiseKey, ProdToIreParams, ReduceOp, SupplyDisturbanceParams,
    contour_delay_samples, contour_fade_len, contour_is_active,
};
use crate::decode::{DecodeConfig, DecodeKernel, DecodeWorkspace};
use crate::discriminator::{Discriminator, DiscriminatorWorkspace};
use crate::fir::Fir;
use crate::iir::{BiquadCoeffs, IirCascade, IirWorkspace, Initial, butter_hp, butter_lp};
use crate::interference::{RfPickupKernel, head_signal_gain, pickup_lanes_move};
use crate::pulse::{GpuTransition, PulseControls, PulseParams, PulseRenderer};
use crate::record::{RecordConfig, RecordKernel, RecordWorkspace};
use crate::sub_deemphasis::{SubDeemphasisGpu, SubDeemphasisParams};
use crate::MAX_LEN;

/// Byte size of one f32 sample.
const F32_BYTES: u64 = std::mem::size_of::<f32>() as u64;

/// Byte size of one u32 mask sample.
const U32_BYTES: u64 = std::mem::size_of::<u32>() as u64;

/// Byte size of one packed GPU transition record.
const TRANSITION_BYTES: u64 = std::mem::size_of::<GpuTransition>() as u64;

/// Number of helical track buffers kept warm in VRAM `[n-1, n, n+1]`.
const RING_SLOTS: usize = 3;

/// Number of asynchronous host readback staging slots for overlapped execution.
const STAGING_SLOTS: usize = 2;

/// Bounded GPU transition cache covering up to `[n-3..n+3]` plus lookahead without aliasing.
const TR_CACHE_CAP: usize = 8;

/// Number of recorded tracks retained in the device transition ring `[n-2..n+2]`.
const TR_RING_SLOTS: usize = 5;

/// Pre-allocated transition capacity per `tr_ring` slot bounding worst-case 6 MHz PAL `N_trk`.
const TR_RING_CAP_ELEMS: usize = 327_680;

/// Maximum source `Baseband` frames retained in the VRAM upload cache across tracks and fields.
const BB_FRAME_CACHE_CAP: usize = 10;

/// Bounded cache capacity for compiled head-resonance peaking overrides.
const RES_OVERRIDE_CACHE_CAP: usize = 8;

/// Number of active field baseband slots kept resident in VRAM `[2k, 2k+1, 2k+2, 2k+3]`.
const FIELD_BB_RING_SLOTS: usize = 4;

/// Bounded cache capacity for animated per-frame CRT magnet interference kernels.
const CRT_OVERRIDE_CACHE_CAP: usize = 8;

/// Workgroup size for the GPU RGB8 -> Baseband Y/Cu/Cv encoder pass.
const ENCODE_FRAME_WG_SIZE: u32 = 256;

/// PAL vertical blanking half-line picture cutoff (`1245 * HALF_LINE_BB`).
const PAL_CARRIES_PICTURE_LIMIT: u32 = 566_475;

const ENCODE_FRAME_WGSL: &str = r#"
struct EncodeFrameUniforms {
    active_w: u32,
    active_h: u32,
    active_start: u32,
    bb_per_line: u32,
    field0_first_line: u32,
    field1_first_line: u32,
    dst_limit: u32,
    zero_mask: u32,
    setup_ire: f32,
    video_span_ire: f32,
    _pad1: f32,
    _pad2: f32,
    byte_to_unit: array<vec4<f32>, 64>,
}

@group(0) @binding(0) var<uniform> u: EncodeFrameUniforms;
@group(0) @binding(1) var<storage, read> rgb_u32: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_y: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_cu: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_cv: array<f32>;

fn read_unit(byte_idx: u32) -> f32 {
    let word = rgb_u32[byte_idx >> 2u];
    let shift = (byte_idx & 3u) * 8u;
    let b = (word >> shift) & 0xFFu;
    return u.byte_to_unit[b >> 2u][b & 3u];
}

fn no_fma(v: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(v) ^ u.zero_mask);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = u.active_w * u.active_h;
    if (idx >= total) {
        return;
    }
    let row = idx / u.active_w;
    let x = idx - row * u.active_w;
    let field = row & 1u;
    let first_line = select(u.field0_first_line, u.field1_first_line, field != 0u);
    let line = first_line + (row >> 1u);
    let dst = line * u.bb_per_line + u.active_start + x;
    if (dst >= u.dst_limit) {
        return;
    }
    let base = idx * 3u;
    let r = read_unit(base);
    let g = read_unit(base + 1u);
    let b = read_unit(base + 2u);
    let yr = no_fma(0.299 * r);
    let yg = no_fma(0.587 * g);
    let yb = no_fma(0.114 * b);
    let y = no_fma(yr + yg) + yb;
    let cu = no_fma(0.492 * no_fma(b - y));
    let cv = no_fma(0.877 * no_fma(r - y));
    out_y[dst] = u.setup_ire + no_fma(u.video_span_ire * y);
    out_cu[dst] = no_fma(u.video_span_ire * cu);
    out_cv[dst] = no_fma(u.video_span_ire * cv);
}
"#;

/// Internal `RecordWorkspace` sizing constants for exact VRAM byte reporting.
const RECORD_WG_SIZE: usize = 256;
const RECORD_PHASE_BLOCK_K: usize = 8;
const RECORD_FSM_ITEMS: usize = 4;
const RECORD_FSM_BLOCK: usize = RECORD_WG_SIZE * RECORD_FSM_ITEMS;
const MIN_STORAGE_BYTES: u64 = 4;

/// Minimum element capacity for newly allocated cached transition buffers.
const MIN_TR_CACHE_ELEMS: usize = 1024;

/// Control array stride in RF samples matching `vhsphys-core`.
const CONTROL_STRIDE: usize = ntsc::head::STRIDE;

/// Guard tail length matching `Controls::new` (`len / STRIDE + 3`).
const CONTROL_TAIL_LEN: usize = 3;

/// Five neighbouring track offsets relative to primary track `0`.
const LATERAL_CHANNELS: usize = 5;

/// Track offset table matching `vhsphys_core::tracking::NEIGHBOURS`.
const NEIGHBOURS: [i64; LATERAL_CHANNELS] = [-2, -1, 0, 1, 2];

/// Channel index for primary track `j = 0` inside `lateral`.
const PRIMARY_LATERAL_IDX: usize = 2;

/// Minimum lateral peak weight before skipping an adjacent crosstalk track.
const MIN_LATERAL_WEIGHT: f32 = 0.003;

/// Minimum opposite-azimuth smoothing angle multiplier (`2 * AZIMUTH_DEG`).
const OPPOSITE_AZIMUTH_SCALE: f64 = 2.0;

/// Minimum azimuth boxcar window width triggering smoothing rather than pass-through.
const MIN_AZIMUTH_WINDOW: usize = 2;

/// Philox stream identifier matching CPU `pipeline::STREAM_HEAD`.
const STREAM_HEAD: u64 = 1;

/// Pole-face contour low-pass Butterworth filter order.
const CONTOUR_ORDER: usize = 2;

/// Pole-face contour low-pass corner frequency in Hz.
const CONTOUR_CORNER_HZ: f64 = 1.2e6;

/// Factor splitting contour amplitude symmetrically between leading and trailing echoes.
const CONTOUR_HALF_SCALE: f64 = 0.5;

/// Media AM envelope one-pole low-pass cutoff in Hz.
const AM_LPF_HZ: f64 = 0.5e6;

/// Colour-under extraction Butterworth low-pass order.
const CHROMA_LPF_ORDER: usize = 4;

/// FM limiter path Butterworth high-pass order.
const FM_HPF_ORDER: usize = 4;

/// Kaiser stopband attenuation in dB for baseband video low-pass FIR design.
const LUMA_FIR_ATTEN_DB: f64 = 55.0;

/// Minimum AGC gain clamp matching `electronics.rs`.
const AGC_MIN_GAIN: f64 = 0.25;

/// Nominal FM discriminator delay-line length in RF samples matching `electronics.rs`.
const DEMOD_DELAY_NOMINAL: f64 = 3.0;

/// Delay-line discriminator idle product factor `1 - 4 * f * tau`.
const DISCRIM_FOUR_F_TAU: f64 = 4.0;

/// Carrier frequency offset above sync tip defining nominal head output in Hz.
const NOMINAL_CARRIER_OFFSET_HZ: f64 = 0.5e6;

/// Scalar statistics slots allocated inside `stats_buf`.
const STATS_LEN: usize = 8;

/// Index of captured initial sample `y[0]` for settled `deemph` and `sub_deemphasis`.
const STAT_Y0: usize = 0;

/// Index of captured line mean DC scalar `mid` for coupling HPF and aperture corrector.
const STAT_MID: usize = 1;

/// Index of captured mean active dropout fraction over `[bb_warm..bb_warm + field_bb)`.
const STAT_DOC: usize = 2;

/// Index of captured carrier RMS over `[seg_warm..seg_warm + field_rf)` prior to EQ.
const STAT_RMS: usize = 3;

/// Internal `IirWorkspace` constants for exact VRAM byte reporting.
const IIR_BLOCK_K: usize = 16;
const IIR_WG_SIZE: usize = 128;
const IIR_PAIR_STATE_BYTES: u64 = 32;

/// Internal `BoxcarWorkspace`/`AgcWorkspace`/`DocWorkspace` constants for VRAM byte reporting.
const SCAN_BLOCK_K: usize = 8;
const SCAN_WG_SIZE: usize = 256;
const DF32_BYTES: u64 = 8;
const AGC_META_BYTES: u64 = 16;

/// Adjacent track offset multiplier relative to one horizontal RF line (`1.5 H` at SP).
const SP_ADJ_OFFSET_LINES_NUM: usize = 3;
const SP_ADJ_OFFSET_LINES_DEN: usize = 2;

/// Television format rules governing RF sample rate, line geometry, and FM levels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VideoStandard {
    Ntsc,
    Pal,
}

impl VideoStandard {
    /// Maps a `vhsphys-core` television standard onto its RF tape playback standard.
    ///
    /// `TvStandard::Pal60` uses a 525-line NTSC RF/deck path and only differs downstream in chroma
    /// decoding.
    pub fn from_core(std: TvStandard) -> Self {
        match std {
            TvStandard::Pal => Self::Pal,
            TvStandard::Ntsc | TvStandard::Pal60 => Self::Ntsc,
        }
    }

    /// Number of RF samples per horizontal line (`2730`).
    pub const fn rf_per_line(self) -> usize {
        match self {
            Self::Ntsc => ntsc::consts::RF_PER_LINE,
            Self::Pal => pal::consts::RF_PER_LINE,
        }
    }

    /// Number of baseband samples per horizontal line (`910`).
    pub const fn bb_per_line(self) -> usize {
        match self {
            Self::Ntsc => ntsc::consts::BB_PER_LINE,
            Self::Pal => pal::consts::BB_PER_LINE,
        }
    }

    /// RF-to-baseband oversampling factor (`3`).
    pub const fn os(self) -> usize {
        match self {
            Self::Ntsc => ntsc::consts::OS,
            Self::Pal => pal::consts::OS,
        }
    }

    /// RF samples in one nominal field (`716_625` NTSC, `853_125` PAL).
    pub const fn field_rf(self) -> usize {
        match self {
            Self::Ntsc => ntsc::consts::FIELD_RF,
            Self::Pal => pal::consts::FIELD_RF,
        }
    }

    /// Baseband samples in one nominal field (`238_875` NTSC, `284_375` PAL).
    pub const fn field_bb(self) -> usize {
        match self {
            Self::Ntsc => ntsc::consts::FIELD_BB,
            Self::Pal => pal::consts::FIELD_BB,
        }
    }

    /// Baseband samples in one complete interlaced frame (`477_750` NTSC, `568_750` PAL).
    pub const fn frame_bb(self) -> usize {
        match self {
            Self::Ntsc => ntsc::consts::FRAME_BB,
            Self::Pal => pal::consts::FRAME_BB,
        }
    }

    /// Overlap margin rendered on each end of a track window (`10_920`).
    pub const fn track_margin_rf(self) -> usize {
        match self {
            Self::Ntsc => ntsc::consts::TRACK_MARGIN_RF,
            Self::Pal => pal::consts::TRACK_MARGIN_RF,
        }
    }

    /// Warm-up margin on each end of an assembled playback segment (`5_460`).
    pub const fn segment_warm_rf(self) -> usize {
        match self {
            Self::Ntsc => ntsc::consts::SEGMENT_WARM_RF,
            Self::Pal => pal::consts::SEGMENT_WARM_RF,
        }
    }

    /// Head-switch lead before field vertical interval in RF samples (`17_745` NTSC, `24_570` PAL).
    pub const fn switch_lead_rf(self) -> usize {
        match self {
            Self::Ntsc => ntsc::consts::SWITCH_LEAD_RF,
            Self::Pal => pal::consts::SWITCH_LEAD_RF,
        }
    }

    /// Rendered track buffer length in RF samples (`N_trk = FIELD_RF + 2 * TRACK_MARGIN_RF`).
    pub const fn track_len_rf(self) -> usize {
        self.field_rf() + 2 * self.track_margin_rf()
    }

    /// Assembled segment buffer length in RF samples (`N_seg = FIELD_RF + 2 * SEGMENT_WARM_RF`).
    pub const fn segment_len_rf(self) -> usize {
        self.field_rf() + 2 * self.segment_warm_rf()
    }

    /// Assembled segment baseband length (`N_bb = N_seg / OS`).
    pub const fn segment_len_bb(self) -> usize {
        self.segment_len_rf() / self.os()
    }

    /// Baseband warm-up sample offset `a` before the active field `[a..a + field_bb)`.
    pub const fn bb_warm_offset(self) -> usize {
        self.segment_warm_rf() / self.os()
    }

    /// Expected length of control and lateral interpolation arrays (`N_trk / STRIDE + 3`).
    pub const fn control_len(self) -> usize {
        self.track_len_rf() / CONTROL_STRIDE + CONTROL_TAIL_LEN
    }

    /// RF sample rate in Hz.
    pub const fn fs_rf(self) -> f64 {
        match self {
            Self::Ntsc => ntsc::consts::FS_RF,
            Self::Pal => pal::consts::FS_RF,
        }
    }

    /// Baseband sample rate in Hz.
    pub const fn fs_bb(self) -> f64 {
        match self {
            Self::Ntsc => ntsc::consts::FS_BB,
            Self::Pal => pal::consts::FS_BB,
        }
    }

    /// Head travel distance per RF sample in micrometres.
    pub const fn um_per_sample(self) -> f64 {
        match self {
            Self::Ntsc => ntsc::consts::UM_PER_SAMPLE,
            Self::Pal => pal::consts::UM_PER_SAMPLE,
        }
    }

    /// Nominal azimuth angle magnitude in degrees (`6.0`).
    pub const fn azimuth_deg(self) -> f64 {
        match self {
            Self::Ntsc => ntsc::consts::AZIMUTH_DEG,
            Self::Pal => pal::consts::AZIMUTH_DEG,
        }
    }

    /// Luma FM sync-tip frequency in Hz.
    pub const fn f_sync_tip(self) -> f64 {
        match self {
            Self::Ntsc => ntsc::consts::F_SYNC_TIP,
            Self::Pal => pal::consts::F_SYNC_TIP,
        }
    }

    /// Sync-tip video level in IRE.
    pub const fn sync_ire(self) -> f32 {
        match self {
            Self::Ntsc => ntsc::consts::SYNC_IRE,
            Self::Pal => pal::consts::SYNC_IRE,
        }
    }

    /// FM deviation sensitivity in Hz per IRE.
    pub const fn hz_per_ire(self) -> f64 {
        match self {
            Self::Ntsc => ntsc::consts::HZ_PER_IRE,
            Self::Pal => pal::consts::HZ_PER_IRE,
        }
    }

    /// Nominal carrier midpoint frequency in Hz (`F_SYNC_TIP + 0.5 MHz`).
    pub const fn nominal_carrier_hz(self) -> f64 {
        self.f_sync_tip() + NOMINAL_CARRIER_OFFSET_HZ
    }

    /// Main pre-emphasis / de-emphasis time constant in seconds.
    pub const fn pre_emph_tau(self) -> f64 {
        match self {
            Self::Ntsc => ntsc::consts::PRE_EMPH_TAU,
            Self::Pal => pal::consts::PRE_EMPH_TAU,
        }
    }

    /// Main pre-emphasis / de-emphasis boost ratio.
    pub const fn pre_emph_ratio(self) -> f64 {
        match self {
            Self::Ntsc => ntsc::consts::PRE_EMPH_RATIO,
            Self::Pal => pal::consts::PRE_EMPH_RATIO,
        }
    }

    /// Global RF sample index where head `field_n` takes over playback.
    pub const fn switch_time(self, field_n: i64) -> i64 {
        field_n * (self.field_rf() as i64) - (self.switch_lead_rf() as i64)
    }

    /// Global RF origin and length `(g0, N_trk)` for rendered track `track_n`.
    pub const fn track_window(self, track_n: i64) -> (i64, usize) {
        (
            self.switch_time(track_n) - (self.track_margin_rf() as i64),
            self.track_len_rf(),
        )
    }

    /// Global RF origin and length `(s0, N_seg)` for assembled segment `field_n`.
    pub const fn segment_window(self, field_n: i64) -> (i64, usize) {
        (
            self.switch_time(field_n) - (self.segment_warm_rf() as i64),
            self.segment_len_rf(),
        )
    }
}

/// Tape transport speed governing adjacent track offset and crosstalk geometry.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TapeSpeedMode {
    #[default]
    Sp,
    Lp,
    Ep,
}

impl TapeSpeedMode {
    /// Converts `ntsc::format::TapeSpeed` into `TapeSpeedMode`.
    pub fn from_ntsc(speed: ntsc::format::TapeSpeed) -> Self {
        match speed {
            ntsc::format::TapeSpeed::Sp => Self::Sp,
            ntsc::format::TapeSpeed::Lp => Self::Lp,
            ntsc::format::TapeSpeed::Ep => Self::Ep,
        }
    }

    /// Converts `pal::format::TapeSpeed` into `TapeSpeedMode`.
    pub fn from_pal(speed: pal::format::TapeSpeed) -> Self {
        match speed {
            pal::format::TapeSpeed::Sp => Self::Sp,
            pal::format::TapeSpeed::Lp => Self::Lp,
            pal::format::TapeSpeed::Ep => Self::Ep,
        }
    }

    /// Fraction of nominal SP tape speed (`1.0`, `0.5`, `1.0 / 3.0`).
    pub fn ratio(self) -> f64 {
        match self {
            Self::Sp => 1.0,
            Self::Lp => 0.5,
            Self::Ep => 1.0 / 3.0,
        }
    }

    /// Along-track offset between adjacent tracks in RF samples (`1.5 H * ratio`).
    pub fn adjacent_track_offset_rf(self, std: VideoStandard) -> f64 {
        ((std.rf_per_line() * SP_ADJ_OFFSET_LINES_NUM) / SP_ADJ_OFFSET_LINES_DEN) as f64
            * self.ratio()
    }
}

/// Playback head electrical and mechanical geometry parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadConfig {
    pub h0_um: f64,
    pub gain: f64,
    pub cnr_db: f64,
    pub q_freq_hz: f64,
    pub q_q: f64,
    pub q_gain_db: f64,
    pub azimuth_error_deg: f64,
    pub width_um: f64,
    pub media_am_noise: f64,
    pub extra_spacing_um: f64,
    pub pole_length_um: f64,
    pub contour_amp: f64,
}

impl HeadConfig {
    /// Converts NTSC `HeadParams` into `HeadConfig`.
    pub fn from_ntsc(hp: &ntsc::head::HeadParams) -> Self {
        Self {
            h0_um: hp.h0_um,
            gain: hp.gain,
            cnr_db: hp.cnr_db,
            q_freq_hz: hp.q_freq_hz,
            q_q: hp.q_q,
            q_gain_db: hp.q_gain_db,
            azimuth_error_deg: hp.azimuth_error_deg,
            width_um: hp.width_um,
            media_am_noise: hp.media_am_noise,
            extra_spacing_um: hp.extra_spacing_um,
            pole_length_um: hp.pole_length_um,
            contour_amp: hp.contour_amp,
        }
    }

    /// Converts PAL `HeadParams` into `HeadConfig`.
    pub fn from_pal(hp: &pal::head::HeadParams) -> Self {
        Self {
            h0_um: hp.h0_um,
            gain: hp.gain,
            cnr_db: hp.cnr_db,
            q_freq_hz: hp.q_freq_hz,
            q_q: hp.q_q,
            q_gain_db: hp.q_gain_db,
            azimuth_error_deg: hp.azimuth_error_deg,
            width_um: hp.width_um,
            media_am_noise: hp.media_am_noise,
            extra_spacing_um: hp.extra_spacing_um,
            pole_length_um: hp.pole_length_um,
            contour_amp: hp.contour_amp,
        }
    }
}

/// The core's supply `(offset, gain modulation)` at a global RF sample.
type SupplyReader = Box<dyn Fn(i64) -> (f32, f32)>;

/// Lanes on the deck's supply (the mains sag and frequency), held as the engine of the standard reads them.
/// The card applies the supply the core's own function gives from them, so the table it modulates the picture
/// with is the one the host's deck would apply.
#[derive(Clone, Debug, PartialEq)]
pub enum SupplyLanesConfig {
    Ntsc(Arc<ntsc::electronics::SupplyLanes>),
    Pal(Arc<pal::electronics::SupplyLanes>),
}

/// Power-supply hum and switching ripple parameters matching `electronics::SupplyParams`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SupplyConfig {
    pub hum_ire: f64,
    pub mains_hz: f64,
    pub ripple_peakiness: f64,
    pub smps_hz: f64,
    pub smps_ire: f64,
    pub phase: f64,
    /// `None` when the values above hold for the whole run.
    pub lanes: Option<SupplyLanesConfig>,
}

impl SupplyConfig {
    /// Converts NTSC `SupplyParams` into `SupplyConfig`.
    pub fn from_ntsc(s: &ntsc::electronics::SupplyParams) -> Self {
        Self {
            hum_ire: s.hum_ire,
            mains_hz: s.mains_hz,
            ripple_peakiness: s.ripple_peakiness,
            smps_hz: s.smps_hz,
            smps_ire: s.smps_ire,
            phase: s.phase,
            lanes: s.lanes.clone().map(SupplyLanesConfig::Ntsc),
        }
    }

    /// Converts PAL `SupplyParams` into `SupplyConfig`.
    pub fn from_pal(s: &pal::electronics::SupplyParams) -> Self {
        Self {
            hum_ire: s.hum_ire,
            mains_hz: s.mains_hz,
            ripple_peakiness: s.ripple_peakiness,
            smps_hz: s.smps_hz,
            smps_ire: s.smps_ire,
            phase: s.phase,
            lanes: s.lanes.clone().map(SupplyLanesConfig::Pal),
        }
    }

    /// The supply `(offset, gain modulation)` the core's deck applies at baseband samples `0..n_bb` of a segment
    /// whose first RF sample is `g0`, or `None` without lanes. The core reads the supply at the middle RF sample
    /// of each baseband sample, so that is where the table is taken.
    fn lane_table(&self, g0: i64, n_bb: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        let (at, os): (SupplyReader, usize) = match self.lanes.as_ref()? {
            SupplyLanesConfig::Ntsc(lanes) => {
                let supply = ntsc::electronics::SupplyParams {
                    hum_ire: self.hum_ire,
                    mains_hz: self.mains_hz,
                    ripple_peakiness: self.ripple_peakiness,
                    smps_hz: self.smps_hz,
                    smps_ire: self.smps_ire,
                    phase: self.phase,
                    lanes: Some(Arc::clone(lanes)),
                };
                (
                    Box::new(move |g| ntsc::electronics::supply_disturbance(&supply, g)),
                    ntsc::consts::OS,
                )
            }
            SupplyLanesConfig::Pal(lanes) => {
                let supply = pal::electronics::SupplyParams {
                    hum_ire: self.hum_ire,
                    mains_hz: self.mains_hz,
                    ripple_peakiness: self.ripple_peakiness,
                    smps_hz: self.smps_hz,
                    smps_ire: self.smps_ire,
                    phase: self.phase,
                    lanes: Some(Arc::clone(lanes)),
                };
                (
                    Box::new(move |g| pal::electronics::supply_disturbance(&supply, g)),
                    pal::consts::OS,
                )
            }
        };
        let (offset, gain) = (0..n_bb).map(|k| at(g0 + (os * k + os / 2) as i64)).unzip();
        Some((offset, gain))
    }
}

/// Common playback deck electronics parameters matching `electronics::DeckParams`.
#[derive(Clone, Debug, PartialEq)]
pub struct DeckConfig {
    pub eq_peaks: Vec<(f64, f64, f64)>,
    pub fm_gain: f64,
    pub agc_enabled: bool,
    pub agc_ms: f64,
    pub agc_target: f64,
    pub agc_max_gain: f64,
    pub doc_enabled: bool,
    pub doc_trip: f64,
    pub doc_release: f64,
    pub doc_recirculation: f64,
    pub limiter_threshold: f64,
    pub fm_hpf_hz: f64,
    pub demod_delay: f64,
    pub demod_lpf_hz: f64,
    pub demod_lpf_order: usize,
    pub luma_lpf_hz: f64,
    pub luma_lpf_transition_hz: f64,
    pub deemph_tau_scale: f64,
    pub sub_deemphasis: Option<SubDeemphasisParams>,
    pub deemph_ratio_scale: f64,
    pub sharp_freq: f64,
    pub sharp_q: f64,
    pub sharp_db: f64,
    pub chroma_lpf_hz: f64,
    pub supply: SupplyConfig,
    pub coupling_hpf_hz: f64,
    pub dc_error_ire: f64,
}

impl DeckConfig {
    /// Converts NTSC `DeckParams` into `DeckConfig`.
    pub fn from_ntsc(d: &ntsc::electronics::DeckParams) -> Self {
        Self {
            eq_peaks: d.eq_peaks.clone(),
            fm_gain: d.fm_gain,
            agc_enabled: d.agc_enabled,
            agc_ms: d.agc_ms,
            agc_target: d.agc_target,
            agc_max_gain: d.agc_max_gain,
            doc_enabled: d.doc_enabled,
            doc_trip: d.doc_trip,
            doc_release: d.doc_release,
            doc_recirculation: d.doc_recirculation,
            limiter_threshold: d.limiter_threshold,
            fm_hpf_hz: d.fm_hpf_hz,
            demod_delay: d.demod_delay,
            demod_lpf_hz: d.demod_lpf_hz,
            demod_lpf_order: d.demod_lpf_order,
            luma_lpf_hz: d.luma_lpf_hz,
            luma_lpf_transition_hz: d.luma_lpf_transition_hz,
            deemph_tau_scale: d.deemph_tau_scale,
            sub_deemphasis: d
                .sub_deemphasis
                .as_ref()
                .map(|se| SubDeemphasisParams::from_ntsc(se, ntsc::consts::FS_RF)),
            deemph_ratio_scale: d.deemph_ratio_scale,
            sharp_freq: d.sharp_freq,
            sharp_q: d.sharp_q,
            sharp_db: d.sharp_db,
            chroma_lpf_hz: d.chroma_lpf_hz,
            supply: SupplyConfig::from_ntsc(&d.supply),
            coupling_hpf_hz: d.coupling_hpf_hz,
            dc_error_ire: d.dc_error_ire,
        }
    }

    /// Converts PAL `DeckParams` into `DeckConfig`.
    pub fn from_pal(d: &pal::electronics::DeckParams) -> Self {
        Self {
            eq_peaks: d.eq_peaks.clone(),
            fm_gain: d.fm_gain,
            agc_enabled: d.agc_enabled,
            agc_ms: d.agc_ms,
            agc_target: d.agc_target,
            agc_max_gain: d.agc_max_gain,
            doc_enabled: d.doc_enabled,
            doc_trip: d.doc_trip,
            doc_release: d.doc_release,
            doc_recirculation: d.doc_recirculation,
            limiter_threshold: d.limiter_threshold,
            fm_hpf_hz: d.fm_hpf_hz,
            demod_delay: d.demod_delay,
            demod_lpf_hz: d.demod_lpf_hz,
            demod_lpf_order: d.demod_lpf_order,
            luma_lpf_hz: d.luma_lpf_hz,
            luma_lpf_transition_hz: d.luma_lpf_transition_hz,
            deemph_tau_scale: d.deemph_tau_scale,
            sub_deemphasis: d
                .sub_deemphasis
                .as_ref()
                .map(|se| SubDeemphasisParams::from_pal(se, pal::consts::FS_RF)),
            deemph_ratio_scale: d.deemph_ratio_scale,
            sharp_freq: d.sharp_freq,
            sharp_q: d.sharp_q,
            sharp_db: d.sharp_db,
            chroma_lpf_hz: d.chroma_lpf_hz,
            supply: SupplyConfig::from_pal(&d.supply),
            coupling_hpf_hz: d.coupling_hpf_hz,
            dc_error_ire: d.dc_error_ire,
        }
    }
}

/// Complete standard-neutral configuration for `VramPlaybackEngine`.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaybackConfig {
    pub standard: VideoStandard,
    pub seed: u64,
    pub speed: TapeSpeedMode,
    pub heads: [HeadConfig; 2],
    pub deck: DeckConfig,
    pub record: RecordConfig,
    pub camera: Option<CameraConfig>,
    pub interference: InterferenceParams,
    pub decode: DecodeConfig,
    pub crt: CrtConfig,
}

impl PlaybackConfig {
    /// Builds a GPU engine configuration directly from `ntsc::pipeline::Params`.
    pub fn from_ntsc(p: &ntsc::pipeline::Params) -> Self {
        Self {
            standard: VideoStandard::from_core(p.standard),
            seed: p.seed,
            speed: TapeSpeedMode::from_ntsc(p.speed),
            heads: [
                HeadConfig::from_ntsc(&p.heads[0]),
                HeadConfig::from_ntsc(&p.heads[1]),
            ],
            deck: DeckConfig::from_ntsc(&p.deck),
            record: RecordConfig::from_ntsc(&p.record),
            // The session's camera on the card reads the host's head-amplifier noise, so that its frames are the
            // host's.
            camera: (p.camera.tube != TubeKind::Off).then(|| {
                CameraConfig::from_ntsc(&p.camera).with_seed(p.seed).with_host_noise(true)
            }),
            interference: p.interference.clone(),
            decode: DecodeConfig::from_ntsc(&p.decode, &p.composite, &p.interference),
            crt: CrtConfig::ntsc(p.interference.clone()),
        }
    }

    /// Builds a GPU engine configuration directly from `pal::pipeline::Params`.
    pub fn from_pal(p: &pal::pipeline::Params) -> Self {
        Self {
            standard: VideoStandard::from_core(p.standard),
            seed: p.seed,
            speed: TapeSpeedMode::from_pal(p.speed),
            heads: [
                HeadConfig::from_pal(&p.heads[0]),
                HeadConfig::from_pal(&p.heads[1]),
            ],
            deck: DeckConfig::from_pal(&p.deck),
            record: RecordConfig::from_pal(&p.record),
            // The session's camera on the card reads the host's head-amplifier noise, so that its frames are the
            // host's.
            camera: (p.camera.tube != TubeKind::Off).then(|| {
                CameraConfig::from_pal(&p.camera).with_seed(p.seed).with_host_noise(true)
            }),
            interference: p.interference.clone(),
            decode: DecodeConfig::from_pal(&p.decode, &p.composite, &p.interference),
            crt: CrtConfig::pal(p.interference.clone()),
        }
    }
}

impl Default for PlaybackConfig {
    fn default() -> Self {
        Self::from_ntsc(&ntsc::pipeline::Params::default())
    }
}

/// Host-prepared transitions, tape controls, and lateral tracking weights for one track window.
#[derive(Clone, Debug)]
pub struct TrackData {
    pub track_n: i64,
    pub transitions: Vec<GpuTransition>,
    pub warp: Vec<f32>,
    pub dd: Vec<f32>,
    pub mag: Vec<f32>,
    pub lateral: [Vec<f32>; LATERAL_CHANNELS],
    pub head_override: Option<HeadConfig>,
    pub itf_override: Option<InterferenceParams>,
    /// The head front end's noise as the host drew it (`vhsphys_core::head::front_end_noise`, two
    /// draws per sample). Without it the card draws its own.
    pub head_noise: Option<Arc<Vec<f32>>>,
}

impl TrackData {
    /// Validates control lengths and stores track `track_n` data for `standard`.
    pub fn new(
        standard: VideoStandard,
        track_n: i64,
        transitions: Vec<GpuTransition>,
        warp: Vec<f32>,
        dd: Vec<f32>,
        mag: Vec<f32>,
        lateral: [Vec<f32>; LATERAL_CHANNELS],
    ) -> Result<Self, GpuError> {
        let expected = standard.control_len();
        if warp.len() != expected || dd.len() != expected || mag.len() != expected {
            return Err(GpuError::InvalidInput(format!(
                "track {track_n} control length ({}, {}, {}) != expected {expected}",
                warp.len(),
                dd.len(),
                mag.len()
            )));
        }
        for (ch, lat) in lateral.iter().enumerate() {
            if lat.len() != expected {
                return Err(GpuError::InvalidInput(format!(
                    "track {track_n} lateral[{ch}] length {} != expected {expected}",
                    lat.len()
                )));
            }
        }
        Ok(Self {
            track_n,
            transitions,
            warp,
            dd,
            mag,
            lateral,
            head_override: None,
            itf_override: None,
            head_noise: None,
        })
    }

    /// Attaches the noise the host drew for the track, so the card mixes the host's noise sample
    /// for sample instead of its own generator's.
    pub fn with_head_noise(mut self, noise: Option<Arc<Vec<f32>>>) -> Self {
        self.head_noise = noise;
        self
    }

    /// Attaches a per-track head parameter override (used for automation curves).
    pub fn with_head_override(mut self, head: HeadConfig) -> Self {
        self.head_override = Some(head);
        self
    }

    /// Attaches a per-track interference override (used for automation curves).
    pub fn with_interference_override(mut self, itf: InterferenceParams) -> Self {
        self.itf_override = Some(itf);
        self
    }

    /// Validates control lengths and stores host-prepared controls and lateral weights without
    /// transitions (used when track transitions are synthesized directly on the GPU).
    pub fn controls_only(
        standard: VideoStandard,
        track_n: i64,
        warp: Vec<f32>,
        dd: Vec<f32>,
        mag: Vec<f32>,
        lateral: [Vec<f32>; LATERAL_CHANNELS],
    ) -> Result<Self, GpuError> {
        Self::new(standard, track_n, Vec::new(), warp, dd, mag, lateral)
    }

    fn apply_overrides(
        mut self,
        head_cfg: HeadConfig,
        base_heads: &[HeadConfig; 2],
        itf: InterferenceParams,
        base_itf: &InterferenceParams,
    ) -> Self {
        let parity = self.track_n.rem_euclid(2) as usize;
        if head_cfg != base_heads[parity] {
            self.head_override = Some(head_cfg);
        }
        if itf != *base_itf {
            self.itf_override = Some(itf);
        }
        self
    }

    /// Samples track `track_n` timebase warp, tape defects, head spacing, and lateral weights for NTSC.
    pub fn sample_ntsc(
        params: &ntsc::pipeline::Params,
        mech: &ntsc::mech::Mech,
        tape: &ntsc::tape::Tape,
        track_n: i64,
        transitions: &[ntsc::record::Transition],
    ) -> Result<Self, GpuError> {
        let (g0, len) = VideoStandard::Ntsc.track_window(track_n);
        let hp = &params.heads[track_n.rem_euclid(2) as usize];
        let mut ctl = ntsc::head::Controls::new(len);
        mech.fill_warp(track_n, g0, &mut ctl);
        tape.paint(track_n, g0, hp.width_um, &mut ctl);
        if hp.extra_spacing_um != 0.0 {
            let extra = hp.extra_spacing_um as f32;
            for v in ctl.dd.iter_mut() {
                *v += extra;
            }
        }
        let lateral = ntsc::tracking::lateral_weights(
            &params.tracking,
            params.speed,
            hp.width_um,
            params.seed,
            track_n,
            len,
            g0,
        );
        let packed = convert_ntsc_transitions(transitions)?;
        Self::new(
            VideoStandard::Ntsc,
            track_n,
            packed,
            ctl.warp,
            ctl.dd,
            ctl.mag,
            lateral,
        )
    }

    /// Samples track `track_n` timebase warp, tape defects, head spacing, and lateral weights for PAL.
    pub fn sample_pal(
        params: &pal::pipeline::Params,
        mech: &pal::mech::Mech,
        tape: &pal::tape::Tape,
        track_n: i64,
        transitions: &[pal::record::Transition],
    ) -> Result<Self, GpuError> {
        let (g0, len) = VideoStandard::Pal.track_window(track_n);
        let hp = &params.heads[track_n.rem_euclid(2) as usize];
        let mut ctl = pal::head::Controls::new(len);
        mech.fill_warp(track_n, g0, &mut ctl);
        tape.paint(track_n, g0, hp.width_um, &mut ctl);
        if hp.extra_spacing_um != 0.0 {
            let extra = hp.extra_spacing_um as f32;
            for v in ctl.dd.iter_mut() {
                *v += extra;
            }
        }
        let lateral = pal::tracking::lateral_weights(
            &params.tracking,
            params.speed,
            hp.width_um,
            params.seed,
            track_n,
            len,
            g0,
        );
        let packed = convert_pal_transitions(transitions)?;
        Self::new(
            VideoStandard::Pal,
            track_n,
            packed,
            ctl.warp,
            ctl.dd,
            ctl.mag,
            lateral,
        )
    }
}

/// Converts a slice of NTSC `Transition` values into packed GPU records.
pub fn convert_ntsc_transitions(
    tr: &[ntsc::record::Transition],
) -> Result<Vec<GpuTransition>, GpuError> {
    tr.iter()
        .copied()
        .map(GpuTransition::from_transition)
        .collect()
}

/// Converts a slice of PAL `Transition` values into packed GPU records.
pub fn convert_pal_transitions(
    tr: &[pal::record::Transition],
) -> Result<Vec<GpuTransition>, GpuError> {
    tr.iter()
        .map(|t| {
            GpuTransition::from_transition(ntsc::record::Transition { t: t.t, s: t.s })
        })
        .collect()
}

/// Lazy provider supplying `TrackData` for tracks missing from `rf_ring` and neighbor transitions.
pub trait TrackSource {
    /// Returns full controls, lateral weights, and transitions for uncached track `track_n`.
    fn track_data(&mut self, track_n: i64) -> Result<Option<&TrackData>, GpuError>;

    /// Returns packed GPU transitions for neighbor track `track_n` during crosstalk rendering.
    fn neighbor_transitions(&mut self, track_n: i64) -> Result<Option<&[GpuTransition]>, GpuError> {
        Ok(self.track_data(track_n)?.map(|td| td.transitions.as_slice()))
    }
}

impl TrackSource for HashMap<i64, TrackData> {
    fn track_data(&mut self, track_n: i64) -> Result<Option<&TrackData>, GpuError> {
        Ok(self.get(&track_n))
    }
}

impl TrackSource for BTreeMap<i64, TrackData> {
    fn track_data(&mut self, track_n: i64) -> Result<Option<&TrackData>, GpuError> {
        Ok(self.get(&track_n))
    }
}

impl<T: TrackSource + ?Sized> TrackSource for &mut T {
    fn track_data(&mut self, track_n: i64) -> Result<Option<&TrackData>, GpuError> {
        (**self).track_data(track_n)
    }

    fn neighbor_transitions(&mut self, track_n: i64) -> Result<Option<&[GpuTransition]>, GpuError> {
        (**self).neighbor_transitions(track_n)
    }
}

/// Borrowed source frame planes (`[0 .. frame_bb)`) plus an optional `Arc` token for cache hits.
#[derive(Clone)]
pub struct BasebandFramePlanes<'a> {
    pub y: &'a [f32],
    pub cu: &'a [f32],
    pub cv: &'a [f32],
    pub cache_key: Option<Weak<dyn Any + Send + Sync>>,
}

/// Borrowed source RGB8 pixel bytes (`ACTIVE_W * ACTIVE_H * 3`) plus an optional `Arc` token for cache hits.
#[derive(Clone)]
pub struct RawFrameRef<'a> {
    pub rgb: &'a [u8],
    pub cache_key: Option<Weak<dyn Any + Send + Sync>>,
}

/// Borrowed camera exposure input (`f0`, optional field `f1`, and `iris_stops`) plus an optional `Arc` token.
#[derive(Clone)]
pub struct CameraFrameRef<'a> {
    pub f0: &'a [u8],
    pub f1: Option<&'a [u8]>,
    pub iris_stops: f64,
    pub cache_key: Option<Weak<dyn Any + Send + Sync>>,
}

/// Lazy provider supplying source baseband frames and track controls for on-device recording.
pub trait BasebandTrackSource {
    /// Returns borrowed `(y, cu, cv)` frame planes for `frame_idx`, or `None` for out-of-range
    /// frames (filled from the on-device `Baseband::blank()` buffer).
    fn frame_planes(&mut self, frame_idx: i64) -> Option<BasebandFramePlanes<'_>>;

    /// Returns packed RGB8 source bytes (`ACTIVE_W * ACTIVE_H * 3`) for on-device `encode_frame`,
    /// or `None` when source frames are supplied as `Baseband` planes.
    fn raw_frame(&mut self, _frame_idx: i64) -> Option<RawFrameRef<'_>> {
        None
    }

    /// Returns earliest contiguous frame index that may hold a deferred camera input, when known.
    fn camera_first_frame(&self) -> Option<i64> {
        None
    }

    /// Returns deferred camera exposure inputs for `frame_idx`, or `None` when absent.
    fn camera_frame(&mut self, _frame_idx: i64) -> Option<CameraFrameRef<'_>> {
        None
    }

    /// Returns track controls and lateral weights for track `track_n` (transitions ignored).
    fn track_controls(&mut self, track_n: i64) -> Result<Option<&TrackData>, GpuError>;
}

impl<T: BasebandTrackSource + ?Sized> BasebandTrackSource for &mut T {
    fn frame_planes(&mut self, frame_idx: i64) -> Option<BasebandFramePlanes<'_>> {
        (**self).frame_planes(frame_idx)
    }

    fn raw_frame(&mut self, frame_idx: i64) -> Option<RawFrameRef<'_>> {
        (**self).raw_frame(frame_idx)
    }

    fn camera_first_frame(&self) -> Option<i64> {
        (**self).camera_first_frame()
    }

    fn camera_frame(&mut self, frame_idx: i64) -> Option<CameraFrameRef<'_>> {
        (**self).camera_frame(frame_idx)
    }

    fn track_controls(&mut self, track_n: i64) -> Result<Option<&TrackData>, GpuError> {
        (**self).track_controls(track_n)
    }
}

/// Output of one active playback field `[bb_warm .. bb_warm + field_bb)`.
#[derive(Clone, Debug)]
pub struct FieldOutput {
    pub field_n: i64,
    pub bb_start: i64,
    pub luma: Vec<f32>,
    pub cunder: Vec<f32>,
    pub dropout: Vec<u8>,
    pub doc_fraction: f32,
    pub carrier_level: f32,
}

/// Exact device and host-staging memory footprint reported by `VramPlaybackEngine::vram_usage`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VramUsage {
    pub ring_and_pipeline_bytes: usize,
    pub workspace_bytes: usize,
    pub staging_bytes: usize,
    pub upload_cache_bytes: usize,
    pub total_bytes: usize,
}

struct ControlUploadSlot {
    warp: wgpu::Buffer,
    dd: wgpu::Buffer,
    mag: wgpu::Buffer,
    lateral: [wgpu::Buffer; LATERAL_CHANNELS],
    /// The host's head noise for the track, two draws per RF sample.
    noise: wgpu::Buffer,
}

impl ControlUploadSlot {
    fn new(gpu: &Gpu, ctl_len: usize, n_trk: usize, slot_idx: usize) -> Self {
        let lateral = std::array::from_fn(|ch| {
            gpu.storage_f32(ctl_len, &format!("playback_ctl_lat_{slot_idx}_{ch}"))
        });
        Self {
            warp: gpu.storage_f32(ctl_len, &format!("playback_ctl_warp_{slot_idx}")),
            dd: gpu.storage_f32(ctl_len, &format!("playback_ctl_dd_{slot_idx}")),
            mag: gpu.storage_f32(ctl_len, &format!("playback_ctl_mag_{slot_idx}")),
            lateral,
            noise: gpu.storage_f32(2 * n_trk, &format!("playback_head_noise_{slot_idx}")),
        }
    }

    fn upload(&self, gpu: &Gpu, td: &TrackData) {
        gpu.queue()
            .write_buffer(&self.warp, 0, bytemuck::cast_slice(&td.warp));
        gpu.queue()
            .write_buffer(&self.dd, 0, bytemuck::cast_slice(&td.dd));
        gpu.queue()
            .write_buffer(&self.mag, 0, bytemuck::cast_slice(&td.mag));
        for (buf, src) in self.lateral.iter().zip(td.lateral.iter()) {
            gpu.queue()
                .write_buffer(buf, 0, bytemuck::cast_slice(src));
        }
        if let Some(noise) = &td.head_noise {
            gpu.queue()
                .write_buffer(&self.noise, 0, bytemuck::cast_slice(noise.as_slice()));
        }
    }

    fn size_bytes(&self) -> usize {
        let lat_bytes: u64 = self.lateral.iter().map(|b| b.size()).sum();
        (self.warp.size() + self.dd.size() + self.mag.size() + lat_bytes + self.noise.size()) as usize
    }
}

struct CachedTransitions {
    track_n: i64,
    len: usize,
    buf: wgpu::Buffer,
    last_used: u64,
}

struct TransitionRingSlot {
    buf: wgpu::Buffer,
    count: wgpu::Buffer,
    track_n: Option<i64>,
}

impl TransitionRingSlot {
    fn new(gpu: &Gpu, slot_idx: usize) -> Self {
        let buf = gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("playback_tr_ring_buf_{slot_idx}")),
            size: (TR_RING_CAP_ELEMS as u64) * TRANSITION_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let count = storage_u32(gpu, 1, &format!("playback_tr_ring_count_{slot_idx}"));
        Self {
            buf,
            count,
            track_n: None,
        }
    }

    fn size_bytes(&self) -> usize {
        (self.buf.size() + self.count.size()) as usize
    }
}

struct CachedBbFrame {
    frame_idx: i64,
    key: Option<Weak<dyn Any + Send + Sync>>,
    bb: BasebandGpu,
    encode_bg: wgpu::BindGroup,
    last_used: u64,
}

struct FieldBbRingSlot {
    field_n: Option<i64>,
    bb_start: i64,
    doc_fraction: f32,
    carrier_level: f32,
    luma: wgpu::Buffer,
    cunder: wgpu::Buffer,
}

impl FieldBbRingSlot {
    fn new(gpu: &Gpu, field_bb: usize, slot_idx: usize) -> Self {
        Self {
            field_n: None,
            bb_start: 0,
            doc_fraction: 0.0,
            carrier_level: 0.0,
            luma: gpu.storage_f32(field_bb, &format!("playback_field_bb_luma_{slot_idx}")),
            cunder: gpu.storage_f32(field_bb, &format!("playback_field_bb_cunder_{slot_idx}")),
        }
    }

    fn size_bytes(&self) -> u64 {
        self.luma.size() + self.cunder.size()
    }
}

struct CachedCrtKernel {
    itf: InterferenceParams,
    kernel: CrtKernel,
    last_used: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EncodeFrameUniforms {
    active_w: u32,
    active_h: u32,
    active_start: u32,
    bb_per_line: u32,
    field0_first_line: u32,
    field1_first_line: u32,
    dst_limit: u32,
    zero_mask: u32,
    setup_ire: f32,
    video_span_ire: f32,
    _pad1: f32,
    _pad2: f32,
    byte_to_unit: [[f32; 4]; 64],
}

struct CachedResCascade {
    key: (u64, u64, u64),
    cascade: Arc<IirCascade>,
    last_used: u64,
}

impl CachedBbFrame {
    fn size_bytes(&self) -> usize {
        self.bb.size_bytes() as usize
    }
}

#[derive(Clone, Copy)]
enum TrackTransitionRef<'a> {
    Host {
        buf: &'a wgpu::Buffer,
        len: usize,
    },
    DeviceCount {
        buf: &'a wgpu::Buffer,
        count_buf: &'a wgpu::Buffer,
    },
}

#[derive(Clone, Copy)]
enum TrackTrSource {
    Empty,
    HostCache(usize),
    DeviceRing(usize),
}

struct TrackTrSlots {
    primary: TrackTrSource,
    neighbors: [TrackTrSource; LATERAL_CHANNELS],
}

type MapRx = mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>;

enum StagingState {
    Idle,
    InFlight {
        field_n: i64,
        seq: u64,
        submission_index: wgpu::SubmissionIndex,
        rx_luma: MapRx,
        rx_cunder: MapRx,
        rx_dropout: Option<MapRx>,
        rx_stats: MapRx,
    },
}

struct StagingSlot {
    luma: wgpu::Buffer,
    cunder: wgpu::Buffer,
    dropout: wgpu::Buffer,
    stats: wgpu::Buffer,
    state: StagingState,
}

impl StagingSlot {
    fn new(gpu: &Gpu, field_bb: usize, slot_idx: usize) -> Self {
        let make_map_buf = |elems: usize, elem_bytes: u64, tag: &str| {
            gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("playback_staging_{tag}_{slot_idx}")),
                size: (elems as u64) * elem_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            luma: make_map_buf(field_bb, F32_BYTES, "luma"),
            cunder: make_map_buf(field_bb, F32_BYTES, "cunder"),
            dropout: make_map_buf(field_bb, U32_BYTES, "dropout"),
            stats: make_map_buf(STATS_LEN, F32_BYTES, "stats"),
            state: StagingState::Idle,
        }
    }

    fn size_bytes(&self) -> usize {
        (self.luma.size() + self.cunder.size() + self.dropout.size() + self.stats.size()) as usize
    }
}

/// Complete GPU playback engine implementing the 3-slot VRAM track ring, zero-compute
/// segment stitching, continuous RF-to-baseband electronics, and async staging readback.
pub struct VramPlaybackEngine {
    config: PlaybackConfig,
    std: VideoStandard,
    ctl_len: usize,

    // Track cache and RF temps.
    rf_ring: [wgpu::Buffer; RING_SLOTS],
    ring_tags: [Option<i64>; RING_SLOTS],
    rf_tmp: wgpu::Buffer,
    rf_tmp2: wgpu::Buffer,
    const_one_mag: wgpu::Buffer,
    ctl_slots: [ControlUploadSlot; RING_SLOTS],
    tr_cache: Vec<CachedTransitions>,
    tr_use_seq: u64,
    tr_ring: [TransitionRingSlot; TR_RING_SLOTS],
    rec_y_bb: wgpu::Buffer,
    rec_cu_bb: wgpu::Buffer,
    rec_cv_bb: wgpu::Buffer,
    bb_blank_y: wgpu::Buffer,
    bb_blank_cu: wgpu::Buffer,
    bb_blank_cv: wgpu::Buffer,
    bb_burst_y: wgpu::Buffer,
    bb_burst_cu: wgpu::Buffer,
    bb_burst_cv: wgpu::Buffer,
    raw_rgb_buf: wgpu::Buffer,
    raw_rgb_staging: Vec<u8>,
    raw_rgb_expected_bytes: usize,
    encode_frame_uniform_buf: wgpu::Buffer,
    encode_frame_bgl: wgpu::BindGroupLayout,
    encode_frame_pipeline: wgpu::ComputePipeline,
    bb_frame_cache: Vec<CachedBbFrame>,
    bb_use_seq: u64,

    // Segment and baseband buffers.
    seg_a: wgpu::Buffer,
    seg_b: wgpu::Buffer,
    doc_mask_rf: wgpu::Buffer,
    bb_cunder_tmp: wgpu::Buffer,
    bb_cunder: wgpu::Buffer,
    bb_dropout: wgpu::Buffer,
    bb_a: wgpu::Buffer,
    bb_b: wgpu::Buffer,
    stats_buf: wgpu::Buffer,
    stats_staging: wgpu::Buffer,
    staging: [StagingSlot; STAGING_SLOTS],
    submit_seq: u64,

    // VRAM decode + CRT ring, stream, and output buffers.
    field_bb_ring: [FieldBbRingSlot; FIELD_BB_RING_SLOTS],
    decode_stream_luma: wgpu::Buffer,
    decode_stream_cunder: wgpu::Buffer,
    decode_out_y: wgpu::Buffer,
    decode_out_cu: wgpu::Buffer,
    decode_out_cv: wgpu::Buffer,
    decode_kernel: DecodeKernel,
    decode_ws: DecodeWorkspace,
    crt_kernel: CrtKernel,
    crt_ws: CrtWorkspace,
    crt_override_cache: Vec<CachedCrtKernel>,
    crt_override_seq: u64,

    // Compiled kernels.
    camera: Option<CameraTubeGpu>,
    camera_next_idx: Option<i64>,
    rec_kernel: RecordKernel,
    pulse: PulseRenderer,
    boxcar: Boxcar,
    ops: DeckOps,
    contour_lp: IirCascade,
    am_lpf: IirCascade,
    res_iir: [Arc<IirCascade>; 2],
    res_override_cache: Vec<CachedResCascade>,
    res_override_seq: u64,
    head_noise: [HeadNoiseParams; 2],
    a_nom: [f64; 2],
    rf_pickup: Option<RfPickupKernel>,

    eq_iir: IirCascade,
    agc: AgcKernel,
    doc: DocKernel,
    /// Low-pass on the colour-under tap at the RF rate, ahead of the baseband grid.
    cu_rf_lpf_iir: IirCascade,
    clpf_iir: IirCascade,
    fm_hpf_iir: IirCascade,
    discrim: Discriminator,
    demod_lpf_iir: IirCascade,
    demod_r_idle: f64,
    prod_to_ire: ProdToIreParams,
    deemph_iir: IirCascade,
    sub_deemph: Option<SubDeemphasisGpu>,
    coupling_hpf_iir: IirCascade,
    luma_fir: Fir,
    luma_taps_len: usize,
    sharp_iir: IirCascade,

    // Reusable scan workspaces.
    rec_ws: RecordWorkspace,
    trk_iir_ws: IirWorkspace,
    trk_boxcar_ws: BoxcarWorkspace,
    seg_iir_ws: IirWorkspace,
    bb_iir_ws: IirWorkspace,
    agc_ws: AgcWorkspace,
    doc_ws: DocWorkspace,
    discrim_ws: DiscriminatorWorkspace,

    // Telemetry counters.
    camera_frames_encoded: u64,
    tracks_rendered: u64,
    ring_cache_hits: u64,
    tracks_recorded: u64,
    tr_ring_cache_hits: u64,
    tr_uploads: u64,
    frames_decoded: u64,
    frames_scanned: u64,
}

impl VramPlaybackEngine {
    /// Validates configuration parameters, preallocates all VRAM pools and staging slots,
    /// and compiles every compute pipeline required for `config`.
    pub fn new(gpu: &Gpu, config: PlaybackConfig) -> Result<Self, GpuError> {
        validate_config(&config)?;
        let std = config.standard;
        let n_trk = std.track_len_rf();
        let n_seg = std.segment_len_rf();
        let n_bb = std.segment_len_bb();
        let field_bb = std.field_bb();
        let ctl_len = std.control_len();

        if n_trk > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "track RF samples",
                len: n_trk,
                max: MAX_LEN,
            });
        }

        let rf_ring = std::array::from_fn(|i| {
            gpu.storage_f32(n_trk, &format!("playback_rf_ring_{i}"))
        });
        let rf_tmp = gpu.storage_f32(n_trk, "playback_rf_tmp");
        let rf_tmp2 = gpu.storage_f32(n_trk, "playback_rf_tmp2");
        let const_one_mag = gpu.upload_f32(&vec![1.0f32; ctl_len], "playback_const_one_mag");
        let ctl_slots = std::array::from_fn(|i| ControlUploadSlot::new(gpu, ctl_len, n_trk, i));
        let tr_ring = std::array::from_fn(|i| TransitionRingSlot::new(gpu, i));
        let rec_tot_bb = config.record.total_bb_len(n_trk)?;
        let rec_y_bb = gpu.storage_f32(rec_tot_bb, "playback_rec_y_bb");
        let rec_cu_bb = gpu.storage_f32(rec_tot_bb, "playback_rec_cu_bb");
        let rec_cv_bb = gpu.storage_f32(rec_tot_bb, "playback_rec_cv_bb");
        let byte_to_unit: [[f32; 4]; 64] = std::array::from_fn(|i| {
            std::array::from_fn(|j| ((i * 4 + j) as f32) / 255.0)
        });
        let ((bb_blank_y, bb_blank_cu, bb_blank_cv), (bb_burst_y, bb_burst_cu, bb_burst_cv), encode_uniforms) =
            match std {
                VideoStandard::Ntsc => {
                    let blank = ntsc::video::Baseband::blank();
                    let mut burst = blank.clone();
                    ntsc::video::write_standard_burst(&mut burst);
                    let u = EncodeFrameUniforms {
                        active_w: ntsc::consts::ACTIVE_W as u32,
                        active_h: ntsc::consts::ACTIVE_H as u32,
                        active_start: ntsc::consts::ACTIVE_START as u32,
                        bb_per_line: ntsc::consts::BB_PER_LINE as u32,
                        field0_first_line: ntsc::consts::FIELD_FIRST_LINE[0] as u32,
                        field1_first_line: ntsc::consts::FIELD_FIRST_LINE[1] as u32,
                        dst_limit: ntsc::consts::FRAME_BB as u32,
                        zero_mask: 0,
                        setup_ire: ntsc::consts::SETUP_IRE,
                        video_span_ire: ntsc::consts::VIDEO_SPAN_IRE,
                        _pad1: 0.0,
                        _pad2: 0.0,
                        byte_to_unit,
                    };
                    (
                        (
                            gpu.upload_f32(&blank.y, "playback_bb_blank_y"),
                            gpu.upload_f32(&blank.cu, "playback_bb_blank_cu"),
                            gpu.upload_f32(&blank.cv, "playback_bb_blank_cv"),
                        ),
                        (
                            gpu.upload_f32(&burst.y, "playback_bb_burst_y"),
                            gpu.upload_f32(&burst.cu, "playback_bb_burst_cu"),
                            gpu.upload_f32(&burst.cv, "playback_bb_burst_cv"),
                        ),
                        u,
                    )
                }
                VideoStandard::Pal => {
                    let blank = pal::video::Baseband::blank();
                    let mut burst = blank.clone();
                    pal::video::write_standard_burst(&mut burst);
                    let u = EncodeFrameUniforms {
                        active_w: pal::consts::ACTIVE_W as u32,
                        active_h: pal::consts::ACTIVE_H as u32,
                        active_start: pal::consts::ACTIVE_START as u32,
                        bb_per_line: pal::consts::BB_PER_LINE as u32,
                        field0_first_line: pal::consts::FIELD_FIRST_LINE[0] as u32,
                        field1_first_line: pal::consts::FIELD_FIRST_LINE[1] as u32,
                        dst_limit: PAL_CARRIES_PICTURE_LIMIT,
                        zero_mask: 0,
                        setup_ire: pal::consts::SETUP_IRE,
                        video_span_ire: pal::consts::VIDEO_SPAN_IRE,
                        _pad1: 0.0,
                        _pad2: 0.0,
                        byte_to_unit,
                    };
                    (
                        (
                            gpu.upload_f32(&blank.y, "playback_bb_blank_y"),
                            gpu.upload_f32(&blank.cu, "playback_bb_blank_cu"),
                            gpu.upload_f32(&blank.cv, "playback_bb_blank_cv"),
                        ),
                        (
                            gpu.upload_f32(&burst.y, "playback_bb_burst_y"),
                            gpu.upload_f32(&burst.cu, "playback_bb_burst_cu"),
                            gpu.upload_f32(&burst.cv, "playback_bb_burst_cv"),
                        ),
                        u,
                    )
                }
            };

        let raw_rgb_expected_bytes =
            (encode_uniforms.active_w as usize) * (encode_uniforms.active_h as usize) * 3;
        let raw_rgb_words = raw_rgb_expected_bytes.div_ceil(4);
        let raw_rgb_staging = vec![0u8; raw_rgb_words * 4];
        let raw_rgb_buf = gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("playback_raw_rgb_buf"),
            size: ((raw_rgb_words * 4) as u64).max(MIN_STORAGE_BYTES),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let encode_frame_uniform_buf =
            gpu.device().create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("playback_encode_frame_uniforms"),
                contents: bytemuck::bytes_of(&encode_uniforms),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let encode_storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let encode_frame_bgl =
            gpu.device()
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("playback_encode_frame_bgl"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: NonZeroU64::new(
                                    std::mem::size_of::<EncodeFrameUniforms>() as u64,
                                ),
                            },
                            count: None,
                        },
                        encode_storage(1, true),
                        encode_storage(2, false),
                        encode_storage(3, false),
                        encode_storage(4, false),
                    ],
                });
        let encode_frame_shader =
            gpu.device().create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("playback_encode_frame_shader"),
                source: wgpu::ShaderSource::Wgsl(ENCODE_FRAME_WGSL.into()),
            });
        let encode_frame_layout =
            gpu.device().create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("playback_encode_frame_layout"),
                bind_group_layouts: &[Some(&encode_frame_bgl)],
                immediate_size: 0,
            });
        let encode_frame_pipeline =
            gpu.device().create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("playback_encode_frame_pipeline"),
                layout: Some(&encode_frame_layout),
                module: &encode_frame_shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let seg_a = gpu.storage_f32(n_seg, "playback_seg_a");
        let seg_b = gpu.storage_f32(n_seg, "playback_seg_b");
        let doc_mask_rf = storage_u32(gpu, n_seg, "playback_doc_mask_rf");
        let bb_cunder_tmp = gpu.storage_f32(n_bb, "playback_bb_cunder_tmp");
        let bb_cunder = gpu.storage_f32(n_bb, "playback_bb_cunder");
        let bb_dropout = storage_u32(gpu, n_bb, "playback_bb_dropout");
        let bb_a = gpu.storage_f32(n_bb, "playback_bb_a");
        let bb_b = gpu.storage_f32(n_bb, "playback_bb_b");
        let stats_buf = gpu.storage_f32(STATS_LEN, "playback_stats");
        let stats_staging = gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("playback_vram_stats_staging"),
            size: (STATS_LEN as u64) * F32_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging = std::array::from_fn(|i| StagingSlot::new(gpu, field_bb, i));

        let frame_bb = std.frame_bb();
        let field_bb_ring = std::array::from_fn(|i| FieldBbRingSlot::new(gpu, field_bb, i));
        let decode_stream_luma = gpu.storage_f32(3 * field_bb, "playback_decode_stream_luma");
        let decode_stream_cunder = gpu.storage_f32(3 * field_bb, "playback_decode_stream_cunder");
        let decode_out_y = gpu.storage_f32(frame_bb, "playback_decode_out_y");
        let decode_out_cu = gpu.storage_f32(frame_bb, "playback_decode_out_cu");
        let decode_out_cv = gpu.storage_f32(frame_bb, "playback_decode_out_cv");
        let decode_kernel = DecodeKernel::new(gpu, config.decode.clone())?;
        let decode_ws = DecodeWorkspace::new(gpu, std)?;
        let crt_kernel = CrtKernel::new(gpu, config.crt.clone())?;
        let crt_ws = CrtWorkspace::new(gpu, std)?;

        let rec_kernel = RecordKernel::new(gpu, &config.record)?;
        let pulse = PulseRenderer::new_single(gpu);
        let boxcar = Boxcar::new(gpu)?;
        let ops = DeckOps::new(gpu)?;

        let contour_lp = IirCascade::new(
            gpu,
            &butter_lp(CONTOUR_ORDER, CONTOUR_CORNER_HZ, std.fs_rf()),
        )?;
        let am_lpf = IirCascade::new(gpu, &[BiquadCoeffs::one_pole_lp(AM_LPF_HZ, std.fs_rf())])?;

        let build_res = |hp: &HeadConfig| -> Result<IirCascade, GpuError> {
            IirCascade::new(
                gpu,
                &[BiquadCoeffs::peaking(
                    hp.q_freq_hz,
                    hp.q_q,
                    hp.q_gain_db,
                    std.fs_rf(),
                )],
            )
        };
        let res0 = Arc::new(build_res(&config.heads[0])?);
        let res1 = if (config.heads[0].q_freq_hz - config.heads[1].q_freq_hz).abs() == 0.0
            && (config.heads[0].q_q - config.heads[1].q_q).abs() == 0.0
            && (config.heads[0].q_gain_db - config.heads[1].q_gain_db).abs() == 0.0
        {
            Arc::clone(&res0)
        } else {
            Arc::new(build_res(&config.heads[1])?)
        };

        let head_noise = [
            compute_head_noise(std, &config.heads[0])?,
            compute_head_noise(std, &config.heads[1])?,
        ];

        let a_nom = [
            compute_a_nom(std, config.heads[0].h0_um),
            compute_a_nom(std, config.heads[1].h0_um),
        ];

        let rf_pickup = if config.interference.rf_on() {
            Some(RfPickupKernel::new(gpu)?)
        } else {
            None
        };

        let d = &config.deck;
        let eq_sections: Vec<BiquadCoeffs> = d
            .eq_peaks
            .iter()
            .map(|&(f, q, g)| BiquadCoeffs::peaking(f, q, g, std.fs_rf()))
            .collect();
        let eq_iir = IirCascade::new(gpu, &eq_sections)?;

        let agc_ref = if d.agc_enabled { d.agc_target } else { 1.0 };
        let agc = AgcKernel::new(
            gpu,
            AgcParams {
                fm_gain: d.fm_gain,
                agc_ms: d.agc_ms,
                reference: agc_ref,
                max_gain: d.agc_max_gain,
                min_gain: AGC_MIN_GAIN,
                fs_rf: std.fs_rf(),
                enabled: d.agc_enabled,
            },
        )?;
        let doc = DocKernel::new(
            gpu,
            DocParams {
                reference: agc_ref,
                trip: d.doc_trip,
                release: d.doc_release,
                recirculation: d.doc_recirculation,
                fs_rf: std.fs_rf(),
                line_len: std.rf_per_line(),
                enabled: d.doc_enabled,
            },
        )?;

        // as the host deck: the tap is low-passed at the RF rate so FM carrier harmonics above the
        // baseband Nyquist do not fold into the colour band when it is averaged onto the grid
        let cu_rf_lpf_iir = IirCascade::new(gpu, &butter_lp(CHROMA_LPF_ORDER, d.chroma_lpf_hz, std.fs_rf()))?;
        let clpf_iir = IirCascade::new(gpu, &butter_lp(CHROMA_LPF_ORDER, d.chroma_lpf_hz, std.fs_bb()))?;
        let fm_hpf_iir = IirCascade::new(gpu, &butter_hp(FM_HPF_ORDER, d.fm_hpf_hz, std.fs_rf()))?;
        let discrim = Discriminator::new(gpu)?;
        let demod_lpf_iir =
            IirCascade::new(gpu, &butter_lp(d.demod_lpf_order, d.demod_lpf_hz, std.fs_rf()))?;

        let f_idle = std.f_sync_tip() - f64::from(std.sync_ire()) * std.hz_per_ire();
        let tau_nom = DEMOD_DELAY_NOMINAL / std.fs_rf();
        let demod_r_idle = ((1.0 - DISCRIM_FOUR_F_TAU * f_idle * tau_nom) as f32) as f64;

        let prod_to_ire = ProdToIreParams::new(
            DEMOD_DELAY_NOMINAL,
            std.fs_rf(),
            std.f_sync_tip(),
            std.hz_per_ire(),
            f64::from(std.sync_ire()),
        )?;

        let tau = std.pre_emph_tau() * d.deemph_tau_scale;
        let ratio = std.pre_emph_ratio() * d.deemph_ratio_scale;
        let deemph_iir = IirCascade::new(
            gpu,
            &[BiquadCoeffs::first_order_pz(ratio / tau, 1.0 / tau, std.fs_rf())],
        )?;

        let sub_deemph = match d.sub_deemphasis {
            Some(se) if !se.is_off() => Some(SubDeemphasisGpu::new(gpu, se)?),
            _ => None,
        };

        let coupling_hpf_iir =
            IirCascade::new(gpu, &[BiquadCoeffs::one_pole_hp(d.coupling_hpf_hz, std.fs_rf())])?;

        let luma_taps = kaiser_lowpass(
            d.luma_lpf_hz,
            d.luma_lpf_transition_hz,
            LUMA_FIR_ATTEN_DB,
            std.fs_bb(),
        );
        let luma_taps_len = luma_taps.len();
        let luma_fir = Fir::new(gpu, &luma_taps)?;

        let sharp_secs = if d.sharp_db != 0.0 {
            vec![BiquadCoeffs::peaking(d.sharp_freq, d.sharp_q, d.sharp_db, std.fs_bb())]
        } else {
            Vec::new()
        };
        let sharp_iir = IirCascade::new(gpu, &sharp_secs)?;

        let rec_ws = RecordWorkspace::new(gpu, n_trk)?;
        let trk_iir_ws = IirWorkspace::new(gpu, n_trk, false)?;
        let trk_boxcar_ws = BoxcarWorkspace::new(gpu, n_trk)?;
        let seg_iir_ws = IirWorkspace::new(gpu, n_seg, true)?;
        let bb_iir_ws = IirWorkspace::new(gpu, n_bb, false)?;
        let agc_ws = AgcWorkspace::new(gpu, n_seg)?;
        let doc_ws = DocWorkspace::new(gpu, n_seg)?;
        let discrim_ws = DiscriminatorWorkspace::new(gpu, n_seg)?;
        let camera = match &config.camera {
            Some(cam_cfg) => CameraTubeGpu::new(gpu, cam_cfg)?,
            None => None,
        };

        Ok(Self {
            config,
            std,
            ctl_len,
            rf_ring,
            ring_tags: [None; RING_SLOTS],
            rf_tmp,
            rf_tmp2,
            const_one_mag,
            ctl_slots,
            tr_cache: Vec::with_capacity(TR_CACHE_CAP),
            tr_use_seq: 0,
            tr_ring,
            rec_y_bb,
            rec_cu_bb,
            rec_cv_bb,
            bb_blank_y,
            bb_blank_cu,
            bb_blank_cv,
            bb_burst_y,
            bb_burst_cu,
            bb_burst_cv,
            raw_rgb_buf,
            raw_rgb_staging,
            raw_rgb_expected_bytes,
            encode_frame_uniform_buf,
            encode_frame_bgl,
            encode_frame_pipeline,
            bb_frame_cache: Vec::with_capacity(BB_FRAME_CACHE_CAP),
            bb_use_seq: 0,
            seg_a,
            seg_b,
            doc_mask_rf,
            bb_cunder_tmp,
            bb_cunder,
            bb_dropout,
            bb_a,
            bb_b,
            stats_buf,
            stats_staging,
            staging,
            submit_seq: 0,
            field_bb_ring,
            decode_stream_luma,
            decode_stream_cunder,
            decode_out_y,
            decode_out_cu,
            decode_out_cv,
            decode_kernel,
            decode_ws,
            crt_kernel,
            crt_ws,
            crt_override_cache: Vec::with_capacity(CRT_OVERRIDE_CACHE_CAP),
            crt_override_seq: 0,
            camera,
            camera_next_idx: None,
            rec_kernel,
            pulse,
            boxcar,
            ops,
            contour_lp,
            am_lpf,
            res_iir: [res0, res1],
            res_override_cache: Vec::with_capacity(RES_OVERRIDE_CACHE_CAP),
            res_override_seq: 0,
            head_noise,
            a_nom,
            rf_pickup,
            eq_iir,
            agc,
            doc,
            cu_rf_lpf_iir,
            clpf_iir,
            fm_hpf_iir,
            discrim,
            demod_lpf_iir,
            demod_r_idle,
            prod_to_ire,
            deemph_iir,
            sub_deemph,
            coupling_hpf_iir,
            luma_fir,
            luma_taps_len,
            sharp_iir,
            rec_ws,
            trk_iir_ws,
            trk_boxcar_ws,
            seg_iir_ws,
            bb_iir_ws,
            agc_ws,
            doc_ws,
            discrim_ws,
            camera_frames_encoded: 0,
            tracks_rendered: 0,
            ring_cache_hits: 0,
            tracks_recorded: 0,
            tr_ring_cache_hits: 0,
            tr_uploads: 0,
            frames_decoded: 0,
            frames_scanned: 0,
        })
    }

    /// Returns the slot index `0..3` in `rf_ring` storing track `track_n`.
    pub const fn rf_ring_slot(track_n: i64) -> usize {
        track_n.rem_euclid(RING_SLOTS as i64) as usize
    }

    /// Returns the active engine configuration.
    pub fn config(&self) -> &PlaybackConfig {
        &self.config
    }

    /// Returns the television standard geometry bound to this engine.
    pub fn standard(&self) -> VideoStandard {
        self.std
    }

    /// Returns `true` when an active [`CameraTubeGpu`] stage is attached to this engine.
    pub fn has_camera(&self) -> bool {
        self.camera.is_some()
    }

    /// Total frames encoded on GPU via [`CameraTubeGpu`] since construction.
    pub fn camera_frames_encoded(&self) -> u64 {
        self.camera_frames_encoded
    }

    /// Returns the currently cached track tags `[slot 0, slot 1, slot 2]`.
    pub fn ring_tags(&self) -> [Option<i64>; RING_SLOTS] {
        self.ring_tags
    }

    /// Returns true if `track_n` is already rendered and resident in `rf_ring`.
    pub fn is_track_cached(&self, track_n: i64) -> bool {
        self.ring_tags[Self::rf_ring_slot(track_n)] == Some(track_n)
    }

    /// Total number of tracks rendered on GPU since construction or last invalidation.
    pub fn tracks_rendered(&self) -> u64 {
        self.tracks_rendered
    }

    /// Total number of `[n-1, n, n+1]` track lookups satisfied from `rf_ring`.
    pub fn ring_cache_hits(&self) -> u64 {
        self.ring_cache_hits
    }

    /// Returns the slot index `0..5` in `tr_ring` storing transitions for track `track_n`.
    pub const fn tr_ring_slot(track_n: i64) -> usize {
        track_n.rem_euclid(TR_RING_SLOTS as i64) as usize
    }

    /// Returns the currently cached recorded track tags `[slot 0 .. slot 4]` in `tr_ring`.
    pub fn tr_ring_tags(&self) -> [Option<i64>; TR_RING_SLOTS] {
        self.tr_ring.each_ref().map(|slot| slot.track_n)
    }

    /// Returns true if recorded transitions for `track_n` are resident in `tr_ring`.
    pub fn is_tr_ring_cached(&self, track_n: i64) -> bool {
        self.tr_ring[Self::tr_ring_slot(track_n)].track_n == Some(track_n)
    }

    /// Returns `(transitions_buf, count_buf)` stored at `tr_ring[slot]` if `slot < 5`.
    pub fn tr_ring_buffers(&self, slot: usize) -> Option<(&wgpu::Buffer, &wgpu::Buffer)> {
        self.tr_ring.get(slot).map(|s| (&s.buf, &s.count))
    }

    /// Total number of tracks synthesized on GPU via `RecordKernel` since construction.
    pub fn tracks_recorded(&self) -> u64 {
        self.tracks_recorded
    }

    /// Total number of recorded-track lookups satisfied directly from `tr_ring`.
    pub fn tr_ring_cache_hits(&self) -> u64 {
        self.tr_ring_cache_hits
    }

    /// Total host-to-device transition array uploads into `tr_cache`.
    pub fn tr_cache_uploads(&self) -> u64 {
        self.tr_uploads
    }

    /// Total frames decoded in VRAM via `DecodeKernel` since construction.
    pub fn frames_decoded(&self) -> u64 {
        self.frames_decoded
    }

    /// Total frames rasterized via `CrtKernel` in VRAM since construction.
    pub fn frames_scanned(&self) -> u64 {
        self.frames_scanned
    }

    /// Marks all cached track slots as empty without reallocating device buffers.
    pub fn invalidate_ring(&mut self) {
        self.ring_tags = [None; RING_SLOTS];
    }

    /// Marks all cached device-recorded transition ring slots as empty.
    pub fn invalidate_tr_ring(&mut self) {
        for slot in &mut self.tr_ring {
            slot.track_n = None;
        }
    }

    /// Marks all 4 active field baseband ring slots as empty.
    pub fn invalidate_field_bb_ring(&mut self) {
        for slot in &mut self.field_bb_ring {
            slot.field_n = None;
        }
    }

    /// Clears cached host-uploaded source `Baseband` frames.
    pub fn invalidate_baseband_cache(&mut self) {
        self.bb_frame_cache.clear();
        self.bb_use_seq = 0;
    }

    /// Replaces the deck's supply (its lanes included) and drops the baseband cached from segments played under the
    /// old one.
    pub fn set_deck_supply(&mut self, supply: SupplyConfig) {
        if self.config.deck.supply == supply {
            return;
        }
        self.config.deck.supply = supply;
        self.invalidate_field_bb_ring();
    }

    /// Updates external interference settings dynamically and invalidates cached track RF.
    pub fn set_interference(&mut self, gpu: &Gpu, itf: InterferenceParams) -> Result<(), GpuError> {
        if itf.rf_on() && self.rf_pickup.is_none() {
            self.rf_pickup = Some(RfPickupKernel::new(gpu)?);
        }
        if self.config.decode.interference != itf {
            let mut dec_cfg = self.config.decode.clone();
            dec_cfg.interference = itf.clone();
            self.decode_kernel = DecodeKernel::new(gpu, dec_cfg.clone())?;
            self.config.decode = dec_cfg;
        }
        if self.config.crt.interference != itf {
            let crt_cfg = CrtConfig::new(self.std, itf.clone());
            self.crt_kernel = CrtKernel::new(gpu, crt_cfg.clone())?;
            self.config.crt = crt_cfg;
            self.crt_override_cache.clear();
        }
        self.config.interference = itf;
        self.invalidate_ring();
        self.invalidate_field_bb_ring();
        Ok(())
    }

    /// Takes the lanes a session's schedule holds on the outside world (`None` for none), leaving the knobs the engine was
    /// built with as they are, and drops what was cached under the old ones. No shader is compiled again beyond the
    /// head's pickup kernel when the room had none before: the head's pickup, the video stages and the picture tube read
    /// the lanes through the host's own evaluation of them (the tube builds its displacement grids again, as a lane can
    /// switch the stray field on).
    pub fn set_interference_lanes(
        &mut self,
        gpu: &Gpu,
        lanes: Option<Arc<InterferenceLanes>>,
    ) -> Result<(), GpuError> {
        let differs = |p: &InterferenceParams| p.lanes != lanes;
        if !differs(&self.config.interference)
            && !differs(&self.config.decode.interference)
            && !differs(&self.config.crt.interference)
        {
            return Ok(());
        }
        let mut itf = self.config.interference.clone();
        itf.lanes = lanes.clone();
        if itf.rf_on() && self.rf_pickup.is_none() {
            self.rf_pickup = Some(RfPickupKernel::new(gpu)?);
        }
        if differs(&self.config.decode.interference) {
            let mut dec_itf = self.config.decode.interference.clone();
            dec_itf.lanes = lanes.clone();
            self.decode_kernel.set_interference(dec_itf.clone());
            self.config.decode.interference = dec_itf;
        }
        if differs(&self.config.crt.interference) {
            let mut crt_itf = self.config.crt.interference.clone();
            crt_itf.lanes = lanes.clone();
            self.crt_kernel.set_interference(gpu, crt_itf.clone())?;
            self.config.crt.interference = crt_itf;
            self.crt_override_cache.clear();
        }
        self.config.interference = itf;
        self.invalidate_ring();
        self.invalidate_field_bb_ring();
        Ok(())
    }

    /// Computes exact device + host-staging byte breakdown owned by this engine.
    pub fn vram_usage(&self) -> VramUsage {
        let ring_bytes: u64 = self.rf_ring.iter().map(|b| b.size()).sum();
        let tr_ring_bytes: u64 = self.tr_ring.iter().map(|s| s.size_bytes() as u64).sum();
        let field_bb_ring_bytes: u64 = self.field_bb_ring.iter().map(FieldBbRingSlot::size_bytes).sum();
        let camera_bytes: u64 = self.camera.as_ref().map_or(0, |c| c.vram_bytes() as u64);
        let ring_and_pipeline_bytes = (ring_bytes
            + tr_ring_bytes
            + field_bb_ring_bytes
            + camera_bytes
            + self.rf_tmp.size()
            + self.rf_tmp2.size()
            + self.const_one_mag.size()
            + self.rec_y_bb.size()
            + self.rec_cu_bb.size()
            + self.rec_cv_bb.size()
            + self.bb_blank_y.size()
            + self.bb_blank_cu.size()
            + self.bb_blank_cv.size()
            + self.bb_burst_y.size()
            + self.bb_burst_cu.size()
            + self.bb_burst_cv.size()
            + self.raw_rgb_buf.size()
            + self.encode_frame_uniform_buf.size()
            + self.decode_stream_luma.size()
            + self.decode_stream_cunder.size()
            + self.decode_out_y.size()
            + self.decode_out_cu.size()
            + self.decode_out_cv.size()
            + self.crt_ws.output_buffer().size()
            + self.seg_a.size()
            + self.seg_b.size()
            + self.doc_mask_rf.size()
            + self.bb_cunder_tmp.size()
            + self.bb_cunder.size()
            + self.bb_dropout.size()
            + self.bb_a.size()
            + self.bb_b.size()
            + self.stats_buf.size()
            + (self.luma_taps_len as u64) * F32_BYTES) as usize;

        let n_trk = self.std.track_len_rf();
        let n_seg = self.std.segment_len_rf();
        let n_bb = self.std.segment_len_bb();
        let workspace_bytes = record_ws_bytes(&self.config.record, n_trk)
            + iir_ws_bytes(n_trk, false)
            + boxcar_ws_bytes(n_trk)
            + iir_ws_bytes(n_seg, true)
            + iir_ws_bytes(n_bb, false)
            + agc_ws_bytes(n_seg)
            + doc_ws_bytes(n_seg)
            + self.discrim_ws.size_bytes();

        let staging_bytes: usize =
            self.staging.iter().map(|s| s.size_bytes()).sum::<usize>() + (self.stats_staging.size() as usize);
        let ctl_bytes: usize = self.ctl_slots.iter().map(|c| c.size_bytes()).sum();
        let tr_bytes: usize = self.tr_cache.iter().map(|t| t.buf.size() as usize).sum();
        let bb_bytes: usize = self
            .bb_frame_cache
            .iter()
            .map(CachedBbFrame::size_bytes)
            .sum();
        let upload_cache_bytes = ctl_bytes + tr_bytes + bb_bytes;

        let total_bytes =
            ring_and_pipeline_bytes + workspace_bytes + staging_bytes + upload_cache_bytes;
        VramUsage {
            ring_and_pipeline_bytes,
            workspace_bytes,
            staging_bytes,
            upload_cache_bytes,
            total_bytes,
        }
    }

    /// Returns total allocated GPU/staging footprint in bytes.
    pub fn vram_bytes(&self) -> usize {
        self.vram_usage().total_bytes
    }

    fn ensure_field_tracks_with(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        field_n: i64,
        mut render_missing: impl FnMut(&mut Self, &Gpu, &mut wgpu::CommandEncoder, i64) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        for m in [field_n - 1, field_n, field_n + 1] {
            if self.is_track_cached(m) {
                self.ring_cache_hits += 1;
                continue;
            }
            render_missing(self, gpu, encoder, m)?;
        }
        Ok(())
    }

    /// Ensures tracks `[field_n - 1, field_n, field_n + 1]` are rendered and resident in `rf_ring`.
    pub fn ensure_field_tracks(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        field_n: i64,
        source: &mut impl TrackSource,
    ) -> Result<(), GpuError> {
        self.ensure_field_tracks_with(gpu, encoder, field_n, |eng, gpu, enc, m| {
            let td_owned = source
                .track_data(m)?
                .ok_or_else(|| GpuError::InvalidInput(format!("missing TrackData for track {m}")))?
                .clone();
            eng.render_track_into_ring(gpu, enc, &td_owned, source)
        })
    }

    /// Ensures tracks `[field_n - 1, field_n, field_n + 1]` are recorded in VRAM (on miss) and
    /// rendered into `rf_ring` without reading recorded transitions back to the host.
    pub fn ensure_field_tracks_from_baseband(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        field_n: i64,
        source: &mut impl BasebandTrackSource,
    ) -> Result<(), GpuError> {
        self.ensure_field_tracks_with(gpu, encoder, field_n, |eng, gpu, enc, m| {
            let td_owned = source
                .track_controls(m)?
                .ok_or_else(|| {
                    GpuError::InvalidInput(format!("missing TrackData controls for track {m}"))
                })?
                .clone();
            eng.render_track_into_ring_from_baseband(gpu, enc, &td_owned, source)
        })
    }

    fn find_cached_bb_frame(
        &mut self,
        frame_idx: i64,
        key: &Option<Weak<dyn Any + Send + Sync>>,
    ) -> Option<usize> {
        let idx = self
            .bb_frame_cache
            .iter()
            .position(|e| e.frame_idx == frame_idx)?;
        let cache_hit = match (&self.bb_frame_cache[idx].key, key) {
            (Some(a), Some(b)) => a.ptr_eq(b) && a.strong_count() > 0,
            _ => false,
        };
        if !cache_hit {
            return None;
        }
        self.bb_use_seq += 1;
        self.bb_frame_cache[idx].last_used = self.bb_use_seq;
        Some(idx)
    }

    fn checkout_bb_frame_slot(
        &mut self,
        gpu: &Gpu,
        frame_idx: i64,
        key: &Option<Weak<dyn Any + Send + Sync>>,
    ) -> (usize, bool) {
        self.bb_use_seq += 1;
        let use_seq = self.bb_use_seq;
        if let Some(idx) = self
            .bb_frame_cache
            .iter()
            .position(|e| e.frame_idx == frame_idx)
        {
            let entry = &mut self.bb_frame_cache[idx];
            let cache_hit = match (&entry.key, key) {
                (Some(a), Some(b)) => a.ptr_eq(b) && a.strong_count() > 0,
                _ => false,
            };
            if !cache_hit {
                entry.key = key.clone();
            }
            entry.last_used = use_seq;
            return (idx, cache_hit);
        }

        if self.bb_frame_cache.len() < BB_FRAME_CACHE_CAP {
            let slot_idx = self.bb_frame_cache.len();
            let frame_bb = self.std.frame_bb();
            let y = gpu.storage_f32(frame_bb, &format!("playback_bb_cache_y_{slot_idx}"));
            let cu = gpu.storage_f32(frame_bb, &format!("playback_bb_cache_cu_{slot_idx}"));
            let cv = gpu.storage_f32(frame_bb, &format!("playback_bb_cache_cv_{slot_idx}"));
            let encode_bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("playback_encode_frame_bg_{slot_idx}")),
                layout: &self.encode_frame_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.encode_frame_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.raw_rgb_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: y.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: cu.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: cv.as_entire_binding(),
                    },
                ],
            });
            self.bb_frame_cache.push(CachedBbFrame {
                frame_idx,
                key: key.clone(),
                bb: BasebandGpu::from_buffers(y, cu, cv, self.std),
                encode_bg,
                last_used: use_seq,
            });
            return (slot_idx, false);
        }

        let victim_idx = self
            .bb_frame_cache
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.last_used)
            .map(|(i, _)| i)
            .unwrap_or(0);
        let victim = &mut self.bb_frame_cache[victim_idx];
        victim.frame_idx = frame_idx;
        victim.key = key.clone();
        victim.last_used = use_seq;
        (victim_idx, false)
    }

    fn ensure_camera_bb_frame(
        &mut self,
        gpu: &Gpu,
        source: &mut impl BasebandTrackSource,
        frame_idx: i64,
    ) -> Result<Option<usize>, GpuError> {
        let Some(key) = source.camera_frame(frame_idx).map(|c| c.cache_key) else {
            return Ok(None);
        };
        if let Some(hit_idx) = self.find_cached_bb_frame(frame_idx, &key) {
            return Ok(Some(hit_idx));
        }
        if let Some(next) = self.camera_next_idx {
            if frame_idx < next {
                return Err(GpuError::InvalidInput(format!(
                    "camera frame {frame_idx} was already scanned and evicted from GPU baseband cache (next={next})"
                )));
            }
        }
        let Some(mut cam) = self.camera.take() else {
            return Err(GpuError::InvalidInput(format!(
                "camera frame {frame_idx} supplied, but VramPlaybackEngine was built without a camera stage"
            )));
        };
        let start_idx = self
            .camera_next_idx
            .unwrap_or_else(|| source.camera_first_frame().unwrap_or(frame_idx));
        let mut target_slot = None;
        let res = (|| -> Result<(), GpuError> {
            for f_idx in start_idx..=frame_idx {
                let Some(cam_in) = source.camera_frame(f_idx) else {
                    continue;
                };
                if (cam.iris_stops() - cam_in.iris_stops).abs() > 0.0 {
                    cam.set_iris_stops(gpu, cam_in.iris_stops);
                }
                let cache_key = cam_in.cache_key.clone();
                let f1 = cam_in.f1.unwrap_or(cam_in.f0);
                let (slot_idx, _) = self.checkout_bb_frame_slot(gpu, f_idx, &cache_key);
                cam.encode_fields_to_vram(gpu, cam_in.f0, f1, &self.bb_frame_cache[slot_idx].bb)?;
                self.camera_next_idx = Some(f_idx + 1);
                self.camera_frames_encoded += 1;
                if f_idx == frame_idx {
                    target_slot = Some(slot_idx);
                }
            }
            Ok(())
        })();
        self.camera = Some(cam);
        res?;
        Ok(target_slot)
    }

    fn ensure_bb_frame(
        &mut self,
        gpu: &Gpu,
        source: &mut impl BasebandTrackSource,
        frame_idx: i64,
    ) -> Result<Option<usize>, GpuError> {
        let frame_bb = self.std.frame_bb();
        if let Some(planes) = source.frame_planes(frame_idx) {
            if planes.y.len() != frame_bb
                || planes.cu.len() != frame_bb
                || planes.cv.len() != frame_bb
            {
                return Err(GpuError::InvalidInput(format!(
                    "baseband frame {frame_idx} plane lengths ({}, {}, {}) != expected {frame_bb}",
                    planes.y.len(),
                    planes.cu.len(),
                    planes.cv.len()
                )));
            }
            let key = planes.cache_key.clone();
            let y_slice = planes.y;
            let cu_slice = planes.cu;
            let cv_slice = planes.cv;
            let (idx, cache_hit) = self.checkout_bb_frame_slot(gpu, frame_idx, &key);
            if !cache_hit {
                let entry = &self.bb_frame_cache[idx];
                gpu.queue()
                    .write_buffer(&entry.bb.y, 0, bytemuck::cast_slice(y_slice));
                gpu.queue()
                    .write_buffer(&entry.bb.cu, 0, bytemuck::cast_slice(cu_slice));
                gpu.queue()
                    .write_buffer(&entry.bb.cv, 0, bytemuck::cast_slice(cv_slice));
            }
            return Ok(Some(idx));
        }

        if let Some(slot_idx) = self.ensure_camera_bb_frame(gpu, source, frame_idx)? {
            return Ok(Some(slot_idx));
        }

        let Some(raw) = source.raw_frame(frame_idx) else {
            return Ok(None);
        };
        if raw.rgb.len() != self.raw_rgb_expected_bytes {
            return Err(GpuError::InvalidInput(format!(
                "raw frame {frame_idx} byte length {} != expected {}",
                raw.rgb.len(),
                self.raw_rgb_expected_bytes
            )));
        }
        let key = raw.cache_key.clone();
        let rgb_slice = raw.rgb;
        let (idx, cache_hit) = self.checkout_bb_frame_slot(gpu, frame_idx, &key);
        if !cache_hit {
            if rgb_slice.len() == self.raw_rgb_staging.len() {
                gpu.queue().write_buffer(&self.raw_rgb_buf, 0, rgb_slice);
            } else {
                self.raw_rgb_staging.fill(0);
                self.raw_rgb_staging[..rgb_slice.len()].copy_from_slice(rgb_slice);
                gpu.queue()
                    .write_buffer(&self.raw_rgb_buf, 0, &self.raw_rgb_staging);
            }
            let entry = &self.bb_frame_cache[idx];
            let copy_bytes = (frame_bb as u64) * F32_BYTES;
            let mut encoder = gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("playback_encode_frame"),
                });
            encoder.copy_buffer_to_buffer(&self.bb_burst_y, 0, &entry.bb.y, 0, copy_bytes);
            encoder.copy_buffer_to_buffer(&self.bb_burst_cu, 0, &entry.bb.cu, 0, copy_bytes);
            encoder.copy_buffer_to_buffer(&self.bb_burst_cv, 0, &entry.bb.cv, 0, copy_bytes);
            let total_pixels = (self.raw_rgb_expected_bytes / 3) as u32;
            let wg_x = total_pixels.div_ceil(ENCODE_FRAME_WG_SIZE);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("playback_encode_frame_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.encode_frame_pipeline);
                pass.set_bind_group(0, &entry.encode_bg, &[]);
                pass.dispatch_workgroups(wg_x, 1, 1);
            }
            gpu.queue().submit(Some(encoder.finish()));
        }
        Ok(Some(idx))
    }

    /// Assembles the padded baseband track window in VRAM and runs `RecordKernel` into
    /// `tr_ring[track_n mod 5]`, returning the populated ring slot index.
    pub fn record_track_into_tr_ring_buffers(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        track_n: i64,
        source: &mut impl BasebandTrackSource,
    ) -> Result<usize, GpuError> {
        let (g0, n_rf) = self.std.track_window(track_n);
        let os = self.std.os() as i64;
        let pad_bb = self.config.record.pad_bb() as i64;
        let tot_bb = self.config.record.total_bb_len(n_rf)?;
        let bb0 = g0.div_euclid(os) - pad_bb;
        let frame_bb = self.std.frame_bb();
        let frame_bb_i64 = frame_bb as i64;

        let mut i = 0usize;
        while i < tot_bb {
            let g = bb0 + i as i64;
            let fr = g.div_euclid(frame_bb_i64);
            let off = g.rem_euclid(frame_bb_i64) as usize;
            let take = (frame_bb - off).min(tot_bb - i);
            let cached_idx = self.ensure_bb_frame(gpu, source, fr)?;
            let (src_y, src_cu, src_cv) = match cached_idx {
                Some(idx) => {
                    let e = &self.bb_frame_cache[idx];
                    (&e.bb.y, &e.bb.cu, &e.bb.cv)
                }
                None => (&self.bb_blank_y, &self.bb_blank_cu, &self.bb_blank_cv),
            };
            let src_off = (off as u64) * F32_BYTES;
            let dst_off = (i as u64) * F32_BYTES;
            let copy_bytes = (take as u64) * F32_BYTES;
            encoder.copy_buffer_to_buffer(src_y, src_off, &self.rec_y_bb, dst_off, copy_bytes);
            encoder.copy_buffer_to_buffer(src_cu, src_off, &self.rec_cu_bb, dst_off, copy_bytes);
            encoder.copy_buffer_to_buffer(src_cv, src_off, &self.rec_cv_bb, dst_off, copy_bytes);
            i += take;
        }

        crate::profile::mark_fine(gpu, encoder, "1.1 source frame to baseband");
        let slot = Self::tr_ring_slot(track_n);
        let parity = track_n.rem_euclid(2) as usize;
        self.rec_kernel.encode_with_workspace(
            gpu,
            encoder,
            &self.rec_ws,
            &self.rec_y_bb,
            &self.rec_cu_bb,
            &self.rec_cv_bb,
            &self.tr_ring[slot].buf,
            &self.tr_ring[slot].count,
            parity,
            g0,
            n_rf,
        )?;
        self.tr_ring[slot].track_n = Some(track_n);
        self.tracks_recorded += 1;
        Ok(slot)
    }

    fn ensure_tr_ring_track(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        track_n: i64,
        source: &mut impl BasebandTrackSource,
    ) -> Result<usize, GpuError> {
        let slot = Self::tr_ring_slot(track_n);
        if self.tr_ring[slot].track_n == Some(track_n) {
            self.tr_ring_cache_hits += 1;
            return Ok(slot);
        }
        self.record_track_into_tr_ring_buffers(gpu, encoder, track_n, source)
    }

    fn resolve_tr_ref(&self, src: TrackTrSource) -> Option<TrackTransitionRef<'_>> {
        match src {
            TrackTrSource::Empty => None,
            TrackTrSource::HostCache(idx) => {
                let e = &self.tr_cache[idx];
                (e.len > 0).then_some(TrackTransitionRef::Host {
                    buf: &e.buf,
                    len: e.len,
                })
            }
            TrackTrSource::DeviceRing(slot) => {
                let s = &self.tr_ring[slot];
                Some(TrackTransitionRef::DeviceCount {
                    buf: &s.buf,
                    count_buf: &s.count,
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_pulse_ref(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        tr: TrackTransitionRef<'_>,
        ctl: &PulseControls,
        lateral: Option<(&wgpu::Buffer, usize)>,
        out: &wgpu::Buffer,
        len: usize,
        params: PulseParams,
    ) -> Result<(), GpuError> {
        match tr {
            TrackTransitionRef::Host { buf, len: tr_len } => {
                self.pulse
                    .encode(gpu, encoder, buf, tr_len, ctl, lateral, out, len, params)
            }
            TrackTransitionRef::DeviceCount { buf, count_buf } => {
                self.pulse.encode_from_count_buf(
                    gpu, encoder, buf, count_buf, ctl, lateral, out, len, params,
                )
            }
        }
    }

    /// Renders `track` (plus overlapping crosstalk neighbours) into its `rf_ring` slot.
    pub fn render_track_into_ring(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        track: &TrackData,
        source: &mut impl TrackSource,
    ) -> Result<(), GpuError> {
        let primary = if track.transitions.is_empty() {
            TrackTrSource::Empty
        } else {
            TrackTrSource::HostCache(self.upload_cached_transitions(
                gpu,
                track.track_n,
                &track.transitions,
            )?)
        };
        let mut neighbors = [TrackTrSource::Empty; LATERAL_CHANNELS];
        for (k, &j) in NEIGHBOURS.iter().enumerate() {
            if j == 0 {
                continue;
            }
            let wmax = track.lateral[k].iter().copied().fold(0.0f32, f32::max);
            if wmax < MIN_LATERAL_WEIGHT {
                continue;
            }
            if let Some(tr_idx) =
                self.ensure_neighbor_transitions_cached(gpu, track.track_n + j, source)?
            {
                if self.tr_cache[tr_idx].len > 0 {
                    neighbors[k] = TrackTrSource::HostCache(tr_idx);
                }
            }
        }
        self.render_track_common(gpu, encoder, track, TrackTrSlots { primary, neighbors })
    }

    /// Ensures `track` and active crosstalk neighbours are recorded in `tr_ring` and renders
    /// `track` into its `rf_ring` slot without any host transition uploads or readbacks.
    pub fn render_track_into_ring_from_baseband(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        track: &TrackData,
        source: &mut impl BasebandTrackSource,
    ) -> Result<(), GpuError> {
        let primary = TrackTrSource::DeviceRing(self.ensure_tr_ring_track(
            gpu,
            encoder,
            track.track_n,
            source,
        )?);
        let mut neighbors = [TrackTrSource::Empty; LATERAL_CHANNELS];
        for (k, &j) in NEIGHBOURS.iter().enumerate() {
            if j == 0 {
                continue;
            }
            let wmax = track.lateral[k].iter().copied().fold(0.0f32, f32::max);
            if wmax < MIN_LATERAL_WEIGHT {
                continue;
            }
            let nb_slot = self.ensure_tr_ring_track(gpu, encoder, track.track_n + j, source)?;
            neighbors[k] = TrackTrSource::DeviceRing(nb_slot);
        }
        crate::profile::mark(gpu, encoder, "1 source frame + record");
        self.render_track_common(gpu, encoder, track, TrackTrSlots { primary, neighbors })?;
        crate::profile::mark(gpu, encoder, "2 head (pulses, noise)");
        Ok(())
    }

    fn resolve_res_iir(
        &mut self,
        gpu: &Gpu,
        track_n: i64,
        head_idx: usize,
        hp: &HeadConfig,
    ) -> Result<Arc<IirCascade>, GpuError> {
        let base_hp = &self.config.heads[head_idx];
        if (hp.q_freq_hz, hp.q_q, hp.q_gain_db)
            == (base_hp.q_freq_hz, base_hp.q_q, base_hp.q_gain_db)
        {
            return Ok(Arc::clone(&self.res_iir[head_idx]));
        }
        if !hp.q_freq_hz.is_finite()
            || hp.q_freq_hz <= 0.0
            || hp.q_freq_hz >= 0.5 * self.std.fs_rf()
            || !hp.q_q.is_finite()
            || hp.q_q <= 0.0
            || !hp.q_gain_db.is_finite()
        {
            return Err(GpuError::InvalidInput(format!(
                "track {track_n} invalid head resonance override: q_freq_hz={}, q_q={}, q_gain_db={}",
                hp.q_freq_hz, hp.q_q, hp.q_gain_db
            )));
        }

        let norm = |v: f64| if v == 0.0 { 0.0f64.to_bits() } else { v.to_bits() };
        let key = (norm(hp.q_freq_hz), norm(hp.q_q), norm(hp.q_gain_db));
        self.res_override_seq += 1;
        let use_seq = self.res_override_seq;

        if let Some(entry) = self.res_override_cache.iter_mut().find(|e| e.key == key) {
            entry.last_used = use_seq;
            return Ok(Arc::clone(&entry.cascade));
        }

        let cascade = Arc::new(IirCascade::new(
            gpu,
            &[BiquadCoeffs::peaking(
                hp.q_freq_hz,
                hp.q_q,
                hp.q_gain_db,
                self.std.fs_rf(),
            )],
        )?);
        let entry = CachedResCascade {
            key,
            cascade: Arc::clone(&cascade),
            last_used: use_seq,
        };
        if self.res_override_cache.len() < RES_OVERRIDE_CACHE_CAP {
            self.res_override_cache.push(entry);
        } else if let Some(victim) = self
            .res_override_cache
            .iter_mut()
            .min_by_key(|e| e.last_used)
        {
            *victim = entry;
        }
        Ok(cascade)
    }

    fn render_track_common(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        track: &TrackData,
        tr_slots: TrackTrSlots,
    ) -> Result<(), GpuError> {
        let track_n = track.track_n;
        let expected_ctl = self.ctl_len;
        if track.warp.len() != expected_ctl
            || track.dd.len() != expected_ctl
            || track.mag.len() != expected_ctl
            || track.lateral.iter().any(|l| l.len() != expected_ctl)
        {
            return Err(GpuError::InvalidInput(format!(
                "track {track_n} control lengths do not match standard expected {expected_ctl}"
            )));
        }

        let max_abs_warp = max_abs_warp(&track.warp)?;
        let warp_range = crate::pulse::warp_range(&track.warp);
        let slot = Self::rf_ring_slot(track_n);
        let head_idx = track_n.rem_euclid(2) as usize;
        let (hp, mut head_params, a_nom) = match track.head_override.as_ref() {
            Some(ov) => {
                if !ov.h0_um.is_finite()
                    || ov.h0_um <= 0.0
                    || !ov.gain.is_finite()
                    || ov.gain < 0.0
                    || !ov.azimuth_error_deg.is_finite()
                    || ov.azimuth_error_deg >= 90.0
                {
                    return Err(GpuError::InvalidInput(format!(
                        "track {track_n} invalid head override: h0_um={}, gain={}, azimuth_error_deg={}",
                        ov.h0_um, ov.gain, ov.azimuth_error_deg
                    )));
                }
                (
                    ov.clone(),
                    compute_head_noise(self.std, ov)?,
                    compute_a_nom(self.std, ov.h0_um),
                )
            }
            None => (
                self.config.heads[head_idx].clone(),
                self.head_noise[head_idx],
                self.a_nom[head_idx],
            ),
        };
        let res_iir = self.resolve_res_iir(gpu, track_n, head_idx, &hp)?;
        let (g0, n_trk) = self.std.track_window(track_n);
        let n_trk_bytes = (n_trk as u64) * F32_BYTES;
        let h0_samples = hp.h0_um / self.std.um_per_sample();

        self.ctl_slots[slot].upload(gpu, track);

        let main_ctl = PulseControls::from_buffers(
            self.ctl_slots[slot].warp.clone(),
            self.ctl_len,
            self.ctl_slots[slot].dd.clone(),
            self.ctl_len,
            self.ctl_slots[slot].mag.clone(),
            self.ctl_len,
            max_abs_warp,
        )?
        .with_warp_range(warp_range);
        let nb_ctl = PulseControls::from_buffers(
            self.ctl_slots[slot].warp.clone(),
            self.ctl_len,
            self.ctl_slots[slot].dd.clone(),
            self.ctl_len,
            self.const_one_mag.clone(),
            self.ctl_len,
            max_abs_warp,
        )?
        .with_warp_range(warp_range);

        let mean_w =
            track.lateral[PRIMARY_LATERAL_IDX].iter().map(|&v| v as f64).sum::<f64>()
                / (track.lateral[PRIMARY_LATERAL_IDX].len() as f64);
        let primary_az_w = if hp.azimuth_error_deg > 0.0 {
            azimuth_window(
                hp.width_um * mean_w,
                hp.azimuth_error_deg,
                self.std.um_per_sample(),
            )
        } else {
            0
        };

        let pulse_params = PulseParams {
            shift: 0.0,
            h0: h0_samples,
            um_per_sample: self.std.um_per_sample(),
        };

        if primary_az_w >= MIN_AZIMUTH_WINDOW {
            encoder.clear_buffer(&self.rf_tmp, 0, Some(n_trk_bytes));
            if let Some(tr) = self.resolve_tr_ref(tr_slots.primary) {
                self.encode_pulse_ref(
                    gpu,
                    encoder,
                    tr,
                    &main_ctl,
                    Some((&self.ctl_slots[slot].lateral[PRIMARY_LATERAL_IDX], self.ctl_len)),
                    &self.rf_tmp,
                    n_trk,
                    pulse_params,
                )?;
            }
            crate::profile::mark_fine(gpu, encoder, "2.0 own-track pulses");
            self.boxcar.encode_azimuth_with_workspace(
                gpu,
                encoder,
                &self.trk_boxcar_ws,
                &self.rf_tmp,
                &self.rf_ring[slot],
                n_trk,
                hp.width_um * mean_w,
                hp.azimuth_error_deg,
                self.std.um_per_sample(),
            )?;
        } else {
            encoder.clear_buffer(&self.rf_ring[slot], 0, Some(n_trk_bytes));
            if let Some(tr) = self.resolve_tr_ref(tr_slots.primary) {
                self.encode_pulse_ref(
                    gpu,
                    encoder,
                    tr,
                    &main_ctl,
                    Some((&self.ctl_slots[slot].lateral[PRIMARY_LATERAL_IDX], self.ctl_len)),
                    &self.rf_ring[slot],
                    n_trk,
                    pulse_params,
                )?;
            }
        }

        crate::profile::mark_fine(gpu, encoder, "2.1 own-track pulses + azimuth");
        let adj_offset = self.config.speed.adjacent_track_offset_rf(self.std);
        for (k, &j) in NEIGHBOURS.iter().enumerate() {
            if j == 0 {
                continue;
            }
            let Some(tr) = self.resolve_tr_ref(tr_slots.neighbors[k]) else {
                continue;
            };
            // A neighbour the head never overlaps has zero weight at every control point,
            // so each of its pulses has zero amplitude and the pass would add nothing.
            if track.lateral[k].iter().all(|&w| w == 0.0) {
                continue;
            }
            let wmax = track.lateral[k].iter().copied().fold(0.0f32, f32::max);
            let nb_params = PulseParams {
                shift: -(j as f64) * adj_offset,
                h0: h0_samples,
                um_per_sample: self.std.um_per_sample(),
            };
            if j.abs() % 2 == 1 {
                encoder.clear_buffer(&self.rf_tmp, 0, Some(n_trk_bytes));
                self.encode_pulse_ref(
                    gpu,
                    encoder,
                    tr,
                    &nb_ctl,
                    Some((&self.ctl_slots[slot].lateral[k], self.ctl_len)),
                    &self.rf_tmp,
                    n_trk,
                    nb_params,
                )?;
                crate::profile::mark_fine(gpu, encoder, "2.15 neighbour pulses");
                self.boxcar.encode_azimuth_add_with_workspace(
                    gpu,
                    encoder,
                    &self.trk_boxcar_ws,
                    &self.rf_tmp,
                    &self.rf_ring[slot],
                    n_trk,
                    hp.width_um * f64::from(wmax),
                    OPPOSITE_AZIMUTH_SCALE * self.std.azimuth_deg(),
                    self.std.um_per_sample(),
                )?;
            } else {
                self.encode_pulse_ref(
                    gpu,
                    encoder,
                    tr,
                    &nb_ctl,
                    Some((&self.ctl_slots[slot].lateral[k], self.ctl_len)),
                    &self.rf_ring[slot],
                    n_trk,
                    nb_params,
                )?;
            }
        }

        crate::profile::mark_fine(gpu, encoder, "2.2 neighbour pulses + azimuth");
        let d_contour = contour_delay_samples(hp.pole_length_um, self.std.um_per_sample());
        if contour_is_active(hp.contour_amp, d_contour, n_trk) {
            self.contour_lp.encode_with_workspace(
                gpu,
                encoder,
                &self.rf_ring[slot],
                &self.rf_tmp,
                n_trk,
                Initial::Zero,
                &self.trk_iir_ws,
            )?;
            self.ops
                .encode_reverse_f32(gpu, encoder, &self.rf_tmp, &self.rf_tmp2, n_trk)?;
            self.contour_lp.encode_with_workspace(
                gpu,
                encoder,
                &self.rf_tmp2,
                &self.rf_tmp,
                n_trk,
                Initial::Zero,
                &self.trk_iir_ws,
            )?;
            self.ops
                .encode_reverse_f32(gpu, encoder, &self.rf_tmp, &self.rf_tmp2, n_trk)?;
            self.ops.encode_contour_fade_add(
                gpu,
                encoder,
                &self.rf_tmp2,
                &self.rf_ring[slot],
                d_contour,
                (CONTOUR_HALF_SCALE * hp.contour_amp) as f32,
                contour_fade_len(n_trk),
                n_trk,
            )?;
        }

        crate::profile::mark_fine(gpu, encoder, "2.3 contour (2 IIR, 2 reverse)");
        let itf = track.itf_override.as_ref().unwrap_or(&self.config.interference);
        if itf.head_magnet_on() {
            let t_mid = (g0 + (n_trk / 2) as i64) as f64 / self.std.fs_rf();
            let magnet_gain = head_signal_gain(itf, t_mid);
            head_params.gain_total = (hp.gain * magnet_gain) as f32;
        }

        let noise_key = NoiseKey::new(self.config.seed, STREAM_HEAD, track_n);
        // the host's draws when it made them, so the noise is the host's sample for sample
        let host_noise = match &track.head_noise {
            Some(noise) if noise.len() != 2 * n_trk => {
                return Err(GpuError::InvalidInput(format!(
                    "track {track_n} head noise has {} draws, expected {}",
                    noise.len(),
                    2 * n_trk
                )));
            }
            Some(_) => Some(&self.ctl_slots[slot].noise),
            None => None,
        };
        if head_params.am_gain > 0.0 {
            match host_noise {
                Some(noise) => self.ops.encode_am_noise_host(
                    gpu,
                    encoder,
                    &self.rf_tmp,
                    noise,
                    head_params.am_gain,
                    n_trk,
                )?,
                None => self.ops.encode_am_noise(
                    gpu,
                    encoder,
                    &self.rf_tmp,
                    &noise_key,
                    head_params.am_gain,
                    n_trk,
                )?,
            }
            self.am_lpf.encode_with_workspace(
                gpu,
                encoder,
                &self.rf_tmp,
                &self.rf_tmp2,
                n_trk,
                Initial::Zero,
                &self.trk_iir_ws,
            )?;
        } else {
            encoder.clear_buffer(&self.rf_tmp2, 0, Some(n_trk_bytes));
        }

        crate::profile::mark_fine(gpu, encoder, "2.4 AM noise + low-pass");
        match host_noise {
            Some(noise) => self.ops.encode_head_mix_host(
                gpu,
                encoder,
                &self.rf_ring[slot],
                &self.rf_tmp2,
                noise,
                head_params,
                n_trk,
            )?,
            None => self.ops.encode_head_mix(
                gpu,
                encoder,
                &self.rf_ring[slot],
                &self.rf_tmp2,
                &noise_key,
                head_params,
                n_trk,
            )?,
        }

        crate::profile::mark_fine(gpu, encoder, "2.5 head mix (noise)");
        res_iir.encode_with_workspace(
            gpu,
            encoder,
            &self.rf_ring[slot],
            &self.rf_tmp,
            n_trk,
            Initial::Zero,
            &self.trk_iir_ws,
        )?;

        crate::profile::mark_fine(gpu, encoder, "2.6 head resonance IIR");
        if itf.rf_on() {
            let Some(rf_pickup) = &self.rf_pickup else {
                return Err(GpuError::InvalidInput(format!(
                    "track {track_n} requires RF pickup kernel, but engine was created with RF interference off"
                )));
            };
            if pickup_lanes_move(itf) {
                // A lane moves what the pickup kernels hold for the whole track, so the pickup is the one the core's own
                // function gives, added to the head signal as the host adds it.
                // The pickup is a function of the absolute index only, so pieces of the track share the cores and give
                // what one call over the whole track gives.
                let mut host_pickup = vec![0.0f32; n_trk];
                let std = self.std;
                let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
                let piece_len = n_trk.div_ceil(threads).max(1);
                std::thread::scope(|scope| {
                    for (k, piece) in host_pickup.chunks_mut(piece_len).enumerate() {
                        let g = g0 + (k * piece_len) as i64;
                        scope.spawn(move || match std {
                            VideoStandard::Ntsc => ntsc::interference::rf_pickup_add(itf, g, piece, a_nom),
                            VideoStandard::Pal => pal::interference::rf_pickup_add(itf, g, piece, a_nom),
                        });
                    }
                });
                let host_buf = gpu.upload_f32(&host_pickup, "playback_rf_pickup_host");
                rf_pickup.encode_add_host_pickup(gpu, encoder, &self.rf_tmp, &host_buf, n_trk)?;
            } else {
                rf_pickup.encode_rf_pickup_add(
                    gpu,
                    encoder,
                    &self.rf_tmp,
                    itf,
                    self.std.fs_rf(),
                    g0,
                    n_trk,
                    a_nom,
                )?;
            }
        }

        crate::profile::mark_fine(gpu, encoder, "2.7 RF pickup");
        encoder.copy_buffer_to_buffer(&self.rf_tmp, 0, &self.rf_ring[slot], 0, n_trk_bytes);
        self.ring_tags[slot] = Some(track_n);
        self.tracks_rendered += 1;
        Ok(())
    }

    /// Assembles `seg_a[0..N_seg]` via 3 zero-compute `copy_buffer_to_buffer` slices from
    /// `rf_ring[n-1, n, n+1]`.
    pub fn encode_assemble_segment(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        field_n: i64,
    ) -> Result<(), GpuError> {
        let prev_n = field_n - 1;
        let next_n = field_n + 1;
        let slot_prev = Self::rf_ring_slot(prev_n);
        let slot_cur = Self::rf_ring_slot(field_n);
        let slot_next = Self::rf_ring_slot(next_n);

        if self.ring_tags[slot_prev] != Some(prev_n)
            || self.ring_tags[slot_cur] != Some(field_n)
            || self.ring_tags[slot_next] != Some(next_n)
        {
            return Err(GpuError::InvalidInput(format!(
                "rf_ring missing required tracks ({prev_n}, {field_n}, {next_n}); tags={:?}",
                self.ring_tags
            )));
        }

        let warm = self.std.segment_warm_rf();
        let margin = self.std.track_margin_rf();
        let field_rf = self.std.field_rf();

        let prev_src_off = ((field_rf + margin - warm) as u64) * F32_BYTES;
        let warm_bytes = (warm as u64) * F32_BYTES;
        let main_src_off = (margin as u64) * F32_BYTES;
        let main_bytes = (field_rf as u64) * F32_BYTES;

        encoder.copy_buffer_to_buffer(
            &self.rf_ring[slot_prev],
            prev_src_off,
            &self.seg_a,
            0,
            warm_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.rf_ring[slot_cur],
            main_src_off,
            &self.seg_a,
            warm_bytes,
            main_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.rf_ring[slot_next],
            main_src_off,
            &self.seg_a,
            warm_bytes + main_bytes,
            warm_bytes,
        );
        Ok(())
    }

    /// Runs the full RF-to-baseband deck electronics pipeline on `seg_a[0..N_seg]`, producing
    /// active luma in `bb_a`, chroma in `bb_cunder`, dropout mask in `bb_dropout`, and scalar
    /// statistics in `stats_buf`.
    ///
    /// With the AGC on, the work recorded in `encoder` so far is submitted on the way and
    /// `encoder` continues as a fresh one, see [`AgcKernel::level_on_host`].
    pub fn encode_process_segment(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        field_n: i64,
    ) -> Result<(), GpuError> {
        let (g0_seg, n_seg) = self.std.segment_window(field_n);
        let n_bb = self.std.segment_len_bb();
        let warm_rf = self.std.segment_warm_rf();
        let field_rf = self.std.field_rf();
        let bb_warm = self.std.bb_warm_offset();
        let field_bb = self.std.field_bb();

        self.ops.encode_reduce_stats(
            gpu,
            encoder,
            &self.seg_a,
            &self.stats_buf,
            ReduceOp::RmsF32,
            warm_rf,
            field_rf,
            STAT_RMS,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.01 carrier level (rms)");

        self.eq_iir.encode_with_workspace(
            gpu,
            encoder,
            &self.seg_a,
            &self.seg_b,
            n_seg,
            Initial::Zero,
            &self.seg_iir_ws,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.02 equaliser");

        if self.agc.params().enabled {
            self.agc
                .level_on_host(gpu, encoder, &self.seg_b, &self.seg_a, n_seg)?;
        } else {
            self.agc.encode_with_workspace(
                gpu,
                encoder,
                &self.agc_ws,
                &self.seg_b,
                &self.seg_a,
                n_seg,
            )?;
        }
        crate::profile::mark_fine(gpu, encoder, "3.03 AGC");

        self.doc.encode_with_workspace(
            gpu,
            encoder,
            &self.doc_ws,
            &self.seg_a,
            &self.doc_mask_rf,
            n_seg,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.04 dropout detector");

        // seg_b is free between the AGC and the FM high-pass
        self.cu_rf_lpf_iir.encode_with_workspace(
            gpu,
            encoder,
            &self.seg_a,
            &self.seg_b,
            n_seg,
            Initial::Zero,
            &self.seg_iir_ws,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.05a colour-under RF low-pass");
        self.ops
            .encode_chroma_extract_box3(gpu, encoder, &self.seg_b, &self.bb_cunder_tmp, n_seg)?;
        crate::profile::mark_fine(gpu, encoder, "3.05 chroma extract");
        self.clpf_iir.encode_with_workspace(
            gpu,
            encoder,
            &self.bb_cunder_tmp,
            &self.bb_cunder,
            n_bb,
            Initial::Zero,
            &self.bb_iir_ws,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.06 chroma low-pass");
        self.ops.encode_chroma_kill_dropout(
            gpu,
            encoder,
            &self.doc_mask_rf,
            &self.bb_cunder,
            &self.bb_dropout,
            n_seg,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.07 chroma dropout kill");
        self.ops.encode_reduce_stats(
            gpu,
            encoder,
            &self.bb_dropout,
            &self.stats_buf,
            ReduceOp::MeanU32Mask,
            bb_warm,
            field_bb,
            STAT_DOC,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.08 dropout fraction");

        self.fm_hpf_iir.encode_with_workspace(
            gpu,
            encoder,
            &self.seg_a,
            &self.seg_b,
            n_seg,
            Initial::Zero,
            &self.seg_iir_ws,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.09 FM high-pass");
        self.discrim.encode_with_workspace(
            gpu,
            encoder,
            &self.discrim_ws,
            &self.seg_b,
            &self.seg_a,
            n_seg,
            self.config.deck.limiter_threshold as f32,
            self.config.deck.demod_delay,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.10 discriminator");
        self.demod_lpf_iir.encode_with_workspace(
            gpu,
            encoder,
            &self.seg_a,
            &self.seg_b,
            n_seg,
            Initial::Settled(self.demod_r_idle),
            &self.seg_iir_ws,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.11 demodulator low-pass");
        self.ops.encode_prod_to_ire(
            gpu,
            encoder,
            &self.seg_b,
            &self.seg_a,
            self.prod_to_ire,
            n_seg,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.12 product to IRE");

        self.ops.encode_reduce_stats(
            gpu,
            encoder,
            &self.seg_a,
            &self.stats_buf,
            ReduceOp::FirstScalar,
            0,
            1,
            STAT_Y0,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.13 first sample (settle)");
        self.deemph_iir.encode_settled_from_with_workspace(
            gpu,
            encoder,
            &self.seg_a,
            &self.seg_b,
            n_seg,
            &self.stats_buf,
            STAT_Y0 as u32,
            &self.seg_iir_ws,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.14 main de-emphasis");

        let (cpl_src, cpl_dst) = if let Some(sub) = &self.sub_deemph {
            self.ops.encode_reduce_stats(
                gpu,
                encoder,
                &self.seg_b,
                &self.stats_buf,
                ReduceOp::FirstScalar,
                0,
                1,
                STAT_Y0,
            )?;
            crate::profile::mark_fine(gpu, encoder, "3.15 first sample (settle)");
            sub.encode_settled_from(
                gpu,
                encoder,
                &self.seg_b,
                &self.seg_a,
                n_seg,
                &self.stats_buf,
                STAT_Y0 as u32,
            )?;
            crate::profile::mark_fine(gpu, encoder, "3.16 sub de-emphasis");
            (&self.seg_a, &self.seg_b)
        } else {
            (&self.seg_b, &self.seg_a)
        };

        let mid_count = n_seg.min(self.std.rf_per_line());
        self.ops.encode_reduce_stats(
            gpu,
            encoder,
            cpl_src,
            &self.stats_buf,
            ReduceOp::MeanF32,
            0,
            mid_count,
            STAT_MID,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.17 first sample (settle)");
        self.coupling_hpf_iir.encode_settled_from_with_workspace(
            gpu,
            encoder,
            cpl_src,
            cpl_dst,
            n_seg,
            &self.stats_buf,
            STAT_MID as u32,
            &self.seg_iir_ws,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.18 coupling high-pass");
        self.ops.encode_add_scalar_and_decimate3(
            gpu,
            encoder,
            cpl_dst,
            &self.stats_buf,
            &self.bb_a,
            STAT_MID,
            n_seg,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.19 decimate to baseband");

        self.luma_fir
            .encode(gpu, encoder, &self.bb_a, &self.bb_b, n_bb)?;
        crate::profile::mark_fine(gpu, encoder, "3.20 luma FIR");
        self.sharp_iir.encode_settled_from_with_workspace(
            gpu,
            encoder,
            &self.bb_b,
            &self.bb_a,
            n_bb,
            &self.stats_buf,
            STAT_MID as u32,
            &self.bb_iir_ws,
        )?;
        crate::profile::mark_fine(gpu, encoder, "3.21 sharpness");

        // Lanes on the mains sag or frequency leave no closed form, so a supply with lanes goes through a table.
        if let Some((offset, gain)) = self.config.deck.supply.lane_table(g0_seg, n_bb) {
            self.ops.encode_supply_table(
                gpu,
                encoder,
                &self.bb_a,
                &offset,
                &gain,
                self.config.deck.dc_error_ire,
                n_bb,
            )?;
        } else {
            let supply = SupplyDisturbanceParams::new(
                self.config.deck.supply.hum_ire,
                self.config.deck.supply.mains_hz,
                self.config.deck.supply.ripple_peakiness,
                self.config.deck.supply.smps_hz,
                self.config.deck.supply.smps_ire,
                self.config.deck.supply.phase,
                self.config.deck.dc_error_ire,
                g0_seg,
                self.std.fs_rf(),
            )?;
            self.ops
                .encode_supply_disturbance(gpu, encoder, &self.bb_a, &supply, n_bb)?;
        }
        crate::profile::mark_fine(gpu, encoder, "3.22 supply hum and ripple");
        Ok(())
    }

    /// Copies the trimmed active `[bb_warm .. bb_warm + field_bb)` slices and scalar statistics
    /// into host-visible staging slot `slot`.
    pub fn encode_stage_field(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        slot: usize,
    ) -> Result<(), GpuError> {
        self.encode_stage_field_with(encoder, slot, true)
    }

    fn encode_stage_field_with(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        slot: usize,
        include_dropout: bool,
    ) -> Result<(), GpuError> {
        let s = self.staging.get(slot).ok_or_else(|| {
            GpuError::InvalidInput(format!("invalid staging slot {slot}"))
        })?;
        if !matches!(s.state, StagingState::Idle) {
            return Err(GpuError::InvalidInput(format!(
                "staging slot {slot} is still in flight; collect before reusing"
            )));
        }
        let bb_warm = self.std.bb_warm_offset() as u64;
        let field_bb = self.std.field_bb() as u64;
        encoder.copy_buffer_to_buffer(
            &self.bb_a,
            bb_warm * F32_BYTES,
            &s.luma,
            0,
            field_bb * F32_BYTES,
        );
        encoder.copy_buffer_to_buffer(
            &self.bb_cunder,
            bb_warm * F32_BYTES,
            &s.cunder,
            0,
            field_bb * F32_BYTES,
        );
        if include_dropout {
            encoder.copy_buffer_to_buffer(
                &self.bb_dropout,
                bb_warm * U32_BYTES,
                &s.dropout,
                0,
                field_bb * U32_BYTES,
            );
        }
        encoder.copy_buffer_to_buffer(
            &self.stats_buf,
            0,
            &s.stats,
            0,
            (STATS_LEN as u64) * F32_BYTES,
        );
        Ok(())
    }

    fn submit_field_with(
        &mut self,
        gpu: &Gpu,
        field_n: i64,
        include_dropout: bool,
        prepare_tracks: impl FnOnce(
            &mut Self,
            &Gpu,
            &mut wgpu::CommandEncoder,
            i64,
        ) -> Result<(), GpuError>,
    ) -> Result<usize, GpuError> {
        let slot = (0..STAGING_SLOTS)
            .find(|&i| matches!(self.staging[i].state, StagingState::Idle))
            .ok_or_else(|| {
                GpuError::InvalidInput(
                    "all staging slots are already in flight; call collect_field first".into(),
                )
            })?;

        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("playback_field"),
            });
        prepare_tracks(self, gpu, &mut encoder, field_n)?;
        self.encode_assemble_segment(&mut encoder, field_n)?;
        self.encode_process_segment(gpu, &mut encoder, field_n)?;
        self.encode_stage_field_with(&mut encoder, slot, include_dropout)?;

        let submission_index = gpu.queue().submit(Some(encoder.finish()));

        let kick = |buf: &wgpu::Buffer| -> MapRx {
            let (tx, rx) = mpsc::channel();
            buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            rx
        };
        let st = &mut self.staging[slot];
        let rx_luma = kick(&st.luma);
        let rx_cunder = kick(&st.cunder);
        let rx_dropout = include_dropout.then(|| kick(&st.dropout));
        let rx_stats = kick(&st.stats);
        let seq = self.submit_seq;
        self.submit_seq += 1;
        st.state = StagingState::InFlight {
            field_n,
            seq,
            submission_index,
            rx_luma,
            rx_cunder,
            rx_dropout,
            rx_stats,
        };
        Ok(slot)
    }

    /// Encodes and submits field `field_n` asynchronously into an idle staging slot and kicks
    /// `map_async` readback without waiting on the CPU.
    pub fn submit_field(
        &mut self,
        gpu: &Gpu,
        field_n: i64,
        source: &mut impl TrackSource,
    ) -> Result<usize, GpuError> {
        self.submit_field_with(gpu, field_n, true, |eng, gpu, enc, n| {
            eng.ensure_field_tracks(gpu, enc, n, source)
        })
    }

    /// Encodes and submits field `field_n` asynchronously from baseband frames, keeping recorded
    /// track transitions resident in VRAM across tracks and fields.
    pub fn submit_field_from_baseband(
        &mut self,
        gpu: &Gpu,
        field_n: i64,
        source: &mut impl BasebandTrackSource,
    ) -> Result<usize, GpuError> {
        self.submit_field_with(gpu, field_n, true, |eng, gpu, enc, n| {
            eng.ensure_field_tracks_from_baseband(gpu, enc, n, source)
        })
    }

    fn submit_field_accel(
        &mut self,
        gpu: &Gpu,
        field_n: i64,
        source: &mut impl TrackSource,
    ) -> Result<usize, GpuError> {
        self.submit_field_with(gpu, field_n, false, |eng, gpu, enc, n| {
            eng.ensure_field_tracks(gpu, enc, n, source)
        })
    }

    fn submit_field_from_baseband_accel(
        &mut self,
        gpu: &Gpu,
        field_n: i64,
        source: &mut impl BasebandTrackSource,
    ) -> Result<usize, GpuError> {
        self.submit_field_with(gpu, field_n, false, |eng, gpu, enc, n| {
            eng.ensure_field_tracks_from_baseband(gpu, enc, n, source)
        })
    }

    /// Polls until staging slot `slot` finishes, reads back `FieldOutput`, and releases `slot`.
    pub fn collect_field(&mut self, gpu: &Gpu, slot: usize) -> Result<FieldOutput, GpuError> {
        let st = self.staging.get_mut(slot).ok_or_else(|| {
            GpuError::InvalidInput(format!("invalid staging slot {slot}"))
        })?;
        let state = std::mem::replace(&mut st.state, StagingState::Idle);
        let StagingState::InFlight {
            field_n,
            seq: _,
            submission_index,
            rx_luma,
            rx_cunder,
            rx_dropout,
            rx_stats,
        } = state
        else {
            return Err(GpuError::InvalidInput(format!(
                "staging slot {slot} has no in-flight submission"
            )));
        };

        gpu.device()
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission_index),
                timeout: None,
            })
            .map_err(|e| GpuError::InvalidInput(format!("device poll failed: {e:?}")))?;

        let await_map = |rx: MapRx, name: &str| -> Result<(), GpuError> {
            match rx.try_recv() {
                Ok(res) => res.map_err(|e| GpuError::InvalidInput(format!("{name} map failed: {e:?}"))),
                Err(mpsc::TryRecvError::Empty) => {
                    let _ = gpu.device().poll(wgpu::PollType::wait_indefinitely());
                    rx.recv()
                        .map_err(|e| GpuError::InvalidInput(format!("{name} map dropped: {e}")))?
                        .map_err(|e| GpuError::InvalidInput(format!("{name} map failed: {e:?}")))
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    Err(GpuError::InvalidInput(format!("{name} map channel disconnected")))
                }
            }
        };

        await_map(rx_luma, "luma")?;
        await_map(rx_cunder, "cunder")?;
        let has_dropout = if let Some(rx) = rx_dropout {
            await_map(rx, "dropout")?;
            true
        } else {
            false
        };
        await_map(rx_stats, "stats")?;

        let field_bb = self.std.field_bb();
        let luma = {
            let view = st
                .luma
                .slice(..)
                .get_mapped_range()
                .map_err(|e| GpuError::InvalidInput(format!("luma range failed: {e:?}")))?;
            bytemuck::cast_slice::<u8, f32>(&view)[..field_bb].to_vec()
        };
        let cunder = {
            let view = st
                .cunder
                .slice(..)
                .get_mapped_range()
                .map_err(|e| GpuError::InvalidInput(format!("cunder range failed: {e:?}")))?;
            bytemuck::cast_slice::<u8, f32>(&view)[..field_bb].to_vec()
        };
        let dropout = if has_dropout {
            let view = st
                .dropout
                .slice(..)
                .get_mapped_range()
                .map_err(|e| GpuError::InvalidInput(format!("dropout range failed: {e:?}")))?;
            bytemuck::cast_slice::<u8, u32>(&view)[..field_bb]
                .iter()
                .map(|&v| v as u8)
                .collect()
        } else {
            Vec::new()
        };
        let stats = {
            let view = st
                .stats
                .slice(..)
                .get_mapped_range()
                .map_err(|e| GpuError::InvalidInput(format!("stats range failed: {e:?}")))?;
            bytemuck::cast_slice::<u8, f32>(&view)[..STATS_LEN].to_vec()
        };

        st.luma.unmap();
        st.cunder.unmap();
        if has_dropout {
            st.dropout.unmap();
        }
        st.stats.unmap();

        let doc_fraction = stats[STAT_DOC];
        let rms = f64::from(stats[STAT_RMS]);
        let carrier_level = (rms * SQRT_2 * self.config.deck.fm_gain) as f32;
        let bb_start = self.std.switch_time(field_n) / (self.std.os() as i64);

        Ok(FieldOutput {
            field_n,
            bb_start,
            luma,
            cunder,
            dropout,
            doc_fraction,
            carrier_level,
        })
    }

    /// Collects the oldest in-flight staging slot if one exists, returning `None` when idle.
    pub fn collect_oldest(&mut self, gpu: &Gpu) -> Result<Option<FieldOutput>, GpuError> {
        let best = self
            .staging
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| match &s.state {
                StagingState::InFlight { seq, .. } => Some((idx, *seq)),
                StagingState::Idle => None,
            })
            .min_by_key(|&(_, seq)| seq)
            .map(|(idx, _)| idx);
        match best {
            Some(slot) => self.collect_field(gpu, slot).map(Some),
            None => Ok(None),
        }
    }

    fn process_field_sync_with(
        &mut self,
        gpu: &Gpu,
        field_n: i64,
        submit: impl FnOnce(&mut Self, &Gpu, i64) -> Result<usize, GpuError>,
    ) -> Result<FieldOutput, GpuError> {
        if let Some(slot) = (0..STAGING_SLOTS)
            .find(|&i| matches!(self.staging[i].state, StagingState::InFlight { .. }))
        {
            return Err(GpuError::InvalidInput(format!(
                "cannot run synchronous field while staging slot {slot} is still in flight"
            )));
        }
        let slot = submit(self, gpu, field_n)?;
        self.collect_field(gpu, slot)
    }

    /// Runs a single field synchronously from track cache update through baseband download.
    pub fn process_field_sync(
        &mut self,
        gpu: &Gpu,
        field_n: i64,
        source: &mut impl TrackSource,
    ) -> Result<FieldOutput, GpuError> {
        self.process_field_sync_with(gpu, field_n, |eng, gpu, n| eng.submit_field(gpu, n, source))
    }

    /// Runs a single field synchronously directly from source baseband frames via on-device
    /// `RecordKernel -> tr_ring -> PulseRenderer` linkage.
    pub fn process_field_from_baseband_sync(
        &mut self,
        gpu: &Gpu,
        field_n: i64,
        source: &mut impl BasebandTrackSource,
    ) -> Result<FieldOutput, GpuError> {
        self.process_field_sync_with(gpu, field_n, |eng, gpu, n| {
            eng.submit_field_from_baseband(gpu, n, source)
        })
    }

    fn ensure_neighbor_transitions_cached(
        &mut self,
        gpu: &Gpu,
        track_n: i64,
        source: &mut impl TrackSource,
    ) -> Result<Option<usize>, GpuError> {
        if let Some(idx) = self.tr_cache.iter().position(|e| e.track_n == track_n) {
            self.tr_use_seq += 1;
            self.tr_cache[idx].last_used = self.tr_use_seq;
            return Ok(Some(idx));
        }
        let Some(tr) = source.neighbor_transitions(track_n)? else {
            return Ok(None);
        };
        if tr.is_empty() {
            return Ok(None);
        }
        let owned = tr.to_vec();
        Ok(Some(self.upload_cached_transitions(gpu, track_n, &owned)?))
    }

    fn upload_cached_transitions(
        &mut self,
        gpu: &Gpu,
        track_n: i64,
        tr: &[GpuTransition],
    ) -> Result<usize, GpuError> {
        if tr.len() > u32::MAX as usize {
            return Err(GpuError::TooLarge {
                what: "transitions",
                len: tr.len(),
                max: u32::MAX as usize,
            });
        }
        let needed_bytes = (tr.len() as u64) * TRANSITION_BYTES;
        self.tr_use_seq += 1;
        let use_seq = self.tr_use_seq;

        let slot_idx = if let Some(idx) = self.tr_cache.iter().position(|e| e.track_n == track_n) {
            idx
        } else if self.tr_cache.len() < TR_CACHE_CAP {
            self.tr_cache.push(CachedTransitions {
                track_n,
                len: tr.len(),
                buf: create_transition_buf(gpu, tr.len().max(MIN_TR_CACHE_ELEMS)),
                last_used: use_seq,
            });
            self.tr_cache.len() - 1
        } else {
            self.tr_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
                .unwrap_or(0)
        };

        let entry = &mut self.tr_cache[slot_idx];
        if entry.buf.size() < needed_bytes {
            entry.buf = create_transition_buf(gpu, tr.len());
        }
        if needed_bytes > 0 {
            gpu.queue()
                .write_buffer(&entry.buf, 0, bytemuck::cast_slice(tr));
            self.tr_uploads += 1;
        }
        entry.track_n = track_n;
        entry.len = tr.len();
        entry.last_used = use_seq;
        Ok(slot_idx)
    }

    fn ensure_field_bb_from_baseband(
        &mut self,
        gpu: &Gpu,
        field_n: i64,
        source: &mut impl BasebandTrackSource,
    ) -> Result<(usize, bool), GpuError> {
        if let Some(slot) = (0..STAGING_SLOTS)
            .find(|&i| matches!(self.staging[i].state, StagingState::InFlight { .. }))
        {
            return Err(GpuError::InvalidInput(format!(
                "cannot synthesize VRAM field while staging slot {slot} is in flight"
            )));
        }
        let slot = field_n.rem_euclid(FIELD_BB_RING_SLOTS as i64) as usize;
        if self.field_bb_ring[slot].field_n == Some(field_n) {
            return Ok((slot, false));
        }

        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("playback_field_bb_vram"),
            });
        crate::profile::restart();
        self.ensure_field_tracks_from_baseband(gpu, &mut encoder, field_n, source)?;
        crate::profile::charge("0 host (controls, uploads)");
        self.encode_assemble_segment(&mut encoder, field_n)?;
        self.encode_process_segment(gpu, &mut encoder, field_n)?;
        crate::profile::mark(gpu, &mut encoder, "3 deck electronics");

        let bb_warm = self.std.bb_warm_offset() as u64;
        let field_bb = self.std.field_bb() as u64;
        encoder.copy_buffer_to_buffer(
            &self.bb_a,
            bb_warm * F32_BYTES,
            &self.field_bb_ring[slot].luma,
            0,
            field_bb * F32_BYTES,
        );
        encoder.copy_buffer_to_buffer(
            &self.bb_cunder,
            bb_warm * F32_BYTES,
            &self.field_bb_ring[slot].cunder,
            0,
            field_bb * F32_BYTES,
        );
        encoder.copy_buffer_to_buffer(
            &self.stats_buf,
            0,
            &self.stats_staging,
            0,
            (STATS_LEN as u64) * F32_BYTES,
        );
        let submission_index = gpu.queue().submit(Some(encoder.finish()));

        let (tx, rx) = mpsc::channel();
        self.stats_staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        gpu.device()
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission_index),
                timeout: None,
            })
            .map_err(|e| GpuError::InvalidInput(format!("device poll failed: {e:?}")))?;
        rx.recv()
            .map_err(|e| GpuError::InvalidInput(format!("stats map dropped: {e}")))?
            .map_err(|e| GpuError::InvalidInput(format!("stats map failed: {e:?}")))?;

        let stats = {
            let view = self
                .stats_staging
                .slice(..)
                .get_mapped_range()
                .map_err(|e| GpuError::InvalidInput(format!("stats range failed: {e:?}")))?;
            bytemuck::cast_slice::<u8, f32>(&view)[..STATS_LEN].to_vec()
        };
        self.stats_staging.unmap();
        crate::profile::charge("4 field copy + stats readback");

        let doc_fraction = stats[STAT_DOC];
        let rms = f64::from(stats[STAT_RMS]);
        let carrier_level = (rms * SQRT_2 * self.config.deck.fm_gain) as f32;
        let bb_start = self.std.switch_time(field_n) / (self.std.os() as i64);

        let entry = &mut self.field_bb_ring[slot];
        entry.field_n = Some(field_n);
        entry.bb_start = bb_start;
        entry.doc_fraction = doc_fraction;
        entry.carrier_level = carrier_level;
        Ok((slot, true))
    }

    fn prepare_vram_decode_frame(
        &mut self,
        gpu: &Gpu,
        frame_k: i64,
        source: &mut impl BasebandTrackSource,
        field_stats: &mut BTreeMap<i64, VramFieldStats>,
        synthesized: &mut usize,
    ) -> Result<wgpu::CommandEncoder, GpuError> {
        let fields = [2 * frame_k, 2 * frame_k + 1, 2 * frame_k + 2];
        let mut slots = [0usize; 3];
        for (idx, &field_n) in fields.iter().enumerate() {
            let (slot, built) = self.ensure_field_bb_from_baseband(gpu, field_n, source)?;
            if built {
                *synthesized += 1;
            }
            let entry = &self.field_bb_ring[slot];
            field_stats.insert(
                field_n,
                VramFieldStats {
                    field_n,
                    bb_start: entry.bb_start,
                    doc_fraction: entry.doc_fraction,
                    carrier_level: entry.carrier_level,
                },
            );
            slots[idx] = slot;
        }

        let field_bb = self.std.field_bb();
        let field_bytes = (field_bb as u64) * F32_BYTES;
        let bb0 = self.field_bb_ring[slots[0]].bb_start;
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("playback_decode_frame_vram"),
            });
        crate::profile::restart();
        for (i, &slot) in slots.iter().enumerate() {
            let dst_off = (i as u64) * field_bytes;
            let ring = &self.field_bb_ring[slot];
            encoder.copy_buffer_to_buffer(
                &ring.luma,
                0,
                &self.decode_stream_luma,
                dst_off,
                field_bytes,
            );
            encoder.copy_buffer_to_buffer(
                &ring.cunder,
                0,
                &self.decode_stream_cunder,
                dst_off,
                field_bytes,
            );
        }
        if crate::decode::line_lock_on_host()
            || crate::decode::video_lanes_move(&self.decode_kernel.config().interference)
        {
            // The line lock is serial, so it runs on the host between two submissions. A lane on the outside world
            // needs the lines the lock found to evaluate its terms at, so it keeps the lock on the host.
            self.decode_kernel.encode_before_lock(
                gpu,
                &mut encoder,
                &self.decode_ws,
                &self.decode_stream_luma,
                &self.decode_stream_cunder,
                3 * field_bb,
                bb0,
                frame_k,
                &self.decode_out_y,
                &self.decode_out_cu,
                &self.decode_out_cv,
            )?;
            gpu.queue().submit(Some(encoder.finish()));
            self.decode_kernel.lock_lines_on_host(
                gpu,
                &self.decode_ws,
                &self.decode_stream_luma,
                3 * field_bb,
                bb0,
                frame_k,
            )?;
            crate::profile::charge("5b.3 line lock: write states");
            encoder = gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("playback_decode_frame_vram_after_lock"),
                });
            self.decode_kernel.encode_after_lock(
                gpu,
                &mut encoder,
                &self.decode_ws,
                &self.decode_stream_luma,
                &self.decode_stream_cunder,
                3 * field_bb,
                bb0,
                frame_k,
                &self.decode_out_y,
                &self.decode_out_cu,
                &self.decode_out_cv,
            )?;
        } else {
            self.decode_kernel.encode_with_workspace(
                gpu,
                &mut encoder,
                &self.decode_ws,
                &self.decode_stream_luma,
                &self.decode_stream_cunder,
                3 * field_bb,
                bb0,
                frame_k,
                &self.decode_out_y,
                &self.decode_out_cu,
                &self.decode_out_cv,
            )?;
        }
        self.frames_decoded += 1;
        Ok(encoder)
    }

    fn prepare_crt_kernel(
        &mut self,
        gpu: &Gpu,
        itf_override: Option<&InterferenceParams>,
    ) -> Result<CrtKernelRef, GpuError> {
        let Some(itf) = itf_override else {
            return Ok(CrtKernelRef::Base);
        };
        if itf == &self.crt_kernel.config().interference {
            return Ok(CrtKernelRef::Base);
        }
        self.crt_override_seq += 1;
        let seq = self.crt_override_seq;
        if let Some(idx) = self.crt_override_cache.iter().position(|e| &e.itf == itf) {
            self.crt_override_cache[idx].last_used = seq;
            return Ok(CrtKernelRef::Override(idx));
        }
        let kernel = CrtKernel::new(gpu, CrtConfig::new(self.std, itf.clone()))?;
        if self.crt_override_cache.len() < CRT_OVERRIDE_CACHE_CAP {
            self.crt_override_cache.push(CachedCrtKernel {
                itf: itf.clone(),
                kernel,
                last_used: seq,
            });
            return Ok(CrtKernelRef::Override(self.crt_override_cache.len() - 1));
        }
        let victim_idx = self
            .crt_override_cache
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.last_used)
            .map(|(i, _)| i)
            .unwrap_or(0);
        self.crt_override_cache[victim_idx] = CachedCrtKernel {
            itf: itf.clone(),
            kernel,
            last_used: seq,
        };
        Ok(CrtKernelRef::Override(victim_idx))
    }

    fn decode_frames_from_baseband(
        &mut self,
        gpu: &Gpu,
        k0: i64,
        k1: i64,
        source: &mut impl BasebandTrackSource,
    ) -> Result<(Vec<RawDecodedPlanes>, Vec<VramFieldStats>, usize), GpuError> {
        let cap = (k1 - k0).max(0) as usize;
        let mut planes_out = Vec::with_capacity(cap);
        let mut field_stats = BTreeMap::new();
        let mut synthesized = 0usize;
        let frame_bb = self.std.frame_bb();
        for k in k0..k1 {
            let encoder =
                self.prepare_vram_decode_frame(gpu, k, source, &mut field_stats, &mut synthesized)?;
            gpu.queue().submit(Some(encoder.finish()));
            let y = gpu.download_f32(&self.decode_out_y, frame_bb);
            let cu = gpu.download_f32(&self.decode_out_cu, frame_bb);
            let cv = gpu.download_f32(&self.decode_out_cv, frame_bb);
            planes_out.push((y, cu, cv));
        }
        Ok((planes_out, field_stats.into_values().collect(), synthesized))
    }

    fn render_frames_from_baseband(
        &mut self,
        gpu: &Gpu,
        k0: i64,
        k1: i64,
        source: &mut impl BasebandTrackSource,
        mut crt_interference: impl FnMut(i64) -> Option<InterferenceParams>,
    ) -> Result<(Vec<Frame>, Vec<VramFieldStats>, usize), GpuError> {
        let cap = (k1 - k0).max(0) as usize;
        let mut frames_out = Vec::with_capacity(cap);
        let mut field_stats = BTreeMap::new();
        let mut synthesized = 0usize;
        for k in k0..k1 {
            let mut encoder =
                self.prepare_vram_decode_frame(gpu, k, source, &mut field_stats, &mut synthesized)?;
            crate::profile::mark(gpu, &mut encoder, "5e decode: composite path");
            let itf_ov = crt_interference(k);
            let kernel_ref = self.prepare_crt_kernel(gpu, itf_ov.as_ref())?;
            let crt_kernel = match kernel_ref {
                CrtKernelRef::Base => &self.crt_kernel,
                CrtKernelRef::Override(idx) => &self.crt_override_cache[idx].kernel,
            };
            crt_kernel.encode_with_workspace(
                gpu,
                &mut encoder,
                &self.crt_ws,
                &self.decode_out_y,
                &self.decode_out_cu,
                &self.decode_out_cv,
                k,
                self.crt_ws.output_buffer(),
            )?;
            gpu.queue().submit(Some(encoder.finish()));
            self.frames_scanned += 1;
            frames_out.push(self.crt_ws.download_frame(gpu)?);
            crate::profile::charge("6 CRT scan + frame download");
        }
        Ok((frames_out, field_stats.into_values().collect(), synthesized))
    }
}

#[derive(Clone, Copy, Debug)]
struct VramFieldStats {
    field_n: i64,
    bb_start: i64,
    doc_fraction: f32,
    carrier_level: f32,
}

#[derive(Clone, Copy)]
enum CrtKernelRef {
    Base,
    Override(usize),
}

type RawDecodedPlanes = (Vec<f32>, Vec<f32>, Vec<f32>);

#[derive(Default)]
struct PlaybackAccelStatsInner {
    fields_processed: AtomicU64,
    tracks_rendered: AtomicU64,
    ring_cache_hits: AtomicU64,
    tracks_recorded: AtomicU64,
    tr_ring_cache_hits: AtomicU64,
    transition_uploads: AtomicU64,
    frames_decoded: AtomicU64,
    frames_scanned: AtomicU64,
    camera_frames_encoded: AtomicU64,
}

/// Cloneable lock-free handle for inspecting `GpuPlaybackAccel` ring cache and throughput stats
/// while the accelerator is owned by a `Session` or `Chain`.
#[derive(Clone, Default)]
pub struct PlaybackAccelStats {
    inner: Arc<PlaybackAccelStatsInner>,
}

impl PlaybackAccelStats {
    /// Total active segment fields synthesized by this accelerator.
    pub fn fields_processed(&self) -> u64 {
        self.inner.fields_processed.load(Ordering::Relaxed)
    }

    /// Cumulative number of track windows rendered into `rf_ring`.
    pub fn tracks_rendered(&self) -> u64 {
        self.inner.tracks_rendered.load(Ordering::Relaxed)
    }

    /// Cumulative number of `rf_ring` track hits reused across sequential fields.
    pub fn ring_cache_hits(&self) -> u64 {
        self.inner.ring_cache_hits.load(Ordering::Relaxed)
    }

    /// Cumulative number of tracks synthesized on device via `RecordKernel`.
    pub fn tracks_recorded(&self) -> u64 {
        self.inner.tracks_recorded.load(Ordering::Relaxed)
    }

    /// Cumulative number of recorded-track lookups satisfied directly from `tr_ring`.
    pub fn tr_ring_cache_hits(&self) -> u64 {
        self.inner.tr_ring_cache_hits.load(Ordering::Relaxed)
    }

    /// Cumulative number of host-to-device transition array uploads into `tr_cache`.
    pub fn transition_uploads(&self) -> u64 {
        self.inner.transition_uploads.load(Ordering::Relaxed)
    }

    /// Total frames decoded on device via `DecodeKernel`.
    pub fn frames_decoded(&self) -> u64 {
        self.inner.frames_decoded.load(Ordering::Relaxed)
    }

    /// Total frames scanned on device via `CrtKernel`.
    pub fn frames_scanned(&self) -> u64 {
        self.inner.frames_scanned.load(Ordering::Relaxed)
    }

    /// Total frames encoded on device via `CameraTubeGpu`.
    pub fn camera_frames_encoded(&self) -> u64 {
        self.inner.camera_frames_encoded.load(Ordering::Relaxed)
    }
}

/// Bridge adapting [`VramPlaybackEngine`] to `vhsphys_core::{ntsc, pal}::pipeline::PlaybackAccel`.
pub struct GpuPlaybackAccel {
    gpu: Arc<Gpu>,
    engine: VramPlaybackEngine,
    base_heads: [HeadConfig; 2],
    base_itf: InterferenceParams,
    stats: PlaybackAccelStats,
}

impl GpuPlaybackAccel {
    /// Wraps a new [`VramPlaybackEngine`] built from `config`.
    pub fn from_config(gpu: Arc<Gpu>, config: PlaybackConfig) -> Result<Self, GpuError> {
        let base_heads = config.heads.clone();
        let base_itf = config.interference.clone();
        let engine = VramPlaybackEngine::new(&gpu, config)?;
        Ok(Self {
            gpu,
            engine,
            base_heads,
            base_itf,
            stats: PlaybackAccelStats::default(),
        })
    }

    /// Follows the lanes on the outside world that `itf` holds, the lanes of a session's `params.interference`. The
    /// per-track settings the session sends are measured against the engine's own, so the engine's base is kept in step
    /// with them. `false` when the card could not take them, which leaves the session to play on the host.
    fn follow_interference_lanes(&mut self, itf: &InterferenceParams) -> bool {
        match self.engine.set_interference_lanes(&self.gpu, itf.lanes.clone()) {
            Ok(()) => {
                self.base_itf.lanes = itf.lanes.clone();
                true
            }
            Err(_) => false,
        }
    }

    /// Builds an NTSC accelerator matching `params` (typically `&session.params`).
    pub fn from_ntsc_params(
        gpu: Arc<Gpu>,
        params: &ntsc::pipeline::Params,
    ) -> Result<Self, GpuError> {
        Self::from_config(gpu, PlaybackConfig::from_ntsc(params))
    }

    /// Builds a PAL accelerator matching `params` (typically `&session.params`).
    pub fn from_pal_params(
        gpu: Arc<Gpu>,
        params: &pal::pipeline::Params,
    ) -> Result<Self, GpuError> {
        Self::from_config(gpu, PlaybackConfig::from_pal(params))
    }

    /// Returns a factory closure suitable for `ntsc::pipeline::Chain::with_playback_accel`.
    pub fn ntsc_factory(
        gpu: Arc<Gpu>,
    ) -> impl FnMut(&ntsc::pipeline::Params) -> Result<Box<dyn ntsc::pipeline::PlaybackAccel>, String>
    {
        Self::ntsc_factory_with(gpu, true)
    }

    /// Returns a factory closure suitable for `pal::pipeline::Chain::with_playback_accel`.
    pub fn pal_factory(
        gpu: Arc<Gpu>,
    ) -> impl FnMut(&pal::pipeline::Params) -> Result<Box<dyn pal::pipeline::PlaybackAccel>, String>
    {
        Self::pal_factory_with(gpu, true)
    }

    /// As `ntsc_factory`; with `camera_on_card` false a camera tube is left to the host, which
    /// hands the card its baseband.
    pub fn ntsc_factory_with(
        gpu: Arc<Gpu>,
        camera_on_card: bool,
    ) -> impl FnMut(&ntsc::pipeline::Params) -> Result<Box<dyn ntsc::pipeline::PlaybackAccel>, String>
    {
        move |params| {
            let mut config = PlaybackConfig::from_ntsc(params);
            if !camera_on_card {
                config.camera = None;
            }
            Self::from_config(Arc::clone(&gpu), config)
                .map(|accel| Box::new(accel) as Box<dyn ntsc::pipeline::PlaybackAccel>)
                .map_err(|e| e.to_string())
        }
    }

    /// As `pal_factory`; with `camera_on_card` false a camera tube is left to the host, which
    /// hands the card its baseband.
    pub fn pal_factory_with(
        gpu: Arc<Gpu>,
        camera_on_card: bool,
    ) -> impl FnMut(&pal::pipeline::Params) -> Result<Box<dyn pal::pipeline::PlaybackAccel>, String>
    {
        move |params| {
            let mut config = PlaybackConfig::from_pal(params);
            if !camera_on_card {
                config.camera = None;
            }
            Self::from_config(Arc::clone(&gpu), config)
                .map(|accel| Box::new(accel) as Box<dyn pal::pipeline::PlaybackAccel>)
                .map_err(|e| e.to_string())
        }
    }

    /// Returns a cloneable stats handle reflecting this accelerator's live counters.
    pub fn stats_handle(&self) -> PlaybackAccelStats {
        self.stats.clone()
    }

    /// Borrows the underlying `VramPlaybackEngine`.
    pub fn engine(&self) -> &VramPlaybackEngine {
        &self.engine
    }

    /// Mutably borrows the underlying `VramPlaybackEngine`.
    pub fn engine_mut(&mut self) -> &mut VramPlaybackEngine {
        &mut self.engine
    }

    fn run_pipelined_fields_with(
        gpu: &Gpu,
        engine: &mut VramPlaybackEngine,
        fields: &[i64],
        out: &mut Vec<FieldOutput>,
        mut submit: impl FnMut(&mut VramPlaybackEngine, &Gpu, i64) -> Result<usize, GpuError>,
    ) -> Result<(), GpuError> {
        let mut in_flight = 0usize;
        for &field_n in fields {
            if in_flight == STAGING_SLOTS {
                if let Some(fo) = engine.collect_oldest(gpu)? {
                    out.push(fo);
                    in_flight -= 1;
                }
            }
            submit(engine, gpu, field_n)?;
            in_flight += 1;
        }
        while let Some(fo) = engine.collect_oldest(gpu)? {
            out.push(fo);
        }
        Ok(())
    }

    fn check_standard(&self, expected: VideoStandard) -> Result<(), String> {
        if self.engine.standard() != expected {
            return Err(format!(
                "GpuPlaybackAccel configured for {:?}, cannot run {:?}",
                self.engine.standard(),
                expected
            ));
        }
        Ok(())
    }

    fn finish_accel_batch(
        &mut self,
        res: Result<Vec<FieldOutput>, GpuError>,
    ) -> Result<Vec<FieldOutput>, String> {
        if res.is_err() {
            while let Ok(Some(_)) = self.engine.collect_oldest(&self.gpu) {}
        }
        let raw = res.map_err(|e| {
            self.sync_stats(0);
            e.to_string()
        })?;
        self.sync_stats(raw.len());
        Ok(raw)
    }

    fn finish_vram_batch<T>(
        &self,
        res: Result<(T, Vec<VramFieldStats>, usize), GpuError>,
    ) -> Result<(T, Vec<VramFieldStats>), String> {
        match res {
            Ok((val, stats, synthesized)) => {
                self.sync_stats(synthesized);
                Ok((val, stats))
            }
            Err(e) => {
                self.sync_stats(0);
                Err(e.to_string())
            }
        }
    }

    fn sync_stats(&self, processed: usize) {
        self.stats
            .inner
            .fields_processed
            .fetch_add(processed as u64, Ordering::Relaxed);
        self.stats
            .inner
            .tracks_rendered
            .store(self.engine.tracks_rendered(), Ordering::Relaxed);
        self.stats
            .inner
            .ring_cache_hits
            .store(self.engine.ring_cache_hits(), Ordering::Relaxed);
        self.stats
            .inner
            .tracks_recorded
            .store(self.engine.tracks_recorded(), Ordering::Relaxed);
        self.stats
            .inner
            .tr_ring_cache_hits
            .store(self.engine.tr_ring_cache_hits(), Ordering::Relaxed);
        self.stats
            .inner
            .transition_uploads
            .store(self.engine.tr_cache_uploads(), Ordering::Relaxed);
        self.stats
            .inner
            .frames_decoded
            .store(self.engine.frames_decoded(), Ordering::Relaxed);
        self.stats
            .inner
            .frames_scanned
            .store(self.engine.frames_scanned(), Ordering::Relaxed);
        self.stats
            .inner
            .camera_frames_encoded
            .store(self.engine.camera_frames_encoded(), Ordering::Relaxed);
    }
}

macro_rules! impl_playback_accel {
    ($mod_name:ident, $helper_mod:ident, $std_val:expr, $head_conv:path, $tr_conv:path, $supply_conv:ident) => {
        mod $helper_mod {
            use super::*;

            pub(super) struct BasebandControlSource<'a> {
                pub(super) std: VideoStandard,
                pub(super) base_heads: &'a [HeadConfig; 2],
                pub(super) base_itf: &'a InterferenceParams,
                pub(super) baseband: vhsphys_core::$mod_name::pipeline::BasebandWindow<'a>,
                pub(super) prepare_controls: &'a mut dyn FnMut(
                    i64,
                ) -> vhsphys_core::$mod_name::pipeline::TrackControlInput,
                pub(super) tracks: HashMap<i64, TrackData>,
            }

            impl BasebandTrackSource for BasebandControlSource<'_> {
                fn frame_planes(&mut self, frame_idx: i64) -> Option<BasebandFramePlanes<'_>> {
                    let rel = frame_idx.checked_sub(self.baseband.first_frame)?;
                    let idx = usize::try_from(rel).ok()?;
                    let frame = self.baseband.frames.get(idx)?;
                    Some(BasebandFramePlanes {
                        y: &frame.y,
                        cu: &frame.cu,
                        cv: &frame.cv,
                        cache_key: Some(Arc::downgrade(frame) as Weak<dyn Any + Send + Sync>),
                    })
                }

                fn raw_frame(&mut self, frame_idx: i64) -> Option<RawFrameRef<'_>> {
                    let raw_map = self.baseband.raw_frames?;
                    let frame = raw_map.get(&frame_idx)?;
                    Some(RawFrameRef {
                        rgb: &frame.rgb,
                        cache_key: Some(Arc::downgrade(frame) as Weak<dyn Any + Send + Sync>),
                    })
                }

                fn camera_first_frame(&self) -> Option<i64> {
                    self.baseband.camera_frames.map(|_| self.baseband.first_frame)
                }

                fn camera_frame(&mut self, frame_idx: i64) -> Option<CameraFrameRef<'_>> {
                    let cam_map = self.baseband.camera_frames?;
                    let input = cam_map.get(&frame_idx)?;
                    Some(CameraFrameRef {
                        f0: &input.f0.rgb,
                        f1: input.f1.as_deref().map(|f| f.rgb.as_slice()),
                        iris_stops: input.iris_stops,
                        cache_key: Some(Arc::downgrade(input) as Weak<dyn Any + Send + Sync>),
                    })
                }

                fn track_controls(&mut self, track_n: i64) -> Result<Option<&TrackData>, GpuError> {
                    if !self.tracks.contains_key(&track_n) {
                        let input = (self.prepare_controls)(track_n);
                        let head_cfg = $head_conv(&input.head);
                        let td = TrackData::controls_only(
                            self.std,
                            input.track_n,
                            input.warp,
                            input.dd,
                            input.mag,
                            input.lateral,
                        )?
                        .apply_overrides(
                            head_cfg,
                            self.base_heads,
                            input.interference,
                            self.base_itf,
                        )
                        .with_head_noise(input.head_noise);
                        self.tracks.insert(track_n, td);
                    }
                    Ok(self.tracks.get(&track_n))
                }
            }
        }

        impl vhsphys_core::$mod_name::pipeline::PlaybackAccel for GpuPlaybackAccel {
            fn set_deck_supply(&mut self, supply: &vhsphys_core::$mod_name::electronics::SupplyParams) -> bool {
                self.engine.set_deck_supply(SupplyConfig::$supply_conv(supply));
                true
            }

            fn set_interference_lanes(&mut self, itf: &InterferenceParams) -> bool {
                self.follow_interference_lanes(itf)
            }

            fn supports_baseband_record(&self) -> bool {
                self.engine.standard() == $std_val
            }

            fn supports_gpu_frame_encode(&self) -> bool {
                self.engine.standard() == $std_val
            }

            fn supports_gpu_camera(&self) -> bool {
                self.engine.has_camera() && self.engine.standard() == $std_val
            }

            fn supports_gpu_decode(&self) -> bool {
                self.engine.standard() == $std_val
            }

            fn supports_gpu_crt(&self) -> bool {
                self.engine.standard() == $std_val
            }

            fn process_segments(
                &mut self,
                fields: &[i64],
                prepare_track: &mut dyn FnMut(
                    i64,
                ) -> vhsphys_core::$mod_name::pipeline::TrackControlInput,
                neighbor_transitions: &mut dyn FnMut(
                    i64,
                ) -> Option<
                    Arc<Vec<vhsphys_core::$mod_name::record::Transition>>,
                >,
            ) -> Result<Vec<(i64, vhsphys_core::$mod_name::pipeline::AccelFieldOutput)>, String> {
                self.check_standard($std_val)?;
                if fields.is_empty() {
                    return Ok(Vec::new());
                }

                struct CallbackSource<'a> {
                    std: VideoStandard,
                    base_heads: &'a [HeadConfig; 2],
                    base_itf: &'a InterferenceParams,
                    prepare_track: &'a mut dyn FnMut(i64) -> vhsphys_core::$mod_name::pipeline::TrackControlInput,
                    neighbor_transitions: &'a mut dyn FnMut(
                        i64,
                    ) -> Option<
                        Arc<Vec<vhsphys_core::$mod_name::record::Transition>>,
                    >,
                    tracks: HashMap<i64, TrackData>,
                    neighbors: HashMap<i64, Vec<GpuTransition>>,
                }

                impl TrackSource for CallbackSource<'_> {
                    fn track_data(&mut self, track_n: i64) -> Result<Option<&TrackData>, GpuError> {
                        if !self.tracks.contains_key(&track_n) {
                            let input = (self.prepare_track)(track_n);
                            let packed = $tr_conv(&input.transitions)?;
                            let head_cfg = $head_conv(&input.head);
                            let td = TrackData::new(
                                self.std,
                                input.track_n,
                                packed,
                                input.warp,
                                input.dd,
                                input.mag,
                                input.lateral,
                            )?
                            .apply_overrides(
                                head_cfg,
                                self.base_heads,
                                input.interference,
                                self.base_itf,
                            )
                            .with_head_noise(input.head_noise);
                            self.tracks.insert(track_n, td);
                        }
                        Ok(self.tracks.get(&track_n))
                    }

                    fn neighbor_transitions(
                        &mut self,
                        track_n: i64,
                    ) -> Result<Option<&[GpuTransition]>, GpuError> {
                        if let Some(td) = self.tracks.get(&track_n) {
                            return Ok(Some(td.transitions.as_slice()));
                        }
                        if !self.neighbors.contains_key(&track_n) {
                            let Some(tr) = (self.neighbor_transitions)(track_n) else {
                                return Ok(None);
                            };
                            let packed = $tr_conv(&tr)?;
                            self.neighbors.insert(track_n, packed);
                        }
                        Ok(self.neighbors.get(&track_n).map(Vec::as_slice))
                    }
                }

                let mut source = CallbackSource {
                    std: self.engine.standard(),
                    base_heads: &self.base_heads,
                    base_itf: &self.base_itf,
                    prepare_track: &mut *prepare_track,
                    neighbor_transitions: &mut *neighbor_transitions,
                    tracks: HashMap::new(),
                    neighbors: HashMap::new(),
                };

                let mut raw = Vec::with_capacity(fields.len());
                let res = Self::run_pipelined_fields_with(
                    &self.gpu,
                    &mut self.engine,
                    fields,
                    &mut raw,
                    |eng, gpu, field_n| eng.submit_field_accel(gpu, field_n, &mut source),
                );
                let raw = self.finish_accel_batch(res.map(|()| raw))?;

                Ok(raw
                    .into_iter()
                    .map(|fo| {
                        (
                            fo.field_n,
                            vhsphys_core::$mod_name::pipeline::AccelFieldOutput {
                                bb_start: fo.bb_start,
                                luma: fo.luma,
                                cunder: fo.cunder,
                                doc_fraction: fo.doc_fraction,
                                carrier_level: fo.carrier_level,
                            },
                        )
                    })
                    .collect())
            }

            fn process_segments_from_baseband(
                &mut self,
                fields: &[i64],
                baseband: vhsphys_core::$mod_name::pipeline::BasebandWindow<'_>,
                prepare_controls: &mut dyn FnMut(
                    i64,
                ) -> vhsphys_core::$mod_name::pipeline::TrackControlInput,
            ) -> Result<Vec<(i64, vhsphys_core::$mod_name::pipeline::AccelFieldOutput)>, String> {
                self.check_standard($std_val)?;
                if fields.is_empty() {
                    return Ok(Vec::new());
                }

                let mut source = $helper_mod::BasebandControlSource {
                    std: self.engine.standard(),
                    base_heads: &self.base_heads,
                    base_itf: &self.base_itf,
                    baseband,
                    prepare_controls: &mut *prepare_controls,
                    tracks: HashMap::new(),
                };

                let mut raw = Vec::with_capacity(fields.len());
                let res = Self::run_pipelined_fields_with(
                    &self.gpu,
                    &mut self.engine,
                    fields,
                    &mut raw,
                    |eng, gpu, field_n| {
                        eng.submit_field_from_baseband_accel(gpu, field_n, &mut source)
                    },
                );
                let raw = self.finish_accel_batch(res.map(|()| raw))?;

                Ok(raw
                    .into_iter()
                    .map(|fo| {
                        (
                            fo.field_n,
                            vhsphys_core::$mod_name::pipeline::AccelFieldOutput {
                                bb_start: fo.bb_start,
                                luma: fo.luma,
                                cunder: fo.cunder,
                                doc_fraction: fo.doc_fraction,
                                carrier_level: fo.carrier_level,
                            },
                        )
                    })
                    .collect())
            }

            fn decode_frames_from_baseband(
                &mut self,
                k0: i64,
                k1: i64,
                baseband: vhsphys_core::$mod_name::pipeline::BasebandWindow<'_>,
                prepare_controls: &mut dyn FnMut(
                    i64,
                ) -> vhsphys_core::$mod_name::pipeline::TrackControlInput,
            ) -> Result<
                (
                    Vec<vhsphys_core::$mod_name::video::Baseband>,
                    Vec<(i64, vhsphys_core::$mod_name::pipeline::AccelFieldStats)>,
                ),
                String,
            > {
                self.check_standard($std_val)?;
                if k1 <= k0 {
                    return Ok((Vec::new(), Vec::new()));
                }

                let mut source = $helper_mod::BasebandControlSource {
                    std: self.engine.standard(),
                    base_heads: &self.base_heads,
                    base_itf: &self.base_itf,
                    baseband,
                    prepare_controls: &mut *prepare_controls,
                    tracks: HashMap::new(),
                };

                let res = self
                    .engine
                    .decode_frames_from_baseband(&self.gpu, k0, k1, &mut source);
                let (planes, stats) = self.finish_vram_batch(res)?;
                let bbs = planes
                    .into_iter()
                    .map(|(y, cu, cv)| vhsphys_core::$mod_name::video::Baseband { y, cu, cv })
                    .collect();
                let mapped_stats = stats
                    .into_iter()
                    .map(|s| {
                        (
                            s.field_n,
                            vhsphys_core::$mod_name::pipeline::AccelFieldStats {
                                bb_start: s.bb_start,
                                doc_fraction: s.doc_fraction,
                                carrier_level: s.carrier_level,
                            },
                        )
                    })
                    .collect();
                Ok((bbs, mapped_stats))
            }

            fn render_frames_from_baseband(
                &mut self,
                k0: i64,
                k1: i64,
                baseband: vhsphys_core::$mod_name::pipeline::BasebandWindow<'_>,
                prepare_controls: &mut dyn FnMut(
                    i64,
                ) -> vhsphys_core::$mod_name::pipeline::TrackControlInput,
                crt_interference: &mut dyn FnMut(i64) -> Option<InterferenceParams>,
            ) -> Result<
                (
                    Vec<Frame>,
                    Vec<(i64, vhsphys_core::$mod_name::pipeline::AccelFieldStats)>,
                ),
                String,
            > {
                self.check_standard($std_val)?;
                if k1 <= k0 {
                    return Ok((Vec::new(), Vec::new()));
                }

                let mut source = $helper_mod::BasebandControlSource {
                    std: self.engine.standard(),
                    base_heads: &self.base_heads,
                    base_itf: &self.base_itf,
                    baseband,
                    prepare_controls: &mut *prepare_controls,
                    tracks: HashMap::new(),
                };

                let res = self.engine.render_frames_from_baseband(
                    &self.gpu,
                    k0,
                    k1,
                    &mut source,
                    crt_interference,
                );
                let (frames, stats) = self.finish_vram_batch(res)?;
                let mapped_stats = stats
                    .into_iter()
                    .map(|s| {
                        (
                            s.field_n,
                            vhsphys_core::$mod_name::pipeline::AccelFieldStats {
                                bb_start: s.bb_start,
                                doc_fraction: s.doc_fraction,
                                carrier_level: s.carrier_level,
                            },
                        )
                    })
                    .collect();
                Ok((frames, mapped_stats))
            }
        }
    };
}

impl_playback_accel!(
    ntsc,
    ntsc_accel_helper,
    VideoStandard::Ntsc,
    HeadConfig::from_ntsc,
    convert_ntsc_transitions,
    from_ntsc
);
impl_playback_accel!(
    pal,
    pal_accel_helper,
    VideoStandard::Pal,
    HeadConfig::from_pal,
    convert_pal_transitions,
    from_pal
);

fn compute_head_noise(std: VideoStandard, hp: &HeadConfig) -> Result<HeadNoiseParams, GpuError> {
    HeadNoiseParams::from_head_fields(
        hp.h0_um,
        hp.gain,
        hp.cnr_db,
        hp.width_um,
        hp.media_am_noise,
        std.fs_rf(),
        std.um_per_sample(),
        std.f_sync_tip(),
    )
}

fn compute_a_nom(std: VideoStandard, h0_um: f64) -> f64 {
    let h0_samples = h0_um / std.um_per_sample();
    let w = TAU * std.nominal_carrier_hz() / std.fs_rf();
    4.0 / PI * w * (-w * h0_samples).exp()
}

fn create_transition_buf(gpu: &Gpu, cap_elems: usize) -> wgpu::Buffer {
    gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("playback_transitions"),
        size: ((cap_elems.max(MIN_TR_CACHE_ELEMS)) as u64) * TRANSITION_BYTES,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn max_abs_warp(warp: &[f32]) -> Result<f32, GpuError> {
    let mut best = 0.0f32;
    for &v in warp {
        if !v.is_finite() {
            return Err(GpuError::InvalidInput(format!("non-finite warp value {v}")));
        }
        let a = v.abs();
        if a > best {
            best = a;
        }
    }
    Ok(best)
}

fn validate_config(cfg: &PlaybackConfig) -> Result<(), GpuError> {
    let std = cfg.standard;
    if cfg.record.standard != std {
        return Err(GpuError::InvalidInput(format!(
            "record config standard {:?} does not match engine standard {:?}",
            cfg.record.standard, std
        )));
    }
    if cfg.decode.standard != std {
        return Err(GpuError::InvalidInput(format!(
            "decode config standard {:?} does not match engine standard {:?}",
            cfg.decode.standard, std
        )));
    }
    if cfg.crt.standard != std {
        return Err(GpuError::InvalidInput(format!(
            "crt config standard {:?} does not match engine standard {:?}",
            cfg.crt.standard, std
        )));
    }
    if let Some(cam) = &cfg.camera {
        if cam.standard != std {
            return Err(GpuError::InvalidInput(format!(
                "camera config standard {:?} does not match engine standard {:?}",
                cam.standard, std
            )));
        }
    }
    for (idx, hp) in cfg.heads.iter().enumerate() {
        let vals = [
            hp.h0_um,
            hp.gain,
            hp.cnr_db,
            hp.q_freq_hz,
            hp.q_q,
            hp.q_gain_db,
            hp.azimuth_error_deg,
            hp.width_um,
            hp.media_am_noise,
            hp.extra_spacing_um,
            hp.pole_length_um,
            hp.contour_amp,
        ];
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(GpuError::InvalidInput(format!("head[{idx}] contains non-finite value")));
        }
        if hp.h0_um <= 0.0 || hp.width_um <= 0.0 || hp.q_freq_hz <= 0.0 || hp.q_q <= 0.0 {
            return Err(GpuError::InvalidInput(format!(
                "head[{idx}] h0_um, width_um, q_freq_hz, q_q must be positive"
            )));
        }
        if hp.azimuth_error_deg < 0.0 || hp.azimuth_error_deg >= 90.0 {
            return Err(GpuError::InvalidInput(format!(
                "head[{idx}] azimuth_error_deg must be in [0, 90), got {}",
                hp.azimuth_error_deg
            )));
        }
    }

    let d = &cfg.deck;
    if d.demod_lpf_order < 2 || !d.demod_lpf_order.is_multiple_of(2) {
        return Err(GpuError::InvalidInput(format!(
            "demod_lpf_order must be an even integer >= 2, got {}",
            d.demod_lpf_order
        )));
    }
    if d.deemph_tau_scale <= 0.0 || d.deemph_ratio_scale <= 0.0 || !d.deemph_tau_scale.is_finite() || !d.deemph_ratio_scale.is_finite() {
        return Err(GpuError::InvalidInput("deemph scales must be finite and positive".into()));
    }
    if d.fm_hpf_hz <= 0.0 || d.demod_lpf_hz <= 0.0 || d.chroma_lpf_hz <= 0.0 || d.coupling_hpf_hz <= 0.0 {
        return Err(GpuError::InvalidInput("deck filter cutoffs must be positive".into()));
    }
    if d.luma_lpf_hz <= 0.0 || d.luma_lpf_transition_hz <= 0.0 {
        return Err(GpuError::InvalidInput("luma FIR cutoffs must be positive".into()));
    }
    if d.sharp_db != 0.0 && (d.sharp_freq <= 0.0 || d.sharp_q <= 0.0 || !d.sharp_db.is_finite()) {
        return Err(GpuError::InvalidInput("sharp peaking parameters invalid".into()));
    }
    for (k, &(f, q, g)) in d.eq_peaks.iter().enumerate() {
        if !f.is_finite() || !q.is_finite() || !g.is_finite() || f <= 0.0 || q <= 0.0 || f >= 0.5 * std.fs_rf() {
            return Err(GpuError::InvalidInput(format!("eq_peaks[{k}] invalid ({f}, {q}, {g})")));
        }
    }
    if std.segment_len_rf() > MAX_LEN || std.track_len_rf() > MAX_LEN {
        return Err(GpuError::TooLarge {
            what: "samples",
            len: std.track_len_rf(),
            max: MAX_LEN,
        });
    }
    Ok(())
}

fn iir_ws_bytes(max_len: usize, with_scratch: bool) -> usize {
    let num_blocks = max_len.div_ceil(IIR_BLOCK_K);
    let num_wg = num_blocks.div_ceil(IIR_WG_SIZE);
    let state_bytes = ((num_blocks as u64) * IIR_PAIR_STATE_BYTES).max(4)
        + 2 * ((num_wg as u64) * IIR_PAIR_STATE_BYTES).max(4);
    let scratch_bytes = if with_scratch {
        ((max_len.max(1) as u64) * F32_BYTES).max(4)
    } else {
        0
    };
    (state_bytes + scratch_bytes) as usize
}

fn boxcar_ws_bytes(max_len: usize) -> usize {
    let max_blocks = max_len.div_ceil(SCAN_BLOCK_K);
    let max_wg = max_blocks.div_ceil(SCAN_WG_SIZE);
    (((max_blocks as u64) * DF32_BYTES).max(DF32_BYTES)
        + 2 * ((max_wg as u64) * DF32_BYTES).max(DF32_BYTES)) as usize
}

fn agc_ws_bytes(max_len: usize) -> usize {
    let num_blocks = max_len.div_ceil(SCAN_BLOCK_K);
    let num_wg = num_blocks.div_ceil(SCAN_WG_SIZE);
    (((num_blocks as u64) * DF32_BYTES).max(4)
        + 2 * ((num_wg as u64) * DF32_BYTES).max(4)
        + AGC_META_BYTES) as usize
}

fn doc_ws_bytes(max_len: usize) -> usize {
    let num_blocks = max_len.div_ceil(SCAN_BLOCK_K);
    let num_wg = num_blocks.div_ceil(SCAN_WG_SIZE);
    (2 * (((num_blocks as u64) * F32_BYTES).max(4) + 2 * ((num_wg as u64) * F32_BYTES).max(4)))
        as usize
}

fn record_ws_bytes(cfg: &RecordConfig, max_n_rf: usize) -> usize {
    if max_n_rf == 0 {
        return 0;
    }
    let os = cfg.standard.os();
    let max_tot_bb = max_n_rf / os + 2 * cfg.pad_bb();
    let max_tot_rf = max_tot_bb * os;
    let max_phase_blocks = max_tot_rf.div_ceil(RECORD_PHASE_BLOCK_K).max(1);
    let max_phase_wg = max_phase_blocks.div_ceil(RECORD_WG_SIZE).max(1);
    let max_fsm_blocks = max_n_rf.div_ceil(RECORD_FSM_BLOCK).max(1);
    let max_packed_words = max_fsm_blocks * RECORD_WG_SIZE;

    let bb_bufs = 5 * ((max_tot_bb as u64) * F32_BYTES).max(MIN_STORAGE_BYTES);
    let rf_bufs = 3 * ((max_tot_rf as u64) * F32_BYTES).max(MIN_STORAGE_BYTES);
    let iir_bytes = iir_ws_bytes(max_tot_rf, false) as u64;
    let phase_bytes = ((max_phase_blocks as u64) * DF32_BYTES).max(MIN_STORAGE_BYTES)
        + 2 * ((max_phase_wg as u64) * DF32_BYTES).max(MIN_STORAGE_BYTES);
    let fsm_bytes = 2 * ((max_fsm_blocks as u64) * U32_BYTES).max(MIN_STORAGE_BYTES)
        + ((max_packed_words as u64) * U32_BYTES).max(MIN_STORAGE_BYTES);
    (bb_bufs + rf_bufs + iir_bytes + phase_bytes + fsm_bytes) as usize
}

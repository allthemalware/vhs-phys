//! GPU deck front-end, head noise, contour, supply disturbance, and baseband plumbing kernels.

use std::borrow::Cow;
use std::num::NonZeroU64;
use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::context::{Gpu, GpuError};
use crate::MAX_LEN;

// Matches shader workgroup size so MAX_LEN fits within 65,535 workgroups per dispatch.
const WG_SIZE: u32 = 256;
// Oversampling ratio between RF samples and 4*fsc baseband samples (OS = 3).
const OS_FACTOR: usize = 3;
// Raised-cosine fade length used to suppress Butterworth startup transients at both ends.
const CONTOUR_FADE: usize = 128;

// SplitMix64 constants used to turn 64-bit seed + stream IDs into independent Philox keys.
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_MUL1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_MUL2: u64 = 0x94D0_49BB_1331_11EB;
const STREAM_MIX_MULT: u64 = 0xD6E8_FEB8_6659_FD93;

// Reference track geometry and head bandwidth constants matching vhsphys_core::head.
const REF_TRACK_PITCH_UM: f64 = 58.0;
const CARRIER_OFFSET_HZ: f64 = 0.5e6;
const HEAD_NOISE_BW_HZ: f64 = 6.0e6;
const AM_LPF_HZ: f64 = 0.5e6;
const AM_NOISE_SCALE: f64 = 0.8;

// Bottom 8 mantissa bits cleared (~16-bit precision) so 8-bit chunk multipliers stay exact in f32.
const PHASE_SPLIT_MASK: u32 = 0xFFFF_FF00;

// Supply ripple waveform constants matching vhsphys_core::electronics::supply_disturbance.
const SUPPLY_HUM_HARMONIC2: f64 = 0.35;
const SUPPLY_HUM_HARMONIC3: f64 = 0.2;
const SUPPLY_HUM_GAIN_SCALE: f64 = 0.8 / 100.0;
const SUPPLY_SMPS_PHASE_MUL: f64 = 1.7;

// Mode selectors matching shader constants in deck_ops.wgsl.
const REDUCE_FIRST_F32: u32 = 0;
const REDUCE_MEAN_F32: u32 = 1;
const REDUCE_MEAN_U32_MASK: u32 = 2;
const REDUCE_RMS_F32: u32 = 3;

/// Samples summed by one workgroup of the two-level reduction (`REDUCE_CHUNK` in the shaders).
const REDUCE_CHUNK: usize = 16_384;

/// f32 words that carry one chunk sum between the two reduction passes.
const REDUCE_WORDS: usize = 3;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PhiloxParamsUniform {
    len: u32,
    key_x: u32,
    key_y: u32,
    ctr_y: u32,
    ctr_z: u32,
    ctr_w: u32,
    offset: u32,
    scale_a: f32,
    scale_b: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DeckOpsUniform {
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

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DeckOpsUniformF64 {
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

const _: () = assert!(std::mem::size_of::<DeckOpsUniformF64>() == 144);

/// Deterministic counter-based key addressing a per-track noise sequence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NoiseKey {
    pub seed: u64,
    pub stream: u64,
    pub track_n: i64,
}

impl NoiseKey {
    /// Creates a counter key from tape seed, stream identifier, and track index.
    pub fn new(seed: u64, stream: u64, track_n: i64) -> Self {
        Self { seed, stream, track_n }
    }

    /// Derives the 64-bit Philox key and high 96 bits of counter `(ctr_y, ctr_z, ctr_w)`.
    pub fn philox_key_and_ctr_hi(&self) -> ([u32; 2], [u32; 3]) {
        let key64 = splitmix64(splitmix64(self.seed) ^ self.stream.wrapping_mul(STREAM_MIX_MULT));
        let key = [key64 as u32, (key64 >> 32) as u32];
        let tn = self.track_n as u64;
        let ctr_hi = [
            tn as u32,
            (tn >> 32) as u32,
            (self.stream as u32) ^ ((self.stream >> 32) as u32),
        ];
        (key, ctr_hi)
    }
}

/// Physical head amplifier + media noise gains derived from `HeadParams`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadNoiseParams {
    pub am_gain: f32,
    pub gain_total: f32,
    pub sigma: f32,
}

impl HeadNoiseParams {
    /// Validates and stores precomputed head noise gains.
    pub fn new(am_gain: f32, gain_total: f32, sigma: f32) -> Result<Self, GpuError> {
        if !am_gain.is_finite() || !gain_total.is_finite() || !sigma.is_finite() {
            return Err(GpuError::InvalidInput("HeadNoiseParams must be finite".into()));
        }
        if am_gain < 0.0 || sigma < 0.0 {
            return Err(GpuError::InvalidInput("HeadNoiseParams gains cannot be negative".into()));
        }
        Ok(Self { am_gain, gain_total, sigma })
    }

    /// Computes head amplifier noise `sigma`, `am_gain`, and output gain from track/head scalars.
    #[allow(clippy::too_many_arguments)]
    pub fn from_head_fields(
        h0_um: f64,
        gain: f64,
        cnr_db: f64,
        width_um: f64,
        media_am_noise: f64,
        fs_rf: f64,
        um_per_sample: f64,
        f_sync_tip: f64,
    ) -> Result<Self, GpuError> {
        let scalars = [
            h0_um,
            gain,
            cnr_db,
            width_um,
            media_am_noise,
            fs_rf,
            um_per_sample,
            f_sync_tip,
        ];
        if scalars.iter().any(|v| !v.is_finite()) {
            return Err(GpuError::InvalidInput("head fields must be finite".into()));
        }
        if width_um <= 0.0 || fs_rf <= 0.0 || um_per_sample <= 0.0 || media_am_noise < 0.0 {
            return Err(GpuError::InvalidInput(
                "head width, fs_rf, um_per_sample must be positive and media_am_noise >= 0".into(),
            ));
        }

        let h0_samples = h0_um / um_per_sample;
        let f_nom = f_sync_tip + CARRIER_OFFSET_HZ;
        let w = std::f64::consts::TAU * f_nom / fs_rf;
        let a_nom = 4.0 / std::f64::consts::PI * w * (-w * h0_samples).exp();
        let cnr_eff_db = cnr_db + 10.0 * (width_um / REF_TRACK_PITCH_UM).log10();
        let media_am = media_am_noise * (REF_TRACK_PITCH_UM / width_um).sqrt();
        let p_band = a_nom * a_nom / 2.0 / 10f64.powf(cnr_eff_db / 10.0);
        let sigma = (p_band * (fs_rf / 2.0) / HEAD_NOISE_BW_HZ).sqrt() as f32;
        let am_gain = (media_am * (fs_rf / 2.0 / AM_LPF_HZ).sqrt() * AM_NOISE_SCALE) as f32;
        let gain_total = gain as f32;
        Self::new(am_gain, gain_total, sigma)
    }

    /// Derives `HeadNoiseParams` from NTSC `HeadParams`.
    pub fn from_ntsc_head(hp: &vhsphys_core::ntsc::head::HeadParams) -> Result<Self, GpuError> {
        use vhsphys_core::ntsc::consts::{FS_RF, F_SYNC_TIP, UM_PER_SAMPLE};
        Self::from_head_fields(
            hp.h0_um,
            hp.gain,
            hp.cnr_db,
            hp.width_um,
            hp.media_am_noise,
            FS_RF,
            UM_PER_SAMPLE,
            F_SYNC_TIP,
        )
    }

    /// Derives `HeadNoiseParams` from PAL `HeadParams`.
    pub fn from_pal_head(hp: &vhsphys_core::pal::head::HeadParams) -> Result<Self, GpuError> {
        use vhsphys_core::pal::consts::{FS_RF, F_SYNC_TIP, UM_PER_SAMPLE};
        Self::from_head_fields(
            hp.h0_um,
            hp.gain,
            hp.cnr_db,
            hp.width_um,
            hp.media_am_noise,
            FS_RF,
            UM_PER_SAMPLE,
            F_SYNC_TIP,
        )
    }
}

/// Single-workgroup GPU reduction modes writing one scalar into `stats_buf[out_slot]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReduceOp {
    /// Copies `src_f32[start]` directly into `stats_buf[out_slot]`.
    FirstScalar,
    /// Double-single compensated arithmetic mean over `src_f32[start .. start + count]`.
    MeanF32,
    /// Exact integer fraction of nonzero entries in `src_u32[start .. start + count]`.
    MeanU32Mask,
    /// Double-single compensated root-mean-square over `src_f32[start .. start + count]`.
    RmsF32,
}

/// Host `f64`-folded double-single affine mapping from discriminator product to IRE.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProdToIreParams {
    pub slope_hi: f32,
    pub slope_lo: f32,
    pub intercept_hi: f32,
    pub intercept_lo: f32,
}

impl ProdToIreParams {
    /// Builds double-single affine coefficients from physical discriminator constants.
    pub fn new(
        demod_delay_nominal: f64,
        fs_rf: f64,
        f_sync_tip: f64,
        hz_per_ire: f64,
        sync_ire: f64,
    ) -> Result<Self, GpuError> {
        let vals = [demod_delay_nominal, fs_rf, f_sync_tip, hz_per_ire, sync_ire];
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(GpuError::InvalidInput("ProdToIreParams constants must be finite".into()));
        }
        if demod_delay_nominal <= 0.0 || fs_rf <= 0.0 || hz_per_ire <= 0.0 {
            return Err(GpuError::InvalidInput(
                "demod_delay_nominal, fs_rf, and hz_per_ire must be positive".into(),
            ));
        }

        let tau = demod_delay_nominal / fs_rf;
        let slope = -1.0 / (4.0 * tau * hz_per_ire);
        let intercept = (1.0 / (4.0 * tau) - f_sync_tip) / hz_per_ire + sync_ire;
        let (slope_hi, slope_lo) = split_df32(slope);
        let (intercept_hi, intercept_lo) = split_df32(intercept);
        Ok(Self {
            slope_hi,
            slope_lo,
            intercept_hi,
            intercept_lo,
        })
    }

    /// Standard 525-line NTSC discriminator-to-IRE mapping.
    pub fn ntsc() -> Self {
        use vhsphys_core::ntsc::consts::{FS_RF, F_SYNC_TIP, HZ_PER_IRE, SYNC_IRE};
        use vhsphys_core::ntsc::electronics::DEMOD_DELAY_NOMINAL;
        Self::new(DEMOD_DELAY_NOMINAL, FS_RF, F_SYNC_TIP, HZ_PER_IRE, f64::from(SYNC_IRE))
            .expect("valid NTSC discriminator constants")
    }

    /// Standard 625-line PAL discriminator-to-IRE mapping.
    pub fn pal() -> Self {
        use vhsphys_core::pal::consts::{FS_RF, F_SYNC_TIP, HZ_PER_IRE, SYNC_IRE};
        use vhsphys_core::pal::electronics::DEMOD_DELAY_NOMINAL;
        Self::new(DEMOD_DELAY_NOMINAL, FS_RF, F_SYNC_TIP, HZ_PER_IRE, f64::from(SYNC_IRE))
            .expect("valid PAL discriminator constants")
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SplitCarrierPhase {
    active: u32,
    phi0_hi: f32,
    phi0_lo: f32,
    s0_hi: f32,
    s0_lo: f32,
    s1_hi: f32,
    s1_lo: f32,
    s2_hi: f32,
    s2_lo: f32,
    phi0_f64: f64,
    step_hi_f64: f64,
    step_lo_f64: f64,
}

impl SplitCarrierPhase {
    fn inactive() -> Self {
        Self {
            active: 0,
            phi0_hi: 0.0,
            phi0_lo: 0.0,
            s0_hi: 0.0,
            s0_lo: 0.0,
            s1_hi: 0.0,
            s1_lo: 0.0,
            s2_hi: 0.0,
            s2_lo: 0.0,
            phi0_f64: 0.0,
            step_hi_f64: 0.0,
            step_lo_f64: 0.0,
        }
    }

    // Folds global sample offset in f64 on host and prepares both df32 radix-split and 24-bit f64 splits.
    fn from_global(g0: i64, f_hz: f64, phase_rad: f64, fs_rf: f64) -> Self {
        let g_base = i128::from(g0) + 1;
        let t0 = (g_base as f64) / fs_rf;
        let mut phi0 = (f_hz * t0 + phase_rad / std::f64::consts::TAU).rem_euclid(1.0);
        if phi0 >= 1.0 {
            phi0 -= 1.0;
        }
        let step_base = (OS_FACTOR as f64) * f_hz / fs_rf;
        let mut s0 = step_base.rem_euclid(1.0);
        if s0 >= 1.0 {
            s0 -= 1.0;
        }
        let mut s1 = (step_base * 128.0).rem_euclid(1.0);
        if s1 >= 1.0 {
            s1 -= 1.0;
        }
        let mut s2 = (step_base * 16_384.0).rem_euclid(1.0);
        if s2 >= 1.0 {
            s2 -= 1.0;
        }

        let (phi0_hi, phi0_lo) = split_df32(phi0);
        let (s0_hi, s0_lo) = split_phase_step(s0);
        let (s1_hi, s1_lo) = split_phase_step(s1);
        let (s2_hi, s2_lo) = split_phase_step(s2);
        let step_hi_f64 = f64::from(s0 as f32);
        let step_lo_f64 = s0 - step_hi_f64;
        Self {
            active: 1,
            phi0_hi,
            phi0_lo,
            s0_hi,
            s0_lo,
            s1_hi,
            s1_lo,
            s2_hi,
            s2_lo,
            phi0_f64: phi0,
            step_hi_f64,
            step_lo_f64,
        }
    }
}

/// Split-phase power-supply ripple and DC offset parameters for baseband luma.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupplyDisturbanceParams {
    hum: SplitCarrierPhase,
    smps: SplitCarrierPhase,
    hum_c2: f32,
    hum_c3: f32,
    hum_add_scale: f32,
    hum_gm_scale: f32,
    smps_add_scale: f32,
    dc_error_ire: f32,
    hum_c2_f64: f64,
    hum_c3_f64: f64,
    hum_add_scale_f64: f64,
    hum_gm_scale_f64: f64,
    smps_add_scale_f64: f64,
    dc_error_ire_f64: f64,
}

impl SupplyDisturbanceParams {
    /// Builds split-phase GPU supply disturbance parameters from scalar physical settings.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hum_ire: f64,
        mains_hz: f64,
        ripple_peakiness: f64,
        smps_hz: f64,
        smps_ire: f64,
        phase_rad: f64,
        dc_error_ire: f64,
        g0: i64,
        fs_rf: f64,
    ) -> Result<Self, GpuError> {
        let scalars = [
            hum_ire,
            mains_hz,
            ripple_peakiness,
            smps_hz,
            smps_ire,
            phase_rad,
            dc_error_ire,
            fs_rf,
        ];
        if scalars.iter().any(|v| !v.is_finite()) {
            return Err(GpuError::InvalidInput("supply parameters must be finite".into()));
        }
        if fs_rf <= 0.0 {
            return Err(GpuError::InvalidInput("fs_rf must be positive".into()));
        }
        let denom = 1.0 + SUPPLY_HUM_HARMONIC2 * ripple_peakiness;
        if denom == 0.0 {
            return Err(GpuError::InvalidInput("degenerate ripple peakiness denominator".into()));
        }

        let hum = if hum_ire != 0.0 {
            SplitCarrierPhase::from_global(g0, 2.0 * mains_hz, phase_rad, fs_rf)
        } else {
            SplitCarrierPhase::inactive()
        };
        let smps = if smps_ire != 0.0 {
            SplitCarrierPhase::from_global(g0, smps_hz, SUPPLY_SMPS_PHASE_MUL * phase_rad, fs_rf)
        } else {
            SplitCarrierPhase::inactive()
        };

        let hum_c2_f64 = SUPPLY_HUM_HARMONIC2 * ripple_peakiness;
        let hum_c3_f64 = SUPPLY_HUM_HARMONIC3 * ripple_peakiness;
        let hum_add_scale_f64 = 0.5 * hum_ire / denom;
        let hum_gm_scale_f64 = 0.5 * hum_ire * SUPPLY_HUM_GAIN_SCALE / denom;
        let smps_add_scale_f64 = 0.5 * smps_ire;

        Ok(Self {
            hum,
            smps,
            hum_c2: hum_c2_f64 as f32,
            hum_c3: hum_c3_f64 as f32,
            hum_add_scale: hum_add_scale_f64 as f32,
            hum_gm_scale: hum_gm_scale_f64 as f32,
            smps_add_scale: smps_add_scale_f64 as f32,
            dc_error_ire: dc_error_ire as f32,
            hum_c2_f64,
            hum_c3_f64,
            hum_add_scale_f64,
            hum_gm_scale_f64,
            smps_add_scale_f64,
            dc_error_ire_f64: dc_error_ire,
        })
    }

    /// Converts NTSC `SupplyParams` and `dc_error_ire` at global RF origin `g0`.
    pub fn from_ntsc_supply(
        s: &vhsphys_core::ntsc::electronics::SupplyParams,
        dc_error_ire: f64,
        g0: i64,
    ) -> Result<Self, GpuError> {
        Self::new(
            s.hum_ire,
            s.mains_hz,
            s.ripple_peakiness,
            s.smps_hz,
            s.smps_ire,
            s.phase,
            dc_error_ire,
            g0,
            vhsphys_core::ntsc::consts::FS_RF,
        )
    }

    /// Converts PAL `SupplyParams` and `dc_error_ire` at global RF origin `g0`.
    pub fn from_pal_supply(
        s: &vhsphys_core::pal::electronics::SupplyParams,
        dc_error_ire: f64,
        g0: i64,
    ) -> Result<Self, GpuError> {
        Self::new(
            s.hum_ire,
            s.mains_hz,
            s.ripple_peakiness,
            s.smps_hz,
            s.smps_ire,
            s.phase,
            dc_error_ire,
            g0,
            vhsphys_core::pal::consts::FS_RF,
        )
    }

    /// Returns true if hum, SMPS ripple, or DC error modifies the baseband signal.
    pub fn is_active(&self) -> bool {
        self.hum.active != 0 || self.smps.active != 0 || self.dc_error_ire_f64 != 0.0
    }
}

/// Computes the contour delay in RF samples (`(pole_length_um / um_per_sample).round()`) matching core.
pub fn contour_delay_samples(pole_length_um: f64, um_per_sample: f64) -> usize {
    (pole_length_um / um_per_sample).round().max(0.0) as usize
}

/// Computes the fade window length `min(128, len / 2)` matching core `contour_low_band`.
pub fn contour_fade_len(len: usize) -> usize {
    CONTOUR_FADE.min(len / 2)
}

/// Returns whether contour pickup runs for a window of length `len`.
pub fn contour_is_active(contour_amp: f64, d: usize, len: usize) -> bool {
    contour_amp > 0.0 && d >= 2 && d < len / 4
}

/// Allocates a GPU `array<u32>` storage buffer initialized to zero.
pub fn storage_u32(gpu: &Gpu, len: usize) -> wgpu::Buffer {
    let byte_len = ((len.max(1)) * std::mem::size_of::<u32>()) as u64;
    gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("deck_ops_u32"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Uploads a slice of `u32` elements to a new GPU storage buffer.
pub fn upload_u32(gpu: &Gpu, data: &[u32]) -> wgpu::Buffer {
    if data.is_empty() {
        return storage_u32(gpu, 1);
    }
    gpu.device().create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("deck_ops_upload_u32"),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
    })
}

/// Downloads `len` `u32` elements from a GPU buffer synchronously.
pub fn download_u32(gpu: &Gpu, buf: &wgpu::Buffer, len: usize) -> Vec<u32> {
    if len == 0 {
        return Vec::new();
    }
    let byte_len = (len * std::mem::size_of::<u32>()) as u64;
    let staging = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("deck_ops_download_u32"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("download_u32") });
    encoder.copy_buffer_to_buffer(buf, 0, &staging, 0, byte_len);
    gpu.queue().submit(std::iter::once(encoder.finish()));

    let slice = staging.slice(0..byte_len);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = gpu.device().poll(wgpu::PollType::wait_indefinitely());
    rx.recv().expect("map callback dropped").expect("staging map failed");

    let view = slice.get_mapped_range().expect("staging buffer map range failed");
    let out = bytemuck::cast_slice::<u8, u32>(&view).to_vec();
    drop(view);
    staging.unmap();
    out
}

/// Downloads `len` `vec4<u32>` entries from a GPU buffer synchronously.
pub fn download_u32x4(gpu: &Gpu, buf: &wgpu::Buffer, len: usize) -> Vec<[u32; 4]> {
    let flat = download_u32(gpu, buf, len * 4);
    flat.as_chunks::<4>().0.to_vec()
}

/// Precompiled deck front-end, contour, baseband plumbing, and supply disturbance kernels.
pub struct DeckOps {
    philox_raw_bgl: wgpu::BindGroupLayout,
    philox_raw_pipeline: wgpu::ComputePipeline,
    am_noise_bgl: wgpu::BindGroupLayout,
    am_noise_pipeline: wgpu::ComputePipeline,
    head_mix_bgl: wgpu::BindGroupLayout,
    head_mix_pipeline: wgpu::ComputePipeline,
    am_noise_host_bgl: wgpu::BindGroupLayout,
    am_noise_host_pipeline: wgpu::ComputePipeline,
    head_mix_host_bgl: wgpu::BindGroupLayout,
    head_mix_host_pipeline: wgpu::ComputePipeline,

    read_f32_write_f32_bgl: wgpu::BindGroupLayout,
    rw_f32_bgl: wgpu::BindGroupLayout,
    chroma_kill_bgl: wgpu::BindGroupLayout,
    reduce_u32_bgl: wgpu::BindGroupLayout,
    add_scalar_decimate3_bgl: wgpu::BindGroupLayout,
    supply_table_bgl: wgpu::BindGroupLayout,

    reverse_f32_pipeline: wgpu::ComputePipeline,
    contour_fade_add_pipeline: wgpu::ComputePipeline,
    scale_f32_pipeline: wgpu::ComputePipeline,
    chroma_extract_box3_pipeline: wgpu::ComputePipeline,
    chroma_kill_dropout_pipeline: wgpu::ComputePipeline,
    reduce_stats_f32_pipeline: wgpu::ComputePipeline,
    reduce_stats_u32_pipeline: wgpu::ComputePipeline,
    reduce_partial_f32_pipeline: wgpu::ComputePipeline,
    reduce_final_f32_pipeline: wgpu::ComputePipeline,
    /// Chunk sums handed from the partial to the final reduction pass.
    reduce_scratch: wgpu::Buffer,
    prod_to_ire_pipeline: wgpu::ComputePipeline,
    add_scalar_and_decimate3_pipeline: wgpu::ComputePipeline,
    supply_disturbance_pipeline: wgpu::ComputePipeline,
    supply_table_pipeline: wgpu::ComputePipeline,
    use_f64: bool,
}

impl DeckOps {
    /// Compiles all `deck_philox` and `deck_ops` compute pipelines upfront.
    pub fn new(gpu: &Gpu) -> Result<Self, GpuError> {
        let device = gpu.device();
        let use_f64 = gpu.has_shader_f64();
        let philox_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("deck_philox.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/deck_philox.wgsl").into()),
        });
        let ops_src: Cow<'static, str> = if use_f64 {
            Cow::Owned(crate::math_f64::with_math_f64(include_str!(
                "shaders/deck_ops_f64.wgsl"
            )))
        } else {
            Cow::Borrowed(include_str!("shaders/deck_ops.wgsl"))
        };
        let ops_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(if use_f64 {
                "deck_ops_f64.wgsl"
            } else {
                "deck_ops.wgsl"
            }),
            source: wgpu::ShaderSource::Wgsl(ops_src),
        });
        let ops_uniform_bytes = if use_f64 {
            std::mem::size_of::<DeckOpsUniformF64>()
        } else {
            std::mem::size_of::<DeckOpsUniform>()
        };

        let philox_raw_bgl = make_bgl(
            device,
            "philox_raw_bgl",
            &[
                bgl_uniform(0, std::mem::size_of::<PhiloxParamsUniform>()),
                bgl_storage(1, false),
            ],
        );
        let am_noise_bgl = make_bgl(
            device,
            "am_noise_bgl",
            &[
                bgl_uniform(0, std::mem::size_of::<PhiloxParamsUniform>()),
                bgl_storage(2, false),
            ],
        );
        let head_mix_bgl = make_bgl(
            device,
            "head_mix_bgl",
            &[
                bgl_uniform(0, std::mem::size_of::<PhiloxParamsUniform>()),
                bgl_storage(2, false),
                bgl_storage(3, true),
            ],
        );
        let am_noise_host_bgl = make_bgl(
            device,
            "am_noise_host_bgl",
            &[
                bgl_uniform(0, std::mem::size_of::<PhiloxParamsUniform>()),
                bgl_storage(2, false),
                bgl_storage(4, true),
            ],
        );
        let head_mix_host_bgl = make_bgl(
            device,
            "head_mix_host_bgl",
            &[
                bgl_uniform(0, std::mem::size_of::<PhiloxParamsUniform>()),
                bgl_storage(2, false),
                bgl_storage(3, true),
                bgl_storage(4, true),
            ],
        );

        let read_f32_write_f32_bgl = make_bgl(
            device,
            "deck_ops_read_f32_write_f32_bgl",
            &[
                bgl_uniform(0, ops_uniform_bytes),
                bgl_storage(1, true),
                bgl_storage(3, false),
            ],
        );
        let rw_f32_bgl = make_bgl(
            device,
            "deck_ops_rw_f32_bgl",
            &[
                bgl_uniform(0, ops_uniform_bytes),
                bgl_storage(3, false),
            ],
        );
        let chroma_kill_bgl = make_bgl(
            device,
            "deck_ops_chroma_kill_bgl",
            &[
                bgl_uniform(0, ops_uniform_bytes),
                bgl_storage(3, false),
                bgl_storage(4, true),
                bgl_storage(5, false),
            ],
        );
        let reduce_u32_bgl = make_bgl(
            device,
            "deck_ops_reduce_u32_bgl",
            &[
                bgl_uniform(0, ops_uniform_bytes),
                bgl_storage(3, false),
                bgl_storage(4, true),
            ],
        );
        let add_scalar_decimate3_bgl = make_bgl(
            device,
            "deck_ops_add_scalar_decimate3_bgl",
            &[
                bgl_uniform(0, ops_uniform_bytes),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ],
        );
        // The two supply tables are read-only inputs next to the luma they modulate in place.
        let supply_table_bgl = make_bgl(
            device,
            "deck_ops_supply_table_bgl",
            &[
                bgl_uniform(0, ops_uniform_bytes),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ],
        );

        let philox_raw_pipeline = make_pipeline(device, &philox_raw_bgl, &philox_shader, "philox_raw");
        let am_noise_pipeline = make_pipeline(device, &am_noise_bgl, &philox_shader, "am_noise");
        let head_mix_pipeline = make_pipeline(device, &head_mix_bgl, &philox_shader, "head_mix");
        let am_noise_host_pipeline =
            make_pipeline(device, &am_noise_host_bgl, &philox_shader, "am_noise_host");
        let head_mix_host_pipeline =
            make_pipeline(device, &head_mix_host_bgl, &philox_shader, "head_mix_host");

        let reverse_f32_pipeline =
            make_pipeline(device, &read_f32_write_f32_bgl, &ops_shader, "reverse_f32");
        let contour_fade_add_pipeline =
            make_pipeline(device, &read_f32_write_f32_bgl, &ops_shader, "contour_fade_add");
        let scale_f32_pipeline = make_pipeline(device, &rw_f32_bgl, &ops_shader, "scale_f32");
        let chroma_extract_box3_pipeline =
            make_pipeline(device, &read_f32_write_f32_bgl, &ops_shader, "chroma_extract_box3");
        let chroma_kill_dropout_pipeline =
            make_pipeline(device, &chroma_kill_bgl, &ops_shader, "chroma_kill_dropout");
        let reduce_stats_f32_pipeline =
            make_pipeline(device, &read_f32_write_f32_bgl, &ops_shader, "reduce_stats_f32");
        let reduce_stats_u32_pipeline =
            make_pipeline(device, &reduce_u32_bgl, &ops_shader, "reduce_stats_u32");
        let reduce_partial_f32_pipeline =
            make_pipeline(device, &read_f32_write_f32_bgl, &ops_shader, "reduce_partial_f32");
        let reduce_final_f32_pipeline =
            make_pipeline(device, &read_f32_write_f32_bgl, &ops_shader, "reduce_final_f32");
        let reduce_scratch = gpu.storage_f32(
            crate::MAX_LEN.div_ceil(REDUCE_CHUNK) * REDUCE_WORDS,
            "reduce_scratch",
        );
        let prod_to_ire_pipeline =
            make_pipeline(device, &read_f32_write_f32_bgl, &ops_shader, "prod_to_ire");
        let add_scalar_and_decimate3_pipeline = make_pipeline(
            device,
            &add_scalar_decimate3_bgl,
            &ops_shader,
            "add_scalar_and_decimate3",
        );
        let supply_disturbance_pipeline =
            make_pipeline(device, &rw_f32_bgl, &ops_shader, "supply_disturbance");
        let supply_table_pipeline =
            make_pipeline(device, &supply_table_bgl, &ops_shader, "supply_table");

        Ok(Self {
            philox_raw_bgl,
            philox_raw_pipeline,
            am_noise_bgl,
            am_noise_pipeline,
            head_mix_bgl,
            head_mix_pipeline,
            am_noise_host_bgl,
            am_noise_host_pipeline,
            head_mix_host_bgl,
            head_mix_host_pipeline,
            read_f32_write_f32_bgl,
            rw_f32_bgl,
            chroma_kill_bgl,
            reduce_u32_bgl,
            add_scalar_decimate3_bgl,
            supply_table_bgl,
            reverse_f32_pipeline,
            contour_fade_add_pipeline,
            scale_f32_pipeline,
            chroma_extract_box3_pipeline,
            chroma_kill_dropout_pipeline,
            reduce_stats_f32_pipeline,
            reduce_stats_u32_pipeline,
            reduce_partial_f32_pipeline,
            reduce_final_f32_pipeline,
            reduce_scratch,
            prod_to_ire_pipeline,
            add_scalar_and_decimate3_pipeline,
            supply_disturbance_pipeline,
            supply_table_pipeline,
            use_f64,
        })
    }

    /// Returns `true` when this kernel executes on the native `f64` shader path.
    pub fn uses_shader_f64(&self) -> bool {
        self.use_f64
    }

    fn upload_basic_uniform(
        &self,
        gpu: &Gpu,
        label: &str,
        len: usize,
        aux_u: [u32; 3],
        aux_f32: f32,
    ) -> wgpu::Buffer {
        if self.use_f64 {
            let u = DeckOpsUniformF64 {
                len: len as u32,
                aux_u0: aux_u[0],
                aux_u1: aux_u[1],
                aux_u2: aux_u[2],
                aux_f32,
                ..DeckOpsUniformF64::zeroed()
            };
            upload_uniform_bytes(gpu, label, bytemuck::bytes_of(&u))
        } else {
            let u = DeckOpsUniform {
                len: len as u32,
                aux_u0: aux_u[0],
                aux_u1: aux_u[1],
                aux_u2: aux_u[2],
                aux_f0: aux_f32,
                ..DeckOpsUniform::zeroed()
            };
            upload_uniform_bytes(gpu, label, bytemuck::bytes_of(&u))
        }
    }

    /// Encodes raw Philox-4x32-10 output `vec4<u32>` words for `idx in 0..len`.
    pub fn encode_philox_raw(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        out: &wgpu::Buffer,
        key: &NoiseKey,
        offset: u32,
        len: usize,
    ) -> Result<(), GpuError> {
        check_len("philox_raw", len)?;
        if len == 0 {
            return Ok(());
        }
        check_buf_bytes("philox_raw.out", out, len * 4 * std::mem::size_of::<u32>())?;
        let uniform = make_philox_uniform(gpu, key, offset, len, 0.0, 0.0);
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("philox_raw_bg"),
            layout: &self.philox_raw_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() },
            ],
        });
        dispatch_1d(encoder, "philox_raw", &self.philox_raw_pipeline, &bg, wg_count(len));
        Ok(())
    }

    /// Runs `encode_philox_raw` standalone and returns all `len` 128-bit Philox blocks.
    pub fn run_philox_raw(
        &self,
        gpu: &Gpu,
        key: &NoiseKey,
        offset: u32,
        len: usize,
    ) -> Result<Vec<[u32; 4]>, GpuError> {
        check_len("philox_raw", len)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let out = storage_u32(gpu, len * 4);
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("run_philox_raw") });
        self.encode_philox_raw(gpu, &mut encoder, &out, key, offset, len)?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        Ok(download_u32x4(gpu, &out, len))
    }

    /// Encodes orthogonal `z0 * am_gain` media-noise input keyed by `key`.
    pub fn encode_am_noise(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        am_in: &wgpu::Buffer,
        key: &NoiseKey,
        am_gain: f32,
        len: usize,
    ) -> Result<(), GpuError> {
        check_len("am_noise", len)?;
        if !am_gain.is_finite() {
            return Err(GpuError::InvalidInput("am_gain must be finite".into()));
        }
        if len == 0 {
            return Ok(());
        }
        check_buf_bytes("am_noise.am_in", am_in, len * std::mem::size_of::<f32>())?;
        let uniform = make_philox_uniform(gpu, key, 0, len, am_gain, 0.0);
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("am_noise_bg"),
            layout: &self.am_noise_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: am_in.as_entire_binding() },
            ],
        });
        dispatch_1d(encoder, "am_noise", &self.am_noise_pipeline, &bg, wg_count(len));
        Ok(())
    }

    /// Runs `encode_am_noise` standalone and downloads the generated `z0 * am_gain` samples.
    pub fn run_am_noise(
        &self,
        gpu: &Gpu,
        key: &NoiseKey,
        am_gain: f32,
        len: usize,
    ) -> Result<Vec<f32>, GpuError> {
        check_len("am_noise", len)?;
        if !am_gain.is_finite() {
            return Err(GpuError::InvalidInput("am_gain must be finite".into()));
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let buf = gpu.storage_f32(len, "run_am_noise_out");
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("run_am_noise") });
        self.encode_am_noise(gpu, &mut encoder, &buf, key, am_gain, len)?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        Ok(gpu.download_f32(&buf, len))
    }

    /// Recomputes `(z0, z1)` in registers using `key`, mixing `rf_buf[i] * (1 + am_env[i]) * gain + z1 * sigma`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_head_mix(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        rf_buf: &wgpu::Buffer,
        am_env: &wgpu::Buffer,
        key: &NoiseKey,
        params: HeadNoiseParams,
        len: usize,
    ) -> Result<(), GpuError> {
        check_len("head_mix", len)?;
        check_distinct_bufs("head_mix", rf_buf, am_env)?;
        if len == 0 {
            return Ok(());
        }
        let byte_len = len * std::mem::size_of::<f32>();
        check_buf_bytes("head_mix.rf_buf", rf_buf, byte_len)?;
        check_buf_bytes("head_mix.am_env", am_env, byte_len)?;
        let uniform = make_philox_uniform(gpu, key, 0, len, params.gain_total, params.sigma);
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("head_mix_bg"),
            layout: &self.head_mix_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: rf_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: am_env.as_entire_binding() },
            ],
        });
        dispatch_1d(encoder, "head_mix", &self.head_mix_pipeline, &bg, wg_count(len));
        Ok(())
    }

    /// Encodes `noise[2 i] * am_gain` into `am_in`: the media noise input from the draws the host
    /// made for the track (`vhsphys_core::head::front_end_noise`, two per sample).
    pub fn encode_am_noise_host(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        am_in: &wgpu::Buffer,
        noise: &wgpu::Buffer,
        am_gain: f32,
        len: usize,
    ) -> Result<(), GpuError> {
        check_len("am_noise_host", len)?;
        if !am_gain.is_finite() {
            return Err(GpuError::InvalidInput("am_gain must be finite".into()));
        }
        if len == 0 {
            return Ok(());
        }
        check_buf_bytes("am_noise_host.am_in", am_in, len * std::mem::size_of::<f32>())?;
        check_buf_bytes("am_noise_host.noise", noise, 2 * len * std::mem::size_of::<f32>())?;
        let uniform = make_scale_uniform(gpu, len, am_gain, 0.0);
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("am_noise_host_bg"),
            layout: &self.am_noise_host_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: am_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: noise.as_entire_binding() },
            ],
        });
        dispatch_1d(encoder, "am_noise_host", &self.am_noise_host_pipeline, &bg, wg_count(len));
        Ok(())
    }

    /// As `encode_head_mix`, with the white draw `noise[2 i + 1]` the host made for the track.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_head_mix_host(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        rf_buf: &wgpu::Buffer,
        am_env: &wgpu::Buffer,
        noise: &wgpu::Buffer,
        params: HeadNoiseParams,
        len: usize,
    ) -> Result<(), GpuError> {
        check_len("head_mix_host", len)?;
        check_distinct_bufs("head_mix_host", rf_buf, am_env)?;
        if len == 0 {
            return Ok(());
        }
        let byte_len = len * std::mem::size_of::<f32>();
        check_buf_bytes("head_mix_host.rf_buf", rf_buf, byte_len)?;
        check_buf_bytes("head_mix_host.am_env", am_env, byte_len)?;
        check_buf_bytes("head_mix_host.noise", noise, 2 * byte_len)?;
        let uniform = make_scale_uniform(gpu, len, params.gain_total, params.sigma);
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("head_mix_host_bg"),
            layout: &self.head_mix_host_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: rf_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: am_env.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: noise.as_entire_binding() },
            ],
        });
        dispatch_1d(encoder, "head_mix_host", &self.head_mix_host_pipeline, &bg, wg_count(len));
        Ok(())
    }

    /// Runs `encode_head_mix` standalone and returns the mixed RF slice.
    pub fn run_head_mix(
        &self,
        gpu: &Gpu,
        rf_input: &[f32],
        am_env: &[f32],
        key: &NoiseKey,
        params: HeadNoiseParams,
    ) -> Result<Vec<f32>, GpuError> {
        if rf_input.len() != am_env.len() {
            return Err(GpuError::InvalidInput(format!(
                "head_mix length mismatch: rf={}, am_env={}",
                rf_input.len(),
                am_env.len()
            )));
        }
        let len = rf_input.len();
        check_len("head_mix", len)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let rf_buf = gpu.upload_f32(rf_input, "run_head_mix_rf");
        let env_buf = gpu.upload_f32(am_env, "run_head_mix_env");
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("run_head_mix") });
        self.encode_head_mix(gpu, &mut encoder, &rf_buf, &env_buf, key, params, len)?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        Ok(gpu.download_f32(&rf_buf, len))
    }

    /// Encodes coalesced tile-wise array reversal `dst[i] = src[len - 1 - i]`.
    pub fn encode_reverse_f32(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
    ) -> Result<(), GpuError> {
        check_len("reverse_f32", len)?;
        check_distinct_bufs("reverse_f32", src, dst)?;
        if len == 0 {
            return Ok(());
        }
        let byte_len = len * std::mem::size_of::<f32>();
        check_buf_bytes("reverse_f32.src", src, byte_len)?;
        check_buf_bytes("reverse_f32.dst", dst, byte_len)?;

        let uniform = self.upload_basic_uniform(gpu, "reverse_f32_uniform", len, [0, 0, 0], 0.0);
        let bg = make_read_write_f32_bg(gpu, &self.read_f32_write_f32_bgl, &uniform, src, dst);
        dispatch_1d(encoder, "reverse_f32", &self.reverse_f32_pipeline, &bg, wg_count(len));
        Ok(())
    }

    /// Runs `encode_reverse_f32` standalone and returns the reversed `Vec<f32>`.
    pub fn run_reverse_f32(&self, gpu: &Gpu, input: &[f32]) -> Result<Vec<f32>, GpuError> {
        let len = input.len();
        check_len("reverse_f32", len)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let src = gpu.upload_f32(input, "run_reverse_src");
        let dst = gpu.storage_f32(len, "run_reverse_dst");
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("run_reverse_f32"),
        });
        self.encode_reverse_f32(gpu, &mut encoder, &src, &dst, len)?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        Ok(gpu.download_f32(&dst, len))
    }

    /// Applies inline raised-cosine fade weights to `low` and adds symmetric contour echoes to `rf_buf`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_contour_fade_add(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        low: &wgpu::Buffer,
        rf_buf: &wgpu::Buffer,
        d: usize,
        half_amp: f32,
        fade: usize,
        len: usize,
    ) -> Result<(), GpuError> {
        check_len("contour_fade_add", len)?;
        if !half_amp.is_finite() {
            return Err(GpuError::InvalidInput("half_amp must be finite".into()));
        }
        check_distinct_bufs("contour_fade_add", low, rf_buf)?;
        if len == 0 || half_amp == 0.0 || d.saturating_mul(2) >= len {
            return Ok(());
        }
        let byte_len = len * std::mem::size_of::<f32>();
        check_buf_bytes("contour_fade_add.low", low, byte_len)?;
        check_buf_bytes("contour_fade_add.rf_buf", rf_buf, byte_len)?;

        let uniform = self.upload_basic_uniform(
            gpu,
            "contour_fade_add_uniform",
            len,
            [fade.min(len / 2) as u32, d as u32, 0],
            half_amp,
        );
        let bg = make_read_write_f32_bg(gpu, &self.read_f32_write_f32_bgl, &uniform, low, rf_buf);
        dispatch_1d(
            encoder,
            "contour_fade_add",
            &self.contour_fade_add_pipeline,
            &bg,
            wg_count(len),
        );
        Ok(())
    }

    /// Runs `encode_contour_fade_add` standalone and returns the updated RF slice.
    pub fn run_contour_fade_add(
        &self,
        gpu: &Gpu,
        low: &[f32],
        rf_input: &[f32],
        d: usize,
        half_amp: f32,
        fade: usize,
    ) -> Result<Vec<f32>, GpuError> {
        if low.len() != rf_input.len() {
            return Err(GpuError::InvalidInput(format!(
                "contour_fade_add length mismatch: low={}, rf={}",
                low.len(),
                rf_input.len()
            )));
        }
        let len = low.len();
        check_len("contour_fade_add", len)?;
        if !half_amp.is_finite() {
            return Err(GpuError::InvalidInput("half_amp must be finite".into()));
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let low_buf = gpu.upload_f32(low, "run_contour_low");
        let rf_buf = gpu.upload_f32(rf_input, "run_contour_rf");
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("run_contour_fade_add"),
        });
        self.encode_contour_fade_add(gpu, &mut encoder, &low_buf, &rf_buf, d, half_amp, fade, len)?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        Ok(gpu.download_f32(&rf_buf, len))
    }

    /// Multiplies `buf[0..len]` in-place by `scale` (no-op if `scale == 1.0` or `len == 0`).
    pub fn encode_scale(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        buf: &wgpu::Buffer,
        scale: f32,
        len: usize,
    ) -> Result<(), GpuError> {
        check_len("scale", len)?;
        if !scale.is_finite() {
            return Err(GpuError::InvalidInput("scale must be finite".into()));
        }
        if len == 0 || scale == 1.0 {
            return Ok(());
        }
        check_buf_bytes("scale.buf", buf, len * std::mem::size_of::<f32>())?;

        let uniform = self.upload_basic_uniform(gpu, "scale_uniform", len, [0, 0, 0], scale);
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scale_bg"),
            layout: &self.rw_f32_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: buf.as_entire_binding() },
            ],
        });
        dispatch_1d(encoder, "scale_f32", &self.scale_f32_pipeline, &bg, wg_count(len));
        Ok(())
    }

    /// Runs `encode_scale` standalone and returns the scaled slice.
    pub fn run_scale(&self, gpu: &Gpu, input: &[f32], scale: f32) -> Result<Vec<f32>, GpuError> {
        let len = input.len();
        check_len("scale", len)?;
        if !scale.is_finite() {
            return Err(GpuError::InvalidInput("scale must be finite".into()));
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let buf = gpu.upload_f32(input, "run_scale_buf");
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("run_scale") });
        self.encode_scale(gpu, &mut encoder, &buf, scale, len)?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        Ok(gpu.download_f32(&buf, len))
    }

    /// Extracts decimated colour-under signal `cu[k] = (rf[3k] + rf[3k+1] + rf[3k+2]) / 3.0`.
    pub fn encode_chroma_extract_box3(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        rf: &wgpu::Buffer,
        cu: &wgpu::Buffer,
        rf_len: usize,
    ) -> Result<(), GpuError> {
        check_len("chroma_extract_box3", rf_len)?;
        check_distinct_bufs("chroma_extract_box3", rf, cu)?;
        let nb = rf_len / OS_FACTOR;
        if nb == 0 {
            return Ok(());
        }
        check_buf_bytes("chroma_extract_box3.rf", rf, rf_len * std::mem::size_of::<f32>())?;
        check_buf_bytes("chroma_extract_box3.cu", cu, nb * std::mem::size_of::<f32>())?;

        let uniform =
            self.upload_basic_uniform(gpu, "chroma_extract_box3_uniform", nb, [0, 0, 0], 0.0);
        let bg = make_read_write_f32_bg(gpu, &self.read_f32_write_f32_bgl, &uniform, rf, cu);
        dispatch_1d(
            encoder,
            "chroma_extract_box3",
            &self.chroma_extract_box3_pipeline,
            &bg,
            wg_count(nb),
        );
        Ok(())
    }

    /// Runs `encode_chroma_extract_box3` standalone on `rf` (`nb = rf.len() / 3`).
    pub fn run_chroma_extract_box3(&self, gpu: &Gpu, rf: &[f32]) -> Result<Vec<f32>, GpuError> {
        let rf_len = rf.len();
        check_len("chroma_extract_box3", rf_len)?;
        let nb = rf_len / OS_FACTOR;
        if nb == 0 {
            return Ok(Vec::new());
        }
        let rf_buf = gpu.upload_f32(rf, "run_chroma_extract_rf");
        let cu_buf = gpu.storage_f32(nb, "run_chroma_extract_cu");
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("run_chroma_extract_box3"),
        });
        self.encode_chroma_extract_box3(gpu, &mut encoder, &rf_buf, &cu_buf, rf_len)?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        Ok(gpu.download_f32(&cu_buf, nb))
    }

    /// Reduces 3 RF dropout flags to baseband `dropout_bb[k]` and zeroes `cu[k]` when tripped.
    pub fn encode_chroma_kill_dropout(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        doc_rf_mask: &wgpu::Buffer,
        cu: &wgpu::Buffer,
        dropout_bb: &wgpu::Buffer,
        rf_len: usize,
    ) -> Result<(), GpuError> {
        check_len("chroma_kill_dropout", rf_len)?;
        check_distinct_bufs("chroma_kill_dropout(mask, cu)", doc_rf_mask, cu)?;
        check_distinct_bufs("chroma_kill_dropout(mask, dropout_bb)", doc_rf_mask, dropout_bb)?;
        check_distinct_bufs("chroma_kill_dropout(cu, dropout_bb)", cu, dropout_bb)?;
        let nb = rf_len / OS_FACTOR;
        if nb == 0 {
            return Ok(());
        }
        check_buf_bytes(
            "chroma_kill_dropout.doc_rf_mask",
            doc_rf_mask,
            rf_len * std::mem::size_of::<u32>(),
        )?;
        check_buf_bytes("chroma_kill_dropout.cu", cu, nb * std::mem::size_of::<f32>())?;
        check_buf_bytes("chroma_kill_dropout.dropout_bb", dropout_bb, nb * std::mem::size_of::<u32>())?;

        let uniform =
            self.upload_basic_uniform(gpu, "chroma_kill_dropout_uniform", nb, [0, 0, 0], 0.0);
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("chroma_kill_dropout_bg"),
            layout: &self.chroma_kill_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: cu.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: doc_rf_mask.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: dropout_bb.as_entire_binding() },
            ],
        });
        dispatch_1d(
            encoder,
            "chroma_kill_dropout",
            &self.chroma_kill_dropout_pipeline,
            &bg,
            wg_count(nb),
        );
        Ok(())
    }

    /// Runs `encode_chroma_kill_dropout` standalone and returns `(cu_out, dropout_bb)`.
    pub fn run_chroma_kill_dropout(
        &self,
        gpu: &Gpu,
        doc_rf_mask: &[u32],
        cu_input: &[f32],
    ) -> Result<(Vec<f32>, Vec<u32>), GpuError> {
        let rf_len = doc_rf_mask.len();
        check_len("chroma_kill_dropout", rf_len)?;
        let nb = rf_len / OS_FACTOR;
        if cu_input.len() != nb {
            return Err(GpuError::InvalidInput(format!(
                "cu_input len {} != rf_len / 3 ({nb})",
                cu_input.len()
            )));
        }
        if nb == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mask_buf = upload_u32(gpu, doc_rf_mask);
        let cu_buf = gpu.upload_f32(cu_input, "run_chroma_kill_cu");
        let dropout_buf = storage_u32(gpu, nb);
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("run_chroma_kill_dropout"),
        });
        self.encode_chroma_kill_dropout(gpu, &mut encoder, &mask_buf, &cu_buf, &dropout_buf, rf_len)?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        Ok((gpu.download_f32(&cu_buf, nb), download_u32(gpu, &dropout_buf, nb)))
    }

    /// Encodes a single-workgroup `df32` reduction over `[start .. start + count)` into `stats_buf[out_slot]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_reduce_stats(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        stats_buf: &wgpu::Buffer,
        op: ReduceOp,
        start: usize,
        count: usize,
        out_slot: usize,
    ) -> Result<(), GpuError> {
        check_len("reduce_stats", count)?;
        check_distinct_bufs("reduce_stats", src, stats_buf)?;
        if count == 0 {
            return Ok(());
        }
        let end = start
            .checked_add(count)
            .ok_or_else(|| GpuError::InvalidInput("reduce_stats start + count overflow".into()))?;
        let end_u32 = u32::try_from(end)
            .map_err(|_| GpuError::InvalidInput("reduce_stats span exceeds u32".into()))?;
        let _ = end_u32;
        let slot_u32 = u32::try_from(out_slot)
            .map_err(|_| GpuError::InvalidInput("out_slot exceeds u32".into()))?;

        check_buf_bytes("reduce_stats.src", src, end * std::mem::size_of::<f32>())?;
        check_buf_bytes(
            "reduce_stats.stats_buf",
            stats_buf,
            (out_slot + 1) * std::mem::size_of::<f32>(),
        )?;

        let mode = match op {
            ReduceOp::FirstScalar => REDUCE_FIRST_F32,
            ReduceOp::MeanF32 => REDUCE_MEAN_F32,
            ReduceOp::MeanU32Mask => REDUCE_MEAN_U32_MASK,
            ReduceOp::RmsF32 => REDUCE_RMS_F32,
        };
        let uniform = self.upload_basic_uniform(
            gpu,
            "reduce_stats_uniform",
            count,
            [start as u32, mode, slot_u32],
            0.0,
        );

        match op {
            ReduceOp::MeanU32Mask => {
                let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("reduce_stats_u32_bg"),
                    layout: &self.reduce_u32_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: stats_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: src.as_entire_binding() },
                    ],
                });
                dispatch_1d(encoder, "reduce_stats_u32", &self.reduce_stats_u32_pipeline, &bg, 1);
            }
            ReduceOp::MeanF32 | ReduceOp::RmsF32 if count > REDUCE_CHUNK => {
                // A long span is summed chunk by chunk across the device, then the chunk
                // sums are added: one workgroup walking the whole span is far slower.
                check_distinct_bufs("reduce_stats.scratch", src, &self.reduce_scratch)?;
                let chunks = count.div_ceil(REDUCE_CHUNK);
                let bg_partial = make_read_write_f32_bg(
                    gpu,
                    &self.read_f32_write_f32_bgl,
                    &uniform,
                    src,
                    &self.reduce_scratch,
                );
                dispatch_1d(
                    encoder,
                    "reduce_partial_f32",
                    &self.reduce_partial_f32_pipeline,
                    &bg_partial,
                    chunks as u32,
                );
                let final_uniform = self.upload_basic_uniform(
                    gpu,
                    "reduce_final_uniform",
                    count,
                    [chunks as u32, mode, slot_u32],
                    0.0,
                );
                let bg_final = make_read_write_f32_bg(
                    gpu,
                    &self.read_f32_write_f32_bgl,
                    &final_uniform,
                    &self.reduce_scratch,
                    stats_buf,
                );
                dispatch_1d(
                    encoder,
                    "reduce_final_f32",
                    &self.reduce_final_f32_pipeline,
                    &bg_final,
                    1,
                );
            }
            ReduceOp::FirstScalar | ReduceOp::MeanF32 | ReduceOp::RmsF32 => {
                let bg = make_read_write_f32_bg(
                    gpu,
                    &self.read_f32_write_f32_bgl,
                    &uniform,
                    src,
                    stats_buf,
                );
                dispatch_1d(encoder, "reduce_stats_f32", &self.reduce_stats_f32_pipeline, &bg, 1);
            }
        }
        Ok(())
    }

    /// Runs `FirstScalar`, `MeanF32`, or `RmsF32` standalone and returns the scalar result.
    pub fn run_reduce_stats_f32(
        &self,
        gpu: &Gpu,
        input: &[f32],
        op: ReduceOp,
        start: usize,
        count: usize,
    ) -> Result<f32, GpuError> {
        if op == ReduceOp::MeanU32Mask {
            return Err(GpuError::InvalidInput(
                "use run_reduce_stats_u32_mask for ReduceOp::MeanU32Mask".into(),
            ));
        }
        check_len("reduce_stats", count)?;
        let end = start
            .checked_add(count)
            .ok_or_else(|| GpuError::InvalidInput("reduce_stats start + count overflow".into()))?;
        if end > input.len() {
            return Err(GpuError::InvalidInput(format!(
                "reduce_stats range [{start}..{end}) out of bounds for len {}",
                input.len()
            )));
        }
        if count == 0 {
            return Ok(0.0);
        }
        let src = gpu.upload_f32(input, "run_reduce_f32_src");
        let stats = gpu.storage_f32(1, "run_reduce_f32_stats");
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("run_reduce_stats_f32"),
        });
        self.encode_reduce_stats(gpu, &mut encoder, &src, &stats, op, start, count, 0)?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        Ok(gpu.download_f32(&stats, 1)[0])
    }

    /// Runs `MeanU32Mask` standalone and returns the fraction of nonzero entries.
    pub fn run_reduce_stats_u32_mask(
        &self,
        gpu: &Gpu,
        mask: &[u32],
        start: usize,
        count: usize,
    ) -> Result<f32, GpuError> {
        check_len("reduce_stats_u32", count)?;
        let end = start
            .checked_add(count)
            .ok_or_else(|| GpuError::InvalidInput("reduce_stats start + count overflow".into()))?;
        if end > mask.len() {
            return Err(GpuError::InvalidInput(format!(
                "reduce_stats range [{start}..{end}) out of bounds for len {}",
                mask.len()
            )));
        }
        if count == 0 {
            return Ok(0.0);
        }
        let src = upload_u32(gpu, mask);
        let stats = gpu.storage_f32(1, "run_reduce_u32_stats");
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("run_reduce_stats_u32"),
        });
        self.encode_reduce_stats(
            gpu,
            &mut encoder,
            &src,
            &stats,
            ReduceOp::MeanU32Mask,
            start,
            count,
            0,
        )?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        Ok(gpu.download_f32(&stats, 1)[0])
    }

    /// Converts discriminator product `prod[0..len]` to IRE in `y[0..len]` using `df32` coefficients.
    pub fn encode_prod_to_ire(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        prod: &wgpu::Buffer,
        y: &wgpu::Buffer,
        params: ProdToIreParams,
        len: usize,
    ) -> Result<(), GpuError> {
        check_len("prod_to_ire", len)?;
        check_distinct_bufs("prod_to_ire", prod, y)?;
        if !params.slope_hi.is_finite()
            || !params.slope_lo.is_finite()
            || !params.intercept_hi.is_finite()
            || !params.intercept_lo.is_finite()
        {
            return Err(GpuError::InvalidInput("ProdToIreParams must be finite".into()));
        }
        if len == 0 {
            return Ok(());
        }
        let byte_len = len * std::mem::size_of::<f32>();
        check_buf_bytes("prod_to_ire.prod", prod, byte_len)?;
        check_buf_bytes("prod_to_ire.y", y, byte_len)?;

        let uniform = if self.use_f64 {
            let slope = f64::from(params.slope_hi) + f64::from(params.slope_lo);
            let intercept = f64::from(params.intercept_hi) + f64::from(params.intercept_lo);
            let u = DeckOpsUniformF64 {
                len: len as u32,
                aux_f64_0: slope,
                aux_f64_1: intercept,
                ..DeckOpsUniformF64::zeroed()
            };
            upload_uniform_bytes(gpu, "prod_to_ire_uniform", bytemuck::bytes_of(&u))
        } else {
            let u = DeckOpsUniform {
                len: len as u32,
                aux_f0: params.slope_hi,
                aux_f1: params.slope_lo,
                aux_f2: params.intercept_hi,
                aux_f3: params.intercept_lo,
                ..DeckOpsUniform::zeroed()
            };
            upload_uniform_bytes(gpu, "prod_to_ire_uniform", bytemuck::bytes_of(&u))
        };
        let bg = make_read_write_f32_bg(gpu, &self.read_f32_write_f32_bgl, &uniform, prod, y);
        dispatch_1d(encoder, "prod_to_ire", &self.prod_to_ire_pipeline, &bg, wg_count(len));
        Ok(())
    }

    /// Runs `encode_prod_to_ire` standalone and downloads the converted IRE slice.
    pub fn run_prod_to_ire(
        &self,
        gpu: &Gpu,
        prod: &[f32],
        params: ProdToIreParams,
    ) -> Result<Vec<f32>, GpuError> {
        let len = prod.len();
        check_len("prod_to_ire", len)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let src = gpu.upload_f32(prod, "run_prod_to_ire_src");
        let dst = gpu.storage_f32(len, "run_prod_to_ire_dst");
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("run_prod_to_ire") });
        self.encode_prod_to_ire(gpu, &mut encoder, &src, &dst, params, len)?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        Ok(gpu.download_f32(&dst, len))
    }

    /// Reads `stats_buf[slot]` on GPU and writes `lb[k] = y[3 * k + 1] + scalar` for `k in 0..rf_len / 3`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_add_scalar_and_decimate3(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        y: &wgpu::Buffer,
        stats_buf: &wgpu::Buffer,
        lb: &wgpu::Buffer,
        slot: usize,
        rf_len: usize,
    ) -> Result<(), GpuError> {
        check_len("add_scalar_and_decimate3", rf_len)?;
        check_distinct_bufs("add_scalar_and_decimate3(y, lb)", y, lb)?;
        check_distinct_bufs("add_scalar_and_decimate3(stats_buf, lb)", stats_buf, lb)?;
        let nb = rf_len / OS_FACTOR;
        if nb == 0 {
            return Ok(());
        }
        let slot_u32 = u32::try_from(slot)
            .map_err(|_| GpuError::InvalidInput("stats slot exceeds u32".into()))?;
        check_buf_bytes("add_scalar_and_decimate3.y", y, rf_len * std::mem::size_of::<f32>())?;
        check_buf_bytes(
            "add_scalar_and_decimate3.stats_buf",
            stats_buf,
            (slot + 1) * std::mem::size_of::<f32>(),
        )?;
        check_buf_bytes("add_scalar_and_decimate3.lb", lb, nb * std::mem::size_of::<f32>())?;

        let uniform = self.upload_basic_uniform(
            gpu,
            "add_scalar_and_decimate3_uniform",
            nb,
            [slot_u32, 0, 0],
            0.0,
        );
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("add_scalar_and_decimate3_bg"),
            layout: &self.add_scalar_decimate3_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: y.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: stats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: lb.as_entire_binding() },
            ],
        });
        dispatch_1d(
            encoder,
            "add_scalar_and_decimate3",
            &self.add_scalar_and_decimate3_pipeline,
            &bg,
            wg_count(nb),
        );
        Ok(())
    }

    /// Runs `encode_add_scalar_and_decimate3` standalone with a host-provided scalar.
    pub fn run_add_scalar_and_decimate3(
        &self,
        gpu: &Gpu,
        y: &[f32],
        scalar: f32,
    ) -> Result<Vec<f32>, GpuError> {
        let rf_len = y.len();
        check_len("add_scalar_and_decimate3", rf_len)?;
        let nb = rf_len / OS_FACTOR;
        if nb == 0 {
            return Ok(Vec::new());
        }
        let y_buf = gpu.upload_f32(y, "run_add_scalar_y");
        let stats_buf = gpu.upload_f32(&[scalar], "run_add_scalar_stats");
        let lb_buf = gpu.storage_f32(nb, "run_add_scalar_lb");
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("run_add_scalar_and_decimate3"),
        });
        self.encode_add_scalar_and_decimate3(
            gpu,
            &mut encoder,
            &y_buf,
            &stats_buf,
            &lb_buf,
            0,
            rf_len,
        )?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        Ok(gpu.download_f32(&lb_buf, nb))
    }

    /// Applies power-supply hum/SMPS modulation and DC error to baseband `luma[0..len]` in place.
    pub fn encode_supply_disturbance(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        luma: &wgpu::Buffer,
        params: &SupplyDisturbanceParams,
        len: usize,
    ) -> Result<(), GpuError> {
        check_len("supply_disturbance", len)?;
        if len == 0 || !params.is_active() {
            return Ok(());
        }
        check_buf_bytes("supply_disturbance.luma", luma, len * std::mem::size_of::<f32>())?;

        let uniform = if self.use_f64 {
            let u = DeckOpsUniformF64 {
                len: len as u32,
                aux_u0: params.hum.active,
                aux_u1: params.smps.active,
                dc_error_ire: params.dc_error_ire_f64,
                hum_c2: params.hum_c2_f64,
                hum_c3: params.hum_c3_f64,
                hum_add_scale: params.hum_add_scale_f64,
                hum_gm_scale: params.hum_gm_scale_f64,
                smps_add_scale: params.smps_add_scale_f64,
                hum_phi0: params.hum.phi0_f64,
                hum_step_hi: params.hum.step_hi_f64,
                hum_step_lo: params.hum.step_lo_f64,
                smps_phi0: params.smps.phi0_f64,
                smps_step_hi: params.smps.step_hi_f64,
                smps_step_lo: params.smps.step_lo_f64,
                ..DeckOpsUniformF64::zeroed()
            };
            upload_uniform_bytes(gpu, "supply_disturbance_uniform", bytemuck::bytes_of(&u))
        } else {
            let (tau_hi, tau_lo) = split_df32(std::f64::consts::TAU);
            let u = DeckOpsUniform {
                len: len as u32,
                aux_u0: params.hum.active,
                aux_u1: params.smps.active,
                aux_f0: params.dc_error_ire,
                aux_f1: tau_hi,
                aux_f2: tau_lo,
                aux_f3: params.hum_c2,
                hum_c3: params.hum_c3,
                hum_add_scale: params.hum_add_scale,
                hum_gm_scale: params.hum_gm_scale,
                smps_add_scale: params.smps_add_scale,
                hum_phi0_hi: params.hum.phi0_hi,
                hum_phi0_lo: params.hum.phi0_lo,
                hum_s0_hi: params.hum.s0_hi,
                hum_s0_lo: params.hum.s0_lo,
                hum_s1_hi: params.hum.s1_hi,
                hum_s1_lo: params.hum.s1_lo,
                hum_s2_hi: params.hum.s2_hi,
                hum_s2_lo: params.hum.s2_lo,
                smps_phi0_hi: params.smps.phi0_hi,
                smps_phi0_lo: params.smps.phi0_lo,
                smps_s0_hi: params.smps.s0_hi,
                smps_s0_lo: params.smps.s0_lo,
                smps_s1_hi: params.smps.s1_hi,
                smps_s1_lo: params.smps.s1_lo,
                smps_s2_hi: params.smps.s2_hi,
                smps_s2_lo: params.smps.s2_lo,
                ..DeckOpsUniform::zeroed()
            };
            upload_uniform_bytes(gpu, "supply_disturbance_uniform", bytemuck::bytes_of(&u))
        };
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("supply_disturbance_bg"),
            layout: &self.rw_f32_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: luma.as_entire_binding() },
            ],
        });
        dispatch_1d(
            encoder,
            "supply_disturbance",
            &self.supply_disturbance_pipeline,
            &bg,
            wg_count(len),
        );
        Ok(())
    }

    /// Runs `encode_supply_disturbance` standalone and downloads the modulated `Vec<f32>`.
    pub fn run_supply_disturbance(
        &self,
        gpu: &Gpu,
        luma_input: &[f32],
        params: &SupplyDisturbanceParams,
    ) -> Result<Vec<f32>, GpuError> {
        let len = luma_input.len();
        check_len("supply_disturbance", len)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let luma_buf = gpu.upload_f32(luma_input, "run_supply_disturbance_luma");
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("run_supply_disturbance"),
        });
        self.encode_supply_disturbance(gpu, &mut encoder, &luma_buf, params, len)?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        Ok(gpu.download_f32(&luma_buf, len))
    }

    /// Applies host-evaluated supply tables to baseband `luma[0..len]` in place:
    /// `luma * (1 + gain) + offset + dc_error_ire`. A supply whose mains sag or frequency follow lanes has
    /// no closed form on the card, so the host evaluates the core's own supply function per sample.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_supply_table(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        luma: &wgpu::Buffer,
        offset: &[f32],
        gain: &[f32],
        dc_error_ire: f64,
        len: usize,
    ) -> Result<(), GpuError> {
        check_len("supply_table", len)?;
        if offset.len() != len || gain.len() != len {
            return Err(GpuError::InvalidInput(
                "supply tables must hold one entry per baseband sample".into(),
            ));
        }
        if !dc_error_ire.is_finite() {
            return Err(GpuError::InvalidInput("supply parameters must be finite".into()));
        }
        if len == 0 {
            return Ok(());
        }
        check_buf_bytes("supply_table.luma", luma, len * std::mem::size_of::<f32>())?;

        let uniform = if self.use_f64 {
            let u = DeckOpsUniformF64 {
                len: len as u32,
                dc_error_ire,
                ..DeckOpsUniformF64::zeroed()
            };
            upload_uniform_bytes(gpu, "supply_table_uniform", bytemuck::bytes_of(&u))
        } else {
            let u = DeckOpsUniform {
                len: len as u32,
                aux_f0: dc_error_ire as f32,
                ..DeckOpsUniform::zeroed()
            };
            upload_uniform_bytes(gpu, "supply_table_uniform", bytemuck::bytes_of(&u))
        };
        let offset_buf = gpu.upload_f32(offset, "supply_table_offset");
        let gain_buf = gpu.upload_f32(gain, "supply_table_gain");
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("supply_table_bg"),
            layout: &self.supply_table_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: offset_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: gain_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: luma.as_entire_binding() },
            ],
        });
        dispatch_1d(
            encoder,
            "supply_table",
            &self.supply_table_pipeline,
            &bg,
            wg_count(len),
        );
        Ok(())
    }

    /// Runs `encode_supply_table` standalone and downloads the modulated `Vec<f32>`.
    pub fn run_supply_table(
        &self,
        gpu: &Gpu,
        luma_input: &[f32],
        offset: &[f32],
        gain: &[f32],
        dc_error_ire: f64,
    ) -> Result<Vec<f32>, GpuError> {
        let len = luma_input.len();
        check_len("supply_table", len)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let luma_buf = gpu.upload_f32(luma_input, "run_supply_table_luma");
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("run_supply_table"),
        });
        self.encode_supply_table(gpu, &mut encoder, &luma_buf, offset, gain, dc_error_ire, len)?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        Ok(gpu.download_f32(&luma_buf, len))
    }
}

/// Standard SplitMix64 mixing step used to hash seeds and stream identifiers.
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(SPLITMIX_GAMMA);
    x = (x ^ (x >> 30)).wrapping_mul(SPLITMIX_MUL1);
    x = (x ^ (x >> 27)).wrapping_mul(SPLITMIX_MUL2);
    x ^ (x >> 31)
}

fn split_df32(v: f64) -> (f32, f32) {
    let hi = v as f32;
    let lo = (v - f64::from(hi)) as f32;
    (hi, lo)
}

fn split_phase_step(v: f64) -> (f32, f32) {
    let hi = f32::from_bits((v as f32).to_bits() & PHASE_SPLIT_MASK);
    let lo = (v - f64::from(hi)) as f32;
    (hi, lo)
}

fn wg_count(len: usize) -> u32 {
    (len as u32).div_ceil(WG_SIZE)
}

fn check_len(what: &'static str, len: usize) -> Result<(), GpuError> {
    if len > MAX_LEN {
        return Err(GpuError::TooLarge { what, len, max: MAX_LEN });
    }
    Ok(())
}

fn check_buf_bytes(what: &str, buf: &wgpu::Buffer, min_bytes: usize) -> Result<(), GpuError> {
    if buf.size() < min_bytes as u64 {
        return Err(GpuError::InvalidInput(format!(
            "{what} buffer too small: {} bytes < required {} bytes",
            buf.size(),
            min_bytes
        )));
    }
    Ok(())
}

fn check_distinct_bufs(what: &str, a: &wgpu::Buffer, b: &wgpu::Buffer) -> Result<(), GpuError> {
    if a == b {
        return Err(GpuError::InvalidInput(format!(
            "{what} requires distinct read and write buffers"
        )));
    }
    Ok(())
}

fn make_philox_uniform(
    gpu: &Gpu,
    key: &NoiseKey,
    offset: u32,
    len: usize,
    scale_a: f32,
    scale_b: f32,
) -> wgpu::Buffer {
    let ([key_x, key_y], [ctr_y, ctr_z, ctr_w]) = key.philox_key_and_ctr_hi();
    let u = PhiloxParamsUniform {
        len: len as u32,
        key_x,
        key_y,
        ctr_y,
        ctr_z,
        ctr_w,
        offset,
        scale_a,
        scale_b,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    upload_uniform_bytes(gpu, "philox_params_uniform", bytemuck::bytes_of(&u))
}

/// The uniform of the noise passes that read the host's draws: no generator key, only the length
/// and the two scales.
fn make_scale_uniform(gpu: &Gpu, len: usize, scale_a: f32, scale_b: f32) -> wgpu::Buffer {
    let u = PhiloxParamsUniform {
        len: len as u32,
        key_x: 0,
        key_y: 0,
        ctr_y: 0,
        ctr_z: 0,
        ctr_w: 0,
        offset: 0,
        scale_a,
        scale_b,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    upload_uniform_bytes(gpu, "host_noise_params_uniform", bytemuck::bytes_of(&u))
}

fn upload_uniform_bytes(gpu: &Gpu, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    gpu.device().create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

fn make_read_write_f32_bg(
    gpu: &Gpu,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    src: &wgpu::Buffer,
    dst: &wgpu::Buffer,
) -> wgpu::BindGroup {
    gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("deck_ops_read_write_f32_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: dst.as_entire_binding() },
        ],
    })
}

fn dispatch_1d(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bg: &wgpu::BindGroup,
    workgroups: u32,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(workgroups, 1, 1);
}

fn bgl_uniform(binding: u32, size_bytes: usize) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(size_bytes as u64),
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

fn make_bgl(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

fn make_pipeline(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry_point),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vhsphys_core::ntsc::consts::OS;
    use std::sync::Arc;
    use vhsphys_core::automation::AutomationTrack;
    use vhsphys_core::ntsc::electronics::{
        supply_disturbance as core_supply_disturbance, SupplyKnobs, SupplyLanes, SupplyParams,
    };

    #[test]
    fn deck_ops_f64_and_portable_match_core() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let portable = Gpu::new_portable().expect("portable GPU context failed");

        let len = 65_543usize;
        let data: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f64;
                (100.0 + 0.03 * (t * 0.011).sin() - 0.02 * (t * 0.043).cos()) as f32
            })
            .collect();
        let mask: Vec<u32> = (0..len).map(|i| u32::from(i % 13 == 0)).collect();

        let mean_cpu = (data.iter().map(|&v| f64::from(v)).sum::<f64>() / len as f64) as f32;
        let rms_cpu = (data
            .iter()
            .map(|&v| {
                let x = f64::from(v);
                x * x
            })
            .sum::<f64>()
            / len as f64)
            .sqrt() as f32;
        let mask_cpu = (mask.iter().filter(|&&m| m != 0).count() as f64 / len as f64) as f32;

        let p2i_ntsc = ProdToIreParams::ntsc();
        let prod: Vec<f32> = data.iter().map(|&v| (v - 100.0) * 0.2).collect();
        let slope = f64::from(p2i_ntsc.slope_hi) + f64::from(p2i_ntsc.slope_lo);
        let intercept = f64::from(p2i_ntsc.intercept_hi) + f64::from(p2i_ntsc.intercept_lo);
        let ire_cpu: Vec<f32> = prod
            .iter()
            .map(|&v| (f64::from(v) * slope + intercept) as f32)
            .collect();

        let supply = SupplyParams {
            hum_ire: 6.5,
            mains_hz: 60.0,
            ripple_peakiness: 0.45,
            smps_hz: 52_000.0,
            smps_ire: 3.5,
            phase: 1.23,
            lanes: None,
        };
        let g0 = 10_000_000_000i64;
        let dc_err = 1.75;
        let sup_params =
            SupplyDisturbanceParams::from_ntsc_supply(&supply, dc_err, g0).expect("supply");
        let sup_cpu: Vec<f32> = data
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                let (add, gm) = core_supply_disturbance(&supply, g0 + (OS * k + 1) as i64);
                v * (1.0 + gm) + add + dc_err as f32
            })
            .collect();

        for (dev, expect_f64) in [(&gpu, gpu.has_shader_f64()), (&portable, false)] {
            let ops = DeckOps::new(dev).expect("DeckOps::new");
            assert_eq!(ops.uses_shader_f64(), expect_f64);

            let mean_gpu = ops
                .run_reduce_stats_f32(dev, &data, ReduceOp::MeanF32, 0, len)
                .expect("MeanF32");
            let rms_gpu = ops
                .run_reduce_stats_f32(dev, &data, ReduceOp::RmsF32, 0, len)
                .expect("RmsF32");
            let mask_gpu = ops
                .run_reduce_stats_u32_mask(dev, &mask, 0, len)
                .expect("MeanU32Mask");
            let ire_gpu = ops.run_prod_to_ire(dev, &prod, p2i_ntsc).expect("prod_to_ire");
            let sup_gpu = ops
                .run_supply_disturbance(dev, &data, &sup_params)
                .expect("supply_disturbance");

            let mean_err = (mean_gpu - mean_cpu).abs();
            let rms_err = (rms_gpu - rms_cpu).abs();
            let mask_err = (mask_gpu - mask_cpu).abs();
            let ire_err = ire_gpu
                .iter()
                .zip(ire_cpu.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0_f32, f32::max);
            let sup_err = sup_gpu
                .iter()
                .zip(sup_cpu.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0_f32, f32::max);
            eprintln!(
                "[deck_ops] f64={expect_f64} mean_err={mean_err:.3e} rms_err={rms_err:.3e} mask_err={mask_err:.3e} ire_err={ire_err:.3e} sup_err={sup_err:.3e}"
            );
            assert!(mean_err < 1.0e-5, "mean_err={mean_err:e}");
            assert!(rms_err < 1.0e-5, "rms_err={rms_err:e}");
            assert!(mask_err < 1.0e-6, "mask_err={mask_err:e}");
            assert!(ire_err < 1.0e-4, "ire_err={ire_err:e}");
            assert!(sup_err < 1.0e-4, "sup_err={sup_err:e}");
        }
    }

    /// A supply with lanes goes through host tables; with lanes that hold the knobs still, the tables must give
    /// what the closed-form kernel gives, and with lanes that move the supply they must give the core's own values.
    #[test]
    fn supply_table_follows_the_core_supply() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let portable = Gpu::new_portable().expect("portable GPU context failed");

        let len = 65_543usize;
        let data: Vec<f32> = (0..len)
            .map(|i| (60.0 + 40.0 * (i as f64 * 0.0007).sin()) as f32)
            .collect();
        let g0 = 10_000_000_000i64;
        let dc_err = 1.75;
        let knobs = SupplyKnobs { c_ratio: 0.5, esr_mult: 2.0, mains_hz: 60.0, mains_sag: 0.1, smps: false };
        let flat = AutomationTrack::linear_ramp(0.0, 0.0, 4.0, 0.0);
        let supply_with = |sag: AutomationTrack, hz: AutomationTrack| SupplyParams {
            hum_ire: 6.5,
            mains_hz: 60.0,
            ripple_peakiness: 0.45,
            smps_hz: 52_000.0,
            smps_ire: 3.5,
            phase: 1.23,
            lanes: Some(Arc::new(SupplyLanes {
                frame_rate: 30.0,
                knobs: knobs.clone(),
                mains_sag: Some(sag),
                mains_hz: Some(hz),
            })),
        };
        let table = |supply: &SupplyParams| -> (Vec<f32>, Vec<f32>) {
            (0..len).map(|k| core_supply_disturbance(supply, g0 + (OS * k + OS / 2) as i64)).unzip()
        };

        let idle = supply_with(flat.clone(), flat.clone());
        let moving = supply_with(
            AutomationTrack::linear_ramp(0.0, 0.0, 4.0, 0.15),
            AutomationTrack::linear_ramp(0.0, 0.0, 4.0, 1.5),
        );
        let closed_form = SupplyDisturbanceParams::from_ntsc_supply(
            &SupplyParams { lanes: None, ..idle.clone() },
            dc_err,
            g0,
        )
        .expect("supply");
        let (idle_add, idle_gm) = table(&idle);
        let (move_add, move_gm) = table(&moving);
        let move_cpu: Vec<f32> = data
            .iter()
            .enumerate()
            .map(|(k, &v)| v * (1.0 + move_gm[k]) + move_add[k] + dc_err as f32)
            .collect();
        let max_diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0_f32, f32::max);

        for (dev, expect_f64) in [(&gpu, gpu.has_shader_f64()), (&portable, false)] {
            let ops = DeckOps::new(dev).expect("DeckOps::new");
            assert_eq!(ops.uses_shader_f64(), expect_f64);
            let analytic = ops.run_supply_disturbance(dev, &data, &closed_form).expect("supply_disturbance");
            let idle_gpu = ops.run_supply_table(dev, &data, &idle_add, &idle_gm, dc_err).expect("supply_table");
            let move_gpu = ops.run_supply_table(dev, &data, &move_add, &move_gm, dc_err).expect("supply_table");
            let idle_err = max_diff(&idle_gpu, &analytic);
            let move_err = max_diff(&move_gpu, &move_cpu);
            eprintln!("[supply_table] f64={expect_f64} idle_err={idle_err:.3e} move_err={move_err:.3e}");
            assert!(idle_err < 1.0e-4, "idle lanes differ from the closed form: {idle_err:e}");
            assert!(move_err < 1.0e-4, "moving lanes differ from the core: {move_err:e}");
        }
    }
}

//! Continuous-baseband television decoding and composite Y/C separation on GPU.

use std::borrow::Cow;
use std::f64::consts::{PI, TAU};
use std::sync::{Mutex, OnceLock};

use bytemuck::{Pod, Zeroable};
use vhsphys_core::dsp::kaiser_lowpass;
use vhsphys_core::interference_params::{InterferenceParams, PhoneMode, RadioMod};
use vhsphys_core::ntsc::interference::{
    C_LIGHT, GSM_FRAME_S, GSM_SLOT_S, LTE_ON_PROBABILITY, LTE_SUBFRAME_S, MAINS_H3, MAINS_H5,
    hash_unit, phone_field_vpm, phone_mean_envelope, program_partials, shielded_vpm,
};
use vhsphys_core::standard::ColourTv;
use vhsphys_core::{ntsc, pal};
use wgpu::util::DeviceExt;

use crate::context::{Gpu, GpuError};
use crate::iir::{IirCascade, IirWorkspace, Initial, butter_lp};
use crate::playback::VideoStandard;

/// Workgroup size for 1D elementwise passes and composite line processing.
const WG_1D: usize = 256;

/// Required stream lead-in margin before line 20 in baseband samples (`decode.rs:291`).
const STREAM_LEAD_MARGIN: i64 = 2000;

/// First active-region baseband line offset (`cs = frame0 + 20 * BB_PER_LINE`).
const CHROMA_START_LINE: i64 = 20;

/// Chroma demodulation padding before `cs` and after `ce` (`decode.rs:292-293`).
const CHROMA_DEMOD_PAD: i64 = 600;

/// Butterworth low-pass order for post-demodulation baseband chroma (`decode.rs:246`).
const CHROMA_LPF_ORDER: usize = 4;

/// Number of entries in the modulo-8 colour-under carrier rotation lookup.
const LINE_ROT_SLOTS: usize = 8;

/// Head parity count (`0` or `1`).
const PARITY_COUNT: usize = 2;

/// Number of synthetic AM radio programme partials (`interference.rs:49`).
const PROGRAM_PARTIALS: usize = 10;

/// Hash stream ID for LTE uplink scheduling (`interference.rs:44`).
const STREAM_LTE: u64 = 82;

/// Number of dimmer time constants over which ringing remains active (`interference.rs:59`).
const DIMMER_WINDOW_TAUS: f64 = 10.0;

/// Half-cycle angle in degrees for dimmer firing fraction (`interference.rs:287`).
const HALF_CYCLE_DEG: f64 = 180.0;

/// Short dipole near-field power constant `30` in `sqrt(30 P G) / d` (`interference.rs:114`).
const DIPOLE_POWER_FACTOR: f64 = 30.0;

/// NTSC I/Q demodulation angle in degrees (`composite.rs:59`).
const IQ_ANGLE_DEG: f64 = 33.0;

/// NTSC chroma band-pass FIR taps (`composite.rs:54-56`).
const NTSC_CHROMA_BANDPASS: [f32; 13] = [
    -1.0 / 64.0,
    0.0,
    6.0 / 64.0,
    0.0,
    -15.0 / 64.0,
    0.0,
    20.0 / 64.0,
    0.0,
    -15.0 / 64.0,
    0.0,
    6.0 / 64.0,
    0.0,
    -1.0 / 64.0,
];

/// PAL composite Kaiser filter cutoff and stopband attenuation (`composite.rs:103, 133`).
const PAL_BP_CUTOFF_HZ: f64 = 1.0e6;
const PAL_BP_TRANSITION_HZ: f64 = 1.0e6;
const PAL_BP_ATTEN_DB: f64 = 35.0;
const COMPOSITE_LPF_PASS_HZ: f64 = 1.0e6;
const COMPOSITE_LPF_Q_PASS_HZ: f64 = 0.3e6;
const COMPOSITE_LPF_TRANS_HZ: f64 = 0.6e6;
const COMPOSITE_LPF_ATTEN_DB: f64 = 50.0;

/// 14-bit radix scale for exact PAL subcarrier phase splitting (`10 + 14 = 24` mantissa bits).
const PAL_PHASE_SPLIT_SCALE: f64 = 16_384.0;

/// Byte sizes for storage buffer allocations.
const F32_BYTES: u64 = std::mem::size_of::<f32>() as u64;
const VEC2_F32_BYTES: u64 = std::mem::size_of::<[f32; 2]>() as u64;
const LINE_STATE_BYTES: u64 = std::mem::size_of::<LineState>() as u64;
const LINE_STATE_F64_BYTES: u64 = std::mem::size_of::<LineStateF64>() as u64;

/// Shader sources loaded at compile time.
const SHADER_SRC: &str = include_str!("shaders/decode_baseband.wgsl");
const SHADER_F64_SRC: &str = include_str!("shaders/decode_baseband_f64.wgsl");

/// Decoded `(y, cu, cv)` baseband planes downloaded from the GPU.
type RawPlanes = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Composite Y/C separator algorithm matching `vhsphys_core::composite::CompositeDecoder`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompositeDecoder {
    /// Luma notch at `fsc` and chroma band-pass.
    #[default]
    Notch,
    /// One-line comb within each field.
    Comb1h,
    /// Two-line comb within each field.
    Comb2h,
}

impl CompositeDecoder {
    fn from_ntsc(d: ntsc::composite::CompositeDecoder) -> Self {
        match d {
            ntsc::composite::CompositeDecoder::Notch => Self::Notch,
            ntsc::composite::CompositeDecoder::Comb1h => Self::Comb1h,
            ntsc::composite::CompositeDecoder::Comb2h => Self::Comb2h,
        }
    }

    fn from_pal(d: pal::composite::CompositeDecoder) -> Self {
        match d {
            pal::composite::CompositeDecoder::Notch => Self::Notch,
            pal::composite::CompositeDecoder::Comb1h => Self::Comb1h,
            pal::composite::CompositeDecoder::Comb2h => Self::Comb2h,
        }
    }

    const fn as_u32(self) -> u32 {
        match self {
            Self::Notch => 0,
            Self::Comb1h => 1,
            Self::Comb2h => 2,
        }
    }
}

/// Standard-neutral television decoder and composite configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodeConfig {
    pub standard: VideoStandard,
    pub afc_alpha: f64,
    pub clamp: bool,
    pub comb: bool,
    pub apc_alpha: f64,
    pub chroma_pll: bool,
    pub pll_omega_n: f64,
    pub pll_zeta: f64,
    pub acc_alpha: f64,
    pub acc_max_gain: f64,
    pub kill_threshold: f64,
    pub chroma_lpf_hz: f64,
    pub burst_nominal: f64,
    pub burst_boost: f64,
    pub chroma_delay: f64,
    pub tv: ColourTv,
    pub delay_line: bool,
    pub tv_phase_deg: f64,
    pub composite_enabled: bool,
    pub composite_decoder: CompositeDecoder,
    pub interference: InterferenceParams,
}

impl DecodeConfig {
    /// Builds a `DecodeConfig` from NTSC `DecodeParams`, `CompositeParams`, and `InterferenceParams`.
    pub fn from_ntsc(
        p: &ntsc::decode::DecodeParams,
        comp: &ntsc::composite::CompositeParams,
        itf: &InterferenceParams,
    ) -> Self {
        Self {
            standard: VideoStandard::Ntsc,
            afc_alpha: p.afc_alpha,
            clamp: p.clamp,
            comb: p.comb,
            apc_alpha: p.apc_alpha,
            chroma_pll: p.chroma_pll,
            pll_omega_n: p.pll_omega_n,
            pll_zeta: p.pll_zeta,
            acc_alpha: p.acc_alpha,
            acc_max_gain: p.acc_max_gain,
            kill_threshold: p.kill_threshold,
            chroma_lpf_hz: p.chroma_lpf_hz,
            burst_nominal: p.burst_nominal,
            burst_boost: p.burst_boost,
            chroma_delay: p.chroma_delay,
            tv: p.tv,
            delay_line: p.delay_line,
            tv_phase_deg: p.tv_phase_deg,
            composite_enabled: comp.enabled,
            composite_decoder: CompositeDecoder::from_ntsc(comp.decoder),
            interference: itf.clone(),
        }
    }

    /// Builds a `DecodeConfig` from PAL `DecodeParams`, `CompositeParams`, and `InterferenceParams`.
    pub fn from_pal(
        p: &pal::decode::DecodeParams,
        comp: &pal::composite::CompositeParams,
        itf: &InterferenceParams,
    ) -> Self {
        Self {
            standard: VideoStandard::Pal,
            afc_alpha: p.afc_alpha,
            clamp: p.clamp,
            comb: p.comb,
            apc_alpha: p.apc_alpha,
            chroma_pll: p.chroma_pll,
            pll_omega_n: p.pll_omega_n,
            pll_zeta: p.pll_zeta,
            acc_alpha: p.acc_alpha,
            acc_max_gain: p.acc_max_gain,
            kill_threshold: p.kill_threshold,
            chroma_lpf_hz: p.chroma_lpf_hz,
            burst_nominal: p.burst_nominal,
            burst_boost: p.burst_boost,
            chroma_delay: p.chroma_delay,
            tv: p.tv,
            delay_line: p.delay_line,
            tv_phase_deg: p.tv_phase_deg,
            composite_enabled: comp.enabled,
            composite_decoder: CompositeDecoder::from_pal(comp.decoder),
            interference: itf.clone(),
        }
    }

    /// Returns the default `DecodeConfig` for `standard`.
    pub fn default_for(standard: VideoStandard) -> Self {
        let itf = InterferenceParams::default();
        match standard {
            VideoStandard::Ntsc => Self::from_ntsc(
                &ntsc::decode::DecodeParams::default(),
                &ntsc::composite::CompositeParams::default(),
                &itf,
            ),
            VideoStandard::Pal => Self::from_pal(
                &pal::decode::DecodeParams::default(),
                &pal::composite::CompositeParams::default(),
                &itf,
            ),
        }
    }
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self::default_for(VideoStandard::Ntsc)
    }
}

#[derive(Clone, Copy)]
struct StandardLayout {
    lines: usize,
    bb_per_line: usize,
    os: usize,
    fs_rf: f64,
    fs_bb: f64,
    field_rf: usize,
    frame_bb: usize,
    sync_ire: f32,
    white_ire: f32,
    burst_amp_ire: f32,
    burst_measure_start: usize,
    burst_measure_len: usize,
    active_start: usize,
    active_w: usize,
    active_h: usize,
    field_active_lines: usize,
    field_first_line: [usize; 2],
    switch_lead_rf: usize,
    comb_lines: usize,
    cu_whole_cycles: f64,
}

impl StandardLayout {
    fn for_standard(std: VideoStandard) -> Self {
        match std {
            VideoStandard::Ntsc => {
                let burst_measure_len = if ntsc::consts::BURST_LEN < 36 { 12 } else { 20 };
                let burst_measure_start =
                    ntsc::consts::BURST_START + (ntsc::consts::BURST_LEN - burst_measure_len) / 2;
                Self {
                    lines: ntsc::consts::LINES,
                    bb_per_line: ntsc::consts::BB_PER_LINE,
                    os: ntsc::consts::OS,
                    fs_rf: ntsc::consts::FS_RF,
                    fs_bb: ntsc::consts::FS_BB,
                    field_rf: ntsc::consts::FIELD_RF,
                    frame_bb: ntsc::consts::FRAME_BB,
                    sync_ire: ntsc::consts::SYNC_IRE,
                    white_ire: ntsc::consts::WHITE_IRE,
                    burst_amp_ire: ntsc::consts::BURST_AMP_IRE,
                    burst_measure_start,
                    burst_measure_len,
                    active_start: ntsc::consts::ACTIVE_START,
                    active_w: ntsc::consts::ACTIVE_W,
                    active_h: ntsc::consts::ACTIVE_H,
                    field_active_lines: ntsc::consts::FIELD_ACTIVE_LINES,
                    field_first_line: ntsc::consts::FIELD_FIRST_LINE,
                    switch_lead_rf: ntsc::consts::SWITCH_LEAD_RF,
                    comb_lines: 1,
                    cu_whole_cycles: ntsc::record::CU_WHOLE_CYCLES_PER_LINE,
                }
            }
            VideoStandard::Pal => {
                let burst_measure_len = if pal::consts::BURST_LEN < 36 { 12 } else { 20 };
                let burst_measure_start =
                    pal::consts::BURST_START + (pal::consts::BURST_LEN - burst_measure_len) / 2;
                Self {
                    lines: pal::consts::LINES,
                    bb_per_line: pal::consts::BB_PER_LINE,
                    os: pal::consts::OS,
                    fs_rf: pal::consts::FS_RF,
                    fs_bb: pal::consts::FS_BB,
                    field_rf: pal::consts::FIELD_RF,
                    frame_bb: pal::consts::FRAME_BB,
                    sync_ire: pal::consts::SYNC_IRE,
                    white_ire: pal::consts::WHITE_IRE,
                    burst_amp_ire: pal::consts::BURST_AMP_IRE,
                    burst_measure_start,
                    burst_measure_len,
                    active_start: pal::consts::ACTIVE_START,
                    active_w: pal::consts::ACTIVE_W,
                    active_h: pal::consts::ACTIVE_H,
                    field_active_lines: pal::consts::FIELD_ACTIVE_LINES,
                    field_first_line: pal::consts::FIELD_FIRST_LINE,
                    switch_lead_rf: pal::consts::SWITCH_LEAD_RF,
                    comb_lines: 2,
                    cu_whole_cycles: pal::record::CU_WHOLE_CYCLES_PER_LINE,
                }
            }
        }
    }

    const fn clen(&self) -> usize {
        (self.lines - CHROMA_START_LINE as usize) * self.bb_per_line
            + (2 * CHROMA_DEMOD_PAD as usize)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineStateF64 {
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

const _: () = assert!(std::mem::size_of::<LineStateF64>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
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

    pi_two_pi_df: [f32; 4],
    line_rot: [[f32; 4]; PARITY_COUNT * LINE_ROT_SLOTS],
    am_partials: [[f32; 4]; PROGRAM_PARTIALS],
    am_steps: [[f32; 4]; PROGRAM_PARTIALS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DecodeUniformsF64 {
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

    line_rot: [[f32; 4]; PARITY_COUNT * LINE_ROT_SLOTS],
    am_partials: [[f64; 2]; PROGRAM_PARTIALS],
    am_steps: [[f64; 2]; PROGRAM_PARTIALS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompositeUniformsF64 {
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

const _: () = assert!(std::mem::size_of::<DecodeUniformsF64>() == 1072);
const _: () = assert!(std::mem::size_of::<CompositeUniformsF64>() == 112);

struct StagePipeline {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl StagePipeline {
    fn new(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        entry: &str,
        entries: &[wgpu::BindGroupLayoutEntry],
    ) -> Self {
        let bgl_label = format!("decode_{entry}_bgl");
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&bgl_label),
            entries,
        });
        let pl_label = format!("decode_{entry}_pl");
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&pl_label),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let p_label = format!("decode_{entry}_pipeline");
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&p_label),
            layout: Some(&layout),
            module: shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self { bgl, pipeline }
    }

    fn dispatch(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        label: &str,
        workgroups_x: u32,
        entries: &[wgpu::BindGroupEntry<'_>],
    ) {
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.bgl,
            entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(workgroups_x, 1, 1);
    }
}

/// Pre-allocated VRAM scratch buffers reused across `DecodeKernel::encode_with_workspace` calls.
pub struct DecodeWorkspace {
    standard: VideoStandard,
    demod_re: wgpu::Buffer,
    demod_im: wgpu::Buffer,
    cre: wgpu::Buffer,
    cim: wgpu::Buffer,
    iir_ws: IirWorkspace,
    line_states: wgpu::Buffer,
    chroma_raw: wgpu::Buffer,
    comp_buf: wgpu::Buffer,
    /// The outside world's `(gain, offset)` for every pixel of the locked lines, written by the host line lock while a
    /// lane moves what the video stages read.
    outside_terms: wgpu::Buffer,
    /// Read-back buffer for the host line lock: the luma stream and both chroma components.
    lock_staging: Mutex<Option<wgpu::Buffer>>,
}

impl DecodeWorkspace {
    /// Allocates reusable scratch storage for one decoded frame of `standard`.
    pub fn new(gpu: &Gpu, standard: VideoStandard) -> Result<Self, GpuError> {
        let layout = StandardLayout::for_standard(standard);
        let clen = layout.clen();
        let active_px = layout.active_h * layout.active_w;
        let comp_samples = layout.active_h * layout.bb_per_line;

        let make_buf = |label: &str, count: usize, elem_bytes: u64| -> wgpu::Buffer {
            gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: ((count as u64) * elem_bytes).max(F32_BYTES),
                // Copy access lets the host line lock read the chroma components back and
                // write the line states.
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let line_state_bytes = if gpu.has_shader_f64() {
            LINE_STATE_F64_BYTES
        } else {
            LINE_STATE_BYTES
        };

        Ok(Self {
            standard,
            demod_re: make_buf("decode_demod_re", clen, F32_BYTES),
            demod_im: make_buf("decode_demod_im", clen, F32_BYTES),
            cre: make_buf("decode_cre", clen, F32_BYTES),
            cim: make_buf("decode_cim", clen, F32_BYTES),
            iir_ws: IirWorkspace::new(gpu, clen, false)?,
            line_states: make_buf("decode_line_states", layout.active_h, line_state_bytes),
            chroma_raw: make_buf("decode_chroma_raw", active_px, VEC2_F32_BYTES),
            comp_buf: make_buf("decode_comp_buf", comp_samples, F32_BYTES),
            outside_terms: make_buf("decode_outside_terms", active_px, VEC2_F32_BYTES),
            lock_staging: Mutex::new(None),
        })
    }

    /// Television standard this workspace is sized for.
    pub fn standard(&self) -> VideoStandard {
        self.standard
    }
}


/// Environment variable that, set to `device`, keeps the line lock on the device (the
/// original single-submission path, for comparison).
const LINE_LOCK_ENV: &str = "VHSPHYS_GPU_LINE_LOCK";

/// Whether the line lock runs on the host (the default).
pub fn line_lock_on_host() -> bool {
    static ON_HOST: OnceLock<bool> = OnceLock::new();
    *ON_HOST.get_or_init(|| !std::env::var(LINE_LOCK_ENV).is_ok_and(|v| v == "device"))
}

/// Value of the shader's `outside_en` for terms the host evaluated (1 is the shader's own evaluation).
const OUTSIDE_HOST_TERMS: u32 = 2;

/// Whether a lane moves anything the video stages read: the phone's distance, the radio field, the shielding, the ground
/// loop, the dimmer's angle, or the mains frequency that the ground loop and the dimmer follow, each while the source it
/// moves is on. The shader holds those once for a whole frame, so such a frame takes the terms the host evaluates for
/// each line it locked to, and its line lock runs on the host whatever `VHSPHYS_GPU_LINE_LOCK` says.
pub fn video_lanes_move(itf: &InterferenceParams) -> bool {
    let Some(l) = itf.lanes.as_deref() else {
        return false;
    };
    let phone = itf.phone_on() && (l.phone_distance_cm.is_some() || l.shielding_db.is_some());
    let am = itf.radio_on()
        && itf.radio.modulation == RadioMod::Am
        && (l.radio_field_vpm.is_some() || l.shielding_db.is_some());
    let ground = itf.ground_on() && (l.ground_loop_mv.is_some() || l.mains_hz.is_some());
    let dimmer = itf.dimmer_on() && (l.dimmer_angle_deg.is_some() || l.mains_hz.is_some());
    phone || am || ground || dimmer
}

/// Which passes of the decoder an encode call covers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DecodePart {
    /// Every pass, with the line lock on the device.
    All,
    /// Plane set-up and chroma demodulation only.
    BeforeLock,
    /// Everything behind the line lock.
    AfterLock,
}

/// Half-width of the window searched for the sync edge around the predicted line start.
const SYNC_SEARCH_HALF: i32 = 45;
/// First stream sample the sync search may look at.
const SYNC_SEARCH_MIN: i32 = 10;
/// Samples kept clear between the search window and the end of the stream.
const SYNC_SEARCH_TAIL: i32 = 60;
/// Smallest fall across four samples that counts as a sync edge candidate, IRE.
const SYNC_EDGE_MIN_IRE: f32 = 14.0;
/// Candidates tried per line, largest edge first.
const SYNC_ATTEMPTS: usize = 6;
/// Sync tip average: first sample after the edge and number of samples.
const SYNC_TIP_START: i32 = 8;
const SYNC_TIP_LEN: i32 = 16;
/// How far the sync tip may sit from the raster's sync level, IRE, as the host decoder.
const SYNC_TIP_TOLERANCE_IRE: f32 = 25.0;
/// How far the level may keep falling after the tip window, as a share of the sync amplitude.
const SYNC_TIP_FLATNESS: f32 = 0.25;
/// Samples after the tip window over which the tip must stay flat.
const SYNC_TIP_REST: i32 = 32;
/// Samples either side of the candidate searched for the mid-level crossing.
const SYNC_CROSS_HALF: i32 = 6;
/// Margin above mid level the signal must hold ahead of the edge, IRE.
const SYNC_PRE_MARGIN_IRE: f64 = 5.0;
/// Width check: samples inspected after the crossing, the level they must stay under
/// (above mid, IRE) and how many of them must.
const SYNC_WIDTH_LEN: i32 = 50;
const SYNC_WIDTH_MARGIN_IRE: f64 = 10.0;
const SYNC_WIDTH_MIN_LOW: u32 = 44;
/// Back-porch clamp: offset from the sync edge and number of samples averaged.
const CLAMP_OFFSET: f64 = 120.0;
const CLAMP_LEN: i32 = 14;
/// Floor of the burst magnitude in the ACC logarithm.
const BURST_MAG_FLOOR: f64 = 1.0e-9;
/// PAL swinging-burst reference angle as a fraction of pi.
const PAL_BURST_ANGLE: f64 = 0.75;
/// Largest fraction below one in each precision.
const FRAC_MAX_F64: f64 = 0.999_999_999_999_999_9;
const FRAC_MAX_F32: f32 = 0.999_999_94;

impl LineState {
    /// Rounds the double-precision line state to the single-precision device layout.
    fn from_f64(st: &LineStateF64) -> Self {
        Self {
            s_est_int: st.s_est_int,
            s_est_frac: (st.s_est_frac as f32).clamp(0.0, FRAC_MAX_F32),
            s_cstart_int: st.s_cstart_int,
            off: st.off as f32,
            cr: st.cr as f32,
            sr: st.sr as f32,
            scale: st.scale as f32,
            killed: st.killed,
        }
    }
}

fn round_away_zero(x: f64) -> i32 {
    if x < 0.0 {
        (x - 0.5).ceil() as i32
    } else {
        (x + 0.5).floor() as i32
    }
}

fn wrap_pi(a: f64) -> f64 {
    let t = a + PI;
    let k = (t / TAU).floor();
    let mut r = t - k * TAU;
    if r < 0.0 {
        r += TAU;
    } else if r >= TAU {
        r -= TAU;
    }
    r - PI
}

/// Sync separator with AFC, back-porch clamp, burst phase lock and ACC for both fields of
/// one frame: the same steps, in the same order, as the device pass `line_sync_and_lock`.
fn lock_lines(p: &PreparedDecodeParams, luma: &[f32], cre: &[f32], cim: &[f32]) -> Vec<LineStateF64> {
    let n_lines = p.field_active_lines as usize;
    let stream_len = p.stream_len as i32;
    // A read outside the stream gives zero; the window limits keep every read inside.
    let y = |i: i32| -> f32 {
        if i >= 0 {
            luma.get(i as usize).copied().unwrap_or(0.0)
        } else {
            0.0
        }
    };
    let mut out = vec![LineStateF64::zeroed(); 2 * n_lines];
    let mut cand = vec![-1.0f32; (2 * SYNC_SEARCH_HALF) as usize];

    for field in 0..2usize {
        let (line0_local, field_mod2) = if field == 1 {
            (p.field1_line0_local, p.field1_mod2)
        } else {
            (p.field0_line0_local, p.field0_mod2)
        };
        let mut carried_err = 0.0f64;
        let mut phi_s = 0.0f64;
        let mut freq_s = 0.0f64;
        let mut g_s = 0.0f64;

        for j in 0..n_lines {
            let n0_local = line0_local + (j as u32 * p.bb_per_line) as i32;
            let pred_err = if j == 0 { 0.0 } else { carried_err };

            let c = n0_local + round_away_zero(pred_err);
            let lo = (c - SYNC_SEARCH_HALF).max(SYNC_SEARCH_MIN);
            let hi = (c + SYNC_SEARCH_HALF).min(stream_len - SYNC_SEARCH_TAIL);
            let count = (hi - lo).max(0) as usize;

            for (k, slot) in cand.iter_mut().enumerate().take(count) {
                let idx = lo + k as i32;
                let d = y(idx - 2) - y(idx + 2);
                let d_prev = y(idx - 3) - y(idx + 1);
                let d_next = y(idx - 1) - y(idx + 3);
                let is_max = d >= SYNC_EDGE_MIN_IRE && d >= d_prev && d >= d_next;
                *slot = if is_max { d } else { -1.0 };
            }

            let mut meas: Option<(i32, f64)> = None;
            for _ in 0..SYNC_ATTEMPTS {
                let mut best: Option<(usize, f32)> = None;
                for (k, &d) in cand.iter().enumerate().take(count) {
                    if d >= SYNC_EDGE_MIN_IRE && best.is_none_or(|(_, bd)| d > bd) {
                        best = Some((k, d));
                    }
                }
                let Some((best_k, _)) = best else {
                    break;
                };
                cand[best_k] = -1.0;

                let i = lo + best_k as i32;
                // summed in f32 in order, as the host decoder sums them
                let mut tip_sum = 0.0f32;
                for t in SYNC_TIP_START..SYNC_TIP_START + SYNC_TIP_LEN {
                    tip_sum += y(i + t);
                }
                let tip32 = tip_sum / SYNC_TIP_LEN as f32;
                let sync32 = p.sync_ire as f32;
                if !(sync32 - SYNC_TIP_TOLERANCE_IRE..=sync32 + SYNC_TIP_TOLERANCE_IRE).contains(&tip32) {
                    continue;
                }
                let rest_from = SYNC_TIP_START + SYNC_TIP_LEN;
                let mut rest_sum = 0.0f32;
                for t in rest_from..rest_from + SYNC_TIP_REST {
                    rest_sum += y(i + t);
                }
                if rest_sum / (SYNC_TIP_REST as f32) < tip32 + SYNC_TIP_FLATNESS * sync32 {
                    continue;
                }
                let tip = f64::from(tip32);
                let mid = tip - 0.5 * p.sync_ire;
                if f64::from(y(i - SYNC_CROSS_HALF)) < mid + SYNC_PRE_MARGIN_IRE {
                    continue;
                }
                let crosses =
                    |q: i32| f64::from(y(q)) >= mid && f64::from(y(q + 1)) < mid;
                let mut jj = i - SYNC_CROSS_HALF;
                while jj < i + SYNC_CROSS_HALF && !crosses(jj) {
                    jj += 1;
                }
                if !crosses(jj) {
                    continue;
                }
                let mut low_cnt = 0u32;
                for k in 1..=SYNC_WIDTH_LEN {
                    if f64::from(y(jj + k)) < mid + SYNC_WIDTH_MARGIN_IRE {
                        low_cnt += 1;
                    }
                }
                if low_cnt < SYNC_WIDTH_MIN_LOW {
                    continue;
                }
                let s0 = f64::from(y(jj));
                let s1 = f64::from(y(jj + 1));
                meas = Some((jj, (s0 - mid) / (s0 - s1)));
                break;
            }

            let mut err_s_est = pred_err;
            let mut s_blank_ref_err = pred_err;
            if let Some((meas_idx, meas_frac)) = meas {
                let meas_err = f64::from(meas_idx - n0_local) + meas_frac;
                err_s_est = if j == 0 {
                    meas_err
                } else {
                    pred_err + (meas_err - pred_err) * p.afc_alpha
                };
                s_blank_ref_err = meas_err;
            }
            carried_err = err_s_est;

            let mut off = 0.0f64;
            if p.clamp_en != 0 {
                let b0 = n0_local + round_away_zero(s_blank_ref_err + CLAMP_OFFSET);
                if b0 >= 0 && b0 + CLAMP_LEN < stream_len {
                    let mut sum_bp = 0.0f64;
                    for k in 0..CLAMP_LEN {
                        sum_bp += f64::from(y(b0 + k));
                    }
                    off = sum_bp / f64::from(CLAMP_LEN);
                }
            }

            let b0_cstart = (n0_local - p.cstart_offset_from_bb0)
                + round_away_zero(
                    s_blank_ref_err + f64::from(p.burst_measure_start) + p.chroma_delay,
                );
            let max_cidx = p.clen as i32 - 1;
            let mut br_sum = 0.0f64;
            let mut bi_sum = 0.0f64;
            for i in 0..p.burst_measure_len as i32 {
                let cidx = (b0_cstart + i).clamp(0, max_cidx) as usize;
                br_sum += f64::from(cre[cidx]);
                bi_sum += f64::from(cim[cidx]);
            }
            let b_len = f64::from(p.burst_measure_len);
            let br = br_sum / b_len;
            let bi = bi_sum / b_len;
            let bmag = (br * br + bi * bi).sqrt();
            let b_ang = if br == 0.0 && bi == 0.0 { 0.0 } else { bi.atan2(br) };

            let is_v_sw = ((field_mod2 + j as u32) & 1) == 1;
            let ref_ang = if p.is_pal_std != 0 {
                if is_v_sw {
                    -PAL_BURST_ANGLE * PI
                } else {
                    PAL_BURST_ANGLE * PI
                }
            } else {
                PI
            };
            let phi_meas = b_ang - ref_ang;
            let killed = bmag < p.kill_thresh_abs;
            // the ACC stops at its amplifier's largest gain, as the host decoder
            let g = (p.burst_nominal / bmag.max(BURST_MAG_FLOOR)).ln().min(p.acc_max_gain.ln());

            if j == 0 {
                // no burst on the field's first line: the loop starts at its reference phase, as the host decoder
                phi_s = if killed { 0.0 } else { wrap_pi(phi_meas) };
                freq_s = 0.0;
                g_s = g;
            } else {
                if p.chroma_pll_en != 0 {
                    if !killed {
                        let err = wrap_pi(wrap_pi(phi_meas) - phi_s);
                        freq_s += err * p.pll_ki;
                        phi_s = wrap_pi(phi_s + freq_s + err * p.pll_kp);
                    } else {
                        phi_s = wrap_pi(phi_s + freq_s);
                    }
                } else if !killed {
                    // the APC holds its phase through a burst dropout, as the host decoder
                    let err = wrap_pi(wrap_pi(phi_meas) - phi_s);
                    phi_s += err * p.apc_alpha;
                }
                g_s += (g - g_s) * p.acc_alpha;
            }

            let gain = g_s.exp().min(p.acc_max_gain);
            let scale = gain * p.scale_const;
            let (sr, cr) = (-phi_s).sin_cos();

            let mut e_floor = err_s_est.floor();
            let mut frac = err_s_est - e_floor;
            if frac >= 1.0 {
                e_floor += 1.0;
                frac -= 1.0;
            } else if frac < 0.0 {
                e_floor -= 1.0;
                frac += 1.0;
            }
            let frac = frac.clamp(0.0, FRAC_MAX_F64);
            let int_off = e_floor as i32;

            out[field * n_lines + j] = LineStateF64 {
                s_est_int: n0_local + int_off,
                s_cstart_int: (n0_local - p.cstart_offset_from_bb0) + int_off,
                killed: u32::from(killed),
                _pad0: 0,
                s_est_frac: frac,
                off,
                cr,
                sr,
                scale,
                _pad1: 0.0,
            };
        }
    }
    out
}

/// Copies three f32 device buffers into one staging buffer (grown on demand and kept in
/// `staging`), waits once, and runs `work` on the mapped samples without copying them.
fn with_three_f32<T>(
    gpu: &Gpu,
    staging: &Mutex<Option<wgpu::Buffer>>,
    srcs: [(&wgpu::Buffer, usize); 3],
    work: impl FnOnce(&[f32], &[f32], &[f32]) -> T,
) -> Result<T, GpuError> {
    let total: u64 = srcs.iter().map(|&(_, n)| (n as u64) * F32_BYTES).sum();
    let mut guard = staging
        .lock()
        .map_err(|_| GpuError::InvalidInput("line lock staging poisoned".into()))?;
    if guard.as_ref().is_none_or(|b| b.size() < total) {
        *guard = Some(gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("decode_lock_staging"),
            size: total.max(F32_BYTES),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
    }
    let buf = guard.as_ref().expect("staging allocated above");

    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("decode_lock_download"),
        });
    let mut dst = 0u64;
    for &(src, n) in &srcs {
        let bytes = (n as u64) * F32_BYTES;
        if bytes > 0 {
            encoder.copy_buffer_to_buffer(src, 0, buf, dst, bytes);
        }
        dst += bytes;
    }
    let index = gpu.queue().submit(Some(encoder.finish()));

    let (tx, rx) = std::sync::mpsc::channel();
    buf.slice(..total.max(F32_BYTES))
        .map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
    gpu.device()
        .poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: None,
        })
        .map_err(|e| GpuError::InvalidInput(format!("device poll failed: {e:?}")))?;
    rx.recv()
        .map_err(|e| GpuError::InvalidInput(format!("line lock map dropped: {e}")))?
        .map_err(|e| GpuError::InvalidInput(format!("line lock map failed: {e:?}")))?;

    let out = {
        let view = buf
            .slice(..total.max(F32_BYTES))
            .get_mapped_range()
            .map_err(|e| GpuError::InvalidInput(format!("line lock range failed: {e:?}")))?;
        let all: &[f32] = bytemuck::cast_slice(&view[..total as usize]);
        let (n0, n1) = (srcs[0].1, srcs[1].1);
        work(&all[..n0], &all[n0..n0 + n1], &all[n0 + n1..])
    };
    buf.unmap();
    Ok(out)
}

/// GPU continuous-baseband television decoder and optional composite Y/C separator.
pub struct DecodeKernel {
    config: DecodeConfig,
    use_f64: bool,
    layout: StandardLayout,
    chroma_lpf: IirCascade,
    carrier_table: wgpu::Buffer,
    line_rot: [[f32; 4]; PARITY_COUNT * LINE_ROT_SLOTS],
    blank_y: wgpu::Buffer,
    burst_cu: wgpu::Buffer,
    burst_cv: wgpu::Buffer,
    comp_bp_taps: wgpu::Buffer,
    comp_lpf_taps: wgpu::Buffer,
    comp_bp_len: usize,
    comp_lpf_i_len: usize,
    comp_lpf_q_len: usize,
    init_planes: StagePipeline,
    demod_chroma: StagePipeline,
    line_sync_and_lock: StagePipeline,
    resample_and_luma: StagePipeline,
    chroma_comb_tv: StagePipeline,
    composite_modulate: StagePipeline,
    composite_sep_demod: StagePipeline,
}

impl DecodeKernel {
    /// Builds filter cascades, lookup tables, and compute pipelines once for `cfg`.
    pub fn new(gpu: &Gpu, cfg: DecodeConfig) -> Result<Self, GpuError> {
        validate_config(&cfg)?;
        let layout = StandardLayout::for_standard(cfg.standard);

        let chroma_lpf = IirCascade::new(
            gpu,
            &butter_lp(CHROMA_LPF_ORDER, cfg.chroma_lpf_hz, layout.fs_bb),
        )?;

        let mut carrier_data = Vec::with_capacity(layout.bb_per_line * 2);
        for col in 0..layout.bb_per_line {
            let th = TAU * layout.cu_whole_cycles * (col as f64) / (layout.bb_per_line as f64);
            carrier_data.push(th.cos() as f32);
            carrier_data.push(th.sin() as f32);
        }
        let carrier_table = gpu.device().create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("decode_carrier_table"),
            contents: bytemuck::cast_slice(&carrier_data),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let mut line_rot = [[0.0f32; 4]; PARITY_COUNT * LINE_ROT_SLOTS];
        for parity in 0..PARITY_COUNT {
            for l in 0..LINE_ROT_SLOTS {
                let (rc, rs) = match cfg.standard {
                    VideoStandard::Ntsc => ntsc::record::line_rotation(parity, l as i64),
                    VideoStandard::Pal => pal::record::line_rotation(parity, l as i64),
                };
                line_rot[parity * LINE_ROT_SLOTS + l] = [rc, rs, 0.0, 0.0];
            }
        }

        let (blank_y_vec, burst_cu_vec, burst_cv_vec) = match cfg.standard {
            VideoStandard::Ntsc => {
                let mut bb = ntsc::video::Baseband::blank();
                ntsc::video::write_standard_burst(&mut bb);
                (bb.y, bb.cu, bb.cv)
            }
            VideoStandard::Pal => {
                let mut bb = pal::video::Baseband::blank();
                pal::video::write_standard_burst(&mut bb);
                (bb.y, bb.cu, bb.cv)
            }
        };
        let blank_y = gpu.upload_f32(&blank_y_vec, "decode_blank_y");
        let burst_cu = gpu.upload_f32(&burst_cu_vec, "decode_burst_cu");
        let burst_cv = gpu.upload_f32(&burst_cv_vec, "decode_burst_cv");

        let comp_is_pal = cfg.standard == VideoStandard::Pal || cfg.tv == ColourTv::Pal;
        let (bp_taps, lpf_i_taps, lpf_q_taps) = if comp_is_pal {
            let bp = build_pal_bandpass(layout.fs_bb);
            let lpf = kaiser_lowpass(
                COMPOSITE_LPF_PASS_HZ,
                COMPOSITE_LPF_TRANS_HZ,
                COMPOSITE_LPF_ATTEN_DB,
                layout.fs_bb,
            );
            (bp, lpf.clone(), lpf)
        } else {
            let bp = NTSC_CHROMA_BANDPASS.to_vec();
            let lpf_i = kaiser_lowpass(
                COMPOSITE_LPF_PASS_HZ,
                COMPOSITE_LPF_TRANS_HZ,
                COMPOSITE_LPF_ATTEN_DB,
                layout.fs_bb,
            );
            let lpf_q = kaiser_lowpass(
                COMPOSITE_LPF_Q_PASS_HZ,
                COMPOSITE_LPF_TRANS_HZ,
                COMPOSITE_LPF_ATTEN_DB,
                layout.fs_bb,
            );
            (bp, lpf_i, lpf_q)
        };
        let comp_bp_len = bp_taps.len();
        let comp_lpf_i_len = lpf_i_taps.len();
        let comp_lpf_q_len = lpf_q_taps.len();
        let mut combined_lpf = Vec::with_capacity(comp_lpf_i_len + comp_lpf_q_len);
        combined_lpf.extend_from_slice(&lpf_i_taps);
        combined_lpf.extend_from_slice(&lpf_q_taps);
        let comp_bp_taps = gpu.upload_f32(&bp_taps, "decode_comp_bp_taps");
        let comp_lpf_taps = gpu.upload_f32(&combined_lpf, "decode_comp_lpf_taps");

        let use_f64 = gpu.has_shader_f64();
        let shader_src = if use_f64 {
            Cow::Owned(crate::math_f64::with_math_f64(SHADER_F64_SRC))
        } else {
            Cow::Borrowed(SHADER_SRC)
        };
        let device = gpu.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(if use_f64 {
                "decode_baseband_f64"
            } else {
                "decode_baseband"
            }),
            source: wgpu::ShaderSource::Wgsl(shader_src),
        });

        let u_decode = uniform_entry(0);
        let u_comp = uniform_entry(10);

        let init_planes = StagePipeline::new(
            device,
            &shader,
            "init_planes",
            &[
                u_decode,
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        );

        let demod_chroma = StagePipeline::new(
            device,
            &shader,
            "demod_chroma",
            &[
                u_decode,
                storage_entry(1, true),
                storage_entry(4, true),
                storage_entry(6, false),
                storage_entry(7, false),
            ],
        );

        let line_sync_and_lock = StagePipeline::new(
            device,
            &shader,
            "line_sync_and_lock",
            &[
                u_decode,
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(11, false),
            ],
        );

        let resample_and_luma = StagePipeline::new(
            device,
            &shader,
            "resample_and_luma",
            &[
                u_decode,
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(5, true),
                storage_entry(6, false),
                storage_entry(9, false),
                storage_entry(12, true),
            ],
        );

        let chroma_comb_tv = StagePipeline::new(
            device,
            &shader,
            "chroma_comb_tv",
            &[
                u_decode,
                storage_entry(4, true),
                storage_entry(6, false),
                storage_entry(7, false),
            ],
        );

        let composite_modulate = StagePipeline::new(
            device,
            &shader,
            "composite_modulate",
            &[
                u_comp,
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(6, false),
            ],
        );

        let composite_sep_demod = StagePipeline::new(
            device,
            &shader,
            "composite_sep_demod",
            &[
                u_comp,
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        );

        Ok(Self {
            config: cfg,
            use_f64,
            layout,
            chroma_lpf,
            carrier_table,
            line_rot,
            blank_y,
            burst_cu,
            burst_cv,
            comp_bp_taps,
            comp_lpf_taps,
            comp_bp_len,
            comp_lpf_i_len,
            comp_lpf_q_len,
            init_planes,
            demod_chroma,
            line_sync_and_lock,
            resample_and_luma,
            chroma_comb_tv,
            composite_modulate,
            composite_sep_demod,
        })
    }

    /// Returns the configuration this kernel was compiled with.
    pub fn config(&self) -> &DecodeConfig {
        &self.config
    }

    /// Takes other interference settings (the lanes of the outside world, say) for the frames that follow. Nothing
    /// compiled depends on them: the video stages read them as uniforms and host-evaluated terms.
    pub fn set_interference(&mut self, interference: InterferenceParams) {
        self.config.interference = interference;
    }

    /// Reports whether this kernel executes its stage logic in native `f64` (`SHADER_F64`).
    pub fn uses_shader_f64(&self) -> bool {
        self.use_f64
    }

    /// Encodes baseband decoding using a temporary workspace without waiting on the device.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        stream_luma: &wgpu::Buffer,
        stream_cunder: &wgpu::Buffer,
        stream_len: usize,
        bb0: i64,
        frame_k: i64,
        out_y: &wgpu::Buffer,
        out_cu: &wgpu::Buffer,
        out_cv: &wgpu::Buffer,
    ) -> Result<(), GpuError> {
        let ws = DecodeWorkspace::new(gpu, self.config.standard)?;
        self.encode_with_workspace(
            gpu,
            encoder,
            &ws,
            stream_luma,
            stream_cunder,
            stream_len,
            bb0,
            frame_k,
            out_y,
            out_cu,
            out_cv,
        )
    }

    /// Encodes baseband decoding (and optional composite Y/C separation) into `encoder` using `ws`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_workspace(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: &DecodeWorkspace,
        stream_luma: &wgpu::Buffer,
        stream_cunder: &wgpu::Buffer,
        stream_len: usize,
        bb0: i64,
        frame_k: i64,
        out_y: &wgpu::Buffer,
        out_cu: &wgpu::Buffer,
        out_cv: &wgpu::Buffer,
    ) -> Result<(), GpuError> {
        self.encode_part(
            gpu,
            encoder,
            ws,
            stream_luma,
            stream_cunder,
            stream_len,
            bb0,
            frame_k,
            out_y,
            out_cu,
            out_cv,
            DecodePart::All,
        )
    }

    /// Encodes the passes ahead of the line lock: plane set-up and chroma demodulation.
    /// Follow with [`Self::lock_lines_on_host`] and [`Self::encode_after_lock`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_before_lock(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: &DecodeWorkspace,
        stream_luma: &wgpu::Buffer,
        stream_cunder: &wgpu::Buffer,
        stream_len: usize,
        bb0: i64,
        frame_k: i64,
        out_y: &wgpu::Buffer,
        out_cu: &wgpu::Buffer,
        out_cv: &wgpu::Buffer,
    ) -> Result<(), GpuError> {
        self.encode_part(
            gpu,
            encoder,
            ws,
            stream_luma,
            stream_cunder,
            stream_len,
            bb0,
            frame_k,
            out_y,
            out_cu,
            out_cv,
            DecodePart::BeforeLock,
        )
    }

    /// Encodes the passes behind the line lock: resampling, comb, colour decoder and the
    /// optional composite path. The workspace line states must already be written.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_after_lock(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: &DecodeWorkspace,
        stream_luma: &wgpu::Buffer,
        stream_cunder: &wgpu::Buffer,
        stream_len: usize,
        bb0: i64,
        frame_k: i64,
        out_y: &wgpu::Buffer,
        out_cu: &wgpu::Buffer,
        out_cv: &wgpu::Buffer,
    ) -> Result<(), GpuError> {
        self.encode_part(
            gpu,
            encoder,
            ws,
            stream_luma,
            stream_cunder,
            stream_len,
            bb0,
            frame_k,
            out_y,
            out_cu,
            out_cv,
            DecodePart::AfterLock,
        )
    }

    /// Runs the sync separator, AFC, back-porch clamp, burst lock and ACC on the host and
    /// writes the per-line states into the workspace.
    ///
    /// Each line depends on the one before it, so the device can only walk the lines on a
    /// single lane, which is slow there and fast here. The work submitted by
    /// [`Self::encode_before_lock`] must be on the queue before this is called; the call
    /// waits for it. The arithmetic is IEEE double throughout.
    pub fn lock_lines_on_host(
        &self,
        gpu: &Gpu,
        ws: &DecodeWorkspace,
        stream_luma: &wgpu::Buffer,
        stream_len: usize,
        bb0: i64,
        frame_k: i64,
    ) -> Result<(), GpuError> {
        let p = self.prepare_decode_params(bb0, frame_k, stream_len);
        let clen = self.layout.clen();
        let states = with_three_f32(
            gpu,
            &ws.lock_staging,
            [(stream_luma, stream_len), (&ws.cre, clen), (&ws.cim, clen)],
            |luma, cre, cim| {
                crate::profile::charge("5b.1 line lock: read-back");
                lock_lines(&p, luma, cre, cim)
            },
        )?;
        crate::profile::charge("5b.2 line lock: host arithmetic");
        if video_lanes_move(&self.config.interference) {
            let terms = self.outside_terms_at(bb0, &states);
            gpu.queue()
                .write_buffer(&ws.outside_terms, 0, bytemuck::cast_slice(&terms));
            crate::profile::charge("5b.3 line lock: outside terms");
        }
        if self.use_f64 {
            gpu.queue()
                .write_buffer(&ws.line_states, 0, bytemuck::cast_slice(&states));
        } else {
            let single: Vec<LineState> = states.iter().map(LineState::from_f64).collect();
            gpu.queue()
                .write_buffer(&ws.line_states, 0, bytemuck::cast_slice(&single));
        }
        Ok(())
    }

    /// What the outside world adds to every pixel of the locked lines, `[gain, offset]` per pixel in line order: the core's
    /// own `video_line_terms` at the position each line locked to, so a lane is read at the time of each pixel as the host
    /// decoder reads it.
    fn outside_terms_at(&self, bb0: i64, states: &[LineStateF64]) -> Vec<[f32; 2]> {
        let w = self.layout.active_w;
        let itf = &self.config.interference;
        let standard = self.config.standard;
        let active_start = self.layout.active_start as f64;
        let mut terms = vec![[0.0f32; 2]; states.len() * w];
        if w == 0 || states.is_empty() {
            return terms;
        }
        // Each line's terms depend on that line alone, so groups of lines share the cores.
        let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
        let lines_per_thread = states.len().div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            for (group, out) in states.chunks(lines_per_thread).zip(terms.chunks_mut(lines_per_thread * w)) {
                scope.spawn(move || {
                    let mut gain = vec![0.0f32; w];
                    let mut add = vec![0.0f32; w];
                    for (st, line) in group.iter().zip(out.chunks_mut(w)) {
                        let base = (bb0 + i64::from(st.s_est_int)) as f64 + st.s_est_frac + active_start;
                        match standard {
                            VideoStandard::Ntsc => {
                                ntsc::interference::video_line_terms(itf, base, &mut gain, &mut add)
                            }
                            VideoStandard::Pal => {
                                pal::interference::video_line_terms(itf, base, &mut gain, &mut add)
                            }
                        }
                        for (px, (g, a)) in line.iter_mut().zip(gain.iter().zip(&add)) {
                            *px = [*g, *a];
                        }
                    }
                });
            }
        });
        terms
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_part(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: &DecodeWorkspace,
        stream_luma: &wgpu::Buffer,
        stream_cunder: &wgpu::Buffer,
        stream_len: usize,
        bb0: i64,
        frame_k: i64,
        out_y: &wgpu::Buffer,
        out_cu: &wgpu::Buffer,
        out_cv: &wgpu::Buffer,
        part: DecodePart,
    ) -> Result<(), GpuError> {
        if ws.standard != self.config.standard {
            return Err(GpuError::InvalidInput(format!(
                "workspace standard {:?} does not match kernel standard {:?}",
                ws.standard, self.config.standard
            )));
        }
        let min_line_state_bytes = (self.layout.active_h as u64)
            * if self.use_f64 {
                LINE_STATE_F64_BYTES
            } else {
                LINE_STATE_BYTES
            };
        if ws.line_states.size() < min_line_state_bytes {
            return Err(GpuError::InvalidInput(format!(
                "workspace line_states buffer ({}) is smaller than required {min_line_state_bytes} bytes",
                ws.line_states.size()
            )));
        }
        if stream_len > i32::MAX as usize {
            return Err(GpuError::TooLarge {
                what: "stream_len",
                len: stream_len,
                max: i32::MAX as usize,
            });
        }
        let stream_bytes = (stream_len as u64) * F32_BYTES;
        if stream_luma.size() < stream_bytes || stream_cunder.size() < stream_bytes {
            return Err(GpuError::InvalidInput(format!(
                "stream buffers too small for {stream_len} samples (need {stream_bytes} bytes)"
            )));
        }
        let frame_bytes = (self.layout.frame_bb as u64) * F32_BYTES;
        if out_y.size() < frame_bytes || out_cu.size() < frame_bytes || out_cv.size() < frame_bytes
        {
            return Err(GpuError::InvalidInput(format!(
                "output buffers too small for {} samples (need {frame_bytes} bytes)",
                self.layout.frame_bb
            )));
        }
        if out_y == out_cu
            || out_y == out_cv
            || out_cu == out_cv
            || out_y == stream_luma
            || out_y == stream_cunder
            || out_cu == stream_luma
            || out_cu == stream_cunder
            || out_cv == stream_luma
            || out_cv == stream_cunder
        {
            return Err(GpuError::InvalidInput(
                "output buffers must be distinct from each other and from input streams".into(),
            ));
        }

        let frame0 = frame_k
            .checked_mul(self.layout.frame_bb as i64)
            .ok_or_else(|| GpuError::InvalidInput("frame_k overflow".into()))?;
        let cs = frame0 + CHROMA_START_LINE * (self.layout.bb_per_line as i64);
        let ce = frame0 + (self.layout.lines as i64) * (self.layout.bb_per_line as i64);
        let stream_end = bb0 + stream_len as i64;
        if bb0 > cs - STREAM_LEAD_MARGIN || stream_end < ce {
            return Err(GpuError::InvalidInput(format!(
                "stream view [{bb0}..{stream_end}) does not cover frame {frame_k} (need <= {} and >= {ce})",
                cs - STREAM_LEAD_MARGIN
            )));
        }

        if part == DecodePart::All && video_lanes_move(&self.config.interference) {
            return Err(GpuError::InvalidInput(
                "lanes on the outside world move the video stages, which need the host line lock \
                 (encode_before_lock, lock_lines_on_host, encode_after_lock)"
                    .into(),
            ));
        }

        let prepared_decode = self.prepare_decode_params(bb0, frame_k, stream_len);
        let decode_uniforms_f64;
        let decode_uniforms_f32;
        let decode_u_bytes: &[u8] = if self.use_f64 {
            decode_uniforms_f64 = prepared_decode.to_f64(self.line_rot);
            bytemuck::bytes_of(&decode_uniforms_f64)
        } else {
            decode_uniforms_f32 = prepared_decode.to_f32(self.line_rot);
            bytemuck::bytes_of(&decode_uniforms_f32)
        };
        let device = gpu.device();
        let decode_u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("decode_uniforms"),
            contents: decode_u_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let clen = self.layout.clen();
        let active_px = self.layout.active_h * self.layout.active_w;

        if part != DecodePart::AfterLock {
        // 0. Initialize output planes with sync structure and standard colour burst.
        self.init_planes.dispatch(
            device,
            encoder,
            "decode_init_planes",
            self.layout.frame_bb.div_ceil(WG_1D) as u32,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: decode_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.blank_y.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.burst_cu.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.burst_cv.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_y.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: out_cu.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: out_cv.as_entire_binding(),
                },
            ],
        );

        // 1. Demodulate colour-under carrier and low-pass filter both components.
        self.demod_chroma.dispatch(
            device,
            encoder,
            "decode_demod_chroma",
            clen.div_ceil(WG_1D) as u32,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: decode_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: stream_cunder.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.carrier_table.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: ws.demod_re.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: ws.demod_im.as_entire_binding(),
                },
            ],
        );

        self.chroma_lpf.encode_with_workspace(
            gpu,
            encoder,
            &ws.demod_re,
            &ws.cre,
            clen,
            Initial::Zero,
            &ws.iir_ws,
        )?;
        self.chroma_lpf.encode_with_workspace(
            gpu,
            encoder,
            &ws.demod_im,
            &ws.cim,
            clen,
            Initial::Zero,
            &ws.iir_ws,
        )?;

        crate::profile::mark(gpu, encoder, "5a decode: chroma demod+lpf");
        }
        if part == DecodePart::BeforeLock {
            return Ok(());
        }
        if part == DecodePart::All {
        // 2. Per-field sync separator, AFC, back-porch clamp, burst APC/PLL, and ACC.
        self.line_sync_and_lock.dispatch(
            device,
            encoder,
            "decode_line_sync_and_lock",
            2,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: decode_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: stream_luma.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ws.cre.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ws.cim.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: ws.line_states.as_entire_binding(),
                },
            ],
        );

        crate::profile::mark(gpu, encoder, "5b decode: line sync/lock");
        }
        // 3a. Active-line Catmull-Rom resampling (plus video interference) into out_y and chroma_raw.
        self.resample_and_luma.dispatch(
            device,
            encoder,
            "decode_resample_and_luma",
            active_px.div_ceil(WG_1D) as u32,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: decode_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: stream_luma.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ws.cre.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ws.cim.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ws.line_states.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_y.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: ws.chroma_raw.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: ws.outside_terms.as_entire_binding(),
                },
            ],
        );

        crate::profile::mark(gpu, encoder, "5c decode: resample+luma");
        // 3b. Deck comb, PAL-60 switch, and TV colour decoder into out_cu and out_cv.
        self.chroma_comb_tv.dispatch(
            device,
            encoder,
            "decode_chroma_comb_tv",
            active_px.div_ceil(WG_1D) as u32,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: decode_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ws.chroma_raw.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_cu.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: out_cv.as_entire_binding(),
                },
            ],
        );

        crate::profile::mark(gpu, encoder, "5d decode: chroma comb/tv");
        // 4. Optional composite modulation and Y/C separation.
        if self.config.composite_enabled {
            let prepared_comp = self.prepare_composite_params(frame_k);
            let comp_uniforms_f64;
            let comp_uniforms_f32;
            let comp_u_bytes: &[u8] = if self.use_f64 {
                comp_uniforms_f64 = prepared_comp.to_f64();
                bytemuck::bytes_of(&comp_uniforms_f64)
            } else {
                comp_uniforms_f32 = prepared_comp.to_f32();
                bytemuck::bytes_of(&comp_uniforms_f32)
            };
            let comp_u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("decode_comp_uniforms"),
                contents: comp_u_bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let comp_samples = self.layout.active_h * self.layout.bb_per_line;
            self.composite_modulate.dispatch(
                device,
                encoder,
                "decode_composite_modulate",
                comp_samples.div_ceil(WG_1D) as u32,
                &[
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: comp_u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: out_y.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out_cu.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out_cv.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: ws.comp_buf.as_entire_binding(),
                    },
                ],
            );

            self.composite_sep_demod.dispatch(
                device,
                encoder,
                "decode_composite_sep_demod",
                self.layout.active_h as u32,
                &[
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: comp_u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: ws.comp_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.comp_bp_taps.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.comp_lpf_taps.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: out_y.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: out_cu.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: out_cv.as_entire_binding(),
                    },
                ],
            );
        }

        Ok(())
    }

    /// Uploads `view`, runs GPU decoding for frame `frame_k`, and returns an NTSC `Baseband`.
    pub fn run_ntsc(
        &self,
        gpu: &Gpu,
        frame_k: i64,
        view: &ntsc::decode::StreamView<'_>,
    ) -> Result<ntsc::video::Baseband, GpuError> {
        if self.config.standard != VideoStandard::Ntsc {
            return Err(GpuError::InvalidInput(
                "DecodeKernel configured for PAL cannot decode an NTSC StreamView".into(),
            ));
        }
        let (y, cu, cv) = self.run_raw(gpu, frame_k, view.bb0, view.luma, view.cunder)?;
        Ok(ntsc::video::Baseband { y, cu, cv })
    }

    /// Uploads `view`, runs GPU decoding for frame `frame_k`, and returns a PAL `Baseband`.
    pub fn run_pal(
        &self,
        gpu: &Gpu,
        frame_k: i64,
        view: &pal::decode::StreamView<'_>,
    ) -> Result<pal::video::Baseband, GpuError> {
        if self.config.standard != VideoStandard::Pal {
            return Err(GpuError::InvalidInput(
                "DecodeKernel configured for NTSC cannot decode a PAL StreamView".into(),
            ));
        }
        let (y, cu, cv) = self.run_raw(gpu, frame_k, view.bb0, view.luma, view.cunder)?;
        Ok(pal::video::Baseband { y, cu, cv })
    }

    fn run_raw(
        &self,
        gpu: &Gpu,
        frame_k: i64,
        bb0: i64,
        luma: &[f32],
        cunder: &[f32],
    ) -> Result<RawPlanes, GpuError> {
        if luma.len() != cunder.len() {
            return Err(GpuError::InvalidInput(format!(
                "luma length ({}) != cunder length ({})",
                luma.len(),
                cunder.len()
            )));
        }
        let luma_buf = gpu.upload_f32(luma, "decode_stream_luma");
        let cunder_buf = gpu.upload_f32(cunder, "decode_stream_cunder");
        let out_y = gpu.storage_f32(self.layout.frame_bb, "decode_out_y");
        let out_cu = gpu.storage_f32(self.layout.frame_bb, "decode_out_cu");
        let out_cv = gpu.storage_f32(self.layout.frame_bb, "decode_out_cv");

        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("decode_run"),
            });
        self.encode(
            gpu,
            &mut encoder,
            &luma_buf,
            &cunder_buf,
            luma.len(),
            bb0,
            frame_k,
            &out_y,
            &out_cu,
            &out_cv,
        )?;
        gpu.queue().submit(Some(encoder.finish()));

        Ok((
            gpu.download_f32(&out_y, self.layout.frame_bb),
            gpu.download_f32(&out_cu, self.layout.frame_bb),
            gpu.download_f32(&out_cv, self.layout.frame_bb),
        ))
    }

    /// As [`Self::run_raw`], with the line lock on the host.
    #[cfg(test)]
    fn run_raw_host_lock(
        &self,
        gpu: &Gpu,
        frame_k: i64,
        bb0: i64,
        luma: &[f32],
        cunder: &[f32],
    ) -> Result<RawPlanes, GpuError> {
        let ws = DecodeWorkspace::new(gpu, self.config.standard)?;
        let luma_buf = gpu.upload_f32(luma, "decode_stream_luma");
        let cunder_buf = gpu.upload_f32(cunder, "decode_stream_cunder");
        let out_y = gpu.storage_f32(self.layout.frame_bb, "decode_out_y");
        let out_cu = gpu.storage_f32(self.layout.frame_bb, "decode_out_cu");
        let out_cv = gpu.storage_f32(self.layout.frame_bb, "decode_out_cv");
        let new_encoder = || {
            gpu.device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("decode_run_host_lock"),
                })
        };

        let mut encoder = new_encoder();
        self.encode_before_lock(
            gpu, &mut encoder, &ws, &luma_buf, &cunder_buf, luma.len(), bb0, frame_k, &out_y,
            &out_cu, &out_cv,
        )?;
        gpu.queue().submit(Some(encoder.finish()));
        self.lock_lines_on_host(gpu, &ws, &luma_buf, luma.len(), bb0, frame_k)?;
        let mut encoder = new_encoder();
        self.encode_after_lock(
            gpu, &mut encoder, &ws, &luma_buf, &cunder_buf, luma.len(), bb0, frame_k, &out_y,
            &out_cu, &out_cv,
        )?;
        gpu.queue().submit(Some(encoder.finish()));

        Ok((
            gpu.download_f32(&out_y, self.layout.frame_bb),
            gpu.download_f32(&out_cu, self.layout.frame_bb),
            gpu.download_f32(&out_cv, self.layout.frame_bb),
        ))
    }

    fn prepare_decode_params(
        &self,
        bb0: i64,
        frame_k: i64,
        stream_len: usize,
    ) -> PreparedDecodeParams {
        let cfg = &self.config;
        let l = &self.layout;
        let frame0 = frame_k * l.frame_bb as i64;
        let cs = frame0 + CHROMA_START_LINE * l.bb_per_line as i64;
        let cstart = cs - CHROMA_DEMOD_PAD;

        let g0_cstart = cstart * l.os as i64 + l.switch_lead_rf as i64;
        let field_idx0_mod2 = g0_cstart.div_euclid(l.field_rf as i64).rem_euclid(2) as u32;
        let g_rem_0 = g0_cstart.rem_euclid(l.field_rf as i64) as u32;
        let cstart_col0 = cstart.rem_euclid(l.bb_per_line as i64) as u32;
        let cstart_line0_mod8 = cstart
            .div_euclid(l.bb_per_line as i64)
            .rem_euclid(LINE_ROT_SLOTS as i64) as u32;

        let line0 = frame_k * l.lines as i64 + l.field_first_line[0] as i64;
        let line1 = frame_k * l.lines as i64 + l.field_first_line[1] as i64;
        let field0_line0_local = (line0 * l.bb_per_line as i64 - bb0) as i32;
        let field1_line0_local = (line1 * l.bb_per_line as i64 - bb0) as i32;
        let frame0_local = (frame0 - bb0) as i32;
        let cstart_rel = (cstart - bb0) as u32;

        // as the host decoder: a negative or NaN figure acts as 0
        let (omega_n, zeta) = (cfg.pll_omega_n.max(0.0), cfg.pll_zeta.max(0.0));
        let pll_kp = 2.0 * zeta * omega_n;
        let pll_ki = omega_n * omega_n;
        let scale_const = (l.burst_amp_ire as f64 * cfg.burst_boost) / cfg.burst_nominal.max(1e-12);
        let delay_floor = cfg.chroma_delay.floor();
        let delay_frac = cfg.chroma_delay - delay_floor;
        let (tv_rot_s, tv_rot_c) = cfg.tv_phase_deg.to_radians().sin_cos();

        let is_pal_std = u32::from(cfg.standard == VideoStandard::Pal);
        let tv_is_pal = u32::from(cfg.tv == ColourTv::Pal);
        let pal60_en = u32::from(cfg.standard != VideoStandard::Pal && cfg.tv == ColourTv::Pal);

        // Video-stage interference setup anchored at global RF sample frame0 * OS
        let itf = &cfg.interference;
        let outside_en = if video_lanes_move(itf) {
            OUTSIDE_HOST_TERMS
        } else {
            u32::from(itf.video_on())
        };
        let g_anchor = frame0 * l.os as i64;
        let t_anchor = g_anchor as f64 / l.fs_rf;

        let phone_on = u32::from(itf.phone_on());
        let phone_mode = match itf.phone.mode {
            PhoneMode::Off => 0,
            PhoneMode::Gsm => 1,
            PhoneMode::Gprs => 2,
            PhoneMode::Lte => 3,
        };
        let ph = &itf.phone;
        let shield = 10f64.powf(-itf.shielding_db / 20.0);
        let phone_k_field = (DIPOLE_POWER_FACTOR * ph.peak_power_w * ph.antenna_gain).sqrt() * shield;
        let phone_kd_factor = TAU * ph.freq_hz / C_LIGHT;
        let e_final = shielded_vpm(
            phone_field_vpm(ph.peak_power_w, ph.antenna_gain, ph.distance_m, ph.freq_hz),
            itf.shielding_db,
        );
        let phone_const_e2 = if phone_on != 0 {
            itf.coupling.video_ire_per_vpm2 * e_final * e_final
        } else {
            0.0
        };
        let t_rem_approach = itf.approach_s - t_anchor;
        let gsm_t0 = t_anchor.rem_euclid(GSM_FRAME_S);
        let gsm_slot_s = if ph.mode == PhoneMode::Gprs {
            2.0 * GSM_SLOT_S
        } else {
            GSM_SLOT_S
        };
        let lte_s0 = (t_anchor / LTE_SUBFRAME_S).floor() as i64;
        let lte_t0 = t_anchor - lte_s0 as f64 * LTE_SUBFRAME_S;
        let mut lte_mask = 0u64;
        if itf.phone.mode == PhoneMode::Lte && phone_on != 0 {
            for bit in 0..64u64 {
                let s = lte_s0 + (bit as i64 - 2);
                if hash_unit(itf.seed, STREAM_LTE, s as u64) < LTE_ON_PROBABILITY {
                    lte_mask |= 1u64 << bit;
                }
            }
        }

        let am_on = u32::from(itf.radio_on() && itf.radio.modulation == RadioMod::Am);
        let e_am = shielded_vpm(itf.radio.field_vpm, itf.shielding_db);
        let am_scale = itf.coupling.video_ire_per_vpm2 * e_am * e_am;
        let mut am_partial_phi0 = [0.0f64; PROGRAM_PARTIALS];
        let mut am_partial_amp = [0.0f64; PROGRAM_PARTIALS];
        let mut am_step_cycles = [0.0f64; PROGRAM_PARTIALS];
        if am_on != 0 {
            let parts = program_partials(itf.seed);
            for (k, &(f_k, amp_k, phi_k)) in parts.iter().enumerate() {
                am_partial_phi0[k] = (t_anchor * f_k + phi_k / TAU).rem_euclid(1.0);
                am_partial_amp[k] = amp_k;
                am_step_cycles[k] = f_k / l.fs_rf;
            }
        }

        let volts_per_ire = 1.0 / (l.white_ire - l.sync_ire) as f64;
        let ground_on = u32::from(itf.ground_on());
        let hum_ire = itf.mains.ground_loop_mv * 1.0e-3 * itf.coupling.ground_to_video / volts_per_ire;
        let mains_rms_norm = ((1.0 + MAINS_H3 * MAINS_H3 + MAINS_H5 * MAINS_H5) / 2.0).sqrt();
        let ground_add_scale = hum_ire * itf.coupling.clamp_residual / mains_rms_norm;
        let ground_gain_scale = itf.coupling.ground_gain_per_ire * hum_ire / mains_rms_norm;
        let mains_phi0 = (t_anchor * itf.mains.freq_hz + itf.mains.phase / TAU).rem_euclid(1.0);
        let mains_step = itf.mains.freq_hz / l.fs_rf;

        let dimmer_on = u32::from(itf.dimmer_on() && itf.mains.freq_hz > 0.0);
        let mut dimmer_scale = 0.0;
        let mut dimmer_k_frac = 0.0;
        let mut dimmer_k_base_mod2 = 0u32;
        let mut dimmer_two_freq = 0.0;
        let mut dimmer_two_freq_step = 0.0;
        let mut dimmer_inv_tau = 0.0;
        let mut dimmer_window_s = 0.0;
        if dimmer_on != 0 {
            let fraction = itf.mains.dimmer_angle_deg / HALF_CYCLE_DEG;
            let shift_s = itf.mains.phase / (TAU * itf.mains.freq_hz);
            let idx_anchor = (t_anchor + shift_s) * 2.0 * itf.mains.freq_hz - fraction;
            let k_base = idx_anchor.floor() as i64;
            dimmer_k_frac = idx_anchor - k_base as f64;
            dimmer_k_base_mod2 = k_base.rem_euclid(2) as u32;
            dimmer_two_freq = 2.0 * itf.mains.freq_hz;
            dimmer_two_freq_step = dimmer_two_freq / l.fs_rf;
            dimmer_scale = itf.coupling.dimmer_video_ire * itf.mains.dimmer_angle_deg.to_radians().sin();
            dimmer_inv_tau = 1.0 / itf.coupling.dimmer_ring_tau_s;
            dimmer_window_s = DIMMER_WINDOW_TAUS * itf.coupling.dimmer_ring_tau_s;
        }

        PreparedDecodeParams {
            clen: l.clen() as u32,
            cstart_rel,
            stream_len: stream_len as u32,
            bb_per_line: l.bb_per_line as u32,
            field_rf: l.field_rf as u32,
            g_rem_0,
            field_idx0_mod2,
            cstart_col0,
            cstart_line0_mod8,
            active_w: l.active_w as u32,
            active_start: l.active_start as u32,
            field_active_lines: l.field_active_lines as u32,
            field0_first_line: l.field_first_line[0] as u32,
            field1_first_line: l.field_first_line[1] as u32,
            field0_line0_local,
            field1_line0_local,
            frame0_local,
            cstart_offset_from_bb0: cstart_rel as i32,
            field0_mod2: line0.rem_euclid(2) as u32,
            field1_mod2: line1.rem_euclid(2) as u32,
            burst_measure_start: l.burst_measure_start as u32,
            burst_measure_len: l.burst_measure_len as u32,
            is_pal_std,
            tv_is_pal,
            clamp_en: u32::from(cfg.clamp),
            comb_en: u32::from(cfg.comb),
            comb_lines: l.comb_lines as u32,
            chroma_pll_en: u32::from(cfg.chroma_pll),
            delay_line_en: u32::from(cfg.delay_line),
            pal60_en,
            outside_en,
            frame_bb: l.frame_bb as u32,
            phone_on,
            phone_mode,
            am_on,
            ground_on,
            dimmer_on,
            lte_mask_lo: lte_mask as u32,
            lte_mask_hi: (lte_mask >> 32) as u32,
            chroma_delay_int: delay_floor as i32,
            dimmer_k_base_mod2,
            sync_ire: l.sync_ire as f64,
            afc_alpha: cfg.afc_alpha,
            apc_alpha: cfg.apc_alpha,
            acc_alpha: cfg.acc_alpha,
            pll_kp,
            pll_ki,
            acc_max_gain: cfg.acc_max_gain,
            kill_thresh_abs: cfg.kill_threshold * cfg.burst_nominal,
            burst_nominal: cfg.burst_nominal,
            scale_const,
            chroma_delay: cfg.chroma_delay,
            chroma_delay_frac: delay_frac,
            tv_rot_c,
            tv_rot_s,
            inv_fs_rf: 1.0 / l.fs_rf,
            approach_s: itf.approach_s,
            t_rem_approach,
            phone_const_e2,
            phone_k_field,
            phone_dist_m: ph.distance_m,
            phone_kd_factor,
            phone_ire_scale: itf.coupling.video_ire_per_vpm2,
            phone_mean_env: phone_mean_envelope(ph.mode),
            gsm_t0,
            gsm_frame_s: GSM_FRAME_S,
            gsm_slot_s,
            lte_t0,
            am_scale,
            am_depth: itf.radio.depth,
            ground_add_scale,
            ground_gain_scale,
            mains_phi0,
            mains_step,
            dimmer_scale,
            dimmer_k_frac,
            dimmer_two_freq,
            dimmer_two_freq_step,
            dimmer_inv_tau,
            dimmer_window_s,
            dimmer_ring_hz: itf.coupling.dimmer_ring_hz,
            am_partial_phi0,
            am_partial_amp,
            am_step_cycles,
        }
    }

    fn prepare_composite_params(&self, frame_k: i64) -> PreparedCompositeParams {
        let cfg = &self.config;
        let l = &self.layout;
        let is_pal = cfg.standard == VideoStandard::Pal || cfg.tv == ColourTv::Pal;
        let comb_step = if is_pal { 2 } else { 1 };
        let (iq_sin, iq_cos) = IQ_ANGLE_DEG.to_radians().sin_cos();

        let pal_step = pal::consts::FSC / l.fs_bb;
        let n_frame = frame_k * (l.lines as i64) * (l.bb_per_line as i64);
        let pal_phi0 = ((n_frame as f64) * pal_step).rem_euclid(1.0);

        PreparedCompositeParams {
            active_h: l.active_h as u32,
            bb_per_line: l.bb_per_line as u32,
            active_start: l.active_start as u32,
            active_w: l.active_w as u32,
            field_active_lines: l.field_active_lines as u32,
            field0_first_line: l.field_first_line[0] as u32,
            field1_first_line: l.field_first_line[1] as u32,
            is_pal: u32::from(is_pal),
            decoder: cfg.composite_decoder.as_u32(),
            comb_step,
            ntsc_frame_mod2: frame_k.rem_euclid(2) as u32,
            frame_line0_mod2: (frame_k * l.lines as i64).rem_euclid(2) as u32,
            bp_len: self.comp_bp_len as u32,
            bp_half: (self.comp_bp_len / 2) as u32,
            lpf_i_len: self.comp_lpf_i_len as u32,
            lpf_i_half: (self.comp_lpf_i_len / 2) as u32,
            lpf_q_len: self.comp_lpf_q_len as u32,
            lpf_q_half: (self.comp_lpf_q_len / 2) as u32,
            iq_sin,
            iq_cos,
            pal_phi0,
            pal_step,
        }
    }
}

struct PreparedDecodeParams {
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
    am_partial_phi0: [f64; PROGRAM_PARTIALS],
    am_partial_amp: [f64; PROGRAM_PARTIALS],
    am_step_cycles: [f64; PROGRAM_PARTIALS],
}

impl PreparedDecodeParams {
    fn to_f32(&self, line_rot: [[f32; 4]; PARITY_COUNT * LINE_ROT_SLOTS]) -> DecodeUniforms {
        let pi_df = split_df32(PI);
        let two_pi_df = split_df32(TAU);
        let inv_fs_rf = split_df32(self.inv_fs_rf);
        let t_rem_approach = split_df32(self.t_rem_approach);
        let gsm_t0 = split_df32(self.gsm_t0);
        let gsm_frame_df = split_df32(self.gsm_frame_s);
        let lte_t0 = split_df32(self.lte_t0);
        let mains_phi0 = split_df32(self.mains_phi0);
        let mains_step = split_df32(self.mains_step);
        let dimmer_k_frac = split_df32(self.dimmer_k_frac);
        let dimmer_two_freq_step = split_df32(self.dimmer_two_freq_step);

        let mut am_partials = [[0.0f32; 4]; PROGRAM_PARTIALS];
        let mut am_steps = [[0.0f32; 4]; PROGRAM_PARTIALS];
        for k in 0..PROGRAM_PARTIALS {
            let [p_hi, p_lo] = split_df32(self.am_partial_phi0[k]);
            let [s_hi, s_lo] = split_df32(self.am_step_cycles[k]);
            am_partials[k] = [p_hi, p_lo, self.am_partial_amp[k] as f32, 0.0];
            am_steps[k] = [s_hi, s_lo, 0.0, 0.0];
        }

        DecodeUniforms {
            clen: self.clen,
            cstart_rel: self.cstart_rel,
            stream_len: self.stream_len,
            bb_per_line: self.bb_per_line,
            field_rf: self.field_rf,
            g_rem_0: self.g_rem_0,
            field_idx0_mod2: self.field_idx0_mod2,
            cstart_col0: self.cstart_col0,
            cstart_line0_mod8: self.cstart_line0_mod8,
            active_w: self.active_w,
            active_start: self.active_start,
            field_active_lines: self.field_active_lines,
            field0_first_line: self.field0_first_line,
            field1_first_line: self.field1_first_line,
            field0_line0_local: self.field0_line0_local,
            field1_line0_local: self.field1_line0_local,
            frame0_local: self.frame0_local,
            cstart_offset_from_bb0: self.cstart_offset_from_bb0,
            field0_mod2: self.field0_mod2,
            field1_mod2: self.field1_mod2,
            burst_measure_start: self.burst_measure_start,
            burst_measure_len: self.burst_measure_len,
            is_pal_std: self.is_pal_std,
            tv_is_pal: self.tv_is_pal,
            clamp_en: self.clamp_en,
            comb_en: self.comb_en,
            comb_lines: self.comb_lines,
            chroma_pll_en: self.chroma_pll_en,
            delay_line_en: self.delay_line_en,
            pal60_en: self.pal60_en,
            outside_en: self.outside_en,
            zero_mask: 0,
            frame_bb: self.frame_bb,
            phone_on: self.phone_on,
            phone_mode: self.phone_mode,
            am_on: self.am_on,
            ground_on: self.ground_on,
            dimmer_on: self.dimmer_on,
            lte_mask_lo: self.lte_mask_lo,
            lte_mask_hi: self.lte_mask_hi,
            sync_ire: self.sync_ire as f32,
            afc_alpha: self.afc_alpha as f32,
            apc_alpha: self.apc_alpha as f32,
            acc_alpha: self.acc_alpha as f32,
            pll_kp: self.pll_kp as f32,
            pll_ki: self.pll_ki as f32,
            acc_max_gain: self.acc_max_gain as f32,
            kill_thresh_abs: self.kill_thresh_abs as f32,
            burst_nominal: self.burst_nominal as f32,
            scale_const: self.scale_const as f32,
            chroma_delay: self.chroma_delay as f32,
            chroma_delay_frac: self.chroma_delay_frac as f32,
            chroma_delay_int: self.chroma_delay_int,
            tv_rot_c: self.tv_rot_c as f32,
            tv_rot_s: self.tv_rot_s as f32,
            inv_fs_rf_hi: inv_fs_rf[0],
            inv_fs_rf_lo: inv_fs_rf[1],
            approach_s: self.approach_s as f32,
            t_rem_approach_hi: t_rem_approach[0],
            t_rem_approach_lo: t_rem_approach[1],
            phone_const_e2: self.phone_const_e2 as f32,
            phone_k_field: self.phone_k_field as f32,
            phone_dist_m: self.phone_dist_m as f32,
            phone_kd_factor: self.phone_kd_factor as f32,
            phone_ire_scale: self.phone_ire_scale as f32,
            phone_mean_env: self.phone_mean_env as f32,
            gsm_t0_hi: gsm_t0[0],
            gsm_t0_lo: gsm_t0[1],
            gsm_frame_s_hi: gsm_frame_df[0],
            gsm_frame_s_lo: gsm_frame_df[1],
            gsm_slot_s: self.gsm_slot_s as f32,
            lte_t0_hi: lte_t0[0],
            lte_t0_lo: lte_t0[1],
            am_scale: self.am_scale as f32,
            am_depth: self.am_depth as f32,
            ground_add_scale: self.ground_add_scale as f32,
            ground_gain_scale: self.ground_gain_scale as f32,
            mains_phi0_hi: mains_phi0[0],
            mains_phi0_lo: mains_phi0[1],
            mains_step_hi: mains_step[0],
            mains_step_lo: mains_step[1],
            dimmer_scale: self.dimmer_scale as f32,
            dimmer_k_frac_hi: dimmer_k_frac[0],
            dimmer_k_frac_lo: dimmer_k_frac[1],
            dimmer_k_base_mod2: self.dimmer_k_base_mod2,
            dimmer_two_freq: self.dimmer_two_freq as f32,
            dimmer_two_freq_step_hi: dimmer_two_freq_step[0],
            dimmer_two_freq_step_lo: dimmer_two_freq_step[1],
            dimmer_inv_tau: self.dimmer_inv_tau as f32,
            dimmer_window_s: self.dimmer_window_s as f32,
            dimmer_ring_hz: self.dimmer_ring_hz as f32,
            _pad0: 0.0,
            pi_two_pi_df: [pi_df[0], pi_df[1], two_pi_df[0], two_pi_df[1]],
            line_rot,
            am_partials,
            am_steps,
        }
    }

    fn to_f64(&self, line_rot: [[f32; 4]; PARITY_COUNT * LINE_ROT_SLOTS]) -> DecodeUniformsF64 {
        let mut am_partials = [[0.0f64; 2]; PROGRAM_PARTIALS];
        let mut am_steps = [[0.0f64; 2]; PROGRAM_PARTIALS];
        for k in 0..PROGRAM_PARTIALS {
            am_partials[k] = [self.am_partial_phi0[k], self.am_partial_amp[k]];
            am_steps[k] = [self.am_step_cycles[k], 0.0];
        }

        DecodeUniformsF64 {
            clen: self.clen,
            cstart_rel: self.cstart_rel,
            stream_len: self.stream_len,
            bb_per_line: self.bb_per_line,
            field_rf: self.field_rf,
            g_rem_0: self.g_rem_0,
            field_idx0_mod2: self.field_idx0_mod2,
            cstart_col0: self.cstart_col0,
            cstart_line0_mod8: self.cstart_line0_mod8,
            active_w: self.active_w,
            active_start: self.active_start,
            field_active_lines: self.field_active_lines,
            field0_first_line: self.field0_first_line,
            field1_first_line: self.field1_first_line,
            field0_line0_local: self.field0_line0_local,
            field1_line0_local: self.field1_line0_local,
            frame0_local: self.frame0_local,
            cstart_offset_from_bb0: self.cstart_offset_from_bb0,
            field0_mod2: self.field0_mod2,
            field1_mod2: self.field1_mod2,
            burst_measure_start: self.burst_measure_start,
            burst_measure_len: self.burst_measure_len,
            is_pal_std: self.is_pal_std,
            tv_is_pal: self.tv_is_pal,
            clamp_en: self.clamp_en,
            comb_en: self.comb_en,
            comb_lines: self.comb_lines,
            chroma_pll_en: self.chroma_pll_en,
            delay_line_en: self.delay_line_en,
            pal60_en: self.pal60_en,
            outside_en: self.outside_en,
            frame_bb: self.frame_bb,
            phone_on: self.phone_on,
            phone_mode: self.phone_mode,
            am_on: self.am_on,
            ground_on: self.ground_on,
            dimmer_on: self.dimmer_on,
            lte_mask_lo: self.lte_mask_lo,
            lte_mask_hi: self.lte_mask_hi,
            chroma_delay_int: self.chroma_delay_int,
            dimmer_k_base_mod2: self.dimmer_k_base_mod2,
            _pad_u0: 0,
            _pad_u1: 0,
            _pad_u2: 0,
            sync_ire: self.sync_ire,
            afc_alpha: self.afc_alpha,
            apc_alpha: self.apc_alpha,
            acc_alpha: self.acc_alpha,
            pll_kp: self.pll_kp,
            pll_ki: self.pll_ki,
            acc_max_gain: self.acc_max_gain,
            kill_thresh_abs: self.kill_thresh_abs,
            burst_nominal: self.burst_nominal,
            scale_const: self.scale_const,
            chroma_delay: self.chroma_delay,
            chroma_delay_frac: self.chroma_delay_frac,
            tv_rot_c: self.tv_rot_c,
            tv_rot_s: self.tv_rot_s,
            inv_fs_rf: self.inv_fs_rf,
            approach_s: self.approach_s,
            t_rem_approach: self.t_rem_approach,
            phone_const_e2: self.phone_const_e2,
            phone_k_field: self.phone_k_field,
            phone_dist_m: self.phone_dist_m,
            phone_kd_factor: self.phone_kd_factor,
            phone_ire_scale: self.phone_ire_scale,
            phone_mean_env: self.phone_mean_env,
            gsm_t0: self.gsm_t0,
            gsm_frame_s: self.gsm_frame_s,
            gsm_slot_s: self.gsm_slot_s,
            lte_t0: self.lte_t0,
            am_scale: self.am_scale,
            am_depth: self.am_depth,
            ground_add_scale: self.ground_add_scale,
            ground_gain_scale: self.ground_gain_scale,
            mains_phi0: self.mains_phi0,
            mains_step: self.mains_step,
            dimmer_scale: self.dimmer_scale,
            dimmer_k_frac: self.dimmer_k_frac,
            dimmer_two_freq: self.dimmer_two_freq,
            dimmer_two_freq_step: self.dimmer_two_freq_step,
            dimmer_inv_tau: self.dimmer_inv_tau,
            dimmer_window_s: self.dimmer_window_s,
            dimmer_ring_hz: self.dimmer_ring_hz,
            line_rot,
            am_partials,
            am_steps,
        }
    }
}

struct PreparedCompositeParams {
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
    iq_sin: f64,
    iq_cos: f64,
    pal_phi0: f64,
    pal_step: f64,
}

impl PreparedCompositeParams {
    fn to_f32(&self) -> CompositeUniforms {
        let [pal_phi0_hi, pal_phi0_lo] = split_df32(self.pal_phi0);
        let pal_s10 = (1024.0 * self.pal_step).rem_euclid(1.0);
        let pal_s10_q = ((pal_s10 * PAL_PHASE_SPLIT_SCALE).floor() / PAL_PHASE_SPLIT_SCALE) as f32;
        let pal_s10_lo = (pal_s10 - f64::from(pal_s10_q)) as f32;
        let pal_s1_q =
            ((self.pal_step * PAL_PHASE_SPLIT_SCALE).floor() / PAL_PHASE_SPLIT_SCALE) as f32;
        let pal_s1_lo = (self.pal_step - f64::from(pal_s1_q)) as f32;

        CompositeUniforms {
            active_h: self.active_h,
            bb_per_line: self.bb_per_line,
            active_start: self.active_start,
            active_w: self.active_w,
            field_active_lines: self.field_active_lines,
            field0_first_line: self.field0_first_line,
            field1_first_line: self.field1_first_line,
            is_pal: self.is_pal,
            decoder: self.decoder,
            comb_step: self.comb_step,
            ntsc_frame_mod2: self.ntsc_frame_mod2,
            frame_line0_mod2: self.frame_line0_mod2,
            bp_len: self.bp_len,
            bp_half: self.bp_half,
            lpf_i_len: self.lpf_i_len,
            lpf_i_half: self.lpf_i_half,
            lpf_q_len: self.lpf_q_len,
            lpf_q_half: self.lpf_q_half,
            zero_mask: 0,
            _pad0: 0,
            iq_sin: self.iq_sin as f32,
            iq_cos: self.iq_cos as f32,
            pal_phi0_hi,
            pal_phi0_lo,
            pal_s10_q,
            pal_s10_lo,
            pal_s1_q,
            pal_s1_lo,
        }
    }

    fn to_f64(&self) -> CompositeUniformsF64 {
        CompositeUniformsF64 {
            active_h: self.active_h,
            bb_per_line: self.bb_per_line,
            active_start: self.active_start,
            active_w: self.active_w,
            field_active_lines: self.field_active_lines,
            field0_first_line: self.field0_first_line,
            field1_first_line: self.field1_first_line,
            is_pal: self.is_pal,
            decoder: self.decoder,
            comb_step: self.comb_step,
            ntsc_frame_mod2: self.ntsc_frame_mod2,
            frame_line0_mod2: self.frame_line0_mod2,
            bp_len: self.bp_len,
            bp_half: self.bp_half,
            lpf_i_len: self.lpf_i_len,
            lpf_i_half: self.lpf_i_half,
            lpf_q_len: self.lpf_q_len,
            lpf_q_half: self.lpf_q_half,
            _pad0: 0,
            _pad1: 0,
            iq_sin: self.iq_sin,
            iq_cos: self.iq_cos,
            pal_phi0: self.pal_phi0,
            pal_step: self.pal_step,
        }
    }
}

fn build_pal_bandpass(fs_bb: f64) -> Vec<f32> {
    let fsc = pal::consts::FSC;
    let lp = kaiser_lowpass(PAL_BP_CUTOFF_HZ, PAL_BP_TRANSITION_HZ, PAL_BP_ATTEN_DB, fs_bb);
    let n = lp.len();
    let mid = (n / 2) as i32;
    let w = TAU * fsc / fs_bb;
    let mut bp: Vec<f32> = lp
        .iter()
        .enumerate()
        .map(|(k, &v)| {
            let d = (k as i32 - mid) as f64;
            (v as f64 * 2.0 * (w * d).cos()) as f32
        })
        .collect();
    let mean: f32 = bp.iter().sum::<f32>() / n as f32;
    for x in &mut bp {
        *x -= mean;
    }
    let gain: f32 = bp
        .iter()
        .enumerate()
        .map(|(k, &v)| v * (w * (k as i32 - mid) as f64).cos() as f32)
        .sum();
    for x in &mut bp {
        *x /= gain;
    }
    bp
}

fn validate_config(cfg: &DecodeConfig) -> Result<(), GpuError> {
    let fs_bb = cfg.standard.fs_bb();
    if !cfg.chroma_lpf_hz.is_finite()
        || cfg.chroma_lpf_hz <= 0.0
        || cfg.chroma_lpf_hz >= 0.5 * fs_bb
    {
        return Err(GpuError::InvalidInput(format!(
            "chroma_lpf_hz ({}) must lie in (0, {})",
            cfg.chroma_lpf_hz,
            0.5 * fs_bb
        )));
    }
    let finite_checks = [
        ("afc_alpha", cfg.afc_alpha),
        ("apc_alpha", cfg.apc_alpha),
        ("acc_alpha", cfg.acc_alpha),
        ("acc_max_gain", cfg.acc_max_gain),
        ("kill_threshold", cfg.kill_threshold),
        ("burst_nominal", cfg.burst_nominal),
        ("burst_boost", cfg.burst_boost),
        ("chroma_delay", cfg.chroma_delay),
        ("tv_phase_deg", cfg.tv_phase_deg),
    ];
    for (name, v) in finite_checks {
        if !v.is_finite() {
            return Err(GpuError::InvalidInput(format!("{name} must be finite")));
        }
    }
    Ok(())
}

fn split_df32(v: f64) -> [f32; 2] {
    let hi = v as f32;
    let lo = (v - f64::from(hi)) as f32;
    [hi, lo]
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

#[cfg(test)]
mod tests {
    use super::*;
    use vhsphys_core::interference_params::{MainsParams, PhoneParams, RadioParams};

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
    }

    #[test]
    fn decode_f64_and_portable_match_core() {
        let Ok(gpu_default) = Gpu::new() else {
            return;
        };
        let gpu_portable = Gpu::new_portable().expect("portable GPU context failed");

        let mut ntsc_sess = ntsc::pipeline::Session::with_start(ntsc::pipeline::Params::default(), 0);
        let ntsc_f = ntsc::video::Frame {
            w: ntsc::consts::ACTIVE_W,
            h: ntsc::consts::ACTIVE_H,
            rgb: vec![160u8; ntsc::consts::ACTIVE_W * ntsc::consts::ACTIVE_H * 3],
        };
        ntsc_sess.push(&ntsc_f);
        ntsc_sess.push(&ntsc_f);
        ntsc_sess.finish();
        let (ntsc_bb0, ntsc_luma, ntsc_cunder) = {
            let s0 = ntsc_sess.debug_field(0);
            let s1 = ntsc_sess.debug_field(1);
            let s2 = ntsc_sess.debug_field(2);
            let mut luma = Vec::new();
            let mut cunder = Vec::new();
            for s in [&s0, &s1, &s2] {
                luma.extend_from_slice(&s.luma);
                cunder.extend_from_slice(&s.cunder);
            }
            (s0.bb_start, luma, cunder)
        };

        let mut pal_sess = pal::pipeline::Session::with_start(pal::pipeline::Params::default(), 0);
        let pal_f = pal::video::Frame {
            w: pal::consts::ACTIVE_W,
            h: pal::consts::ACTIVE_H,
            rgb: vec![140u8; pal::consts::ACTIVE_W * pal::consts::ACTIVE_H * 3],
        };
        pal_sess.push(&pal_f);
        pal_sess.push(&pal_f);
        pal_sess.finish();
        let (pal_bb0, pal_luma, pal_cunder) = {
            let s0 = pal_sess.debug_field(0);
            let s1 = pal_sess.debug_field(1);
            let s2 = pal_sess.debug_field(2);
            let mut luma = Vec::new();
            let mut cunder = Vec::new();
            for s in [&s0, &s1, &s2] {
                luma.extend_from_slice(&s.luma);
                cunder.extend_from_slice(&s.cunder);
            }
            (s0.bb_start, luma, cunder)
        };

        let itf = InterferenceParams {
            approach_s: 100.0,
            phone: PhoneParams {
                mode: PhoneMode::Lte,
                distance_m: 0.25,
                peak_power_w: 2.0,
                ..PhoneParams::default()
            },
            radio: RadioParams {
                modulation: RadioMod::Am,
                field_vpm: 3.0,
                depth: 0.8,
                ..RadioParams::default()
            },
            mains: MainsParams {
                ground_loop_mv: 140.0,
                phase: 0.7,
                dimmer_angle_deg: 65.0,
                ..MainsParams::default()
            },
            ..InterferenceParams::default()
        };

        let ntsc_comp = ntsc::composite::CompositeParams {
            enabled: true,
            decoder: ntsc::composite::CompositeDecoder::Comb2h,
        };
        let shift_k = 1000i64;
        let ntsc_view = ntsc::decode::StreamView {
            bb0: ntsc_bb0 + shift_k * ntsc::consts::FRAME_BB as i64,
            luma: &ntsc_luma,
            cunder: &ntsc_cunder,
        };
        let ntsc_cpu = ntsc::decode::decode_baseband(
            shift_k,
            &ntsc_view,
            &ntsc_sess.params.decode,
            &ntsc_comp,
            &itf,
        );
        let ntsc_cfg = DecodeConfig::from_ntsc(&ntsc_sess.params.decode, &ntsc_comp, &itf);

        let pal_comp = pal::composite::CompositeParams {
            enabled: true,
            decoder: pal::composite::CompositeDecoder::Notch,
        };
        let pal_view = pal::decode::StreamView {
            bb0: pal_bb0 + shift_k * pal::consts::FRAME_BB as i64,
            luma: &pal_luma,
            cunder: &pal_cunder,
        };
        let pal_cpu = pal::decode::decode_baseband(
            shift_k,
            &pal_view,
            &pal_sess.params.decode,
            &pal_comp,
            &itf,
        );
        let pal_cfg = DecodeConfig::from_pal(&pal_sess.params.decode, &pal_comp, &itf);

        for (label, gpu, expected_f64) in [
            ("default", &gpu_default, gpu_default.has_shader_f64()),
            ("portable", &gpu_portable, false),
        ] {
            let kn = DecodeKernel::new(gpu, ntsc_cfg.clone()).expect("build NTSC DecodeKernel");
            assert_eq!(kn.uses_shader_f64(), expected_f64);
            let bb_n = kn.run_ntsc(gpu, shift_k, &ntsc_view).expect("run NTSC");
            let ey_n = max_abs_diff(&bb_n.y, &ntsc_cpu.y);
            let ecu_n = max_abs_diff(&bb_n.cu, &ntsc_cpu.cu);
            let ecv_n = max_abs_diff(&bb_n.cv, &ntsc_cpu.cv);

            let kp = DecodeKernel::new(gpu, pal_cfg.clone()).expect("build PAL DecodeKernel");
            assert_eq!(kp.uses_shader_f64(), expected_f64);
            let bb_p = kp.run_pal(gpu, shift_k, &pal_view).expect("run PAL");
            let ey_p = max_abs_diff(&bb_p.y, &pal_cpu.y);
            let ecu_p = max_abs_diff(&bb_p.cu, &pal_cpu.cu);
            let ecv_p = max_abs_diff(&bb_p.cv, &pal_cpu.cv);

            eprintln!(
                "decode {label} (f64={expected_f64}): ntsc=({ey_n:.3e},{ecu_n:.3e},{ecv_n:.3e}) pal=({ey_p:.3e},{ecu_p:.3e},{ecv_p:.3e})"
            );
            assert!(ey_n <= 5e-4 && ecu_n <= 5e-4 && ecv_n <= 5e-4);
            assert!(ey_p <= 5e-4 && ecu_p <= 5e-4 && ecv_p <= 5e-4);

            // The same frames with the line lock on the host: inside the same bound
            // against the reference, and no further from the device lock than that.
            let host_n = kn
                .run_raw_host_lock(gpu, shift_k, ntsc_view.bb0, ntsc_view.luma, ntsc_view.cunder)
                .expect("run NTSC host lock");
            let host_p = kp
                .run_raw_host_lock(gpu, shift_k, pal_view.bb0, pal_view.luma, pal_view.cunder)
                .expect("run PAL host lock");
            for (std_label, host, cpu, dev) in [
                ("ntsc", &host_n, (&ntsc_cpu.y, &ntsc_cpu.cu, &ntsc_cpu.cv), (&bb_n.y, &bb_n.cu, &bb_n.cv)),
                ("pal", &host_p, (&pal_cpu.y, &pal_cpu.cu, &pal_cpu.cv), (&bb_p.y, &bb_p.cu, &bb_p.cv)),
            ] {
                let to_cpu = [
                    max_abs_diff(&host.0, cpu.0),
                    max_abs_diff(&host.1, cpu.1),
                    max_abs_diff(&host.2, cpu.2),
                ];
                let to_dev = [
                    max_abs_diff(&host.0, dev.0),
                    max_abs_diff(&host.1, dev.1),
                    max_abs_diff(&host.2, dev.2),
                ];
                eprintln!(
                    "decode host lock {label} {std_label}: to reference {to_cpu:?}, to device lock {to_dev:?}"
                );
                assert!(to_cpu.iter().all(|&e| e <= 5e-4), "{label} {std_label}: {to_cpu:?}");
                assert!(to_dev.iter().all(|&e| e <= 5e-4), "{label} {std_label}: {to_dev:?}");
            }
        }
    }
}

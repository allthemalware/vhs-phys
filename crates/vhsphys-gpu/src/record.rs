//! GPU continuous-signal baseband-to-RF track recording matching `vhsphys_core::record::record_track`.

use std::f64::consts::TAU;
use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use vhsphys_core::{ntsc, pal};
use wgpu::util::DeviceExt;

use crate::context::{Gpu, GpuError};
use crate::iir::{BiquadCoeffs, IirCascade, IirWorkspace, Initial, butter_hp, butter_lp};
use crate::playback::VideoStandard;
use crate::pulse::GpuTransition;
use crate::sub_deemphasis::SubDeemphasisParams;
use crate::MAX_LEN;

/// Workgroup size for 1D elementwise and reduce/scan passes.
const WG_SIZE: usize = 256;

/// Samples accumulated per thread in the FM phase prefix scan (`PHASE_WG_SPAN = 2048`).
const PHASE_BLOCK_K: usize = 8;

/// RF samples covered per thread block in the hysteresis FSM and compaction passes.
const FSM_ITEMS: usize = 4;
const FSM_BLOCK: usize = WG_SIZE * FSM_ITEMS;

/// Baseband warm-up lines prepended and appended around the track window (`PAD = 2 * BB_PER_LINE`).
const WARMUP_LINES_BB: usize = 2;

/// Number of entries in the modulo-8 colour-under carrier rotation lookup.
const LINE_ROT_SLOTS: usize = 8;

/// Valid head parity count (`0` or `1`).
const PARITY_COUNT: usize = 2;

/// Colour-under amplitude divisor converting `chroma_level` from IRE-percent units.
const CHROMA_LEVEL_SCALE: f64 = 100.0;

/// Byte size constants.
const F32_BYTES: u64 = std::mem::size_of::<f32>() as u64;
const VEC2_F32_BYTES: u64 = std::mem::size_of::<[f32; 2]>() as u64;
const U32_BYTES: u64 = std::mem::size_of::<u32>() as u64;
const TRANSITION_BYTES: u64 = std::mem::size_of::<GpuTransition>() as u64;
const MIN_BUFFER_BYTES: u64 = 4;

/// Shader source loaded at compile time.
const SHADER_SRC: &str = include_str!("shaders/record_track.wgsl");
const SHADER_F64_SRC: &str = include_str!("shaders/record_track_f64.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuTransitionLayout {
    t_int: i32,
    t_frac: f32,
    s: i32,
    _pad: i32,
}

/// Unpacks a split-position `GpuTransition` into continuous RF-sample position and polarity.
pub fn unpack_transition(tr: GpuTransition) -> (f64, i8) {
    const {
        assert!(std::mem::size_of::<GpuTransition>() == std::mem::size_of::<GpuTransitionLayout>());
    }
    let raw: GpuTransitionLayout = bytemuck::cast(tr);
    (f64::from(raw.t_int) + f64::from(raw.t_frac), raw.s as i8)
}

/// Standard-neutral tape record modulator parameters matching `vhsphys_core::record::RecordParams`.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordConfig {
    pub standard: VideoStandard,
    pub luma_lpf_hz: f64,
    pub emph_tau: f64,
    pub emph_ratio: f64,
    pub white_clip_ire: f32,
    pub dark_clip_ire: f32,
    pub fm_freq_error: f64,
    pub fm_deviation_scale: f64,
    pub fm_hpf_hz: f64,
    pub chroma_lpf_hz: f64,
    pub chroma_level: f64,
    pub burst_boost: f32,
    pub sub_emphasis: Option<SubDeemphasisParams>,
    pub carrier_interleave_hz: f64,
    pub relay_threshold: f64,
    pub drive_offset: f64,
}

impl RecordConfig {
    /// Builds a record configuration from NTSC `RecordParams`.
    pub fn from_ntsc(p: &ntsc::record::RecordParams) -> Self {
        Self {
            standard: VideoStandard::Ntsc,
            luma_lpf_hz: p.luma_lpf_hz,
            emph_tau: p.emph_tau,
            emph_ratio: p.emph_ratio,
            white_clip_ire: p.white_clip_ire,
            dark_clip_ire: p.dark_clip_ire,
            fm_freq_error: p.fm_freq_error,
            fm_deviation_scale: p.fm_deviation_scale,
            fm_hpf_hz: p.fm_hpf_hz,
            chroma_lpf_hz: p.chroma_lpf_hz,
            chroma_level: p.chroma_level,
            burst_boost: p.burst_boost,
            sub_emphasis: p
                .sub_emphasis
                .as_ref()
                .map(|se| SubDeemphasisParams::from_ntsc(se, ntsc::consts::FS_RF)),
            carrier_interleave_hz: p.carrier_interleave_hz,
            relay_threshold: p.relay_threshold,
            drive_offset: p.drive_offset,
        }
    }

    /// Builds a record configuration from PAL `RecordParams`.
    pub fn from_pal(p: &pal::record::RecordParams) -> Self {
        Self {
            standard: VideoStandard::Pal,
            luma_lpf_hz: p.luma_lpf_hz,
            emph_tau: p.emph_tau,
            emph_ratio: p.emph_ratio,
            white_clip_ire: p.white_clip_ire,
            dark_clip_ire: p.dark_clip_ire,
            fm_freq_error: p.fm_freq_error,
            fm_deviation_scale: p.fm_deviation_scale,
            fm_hpf_hz: p.fm_hpf_hz,
            chroma_lpf_hz: p.chroma_lpf_hz,
            chroma_level: p.chroma_level,
            burst_boost: p.burst_boost,
            sub_emphasis: p
                .sub_emphasis
                .as_ref()
                .map(|se| SubDeemphasisParams::from_pal(se, pal::consts::FS_RF)),
            carrier_interleave_hz: p.carrier_interleave_hz,
            relay_threshold: p.relay_threshold,
            drive_offset: p.drive_offset,
        }
    }

    /// Returns the default `RecordConfig` for `standard`.
    pub fn default_for(standard: VideoStandard) -> Self {
        match standard {
            VideoStandard::Ntsc => Self::from_ntsc(&ntsc::record::RecordParams::default()),
            VideoStandard::Pal => Self::from_pal(&pal::record::RecordParams::default()),
        }
    }

    /// Number of baseband warm-up samples on each side of the recorded window (`1,820`).
    pub const fn pad_bb(&self) -> usize {
        WARMUP_LINES_BB * self.standard.bb_per_line()
    }

    /// Expected baseband slice length (`n_rf / OS + 2 * PAD`) for an `n_rf`-sample window.
    pub fn total_bb_len(&self, n_rf: usize) -> Result<usize, GpuError> {
        let os = self.standard.os();
        if !n_rf.is_multiple_of(os) {
            return Err(GpuError::InvalidInput(format!(
                "n_rf ({n_rf}) must be a multiple of {os}"
            )));
        }
        Ok(n_rf / os + 2 * self.pad_bb())
    }

    /// Upsampled internal RF length (`total_bb_len * OS`) for an `n_rf`-sample window.
    pub fn total_rf_len(&self, n_rf: usize) -> Result<usize, GpuError> {
        Ok(self.total_bb_len(n_rf)? * self.standard.os())
    }
}

impl Default for RecordConfig {
    fn default() -> Self {
        Self::default_for(VideoStandard::Ntsc)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RecordUniforms {
    tot_bb: u32,
    tot_rf: u32,
    n_rf: u32,
    pad_bb: u32,

    off_rf: u32,
    bb0_line_mod2: u32,
    bb0_col: u32,
    rf_r0: u32,

    burst_start: u32,
    burst_end: u32,
    v_switch_en: u32,
    phase_blocks: u32,

    phase_wg: u32,
    phase_spine_chunk: u32,
    fsm_blocks: u32,
    fsm_spine_chunk: u32,

    max_transitions: u32,
    zero_mask: u32,
    _pad0: u32,
    _pad1: u32,

    burst_boost: f32,
    sub_gain: f32,
    sub_clip: f32,
    dark_clip_ire: f32,

    white_clip_ire: f32,
    chroma_amp: f32,
    drive_offset: f32,
    relay_threshold: f32,

    fm_c0_c1: [f32; 4],
    two_pi_df: [f32; 4],
    line_rot: [[f32; 4]; LINE_ROT_SLOTS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RecordUniformsF64 {
    tot_bb: u32,
    tot_rf: u32,
    n_rf: u32,
    pad_bb: u32,

    off_rf: u32,
    bb0_line_mod2: u32,
    bb0_col: u32,
    rf_r0: u32,

    burst_start: u32,
    burst_end: u32,
    v_switch_en: u32,
    phase_blocks: u32,

    phase_wg: u32,
    phase_spine_chunk: u32,
    fsm_blocks: u32,
    fsm_spine_chunk: u32,

    max_transitions: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,

    burst_boost: f64,
    sub_gain: f64,
    sub_clip: f64,
    dark_clip_ire: f64,

    white_clip_ire: f64,
    chroma_amp: f64,
    drive_offset: f64,
    relay_threshold: f64,

    fm_c0: f64,
    fm_c1: f64,

    line_rot: [[f32; 4]; LINE_ROT_SLOTS],
}

const _: () = assert!(std::mem::size_of::<RecordUniformsF64>() == 288);

struct PreparedRecordParams {
    tot_bb: u32,
    tot_rf: u32,
    n_rf: u32,
    pad_bb: u32,
    off_rf: u32,
    bb0_line_mod2: u32,
    bb0_col: u32,
    rf_r0: u32,
    burst_start: u32,
    burst_end: u32,
    v_switch_en: u32,
    phase_blocks: u32,
    phase_wg: u32,
    phase_spine_chunk: u32,
    fsm_blocks: u32,
    fsm_spine_chunk: u32,
    max_transitions: u32,
    burst_boost: f64,
    sub_gain: f64,
    sub_clip: f64,
    dark_clip_ire: f64,
    white_clip_ire: f64,
    chroma_amp: f64,
    drive_offset: f64,
    relay_threshold: f64,
    fm_c0: f64,
    fm_c1: f64,
    line_rot: [[f32; 4]; LINE_ROT_SLOTS],
}

impl PreparedRecordParams {
    fn to_f32(&self) -> RecordUniforms {
        let [c0_hi, c0_lo] = split_df32(self.fm_c0);
        let [c1_hi, c1_lo] = split_df32(self.fm_c1);
        let [tp_hi, tp_lo] = split_df32(TAU);
        RecordUniforms {
            tot_bb: self.tot_bb,
            tot_rf: self.tot_rf,
            n_rf: self.n_rf,
            pad_bb: self.pad_bb,
            off_rf: self.off_rf,
            bb0_line_mod2: self.bb0_line_mod2,
            bb0_col: self.bb0_col,
            rf_r0: self.rf_r0,
            burst_start: self.burst_start,
            burst_end: self.burst_end,
            v_switch_en: self.v_switch_en,
            phase_blocks: self.phase_blocks,
            phase_wg: self.phase_wg,
            phase_spine_chunk: self.phase_spine_chunk,
            fsm_blocks: self.fsm_blocks,
            fsm_spine_chunk: self.fsm_spine_chunk,
            max_transitions: self.max_transitions,
            zero_mask: 0,
            _pad0: 0,
            _pad1: 0,
            burst_boost: self.burst_boost as f32,
            sub_gain: self.sub_gain as f32,
            sub_clip: self.sub_clip as f32,
            dark_clip_ire: self.dark_clip_ire as f32,
            white_clip_ire: self.white_clip_ire as f32,
            chroma_amp: self.chroma_amp as f32,
            drive_offset: self.drive_offset as f32,
            relay_threshold: self.relay_threshold as f32,
            fm_c0_c1: [c0_hi, c0_lo, c1_hi, c1_lo],
            two_pi_df: [tp_hi, tp_lo, 0.0, 0.0],
            line_rot: self.line_rot,
        }
    }

    fn to_f64(&self) -> RecordUniformsF64 {
        RecordUniformsF64 {
            tot_bb: self.tot_bb,
            tot_rf: self.tot_rf,
            n_rf: self.n_rf,
            pad_bb: self.pad_bb,
            off_rf: self.off_rf,
            bb0_line_mod2: self.bb0_line_mod2,
            bb0_col: self.bb0_col,
            rf_r0: self.rf_r0,
            burst_start: self.burst_start,
            burst_end: self.burst_end,
            v_switch_en: self.v_switch_en,
            phase_blocks: self.phase_blocks,
            phase_wg: self.phase_wg,
            phase_spine_chunk: self.phase_spine_chunk,
            fsm_blocks: self.fsm_blocks,
            fsm_spine_chunk: self.fsm_spine_chunk,
            max_transitions: self.max_transitions,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            burst_boost: self.burst_boost,
            sub_gain: self.sub_gain,
            sub_clip: self.sub_clip,
            dark_clip_ire: self.dark_clip_ire,
            white_clip_ire: self.white_clip_ire,
            chroma_amp: self.chroma_amp,
            drive_offset: self.drive_offset,
            // the host's relay compares and crosses at the threshold rounded to f32
            relay_threshold: f64::from(self.relay_threshold as f32),
            fm_c0: self.fm_c0,
            fm_c1: self.fm_c1,
            line_rot: self.line_rot,
        }
    }
}

enum RecordUniformPlan {
    Df32(RecordUniforms),
    F64(RecordUniformsF64),
}

impl RecordUniformPlan {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Df32(u) => bytemuck::bytes_of(u),
            Self::F64(u) => bytemuck::bytes_of(u),
        }
    }
}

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
        let bgl_label = format!("record_{entry}_bgl");
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&bgl_label),
            entries,
        });
        let pl_label = format!("record_{entry}_pl");
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&pl_label),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let p_label = format!("record_{entry}_pipeline");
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

/// Pre-allocated VRAM scratch buffers enabling zero-allocation `RecordKernel::encode_with_workspace`.
pub struct RecordWorkspace {
    max_n_rf: usize,
    bb_y: wgpu::Buffer,
    bb_cu_prep: wgpu::Buffer,
    bb_cv_prep: wgpu::Buffer,
    bb_cu: wgpu::Buffer,
    bb_cv: wgpu::Buffer,
    rf_a: wgpu::Buffer,
    rf_b: wgpu::Buffer,
    rf_c: wgpu::Buffer,
    iir_ws: IirWorkspace,
    phase_block_incl: wgpu::Buffer,
    phase_wg_sum: wgpu::Buffer,
    phase_wg_start: wgpu::Buffer,
    fsm_block_max: wgpu::Buffer,
    packed_flags: wgpu::Buffer,
    wg_tr_counts: wgpu::Buffer,
}

impl RecordWorkspace {
    /// Allocates reusable scratch storage sized for record windows up to `max_n_rf` RF samples.
    pub fn new(gpu: &Gpu, max_n_rf: usize) -> Result<Self, GpuError> {
        let os = VideoStandard::Ntsc.os();
        let pad_bb = WARMUP_LINES_BB * VideoStandard::Ntsc.bb_per_line();
        let pad_rf = 2 * pad_bb * os;
        if max_n_rf > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "n_rf",
                len: max_n_rf,
                max: MAX_LEN,
            });
        }
        if max_n_rf > 0 && max_n_rf.saturating_add(pad_rf) > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "record_rf_samples",
                len: max_n_rf.saturating_add(pad_rf),
                max: MAX_LEN,
            });
        }
        if !max_n_rf.is_multiple_of(os) {
            return Err(GpuError::InvalidInput(format!(
                "max_n_rf ({max_n_rf}) must be a multiple of {os}"
            )));
        }

        let max_tot_bb = if max_n_rf == 0 {
            0
        } else {
            max_n_rf / os + 2 * pad_bb
        };
        let max_tot_rf = max_tot_bb * os;

        let max_phase_blocks = max_tot_rf.div_ceil(PHASE_BLOCK_K).max(1);
        let max_phase_wg = max_phase_blocks.div_ceil(WG_SIZE).max(1);
        let max_fsm_blocks = max_n_rf.div_ceil(FSM_BLOCK).max(1);
        let max_packed_words = max_fsm_blocks * WG_SIZE;

        let device = gpu.device();
        let make_buf = |label: &str, count: usize, elem_bytes: u64| -> wgpu::Buffer {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: ((count as u64) * elem_bytes).max(MIN_BUFFER_BYTES),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };

        Ok(Self {
            max_n_rf,
            bb_y: make_buf("record_bb_y", max_tot_bb, F32_BYTES),
            bb_cu_prep: make_buf("record_bb_cu_prep", max_tot_bb, F32_BYTES),
            bb_cv_prep: make_buf("record_bb_cv_prep", max_tot_bb, F32_BYTES),
            bb_cu: make_buf("record_bb_cu", max_tot_bb, F32_BYTES),
            bb_cv: make_buf("record_bb_cv", max_tot_bb, F32_BYTES),
            rf_a: make_buf("record_rf_a", max_tot_rf, F32_BYTES),
            rf_b: make_buf("record_rf_b", max_tot_rf, F32_BYTES),
            rf_c: make_buf("record_rf_c", max_tot_rf, F32_BYTES),
            iir_ws: IirWorkspace::new(gpu, max_tot_rf, false)?,
            phase_block_incl: make_buf("record_phase_block_incl", max_phase_blocks, VEC2_F32_BYTES),
            phase_wg_sum: make_buf("record_phase_wg_sum", max_phase_wg, VEC2_F32_BYTES),
            phase_wg_start: make_buf("record_phase_wg_start", max_phase_wg, VEC2_F32_BYTES),
            fsm_block_max: make_buf("record_fsm_block_max", max_fsm_blocks, U32_BYTES),
            packed_flags: make_buf("record_packed_flags", max_packed_words, U32_BYTES),
            wg_tr_counts: make_buf("record_wg_tr_counts", max_fsm_blocks, U32_BYTES),
        })
    }

    /// Maximum `n_rf` window size supported by this workspace.
    pub fn max_n_rf(&self) -> usize {
        self.max_n_rf
    }
}

struct SubEmphasisStages {
    h1: IirCascade,
    h2: Option<IirCascade>,
    gain: f64,
    clip: f64,
}

/// GPU continuous-signal baseband-to-RF track recorder.
pub struct RecordKernel {
    config: RecordConfig,
    use_f64: bool,
    carrier_table: wgpu::Buffer,
    chroma_lpf: IirCascade,
    luma_lpf: IirCascade,
    sub_emph: Option<SubEmphasisStages>,
    emph: IirCascade,
    fm_hpf: IirCascade,
    clear_count: StagePipeline,
    chroma_prep: StagePipeline,
    upsample3: StagePipeline,
    sub_emph_limit_add: StagePipeline,
    sub_emph_limit: StagePipeline,
    sub_emph_add: StagePipeline,
    fm_phase_local_scan: StagePipeline,
    fm_phase_wg_scan: StagePipeline,
    fm_phase_finalize: StagePipeline,
    build_i_rec: StagePipeline,
    fsm_reduce: StagePipeline,
    fsm_scan_blocks: StagePipeline,
    fsm_resolve_count: StagePipeline,
    tr_scan_blocks: StagePipeline,
    tr_emit: StagePipeline,
}

impl RecordKernel {
    /// Builds filter cascades, carrier tables, and compute pipelines once for `config`.
    pub fn new(gpu: &Gpu, config: &RecordConfig) -> Result<Self, GpuError> {
        validate_config(config)?;

        let std = config.standard;
        let fs_bb = std.fs_bb();
        let fs_rf = std.fs_rf();
        let rf_per_line = std.rf_per_line();
        let cu_whole_cycles = match std {
            VideoStandard::Ntsc => ntsc::record::CU_WHOLE_CYCLES_PER_LINE,
            VideoStandard::Pal => pal::record::CU_WHOLE_CYCLES_PER_LINE,
        };

        let mut carrier_data = Vec::with_capacity(rf_per_line * 2);
        for r in 0..rf_per_line {
            let phase = TAU * cu_whole_cycles * (r as f64) / (rf_per_line as f64);
            carrier_data.push(phase.cos() as f32);
            carrier_data.push(phase.sin() as f32);
        }
        let carrier_table = gpu.device().create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("record_carrier_table"),
            contents: bytemuck::cast_slice(&carrier_data),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let chroma_lpf = IirCascade::new(gpu, &butter_lp(2, config.chroma_lpf_hz, fs_bb))?;
        let luma_lpf = IirCascade::new(gpu, &butter_lp(2, config.luma_lpf_hz, fs_bb))?;
        let sub_emph = build_sub_emphasis(gpu, config.sub_emphasis.as_ref(), fs_rf)?;
        let emph = IirCascade::new(
            gpu,
            &[BiquadCoeffs::first_order_pz(
                1.0 / config.emph_tau,
                config.emph_ratio / config.emph_tau,
                fs_rf,
            )],
        )?;
        let fm_hpf = IirCascade::new(gpu, &butter_hp(2, config.fm_hpf_hz, fs_rf))?;

        let device = gpu.device();
        let use_f64 = gpu.has_shader_f64();
        let shader_src: std::borrow::Cow<'static, str> = if use_f64 {
            std::borrow::Cow::Owned(crate::math_f64::with_math_f64(SHADER_F64_SRC))
        } else {
            std::borrow::Cow::Borrowed(SHADER_SRC)
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(if use_f64 { "record_track_f64" } else { "record_track" }),
            source: wgpu::ShaderSource::Wgsl(shader_src),
        });

        let u0 = uniform_entry(0);
        let clear_count = StagePipeline::new(
            device,
            &shader,
            "clear_count",
            &[storage_entry(13, false)],
        );
        let chroma_prep = StagePipeline::new(
            device,
            &shader,
            "chroma_prep",
            &[
                u0,
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        );
        let upsample3 = StagePipeline::new(
            device,
            &shader,
            "upsample3",
            &[u0, storage_entry(1, true), storage_entry(4, false)],
        );
        let sub_emph_entries = [
            u0,
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(4, false),
        ];
        let sub_emph_limit_add = StagePipeline::new(
            device,
            &shader,
            "sub_emph_limit_add",
            &sub_emph_entries,
        );
        let sub_emph_limit =
            StagePipeline::new(device, &shader, "sub_emph_limit", &sub_emph_entries);
        let sub_emph_add = StagePipeline::new(device, &shader, "sub_emph_add", &sub_emph_entries);
        let fm_phase_local_scan = StagePipeline::new(
            device,
            &shader,
            "fm_phase_local_scan",
            &[
                u0,
                storage_entry(1, true),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        );
        let fm_phase_wg_scan = StagePipeline::new(
            device,
            &shader,
            "fm_phase_wg_scan",
            &[u0, storage_entry(8, false), storage_entry(9, false)],
        );
        let fm_phase_finalize = StagePipeline::new(
            device,
            &shader,
            "fm_phase_finalize",
            &[
                u0,
                storage_entry(1, true),
                storage_entry(4, false),
                storage_entry(7, false),
                storage_entry(9, false),
            ],
        );
        let build_i_rec = StagePipeline::new(
            device,
            &shader,
            "build_i_rec",
            &[
                u0,
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(6, true),
            ],
        );
        let fsm_reduce = StagePipeline::new(
            device,
            &shader,
            "fsm_reduce",
            &[
                u0,
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(10, false),
            ],
        );
        let fsm_scan_blocks = StagePipeline::new(
            device,
            &shader,
            "fsm_scan_blocks",
            &[u0, storage_entry(10, false)],
        );
        let fsm_resolve_count = StagePipeline::new(
            device,
            &shader,
            "fsm_resolve_count",
            &[
                u0,
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(10, false),
                storage_entry(11, false),
                storage_entry(12, false),
            ],
        );
        let tr_scan_blocks = StagePipeline::new(
            device,
            &shader,
            "tr_scan_blocks",
            &[u0, storage_entry(12, false), storage_entry(13, false)],
        );
        let tr_emit = StagePipeline::new(
            device,
            &shader,
            "tr_emit",
            &[
                u0,
                storage_entry(2, true),
                storage_entry(11, false),
                storage_entry(12, false),
                storage_entry(14, false),
            ],
        );

        Ok(Self {
            config: config.clone(),
            use_f64,
            carrier_table,
            chroma_lpf,
            luma_lpf,
            sub_emph,
            emph,
            fm_hpf,
            clear_count,
            chroma_prep,
            upsample3,
            sub_emph_limit_add,
            sub_emph_limit,
            sub_emph_add,
            fm_phase_local_scan,
            fm_phase_wg_scan,
            fm_phase_finalize,
            build_i_rec,
            fsm_reduce,
            fsm_scan_blocks,
            fsm_resolve_count,
            tr_scan_blocks,
            tr_emit,
        })
    }

    /// Returns the configuration this kernel was compiled with.
    pub fn config(&self) -> &RecordConfig {
        &self.config
    }

    /// Returns `true` when native `SHADER_F64` kernels are active.
    pub fn uses_shader_f64(&self) -> bool {
        self.use_f64
    }

    /// Encodes `record_track` using temporary workspace buffers without waiting on the device.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        y_bb: &wgpu::Buffer,
        cu_bb: &wgpu::Buffer,
        cv_bb: &wgpu::Buffer,
        out_transitions: &wgpu::Buffer,
        count_buf: &wgpu::Buffer,
        parity: usize,
        g0: i64,
        n_rf: usize,
    ) -> Result<(), GpuError> {
        let ws = RecordWorkspace::new(gpu, n_rf)?;
        self.encode_with_workspace(
            gpu,
            encoder,
            &ws,
            y_bb,
            cu_bb,
            cv_bb,
            out_transitions,
            count_buf,
            parity,
            g0,
            n_rf,
        )
    }

    /// Encodes `record_track` into `encoder` using pre-allocated workspace buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_workspace(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: &RecordWorkspace,
        y_bb: &wgpu::Buffer,
        cu_bb: &wgpu::Buffer,
        cv_bb: &wgpu::Buffer,
        out_transitions: &wgpu::Buffer,
        count_buf: &wgpu::Buffer,
        parity: usize,
        g0: i64,
        n_rf: usize,
    ) -> Result<(), GpuError> {
        let os = self.config.standard.os();
        if parity >= PARITY_COUNT {
            return Err(GpuError::InvalidInput(format!(
                "parity must be 0 or 1, got {parity}"
            )));
        }
        if g0.rem_euclid(os as i64) != 0 {
            return Err(GpuError::InvalidInput(format!(
                "g0 ({g0}) must be a multiple of {os}"
            )));
        }
        if n_rf > ws.max_n_rf {
            return Err(GpuError::TooLarge {
                what: "n_rf",
                len: n_rf,
                max: ws.max_n_rf,
            });
        }
        if out_transitions == count_buf {
            return Err(GpuError::InvalidInput(
                "out_transitions and count_buf must be distinct buffers".to_string(),
            ));
        }
        for (label, inp) in [("y_bb", y_bb), ("cu_bb", cu_bb), ("cv_bb", cv_bb)] {
            if inp == out_transitions || inp == count_buf {
                return Err(GpuError::InvalidInput(format!(
                    "{label} must not alias out_transitions or count_buf"
                )));
            }
        }
        if count_buf.size() < U32_BYTES {
            return Err(GpuError::InvalidInput(format!(
                "count_buf too small: need at least {U32_BYTES} bytes, got {}",
                count_buf.size()
            )));
        }

        let tot_bb = self.config.total_bb_len(n_rf)?;
        let tot_rf = tot_bb * os;
        if tot_rf > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "record_rf_samples",
                len: tot_rf,
                max: MAX_LEN,
            });
        }

        let device = gpu.device();
        if n_rf == 0 {
            self.clear_count.dispatch(
                device,
                encoder,
                "record_clear_count",
                1,
                &[wgpu::BindGroupEntry {
                    binding: 13,
                    resource: count_buf.as_entire_binding(),
                }],
            );
            return Ok(());
        }

        let needed_bb_bytes = (tot_bb as u64) * F32_BYTES;
        for (label, buf) in [("y_bb", y_bb), ("cu_bb", cu_bb), ("cv_bb", cv_bb)] {
            if buf.size() < needed_bb_bytes {
                return Err(GpuError::InvalidInput(format!(
                    "{label} buffer too small for {tot_bb} samples (need {needed_bb_bytes} bytes, got {})",
                    buf.size()
                )));
            }
        }
        if out_transitions.size() < TRANSITION_BYTES {
            return Err(GpuError::InvalidInput(format!(
                "out_transitions buffer too small: need at least {TRANSITION_BYTES} bytes, got {}",
                out_transitions.size()
            )));
        }

        let max_transitions = (out_transitions.size() / TRANSITION_BYTES).min(u32::MAX as u64) as u32;
        let phase_blocks = tot_rf.div_ceil(PHASE_BLOCK_K);
        let phase_wg = phase_blocks.div_ceil(WG_SIZE);
        let phase_spine_chunk = phase_wg.div_ceil(WG_SIZE).max(1);
        let fsm_blocks = n_rf.div_ceil(FSM_BLOCK);
        let fsm_spine_chunk = fsm_blocks.div_ceil(WG_SIZE).max(1);

        let uniforms = self.build_uniforms(
            parity,
            g0,
            n_rf,
            tot_bb,
            tot_rf,
            phase_blocks,
            phase_wg,
            phase_spine_chunk,
            fsm_blocks,
            fsm_spine_chunk,
            max_transitions,
        );
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("record_params"),
            contents: uniforms.as_bytes(),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bb_wg = tot_bb.div_ceil(WG_SIZE) as u32;
        let tot_rf_wg = tot_rf.div_ceil(WG_SIZE) as u32;
        let n_rf_wg = n_rf.div_ceil(WG_SIZE) as u32;
        let phase_wg_u32 = phase_wg as u32;
        let fsm_blocks_u32 = fsm_blocks as u32;

        // 1. Chroma preparation (PAL V-switch + horizontal burst boost) + baseband LPF.
        self.chroma_prep.dispatch(
            device,
            encoder,
            "record_chroma_prep",
            bb_wg,
            &[
                binding(0, &params_buf),
                binding(1, cu_bb),
                binding(2, cv_bb),
                binding(4, &ws.bb_cu_prep),
                binding(5, &ws.bb_cv_prep),
            ],
        );
        self.chroma_lpf.encode_with_workspace(
            gpu,
            encoder,
            &ws.bb_cu_prep,
            &ws.bb_cu,
            tot_bb,
            Initial::Zero,
            &ws.iir_ws,
        )?;
        self.chroma_lpf.encode_with_workspace(
            gpu,
            encoder,
            &ws.bb_cv_prep,
            &ws.bb_cv,
            tot_bb,
            Initial::Zero,
            &ws.iir_ws,
        )?;

        // 2. Luma baseband LPF, 3x cubic upsampling, optional sub-preemphasis, and main emphasis.
        self.luma_lpf.encode_with_workspace(
            gpu,
            encoder,
            y_bb,
            &ws.bb_y,
            tot_bb,
            Initial::Zero,
            &ws.iir_ws,
        )?;
        crate::profile::mark_fine(gpu, encoder, "1.2 chroma + luma low-pass");
        self.upsample3.dispatch(
            device,
            encoder,
            "record_upsample3_y",
            bb_wg,
            &[
                binding(0, &params_buf),
                binding(1, &ws.bb_y),
                binding(4, &ws.rf_a),
            ],
        );

        let emph_input: &wgpu::Buffer = if let Some(sub) = &self.sub_emph {
            sub.h1.encode_with_workspace(
                gpu,
                encoder,
                &ws.rf_a,
                &ws.rf_b,
                tot_rf,
                Initial::Zero,
                &ws.iir_ws,
            )?;
            if let Some(h2) = &sub.h2 {
                self.sub_emph_limit.dispatch(
                    device,
                    encoder,
                    "record_sub_emph_limit",
                    tot_rf_wg,
                    &[
                        binding(0, &params_buf),
                        binding(1, &ws.rf_b),
                        binding(2, &ws.rf_a),
                        binding(4, &ws.rf_c),
                    ],
                );
                h2.encode_with_workspace(
                    gpu,
                    encoder,
                    &ws.rf_c,
                    &ws.rf_b,
                    tot_rf,
                    Initial::Zero,
                    &ws.iir_ws,
                )?;
                self.sub_emph_add.dispatch(
                    device,
                    encoder,
                    "record_sub_emph_add",
                    tot_rf_wg,
                    &[
                        binding(0, &params_buf),
                        binding(1, &ws.rf_b),
                        binding(2, &ws.rf_a),
                        binding(4, &ws.rf_c),
                    ],
                );
            } else {
                self.sub_emph_limit_add.dispatch(
                    device,
                    encoder,
                    "record_sub_emph_limit_add",
                    tot_rf_wg,
                    &[
                        binding(0, &params_buf),
                        binding(1, &ws.rf_b),
                        binding(2, &ws.rf_a),
                        binding(4, &ws.rf_c),
                    ],
                );
            }
            &ws.rf_c
        } else {
            &ws.rf_a
        };

        crate::profile::mark_fine(gpu, encoder, "1.3 upsample + sub-emphasis");
        self.emph.encode_with_workspace(
            gpu,
            encoder,
            emph_input,
            &ws.rf_b,
            tot_rf,
            Initial::Zero,
            &ws.iir_ws,
        )?;

        // 3. Clamped luma -> FM phase integration (df32 mod-1 scan) -> carrier -> record HPF.
        crate::profile::mark_fine(gpu, encoder, "1.4 main emphasis");
        self.fm_phase_local_scan.dispatch(
            device,
            encoder,
            "record_fm_phase_local_scan",
            phase_wg_u32,
            &[
                binding(0, &params_buf),
                binding(1, &ws.rf_b),
                binding(7, &ws.phase_block_incl),
                binding(8, &ws.phase_wg_sum),
            ],
        );
        self.fm_phase_wg_scan.dispatch(
            device,
            encoder,
            "record_fm_phase_wg_scan",
            1,
            &[
                binding(0, &params_buf),
                binding(8, &ws.phase_wg_sum),
                binding(9, &ws.phase_wg_start),
            ],
        );
        self.fm_phase_finalize.dispatch(
            device,
            encoder,
            "record_fm_phase_finalize",
            phase_wg_u32,
            &[
                binding(0, &params_buf),
                binding(1, &ws.rf_b),
                binding(4, &ws.rf_a),
                binding(7, &ws.phase_block_incl),
                binding(9, &ws.phase_wg_start),
            ],
        );
        crate::profile::mark_fine(gpu, encoder, "1.5 FM phase scan");
        self.fm_hpf.encode_with_workspace(
            gpu,
            encoder,
            &ws.rf_a,
            &ws.rf_b,
            tot_rf,
            Initial::Zero,
            &ws.iir_ws,
        )?;

        // 4. Colour-under modulation sum, hysteresis FSM prefix scan, and stream compaction.
        self.build_i_rec.dispatch(
            device,
            encoder,
            "record_build_i_rec",
            n_rf_wg,
            &[
                binding(0, &params_buf),
                binding(1, &ws.rf_b),
                binding(2, &ws.bb_cu),
                binding(3, &ws.bb_cv),
                binding(4, &ws.rf_a),
                binding(6, &self.carrier_table),
            ],
        );
        crate::profile::mark_fine(gpu, encoder, "1.6 high-pass + record current");
        self.fsm_reduce.dispatch(
            device,
            encoder,
            "record_fsm_reduce",
            fsm_blocks_u32,
            &[
                binding(0, &params_buf),
                binding(1, &ws.rf_b),
                binding(2, &ws.rf_a),
                binding(10, &ws.fsm_block_max),
            ],
        );
        self.fsm_scan_blocks.dispatch(
            device,
            encoder,
            "record_fsm_scan_blocks",
            1,
            &[binding(0, &params_buf), binding(10, &ws.fsm_block_max)],
        );
        self.fsm_resolve_count.dispatch(
            device,
            encoder,
            "record_fsm_resolve_count",
            fsm_blocks_u32,
            &[
                binding(0, &params_buf),
                binding(1, &ws.rf_b),
                binding(2, &ws.rf_a),
                binding(10, &ws.fsm_block_max),
                binding(11, &ws.packed_flags),
                binding(12, &ws.wg_tr_counts),
            ],
        );
        self.tr_scan_blocks.dispatch(
            device,
            encoder,
            "record_tr_scan_blocks",
            1,
            &[
                binding(0, &params_buf),
                binding(12, &ws.wg_tr_counts),
                binding(13, count_buf),
            ],
        );
        self.tr_emit.dispatch(
            device,
            encoder,
            "record_tr_emit",
            fsm_blocks_u32,
            &[
                binding(0, &params_buf),
                binding(2, &ws.rf_a),
                binding(11, &ws.packed_flags),
                binding(12, &ws.wg_tr_counts),
                binding(14, out_transitions),
            ],
        );

        Ok(())
    }

    /// Uploads `(y, cu, cv)`, records one track on the GPU, and downloads emitted `GpuTransition`s.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        gpu: &Gpu,
        y: &[f32],
        cu: &[f32],
        cv: &[f32],
        parity: usize,
        g0: i64,
        n_rf: usize,
    ) -> Result<Vec<GpuTransition>, GpuError> {
        let tot_bb = self.config.total_bb_len(n_rf)?;
        if n_rf == 0 {
            if y.len() != cu.len() || cu.len() != cv.len() || (!y.is_empty() && y.len() != tot_bb)
            {
                return Err(GpuError::InvalidInput(format!(
                    "for n_rf == 0, y/cu/cv lengths ({}, {}, {}) must all be 0 or {tot_bb}",
                    y.len(),
                    cu.len(),
                    cv.len()
                )));
            }
            if parity >= PARITY_COUNT {
                return Err(GpuError::InvalidInput(format!(
                    "parity must be 0 or 1, got {parity}"
                )));
            }
            if g0.rem_euclid(self.config.standard.os() as i64) != 0 {
                return Err(GpuError::InvalidInput(format!(
                    "g0 ({g0}) must be a multiple of {}",
                    self.config.standard.os()
                )));
            }
            return Ok(Vec::new());
        }

        let tot_rf = self.config.total_rf_len(n_rf)?;
        if tot_rf > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "record_rf_samples",
                len: tot_rf,
                max: MAX_LEN,
            });
        }

        if y.len() != tot_bb || cu.len() != tot_bb || cv.len() != tot_bb {
            return Err(GpuError::InvalidInput(format!(
                "baseband plane lengths ({}, {}, {}) do not match expected {tot_bb}",
                y.len(),
                cu.len(),
                cv.len()
            )));
        }

        let y_buf = gpu.upload_f32(y, "record_y_bb");
        let cu_buf = gpu.upload_f32(cu, "record_cu_bb");
        let cv_buf = gpu.upload_f32(cv, "record_cv_bb");

        let device = gpu.device();
        let out_transitions = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("record_out_transitions"),
            // At most one threshold crossing can occur per RF step.
            size: (n_rf as u64) * TRANSITION_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let count_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("record_count_buf"),
            size: U32_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("record_track_run"),
        });
        self.encode(
            gpu,
            &mut encoder,
            &y_buf,
            &cu_buf,
            &cv_buf,
            &out_transitions,
            &count_buf,
            parity,
            g0,
            n_rf,
        )?;
        gpu.queue().submit(Some(encoder.finish()));

        let count = download_u32_scalar(gpu, &count_buf) as usize;
        Ok(download_transitions(gpu, &out_transitions, count))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_uniforms(
        &self,
        parity: usize,
        g0: i64,
        n_rf: usize,
        tot_bb: usize,
        tot_rf: usize,
        phase_blocks: usize,
        phase_wg: usize,
        phase_spine_chunk: usize,
        fsm_blocks: usize,
        fsm_spine_chunk: usize,
        max_transitions: u32,
    ) -> RecordUniformPlan {
        let std = self.config.standard;
        let os = std.os() as i64;
        let pad_bb = self.config.pad_bb();
        let bb_per_line = std.bb_per_line() as i64;
        let rf_per_line = std.rf_per_line() as i64;

        let bb0 = g0.div_euclid(os) - pad_bb as i64;
        let bb0_line_mod2 = bb0.div_euclid(bb_per_line).rem_euclid(2) as u32;
        let bb0_col = bb0.rem_euclid(bb_per_line) as u32;

        let rf_line0_mod8 = g0.div_euclid(rf_per_line).rem_euclid(LINE_ROT_SLOTS as i64);
        let rf_r0 = g0.rem_euclid(rf_per_line) as u32;

        let (burst_start, burst_len, v_switch_en) = match std {
            VideoStandard::Ntsc => (
                ntsc::consts::BURST_START as u32,
                ntsc::consts::BURST_LEN as u32,
                0u32,
            ),
            VideoStandard::Pal => (
                pal::consts::BURST_START as u32,
                pal::consts::BURST_LEN as u32,
                1u32,
            ),
        };

        let mut line_rot = [[0.0f32; 4]; LINE_ROT_SLOTS];
        for (k, slot) in line_rot.iter_mut().enumerate() {
            let line_idx = (rf_line0_mod8 + k as i64).rem_euclid(LINE_ROT_SLOTS as i64);
            let (rc, rs) = match std {
                VideoStandard::Ntsc => ntsc::record::line_rotation(parity, line_idx),
                VideoStandard::Pal => pal::record::line_rotation(parity, line_idx),
            };
            *slot = [rc, rs, 0.0, 0.0];
        }

        let offset_hz = if parity == 1 {
            self.config.carrier_interleave_hz
        } else {
            0.0
        };
        let f0 = (std.f_sync_tip() + offset_hz) * (1.0 + self.config.fm_freq_error);
        let df_per_ire = std.hz_per_ire() * self.config.fm_deviation_scale;
        let fs_rf = std.fs_rf();
        let fm_c0 = (f0 - f64::from(std.sync_ire()) * df_per_ire) / fs_rf;
        let fm_c1 = df_per_ire / fs_rf;

        let (sub_gain, sub_clip) = match &self.sub_emph {
            Some(sub) => (sub.gain, sub.clip),
            None => (0.0, 1.0),
        };

        let prepared = PreparedRecordParams {
            tot_bb: tot_bb as u32,
            tot_rf: tot_rf as u32,
            n_rf: n_rf as u32,
            pad_bb: pad_bb as u32,

            off_rf: (pad_bb * std.os()) as u32,
            bb0_line_mod2,
            bb0_col,
            rf_r0,

            burst_start,
            burst_end: burst_start + burst_len,
            v_switch_en,
            phase_blocks: phase_blocks as u32,

            phase_wg: phase_wg as u32,
            phase_spine_chunk: phase_spine_chunk as u32,
            fsm_blocks: fsm_blocks as u32,
            fsm_spine_chunk: fsm_spine_chunk as u32,

            max_transitions,
            burst_boost: f64::from(self.config.burst_boost),
            sub_gain,
            sub_clip,
            dark_clip_ire: f64::from(self.config.dark_clip_ire),
            white_clip_ire: f64::from(self.config.white_clip_ire),
            chroma_amp: self.config.chroma_level / CHROMA_LEVEL_SCALE,
            drive_offset: self.config.drive_offset,
            relay_threshold: self.config.relay_threshold,
            fm_c0,
            fm_c1,
            line_rot,
        };

        if self.use_f64 {
            RecordUniformPlan::F64(prepared.to_f64())
        } else {
            RecordUniformPlan::Df32(prepared.to_f32())
        }
    }
}

fn validate_config(config: &RecordConfig) -> Result<(), GpuError> {
    let std = config.standard;
    let fs_bb = std.fs_bb();
    let fs_rf = std.fs_rf();
    let nyq_bb = 0.5 * fs_bb;
    let nyq_rf = 0.5 * fs_rf;

    let finite_f64 = [
        ("luma_lpf_hz", config.luma_lpf_hz),
        ("emph_tau", config.emph_tau),
        ("emph_ratio", config.emph_ratio),
        ("fm_freq_error", config.fm_freq_error),
        ("fm_deviation_scale", config.fm_deviation_scale),
        ("fm_hpf_hz", config.fm_hpf_hz),
        ("chroma_lpf_hz", config.chroma_lpf_hz),
        ("chroma_level", config.chroma_level),
        ("carrier_interleave_hz", config.carrier_interleave_hz),
        ("relay_threshold", config.relay_threshold),
        ("drive_offset", config.drive_offset),
    ];
    for (name, val) in finite_f64 {
        if !val.is_finite() {
            return Err(GpuError::InvalidInput(format!("{name} must be finite, got {val}")));
        }
    }
    let finite_f32 = [
        ("white_clip_ire", config.white_clip_ire),
        ("dark_clip_ire", config.dark_clip_ire),
        ("burst_boost", config.burst_boost),
    ];
    for (name, val) in finite_f32 {
        if !val.is_finite() {
            return Err(GpuError::InvalidInput(format!("{name} must be finite, got {val}")));
        }
    }

    if !(0.0 < config.luma_lpf_hz && config.luma_lpf_hz < nyq_bb) {
        return Err(GpuError::InvalidInput(format!(
            "luma_lpf_hz ({}) must lie in (0, {nyq_bb})",
            config.luma_lpf_hz
        )));
    }
    if !(0.0 < config.chroma_lpf_hz && config.chroma_lpf_hz < nyq_bb) {
        return Err(GpuError::InvalidInput(format!(
            "chroma_lpf_hz ({}) must lie in (0, {nyq_bb})",
            config.chroma_lpf_hz
        )));
    }
    if !(0.0 < config.fm_hpf_hz && config.fm_hpf_hz < nyq_rf) {
        return Err(GpuError::InvalidInput(format!(
            "fm_hpf_hz ({}) must lie in (0, {nyq_rf})",
            config.fm_hpf_hz
        )));
    }
    if config.emph_tau <= 0.0 || config.emph_ratio <= 0.0 {
        return Err(GpuError::InvalidInput(format!(
            "emph_tau ({}) and emph_ratio ({}) must be positive",
            config.emph_tau, config.emph_ratio
        )));
    }
    if config.dark_clip_ire > config.white_clip_ire {
        return Err(GpuError::InvalidInput(format!(
            "dark_clip_ire ({}) must not exceed white_clip_ire ({})",
            config.dark_clip_ire, config.white_clip_ire
        )));
    }
    if config.relay_threshold < 0.0 {
        return Err(GpuError::InvalidInput(format!(
            "relay_threshold ({}) must be non-negative",
            config.relay_threshold
        )));
    }

    if let Some(se) = &config.sub_emphasis {
        let fields = [
            ("sub_emphasis.hp_hz", se.hp_hz),
            ("sub_emphasis.lp_hz", se.lp_hz),
            ("sub_emphasis.gain", se.gain),
            ("sub_emphasis.clip_ire", se.clip_ire),
            ("sub_emphasis.post_hp_hz", se.post_hp_hz),
            ("sub_emphasis.fs_rf", se.fs_rf),
        ];
        for (name, val) in fields {
            if !val.is_finite() {
                return Err(GpuError::InvalidInput(format!("{name} must be finite, got {val}")));
            }
        }
        if !se.is_off() {
            if (se.fs_rf - fs_rf).abs() > 1.0 {
                return Err(GpuError::InvalidInput(format!(
                    "sub_emphasis.fs_rf ({}) does not match standard RF rate ({fs_rf})",
                    se.fs_rf
                )));
            }
            if !(0.0 < se.hp_hz && se.hp_hz < nyq_rf) {
                return Err(GpuError::InvalidInput(format!(
                    "sub_emphasis.hp_hz ({}) must lie in (0, {nyq_rf})",
                    se.hp_hz
                )));
            }
            if !(0.0..nyq_rf).contains(&se.lp_hz) {
                return Err(GpuError::InvalidInput(format!(
                    "sub_emphasis.lp_hz ({}) must lie in [0, {nyq_rf})",
                    se.lp_hz
                )));
            }
            if !(0.0..nyq_rf).contains(&se.post_hp_hz) {
                return Err(GpuError::InvalidInput(format!(
                    "sub_emphasis.post_hp_hz ({}) must lie in [0, {nyq_rf})",
                    se.post_hp_hz
                )));
            }
        }
    }

    Ok(())
}

fn build_sub_emphasis(
    gpu: &Gpu,
    sub: Option<&SubDeemphasisParams>,
    fs_rf: f64,
) -> Result<Option<SubEmphasisStages>, GpuError> {
    let Some(se) = sub else {
        return Ok(None);
    };
    if se.is_off() {
        return Ok(None);
    }

    let mut h1_secs = vec![BiquadCoeffs::one_pole_hp(se.hp_hz, fs_rf)];
    if se.lp_hz > 0.0 {
        h1_secs.push(BiquadCoeffs::one_pole_lp(se.lp_hz, fs_rf));
    }
    let h1 = IirCascade::new(gpu, &h1_secs)?;
    let h2 = if se.post_hp_hz > 0.0 {
        Some(IirCascade::new(
            gpu,
            &[BiquadCoeffs::one_pole_hp(se.post_hp_hz, fs_rf)],
        )?)
    } else {
        None
    };

    Ok(Some(SubEmphasisStages {
        h1,
        h2,
        gain: se.gain,
        clip: se.clip_ire,
    }))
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

fn binding(idx: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding: idx,
        resource: buf.as_entire_binding(),
    }
}

fn download_bytes(gpu: &Gpu, buf: &wgpu::Buffer, byte_len: u64, label: &str) -> Vec<u8> {
    if byte_len == 0 {
        return Vec::new();
    }
    let device = gpu.device();
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("record_download_staging"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some(label),
    });
    encoder.copy_buffer_to_buffer(buf, 0, &staging, 0, byte_len);
    gpu.queue().submit(Some(encoder.finish()));

    let (tx, rx) = mpsc::channel();
    staging.slice(..).map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll failed during record download");
    rx.recv()
        .expect("buffer map callback dropped")
        .expect("failed to map staging buffer for read");

    let bytes = {
        let view = staging
            .slice(..)
            .get_mapped_range()
            .expect("failed to get mapped buffer range");
        view.to_vec()
    };
    staging.unmap();
    bytes
}

fn download_u32_scalar(gpu: &Gpu, buf: &wgpu::Buffer) -> u32 {
    let raw = download_bytes(gpu, buf, U32_BYTES, "record_download_count");
    let words: &[u32] = bytemuck::cast_slice(&raw);
    words[0]
}

fn download_transitions(gpu: &Gpu, buf: &wgpu::Buffer, count: usize) -> Vec<GpuTransition> {
    if count == 0 {
        return Vec::new();
    }
    let byte_len = (count as u64) * TRANSITION_BYTES;
    let raw = download_bytes(gpu, buf, byte_len, "record_download_transitions");
    bytemuck::cast_slice::<u8, GpuTransition>(&raw).to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SynthSource;

    impl SynthSource {
        fn fill_planes(&self, bb_start: i64, y: &mut [f32], cu: &mut [f32], cv: &mut [f32]) {
            for (idx, ((yo, uo), vo)) in y.iter_mut().zip(cu.iter_mut()).zip(cv.iter_mut()).enumerate()
            {
                let k = (bb_start + idx as i64) as f64;
                *yo = (25.0 + 55.0 * (k * 0.037).sin() + 10.0 * (k * 0.19).cos()) as f32;
                *uo = (35.0 * (k * 0.023).cos()) as f32;
                *vo = (-28.0 * (k * 0.031).sin()) as f32;
            }
        }
    }

    impl ntsc::record::VideoSource for SynthSource {
        fn fill(&self, bb_start: i64, y: &mut [f32], cu: &mut [f32], cv: &mut [f32]) {
            self.fill_planes(bb_start, y, cu, cv);
        }
    }

    impl pal::record::VideoSource for SynthSource {
        fn fill(&self, bb_start: i64, y: &mut [f32], cu: &mut [f32], cv: &mut [f32]) {
            self.fill_planes(bb_start, y, cu, cv);
        }
    }

    fn compare_transitions(label: &str, gpu: &[GpuTransition], cpu: &[(f64, i8)]) -> f64 {
        assert_eq!(
            gpu.len(),
            cpu.len(),
            "{label}: transition count mismatch (gpu={}, cpu={})",
            gpu.len(),
            cpu.len()
        );
        let mut max_dt = 0.0f64;
        for (i, (&g, &(ct, cs))) in gpu.iter().zip(cpu).enumerate() {
            let (gt, gs) = unpack_transition(g);
            assert_eq!(gs, cs, "{label}: polarity mismatch at {i}");
            let dt = (gt - ct).abs();
            max_dt = max_dt.max(dt);
            assert!(
                dt <= 1.0e-4,
                "{label}: timing error at {i}: |{gt} - {ct}| = {dt:.3e}"
            );
        }
        max_dt
    }

    #[test]
    fn record_f64_and_portable_match_core() {
        let Ok(gpu_default) = Gpu::new() else {
            return;
        };
        let gpu_portable = Gpu::new_portable().expect("portable GPU context failed");

        let src = SynthSource;
        let g0_ntsc = 12 * ntsc::consts::RF_PER_LINE as i64 + 138;
        let n_ntsc = 8 * ntsc::consts::RF_PER_LINE;
        let pad_ntsc = WARMUP_LINES_BB * ntsc::consts::BB_PER_LINE;
        let tot_ntsc = n_ntsc / ntsc::consts::OS + 2 * pad_ntsc;
        let bb0_ntsc = g0_ntsc / (ntsc::consts::OS as i64) - (pad_ntsc as i64);
        let (mut y_n, mut cu_n, mut cv_n) =
            (vec![0.0; tot_ntsc], vec![0.0; tot_ntsc], vec![0.0; tot_ntsc]);
        ntsc::record::VideoSource::fill(&src, bb0_ntsc, &mut y_n, &mut cu_n, &mut cv_n);

        let ntsc_default_p = ntsc::record::RecordParams::default();
        let ntsc_lp_p = ntsc::record::RecordParams {
            sub_emphasis: ntsc::emphasis::SubEmphasisParams::for_speed(ntsc::format::TapeSpeed::Lp),
            carrier_interleave_hz: ntsc::consts::FH / 2.0,
            ..Default::default()
        };

        let g0_pal = 15 * pal::consts::RF_PER_LINE as i64 + 210;
        let n_pal = 8 * pal::consts::RF_PER_LINE;
        let pad_pal = WARMUP_LINES_BB * pal::consts::BB_PER_LINE;
        let tot_pal = n_pal / pal::consts::OS + 2 * pad_pal;
        let bb0_pal = g0_pal / (pal::consts::OS as i64) - (pad_pal as i64);
        let (mut y_p, mut cu_p, mut cv_p) =
            (vec![0.0; tot_pal], vec![0.0; tot_pal], vec![0.0; tot_pal]);
        pal::record::VideoSource::fill(&src, bb0_pal, &mut y_p, &mut cu_p, &mut cv_p);

        let pal_p = pal::record::RecordParams::default();

        let cpu_ntsc_def: Vec<(f64, i8)> =
            ntsc::record::record_track(&src, &ntsc_default_p, 0, g0_ntsc, n_ntsc)
                .into_iter()
                .map(|c| (c.t, c.s))
                .collect();
        let cpu_ntsc_lp: Vec<(f64, i8)> =
            ntsc::record::record_track(&src, &ntsc_lp_p, 1, g0_ntsc, n_ntsc)
                .into_iter()
                .map(|c| (c.t, c.s))
                .collect();
        let cpu_pal: Vec<(f64, i8)> = pal::record::record_track(&src, &pal_p, 1, g0_pal, n_pal)
            .into_iter()
            .map(|c| (c.t, c.s))
            .collect();

        for (tag, gpu, expect_f64) in [
            ("default", &gpu_default, gpu_default.has_shader_f64()),
            ("portable", &gpu_portable, false),
        ] {
            let k_n = RecordKernel::new(gpu, &RecordConfig::from_ntsc(&ntsc_default_p))
                .expect("ntsc kernel should compile");
            assert_eq!(k_n.uses_shader_f64(), expect_f64);
            let tr_n = k_n
                .run(gpu, &y_n, &cu_n, &cv_n, 0, g0_ntsc, n_ntsc)
                .expect("ntsc record should succeed");
            let dt_n = compare_transitions(&format!("{tag}_ntsc"), &tr_n, &cpu_ntsc_def);

            let k_lp = RecordKernel::new(gpu, &RecordConfig::from_ntsc(&ntsc_lp_p))
                .expect("ntsc lp kernel should compile");
            assert_eq!(k_lp.uses_shader_f64(), expect_f64);
            let tr_lp = k_lp
                .run(gpu, &y_n, &cu_n, &cv_n, 1, g0_ntsc, n_ntsc)
                .expect("ntsc lp record should succeed");
            let dt_lp = compare_transitions(&format!("{tag}_ntsc_lp"), &tr_lp, &cpu_ntsc_lp);

            let k_pal = RecordKernel::new(gpu, &RecordConfig::from_pal(&pal_p))
                .expect("pal kernel should compile");
            assert_eq!(k_pal.uses_shader_f64(), expect_f64);
            let tr_pal = k_pal
                .run(gpu, &y_p, &cu_p, &cv_p, 1, g0_pal, n_pal)
                .expect("pal record should succeed");
            let dt_pal = compare_transitions(&format!("{tag}_pal"), &tr_pal, &cpu_pal);

            eprintln!(
                "record {tag} f64={expect_f64}: max_dt ntsc={dt_n:.3e} lp={dt_lp:.3e} pal={dt_pal:.3e}"
            );
        }

        // Compare full-track PAL frame between default (f64) and portable (df32) vs CPU.
        let w = pal::consts::ACTIVE_W;
        let h = pal::consts::ACTIVE_H;
        let mut rgb = vec![0u8; w * h * 3];
        for row in 0..h {
            for col in 0..w {
                let idx = (row * w + col) * 3;
                let bar = (col * 8) / w;
                let lum = ((row * 255) / h) as u8;
                rgb[idx] = if (bar & 4) != 0 { 220 } else { lum };
                rgb[idx + 1] = if (bar & 2) != 0 { 220 } else { lum / 2 };
                rgb[idx + 2] = if (bar & 1) != 0 { 220 } else { 255 - lum };
            }
        }
        let frame_bb = pal::video::encode_frame(&pal::video::Frame { w, h, rgb });
        let store = pal::record::FrameStore::new(vec![frame_bb]);
        let full_g0 = pal::consts::switch_time(1) - (pal::consts::TRACK_MARGIN_RF as i64);
        let full_n = pal::consts::FIELD_RF + 2 * pal::consts::TRACK_MARGIN_RF;
        let full_pad = WARMUP_LINES_BB * pal::consts::BB_PER_LINE;
        let full_tot = full_n / pal::consts::OS + 2 * full_pad;
        let full_bb0 = full_g0 / (pal::consts::OS as i64) - (full_pad as i64);
        let (mut fy, mut fcu, mut fcv) = (vec![0.0; full_tot], vec![0.0; full_tot], vec![0.0; full_tot]);
        pal::record::VideoSource::fill(&store, full_bb0, &mut fy, &mut fcu, &mut fcv);
        let full_cpu: Vec<(f64, i8)> = pal::record::record_track(&store, &pal_p, 1, full_g0, full_n)
            .into_iter()
            .map(|c| (c.t, c.s))
            .collect();
        for (tag, gpu) in [("default", &gpu_default), ("portable", &gpu_portable)] {
            let k = RecordKernel::new(gpu, &RecordConfig::from_pal(&pal_p)).unwrap();
            let tr = k.run(gpu, &fy, &fcu, &fcv, 1, full_g0, full_n).unwrap();
            let dt_full = compare_transitions(&format!("{tag}_full_pal_bars"), &tr, &full_cpu);
            eprintln!("full_pal_bars {tag} f64={}: max_dt={dt_full:.3e}", k.uses_shader_f64());
        }
    }
}

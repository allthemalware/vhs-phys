//! GPU feed-forward AGC and dropout compensator (DOC) kernels.

use std::sync::{Mutex, mpsc};

use bytemuck::{Pod, Zeroable};
use vhsphys_core::consts::{rf_samples, FS_RF, OS, RF_PER_LINE};
use vhsphys_core::electronics::DeckParams;
use wgpu::util::DeviceExt;

use crate::context::{Gpu, GpuError};
use crate::MAX_LEN;

/// Compute workgroup width matching `agc.wgsl` and `doc.wgsl`.
const WG_SIZE: usize = 256;

/// Samples processed sequentially by each thread block in scan passes.
const BLOCK_K: usize = 8;

/// Coalesced residue-line workgroup width for 1H recirculation in `doc.wgsl`.
const RECIRC_WG_SIZE: usize = 64;

/// Number of binary powers `coeff^(BLOCK_K * 2^p)` uploaded per scan (`p = 0..19`).
const NUM_POWS: usize = 19;

/// Maximum samples averaged to initialize the feed-forward AGC level (`electronics.rs`).
const AGC_INIT_WINDOW: usize = 4000;

/// Default minimum AGC gain floor (`electronics.rs`).
const DEFAULT_AGC_MIN_GAIN: f64 = 0.25;

/// Smallest carrier level the core's AGC divides by (`electronics.rs`).
const CORE_AGC_MIN_LEVEL: f32 = 1.0e-6;

/// Dropout detector envelope decay time constant in seconds (`electronics.rs`).
const DOC_ENV_TAU_SEC: f64 = 0.35e-6;

/// Default DeckParams-aligned AGC parameters.
const DEFAULT_FM_GAIN: f64 = 1.0;
const DEFAULT_AGC_MS: f64 = 6.0;
const DEFAULT_AGC_TARGET: f64 = 0.6;
const DEFAULT_AGC_MAX_GAIN: f64 = 6.0;

/// Default DeckParams-aligned DOC parameters.
const DEFAULT_DOC_TRIP: f64 = 0.30;
const DEFAULT_DOC_RELEASE: f64 = 0.45;
const DEFAULT_DOC_RECIRCULATION: f64 = 1.0;

/// Byte size constants for storage and scratch allocations.
const F32_BYTES: u64 = std::mem::size_of::<f32>() as u64;
const U32_BYTES: u64 = std::mem::size_of::<u32>() as u64;
const VEC2_F32_BYTES: u64 = 2 * F32_BYTES;
const VEC4_F32_BYTES: u64 = 4 * F32_BYTES;

/// Minimum storage buffer size so empty bindings remain valid.
const MIN_BUFFER_BYTES: u64 = 4;

/// Compiled WGSL sources.
const AGC_SHADER_SRC: &str = include_str!("shaders/agc.wgsl");
const AGC_F64_SHADER_SRC: &str = include_str!("shaders/agc_f64.wgsl");
const DOC_SHADER_SRC: &str = include_str!("shaders/doc.wgsl");

/// Maximum number of immutable uniform parameter buffers cached per kernel.
const UNIFORM_CACHE_CAP: usize = 8;

const AGC_PARAMS_BYTES: usize = std::mem::size_of::<AgcParamsGpu>();
const AGC_PARAMS_F64_BYTES: usize = std::mem::size_of::<AgcParamsF64Gpu>();
const DOC_PARAMS_BYTES: usize = std::mem::size_of::<DocParamsGpu>();

const _: () = assert!(AGC_PARAMS_F64_BYTES == 384);

type UniformCache<const N: usize> = Mutex<Vec<([u8; N], wgpu::Buffer)>>;

fn cached_uniform<const N: usize>(
    cache: &UniformCache<N>,
    device: &wgpu::Device,
    label: &str,
    bytes: &[u8],
) -> wgpu::Buffer {
    let mut guard = cache.lock().expect("uniform cache mutex poisoned");
    if let Some((_, buf)) = guard.iter().find(|(k, _)| k.as_slice() == bytes) {
        return buf.clone();
    }
    let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage: wgpu::BufferUsages::UNIFORM,
    });
    if guard.len() >= UNIFORM_CACHE_CAP {
        guard.remove(0);
    }
    let key: [u8; N] = bytes.try_into().expect("uniform byte size mismatch");
    guard.push((key, buf.clone()));
    buf
}

/// Parameters controlling the feed-forward AGC stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AgcParams {
    /// Gain applied ahead of the AGC envelope detector.
    pub fm_gain: f64,
    /// AGC level-follower time constant in milliseconds.
    pub agc_ms: f64,
    /// Target rectified envelope reference level.
    pub reference: f64,
    /// Maximum allowed AGC gain.
    pub max_gain: f64,
    /// Minimum allowed AGC gain (defaults to `0.25`).
    pub min_gain: f64,
    /// RF sample rate in Hz.
    pub fs_rf: f64,
    /// Enables feed-forward AGC level control; when false only `fm_gain` is applied.
    pub enabled: bool,
}

impl Default for AgcParams {
    fn default() -> Self {
        Self {
            fm_gain: DEFAULT_FM_GAIN,
            agc_ms: DEFAULT_AGC_MS,
            reference: DEFAULT_AGC_TARGET,
            max_gain: DEFAULT_AGC_MAX_GAIN,
            min_gain: DEFAULT_AGC_MIN_GAIN,
            fs_rf: FS_RF,
            enabled: true,
        }
    }
}

impl AgcParams {
    /// Builds AGC parameters from `DeckParams` and the active RF sample rate.
    pub fn from_deck(p: &DeckParams, fs_rf: f64) -> Self {
        let reference = if p.agc_enabled { p.agc_target } else { 1.0 };
        Self {
            fm_gain: p.fm_gain,
            agc_ms: p.agc_ms,
            reference,
            max_gain: p.agc_max_gain,
            min_gain: DEFAULT_AGC_MIN_GAIN,
            fs_rf,
            enabled: p.agc_enabled,
        }
    }
}

/// Parameters controlling the dropout compensator (DOC) stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DocParams {
    /// AGC envelope reference level used as initial envelope `env[-1]` and threshold scale.
    pub reference: f64,
    /// Trip threshold as a fraction of `reference` (e.g. `0.30`).
    pub trip: f64,
    /// Release threshold as a fraction of `reference` (e.g. `0.45`).
    pub release: f64,
    /// Gain applied per 1H line recirculation (`0.85` glass, `1.0` CCD).
    pub recirculation: f64,
    /// RF sample rate in Hz.
    pub fs_rf: f64,
    /// RF samples per horizontal line (`2730` for both NTSC and PAL).
    pub line_len: usize,
    /// Enables dropout detection and 1H recirculation; when false clears `doc_mask` only.
    pub enabled: bool,
}

impl Default for DocParams {
    fn default() -> Self {
        Self {
            reference: DEFAULT_AGC_TARGET,
            trip: DEFAULT_DOC_TRIP,
            release: DEFAULT_DOC_RELEASE,
            recirculation: DEFAULT_DOC_RECIRCULATION,
            fs_rf: FS_RF,
            line_len: RF_PER_LINE,
            enabled: true,
        }
    }
}

impl DocParams {
    /// Builds DOC parameters from `DeckParams`, RF sample rate, and line length.
    pub fn from_deck(p: &DeckParams, fs_rf: f64, line_len: usize) -> Self {
        let reference = if p.agc_enabled { p.agc_target } else { 1.0 };
        Self {
            reference,
            trip: p.doc_trip,
            release: p.doc_release,
            recirculation: p.doc_recirculation,
            fs_rf,
            line_len,
            enabled: p.doc_enabled,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AgcParamsGpu {
    n: u32,
    num_blocks: u32,
    num_wg: u32,
    spine_chunk: u32,
    spine_log2_chunk: u32,
    zero_guard: u32,
    k_init: u32,
    _pad0: u32,
    fm_gain: f32,
    reference: f32,
    min_gain: f32,
    max_gain: f32,
    decay_alpha: [f32; 4],
    decay_pows: [[f32; 4]; NUM_POWS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AgcParamsF64Gpu {
    n: u32,
    num_blocks: u32,
    num_wg: u32,
    spine_chunk: u32,
    spine_log2_chunk: u32,
    zero_guard: u32,
    k_init: u32,
    _pad0: u32,
    fm_gain: f64,
    reference: f64,
    min_gain: f64,
    max_gain: f64,
    decay: f64,
    alpha: f64,
    decay_pows: [[f64; 2]; NUM_POWS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DocParamsGpu {
    n: u32,
    num_blocks: u32,
    num_wg: u32,
    spine_chunk: u32,
    spine_log2_chunk: u32,
    line_len: u32,
    active_residues: u32,
    bb_len: u32,
    os: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    reference: f32,
    gamma: f32,
    trip: f32,
    rel: f32,
    recirculation: f32,
    _fpad0: f32,
    _fpad1: f32,
    _fpad2: f32,
    gamma_pows: [[f32; 4]; NUM_POWS],
}

fn split_df32(v: f64) -> [f32; 2] {
    // Flush subnormal decay powers cleanly so GPU backends with FTZ never diverge.
    if v.abs() < f32::MIN_POSITIVE as f64 {
        return [0.0, 0.0];
    }
    let hi = v as f32;
    let lo = (v - hi as f64) as f32;
    [hi, lo]
}

fn spine_chunk_for_wg(num_wg: usize) -> (u32, u32) {
    if num_wg <= WG_SIZE {
        (1, 0)
    } else if num_wg <= WG_SIZE * 2 {
        (2, 1)
    } else if num_wg <= WG_SIZE * 4 {
        (4, 2)
    } else {
        (8, 3)
    }
}

fn validate_agc_params(p: &AgcParams) -> Result<(), GpuError> {
    if !p.fm_gain.is_finite() {
        return Err(GpuError::InvalidInput(format!(
            "fm_gain must be finite, got {}",
            p.fm_gain
        )));
    }
    if p.enabled {
        if !p.agc_ms.is_finite() || p.agc_ms <= 0.0 {
            return Err(GpuError::InvalidInput(format!(
                "agc_ms must be finite and positive, got {}",
                p.agc_ms
            )));
        }
        if !p.fs_rf.is_finite() || p.fs_rf <= 0.0 {
            return Err(GpuError::InvalidInput(format!(
                "fs_rf must be finite and positive, got {}",
                p.fs_rf
            )));
        }
        if !p.reference.is_finite() || p.reference < 0.0 {
            return Err(GpuError::InvalidInput(format!(
                "reference must be finite and non-negative, got {}",
                p.reference
            )));
        }
        if !p.min_gain.is_finite() || p.min_gain < 0.0 {
            return Err(GpuError::InvalidInput(format!(
                "min_gain must be finite and non-negative, got {}",
                p.min_gain
            )));
        }
        if !p.max_gain.is_finite() || p.max_gain < p.min_gain {
            return Err(GpuError::InvalidInput(format!(
                "max_gain ({}) must be finite and >= min_gain ({})",
                p.max_gain, p.min_gain
            )));
        }
    }
    Ok(())
}

fn validate_doc_params(p: &DocParams) -> Result<(), GpuError> {
    if !p.reference.is_finite() || p.reference < 0.0 {
        return Err(GpuError::InvalidInput(format!(
            "reference must be finite and non-negative, got {}",
            p.reference
        )));
    }
    if !p.trip.is_finite() || p.trip < 0.0 {
        return Err(GpuError::InvalidInput(format!(
            "trip must be finite and non-negative, got {}",
            p.trip
        )));
    }
    if !p.release.is_finite() || p.release < 0.0 {
        return Err(GpuError::InvalidInput(format!(
            "release must be finite and non-negative, got {}",
            p.release
        )));
    }
    if !p.recirculation.is_finite() || p.recirculation < 0.0 {
        return Err(GpuError::InvalidInput(format!(
            "recirculation must be finite and non-negative, got {}",
            p.recirculation
        )));
    }
    if !p.fs_rf.is_finite() || p.fs_rf <= 0.0 {
        return Err(GpuError::InvalidInput(format!(
            "fs_rf must be finite and positive, got {}",
            p.fs_rf
        )));
    }
    if p.line_len == 0 || p.line_len > MAX_LEN {
        return Err(GpuError::InvalidInput(format!(
            "line_len must be in 1..={MAX_LEN}, got {}",
            p.line_len
        )));
    }
    Ok(())
}

fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

/// Allocates a zeroed `u32` storage buffer sized for `len` words.
pub fn storage_u32(gpu: &Gpu, len: usize, label: &str) -> wgpu::Buffer {
    let byte_len = len
        .checked_mul(U32_BYTES as usize)
        .expect("u32 buffer byte length overflow") as u64;
    gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: byte_len.max(MIN_BUFFER_BYTES),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Allocates a `u32` storage buffer initialized with `data`.
pub fn upload_u32(gpu: &Gpu, data: &[u32], label: &str) -> wgpu::Buffer {
    if data.is_empty() {
        return storage_u32(gpu, 0, label);
    }
    gpu.device()
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        })
}

/// Blocks until `len` `u32` words are copied from `buf` and returned on the host.
pub fn download_u32(gpu: &Gpu, buf: &wgpu::Buffer, len: usize) -> Vec<u32> {
    if len == 0 {
        return Vec::new();
    }
    let byte_len = (len as u64) * U32_BYTES;
    let staging = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("download_u32_staging"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("download_u32"),
        });
    encoder.copy_buffer_to_buffer(buf, 0, &staging, 0, byte_len);
    gpu.queue().submit(Some(encoder.finish()));

    let (tx, rx) = mpsc::channel();
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
    gpu.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll failed during u32 buffer download");
    rx.recv()
        .expect("u32 buffer map callback dropped")
        .expect("failed to map u32 staging buffer for read");

    let data = {
        let view = staging
            .slice(..)
            .get_mapped_range()
            .expect("failed to get mapped u32 buffer range");
        bytemuck::cast_slice::<u8, u32>(&view).to_vec()
    };
    staging.unmap();
    data
}

/// Reusable GPU scratch workspace for `AgcKernel`.
pub struct AgcWorkspace {
    max_len: usize,
    block_incl: wgpu::Buffer,
    wg_sum: wgpu::Buffer,
    wg_start: wgpu::Buffer,
    meta: wgpu::Buffer,
}

impl AgcWorkspace {
    /// Preallocates AGC scan buffers capable of handling up to `max_len <= MAX_LEN` samples.
    pub fn new(gpu: &Gpu, max_len: usize) -> Result<Self, GpuError> {
        if max_len > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len: max_len,
                max: MAX_LEN,
            });
        }
        let num_blocks = max_len.div_ceil(BLOCK_K);
        let num_wg = num_blocks.div_ceil(WG_SIZE);
        let device = gpu.device();

        let block_incl = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("agc_block_incl"),
            size: ((num_blocks as u64) * VEC2_F32_BYTES).max(MIN_BUFFER_BYTES),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let wg_sum = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("agc_wg_sum"),
            size: ((num_wg as u64) * VEC2_F32_BYTES).max(MIN_BUFFER_BYTES),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let wg_start = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("agc_wg_start"),
            size: ((num_wg as u64) * VEC2_F32_BYTES).max(MIN_BUFFER_BYTES),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let meta = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("agc_meta"),
            size: VEC4_F32_BYTES,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        Ok(Self {
            max_len,
            block_incl,
            wg_sum,
            wg_start,
            meta,
        })
    }

    /// Returns the maximum sample length supported by this workspace.
    pub fn max_len(&self) -> usize {
        self.max_len
    }
}

/// Levels `rf` in place with the same `f32` steps, in the same order, as the core's AGC.
///
/// The follower moves by a few millionths of the level error per sample, so its `f32` rounding
/// adds up to some 1e-5 of the level over a field. On a weak carrier that is enough to move a
/// dropout or limiter decision, and with it whole lines of the picture. A more precise follower
/// therefore ends up on a different picture than the core, and only the same steps agree with it.
pub fn level_like_core(rf: &mut [f32], p: &AgcParams) {
    if rf.is_empty() {
        return;
    }
    let fm_gain = p.fm_gain as f32;
    for v in rf.iter_mut() {
        *v *= fm_gain;
    }
    if !p.enabled {
        return;
    }
    let reference = p.reference as f32;
    let (min_gain, max_gain) = (p.min_gain as f32, p.max_gain as f32);
    let alpha = (1.0 - (-1.0 / (p.agc_ms * 1.0e-3 * p.fs_rf)).exp()) as f32;
    let k = rf.len().min(rf_samples(AGC_INIT_WINDOW));
    let mut avg = rf[..k].iter().map(|v| v.abs()).sum::<f32>() / k as f32;
    for v in rf.iter_mut() {
        let a = v.abs();
        let g = (reference / (avg * std::f32::consts::FRAC_PI_2).max(CORE_AGC_MIN_LEVEL))
            .clamp(min_gain, max_gain);
        avg += alpha * (a - avg);
        *v *= g;
    }
}

enum AgcUniformCache {
    Df32(UniformCache<AGC_PARAMS_BYTES>),
    F64(UniformCache<AGC_PARAMS_F64_BYTES>),
}

enum AgcDecayTable {
    Df32 {
        decay_alpha: [f32; 4],
        decay_pows: [[f32; 4]; NUM_POWS],
    },
    F64 {
        decay: f64,
        alpha: f64,
        decay_pows: [[f64; 2]; NUM_POWS],
    },
}

/// GPU feed-forward AGC kernel using VRAM mean reduction and affine prefix scan (`f64` or `df32`).
pub struct AgcKernel {
    params: AgcParams,
    decay_table: AgcDecayTable,
    bgl_scan: wgpu::BindGroupLayout,
    bgl_inout: wgpu::BindGroupLayout,
    bgl_inplace: wgpu::BindGroupLayout,
    bgl_scale_inout: wgpu::BindGroupLayout,
    bgl_scale_inplace: wgpu::BindGroupLayout,
    mean_init_pipeline: wgpu::ComputePipeline,
    local_scan_pipeline: wgpu::ComputePipeline,
    wg_scan_pipeline: wgpu::ComputePipeline,
    finalize_inout_pipeline: wgpu::ComputePipeline,
    finalize_inplace_pipeline: wgpu::ComputePipeline,
    scale_inout_pipeline: wgpu::ComputePipeline,
    scale_inplace_pipeline: wgpu::ComputePipeline,
    uniform_cache: AgcUniformCache,
}

impl AgcKernel {
    /// Compiles AGC pipelines and precomputes exponential decay powers on the active path.
    pub fn new(gpu: &Gpu, params: AgcParams) -> Result<Self, GpuError> {
        validate_agc_params(&params)?;
        let use_f64 = gpu.has_shader_f64();

        let (decay_table, uniform_cache) = if use_f64 {
            let (decay, alpha, decay_pows) = if params.enabled {
                let decay = (-1.0 / (params.agc_ms * 1.0e-3 * params.fs_rf)).exp();
                let alpha = 1.0 - decay;
                let mut pow = decay.powi(BLOCK_K as i32);
                let mut pows = [[0.0f64; 2]; NUM_POWS];
                for slot in &mut pows {
                    *slot = [pow, 0.0];
                    pow *= pow;
                }
                (decay, alpha, pows)
            } else {
                (0.0, 0.0, [[0.0; 2]; NUM_POWS])
            };
            (
                AgcDecayTable::F64 {
                    decay,
                    alpha,
                    decay_pows,
                },
                AgcUniformCache::F64(Mutex::new(Vec::new())),
            )
        } else {
            let (decay_alpha, decay_pows) = if params.enabled {
                let decay = (-1.0 / (params.agc_ms * 1.0e-3 * params.fs_rf)).exp();
                let alpha = 1.0 - decay;
                let [d_hi, d_lo] = split_df32(decay);
                let [a_hi, a_lo] = split_df32(alpha);
                let mut pow = decay.powi(BLOCK_K as i32);
                let mut pows = [[0.0f32; 4]; NUM_POWS];
                for slot in &mut pows {
                    let [p_hi, p_lo] = split_df32(pow);
                    *slot = [p_hi, p_lo, 0.0, 0.0];
                    pow *= pow;
                }
                ([d_hi, d_lo, a_hi, a_lo], pows)
            } else {
                ([0.0; 4], [[0.0; 4]; NUM_POWS])
            };
            (
                AgcDecayTable::Df32 {
                    decay_alpha,
                    decay_pows,
                },
                AgcUniformCache::Df32(Mutex::new(Vec::new())),
            )
        };

        let device = gpu.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(if use_f64 { "agc_f64" } else { "agc" }),
            source: wgpu::ShaderSource::Wgsl(
                if use_f64 {
                    AGC_F64_SHADER_SRC
                } else {
                    AGC_SHADER_SRC
                }
                .into(),
            ),
        });

        let bgl_scan = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("agc_bgl_scan"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(3, false),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, false),
            ],
        });
        let bgl_inout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("agc_bgl_inout"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, false),
                bgl_storage(5, false),
            ],
        });
        let bgl_inplace = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("agc_bgl_inplace"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(2, false),
                bgl_storage(3, false),
                bgl_storage(5, false),
            ],
        });
        let bgl_scale_inout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("agc_bgl_scale_inout"),
            entries: &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
        });
        let bgl_scale_inplace = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("agc_bgl_scale_inplace"),
            entries: &[bgl_uniform(0), bgl_storage(2, false)],
        });

        let make_pipeline = |layout: &wgpu::BindGroupLayout, entry: &str, label: &str| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let mean_init_pipeline = make_pipeline(&bgl_scan, "mean_init", "agc_mean_init");
        let local_scan_pipeline = make_pipeline(&bgl_scan, "local_scan", "agc_local_scan");
        let wg_scan_pipeline = make_pipeline(&bgl_scan, "wg_scan", "agc_wg_scan");
        let finalize_inout_pipeline = make_pipeline(&bgl_inout, "finalize_inout", "agc_fin_inout");
        let finalize_inplace_pipeline =
            make_pipeline(&bgl_inplace, "finalize_inplace", "agc_fin_inplace");
        let scale_inout_pipeline =
            make_pipeline(&bgl_scale_inout, "scale_inout", "agc_scale_inout");
        let scale_inplace_pipeline =
            make_pipeline(&bgl_scale_inplace, "scale_inplace", "agc_scale_inplace");

        Ok(Self {
            params,
            decay_table,
            bgl_scan,
            bgl_inout,
            bgl_inplace,
            bgl_scale_inout,
            bgl_scale_inplace,
            mean_init_pipeline,
            local_scan_pipeline,
            wg_scan_pipeline,
            finalize_inout_pipeline,
            finalize_inplace_pipeline,
            scale_inout_pipeline,
            scale_inplace_pipeline,
            uniform_cache,
        })
    }

    /// Returns `true` when this kernel executes on the native `f64` shader path.
    pub fn uses_shader_f64(&self) -> bool {
        matches!(self.uniform_cache, AgcUniformCache::F64(_))
    }

    /// Returns the configuration parameters used by this kernel.
    pub fn params(&self) -> AgcParams {
        self.params
    }

    fn cached_params_and_wg(&self, device: &wgpu::Device, len: usize) -> (wgpu::Buffer, u32) {
        let num_blocks = len.div_ceil(BLOCK_K);
        let num_wg = num_blocks.div_ceil(WG_SIZE);
        let (spine_chunk, spine_log2_chunk) = spine_chunk_for_wg(num_wg);
        let k_init = len.min(AGC_INIT_WINDOW) as u32;
        let buf = match (&self.decay_table, &self.uniform_cache) {
            (
                AgcDecayTable::F64 {
                    decay,
                    alpha,
                    decay_pows,
                },
                AgcUniformCache::F64(cache),
            ) => {
                let gpu_params = AgcParamsF64Gpu {
                    n: len as u32,
                    num_blocks: num_blocks as u32,
                    num_wg: num_wg as u32,
                    spine_chunk,
                    spine_log2_chunk,
                    zero_guard: 0,
                    k_init,
                    _pad0: 0,
                    fm_gain: self.params.fm_gain,
                    reference: self.params.reference,
                    min_gain: self.params.min_gain,
                    max_gain: self.params.max_gain,
                    decay: *decay,
                    alpha: *alpha,
                    decay_pows: *decay_pows,
                };
                cached_uniform(
                    cache,
                    device,
                    "agc_params_f64",
                    bytemuck::bytes_of(&gpu_params),
                )
            }
            (
                AgcDecayTable::Df32 {
                    decay_alpha,
                    decay_pows,
                },
                AgcUniformCache::Df32(cache),
            ) => {
                let gpu_params = AgcParamsGpu {
                    n: len as u32,
                    num_blocks: num_blocks as u32,
                    num_wg: num_wg as u32,
                    spine_chunk,
                    spine_log2_chunk,
                    zero_guard: 0,
                    k_init,
                    _pad0: 0,
                    fm_gain: self.params.fm_gain as f32,
                    reference: self.params.reference as f32,
                    min_gain: self.params.min_gain as f32,
                    max_gain: self.params.max_gain as f32,
                    decay_alpha: *decay_alpha,
                    decay_pows: *decay_pows,
                };
                cached_uniform(cache, device, "agc_params", bytemuck::bytes_of(&gpu_params))
            }
            _ => unreachable!("AGC uniform cache mode matches decay table mode"),
        };
        (buf, num_wg as u32)
    }

    fn encode_impl(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: &AgcWorkspace,
        input: &wgpu::Buffer,
        output: Option<&wgpu::Buffer>,
        len: usize,
    ) -> Result<(), GpuError> {
        if len > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len,
                max: MAX_LEN,
            });
        }
        if len > ws.max_len {
            return Err(GpuError::InvalidInput(format!(
                "AGC workspace max_len ({}) is smaller than {len}",
                ws.max_len
            )));
        }
        if len == 0 {
            return Ok(());
        }

        let needed_bytes = (len as u64) * F32_BYTES;
        if input.size() < needed_bytes {
            return Err(GpuError::InvalidInput(format!(
                "AGC input buffer too small for {len} samples (need {needed_bytes} bytes)"
            )));
        }
        if let Some(out) = output {
            if out.size() < needed_bytes {
                return Err(GpuError::InvalidInput(format!(
                    "AGC output buffer too small for {len} samples (need {needed_bytes} bytes)"
                )));
            }
        }

        let device = gpu.device();
        let (params_buf, wg_count) = self.cached_params_and_wg(device, len);

        if !self.params.enabled {
            let unity_gain = (self.params.fm_gain as f32) == 1.0;
            match output {
                None => {
                    if unity_gain {
                        return Ok(());
                    }
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("agc_scale_inplace_bg"),
                        layout: &self.bgl_scale_inplace,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: params_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: input.as_entire_binding(),
                            },
                        ],
                    });
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("agc_scale_inplace"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.scale_inplace_pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(len.div_ceil(WG_SIZE) as u32, 1, 1);
                }
                Some(out) => {
                    if unity_gain {
                        encoder.copy_buffer_to_buffer(input, 0, out, 0, needed_bytes);
                        return Ok(());
                    }
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("agc_scale_inout_bg"),
                        layout: &self.bgl_scale_inout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: params_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: input.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: out.as_entire_binding(),
                            },
                        ],
                    });
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("agc_scale_inout"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.scale_inout_pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(len.div_ceil(WG_SIZE) as u32, 1, 1);
                }
            }
            return Ok(());
        }

        let scan_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("agc_scan_bg"),
            layout: &self.bgl_scan,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ws.block_incl.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ws.wg_sum.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ws.wg_start.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: ws.meta.as_entire_binding(),
                },
            ],
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("agc_mean_init"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.mean_init_pipeline);
            pass.set_bind_group(0, &scan_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("agc_local_scan"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.local_scan_pipeline);
            pass.set_bind_group(0, &scan_bg, &[]);
            pass.dispatch_workgroups(wg_count, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("agc_wg_scan"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.wg_scan_pipeline);
            pass.set_bind_group(0, &scan_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        match output {
            None => {
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("agc_inplace_bg"),
                    layout: &self.bgl_inplace,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: input.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: ws.block_incl.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: ws.wg_start.as_entire_binding(),
                        },
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("agc_finalize_inplace"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.finalize_inplace_pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_count, 1, 1);
            }
            Some(out) => {
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("agc_inout_bg"),
                    layout: &self.bgl_inout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: input.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: out.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: ws.block_incl.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: ws.wg_start.as_entire_binding(),
                        },
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("agc_finalize_inout"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.finalize_inout_pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_count, 1, 1);
            }
        }

        Ok(())
    }

    /// Encodes AGC (`input -> output`, or in-place if `input == output`) into `encoder`.
    pub fn encode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        len: usize,
    ) -> Result<(), GpuError> {
        let ws = AgcWorkspace::new(gpu, len)?;
        self.encode_with_workspace(gpu, encoder, &ws, input, output, len)
    }

    /// Encodes AGC using a preallocated workspace (`input -> output`, or in-place if equal).
    pub fn encode_with_workspace(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: &AgcWorkspace,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        len: usize,
    ) -> Result<(), GpuError> {
        let target = if input == output { None } else { Some(output) };
        self.encode_impl(gpu, encoder, ws, input, target, len)
    }

    /// Encodes in-place AGC directly on `buf` without extra output storage.
    pub fn encode_in_place(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        buf: &wgpu::Buffer,
        len: usize,
    ) -> Result<(), GpuError> {
        let ws = AgcWorkspace::new(gpu, len)?;
        self.encode_in_place_with_workspace(gpu, encoder, &ws, buf, len)
    }

    /// Encodes in-place AGC using a preallocated workspace.
    pub fn encode_in_place_with_workspace(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: &AgcWorkspace,
        buf: &wgpu::Buffer,
        len: usize,
    ) -> Result<(), GpuError> {
        self.encode_impl(gpu, encoder, ws, buf, None, len)
    }

    /// Levels `input` into `output` bit for bit as the core does, see [`level_like_core`].
    ///
    /// Every sample's rounding depends on the one before it, which rules out a parallel scan,
    /// and a shader may fuse or loosen the `f32` steps. So the walk runs on the host: the work
    /// recorded so far is submitted and waited for, and `encoder` is replaced by a fresh one
    /// for whatever follows.
    pub fn level_on_host(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        len: usize,
    ) -> Result<(), GpuError> {
        let needed_bytes = (len as u64) * F32_BYTES;
        if input.size() < needed_bytes || output.size() < needed_bytes {
            return Err(GpuError::InvalidInput(format!(
                "AGC buffers too small for {len} samples (need {needed_bytes} bytes)"
            )));
        }
        if len == 0 {
            return Ok(());
        }
        let fresh = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("agc_after_level"),
            });
        let done = std::mem::replace(encoder, fresh);
        gpu.queue().submit(Some(done.finish()));

        let mut rf = gpu.download_f32(input, len);
        level_like_core(&mut rf, &self.params);
        gpu.queue()
            .write_buffer(output, 0, bytemuck::cast_slice(&rf));
        Ok(())
    }

    /// Uploads `input`, runs AGC on the GPU, and downloads the scaled output.
    pub fn run(&self, gpu: &Gpu, input: &[f32]) -> Result<Vec<f32>, GpuError> {
        if input.len() > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len: input.len(),
                max: MAX_LEN,
            });
        }
        if input.is_empty() {
            return Ok(Vec::new());
        }

        let in_buf = gpu.upload_f32(input, "agc_input");
        let out_buf = gpu.storage_f32(input.len(), "agc_output");
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("agc_run"),
            });
        self.encode(gpu, &mut encoder, &in_buf, &out_buf, input.len())?;
        gpu.queue().submit(Some(encoder.finish()));
        Ok(gpu.download_f32(&out_buf, input.len()))
    }
}

/// Reusable GPU scratch workspace for `DocKernel`.
pub struct DocWorkspace {
    max_len: usize,
    env_block_incl: wgpu::Buffer,
    env_wg_sum: wgpu::Buffer,
    env_wg_start: wgpu::Buffer,
    fsm_block_incl: wgpu::Buffer,
    fsm_wg_sum: wgpu::Buffer,
    fsm_wg_start: wgpu::Buffer,
}

impl DocWorkspace {
    /// Preallocates DOC scan buffers capable of handling up to `max_len <= MAX_LEN` samples.
    pub fn new(gpu: &Gpu, max_len: usize) -> Result<Self, GpuError> {
        if max_len > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len: max_len,
                max: MAX_LEN,
            });
        }
        let num_blocks = max_len.div_ceil(BLOCK_K);
        let num_wg = num_blocks.div_ceil(WG_SIZE);
        let device = gpu.device();

        let make_buf = |label: &str, count: usize, elem_bytes: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: ((count as u64) * elem_bytes).max(MIN_BUFFER_BYTES),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };

        Ok(Self {
            max_len,
            env_block_incl: make_buf("doc_env_block_incl", num_blocks, F32_BYTES),
            env_wg_sum: make_buf("doc_env_wg_sum", num_wg, F32_BYTES),
            env_wg_start: make_buf("doc_env_wg_start", num_wg, F32_BYTES),
            fsm_block_incl: make_buf("doc_fsm_block_incl", num_blocks, U32_BYTES),
            fsm_wg_sum: make_buf("doc_fsm_wg_sum", num_wg, U32_BYTES),
            fsm_wg_start: make_buf("doc_fsm_wg_start", num_wg, U32_BYTES),
        })
    }

    /// Returns the maximum sample length supported by this workspace.
    pub fn max_len(&self) -> usize {
        self.max_len
    }
}

/// Exact 3-stage GPU dropout compensator (tropical envelope scan + 7-state FSM scan + 1H walk).
pub struct DocKernel {
    params: DocParams,
    gamma: f32,
    trip_abs: f32,
    rel_abs: f32,
    gamma_pows: [[f32; 4]; NUM_POWS],
    bgl_env_local: wgpu::BindGroupLayout,
    bgl_env_wg: wgpu::BindGroupLayout,
    bgl_fsm_local: wgpu::BindGroupLayout,
    bgl_fsm_wg: wgpu::BindGroupLayout,
    bgl_fsm_fin: wgpu::BindGroupLayout,
    bgl_recirc: wgpu::BindGroupLayout,
    bgl_clear: wgpu::BindGroupLayout,
    bgl_bb: wgpu::BindGroupLayout,
    env_local_pipeline: wgpu::ComputePipeline,
    env_wg_pipeline: wgpu::ComputePipeline,
    fsm_local_pipeline: wgpu::ComputePipeline,
    fsm_wg_pipeline: wgpu::ComputePipeline,
    fsm_fin_pipeline: wgpu::ComputePipeline,
    recirc_pipeline: wgpu::ComputePipeline,
    clear_mask_pipeline: wgpu::ComputePipeline,
    extract_bb_pipeline: wgpu::ComputePipeline,
    uniform_cache: UniformCache<DOC_PARAMS_BYTES>,
}

impl DocKernel {
    /// Compiles DOC pipelines and precomputes tropical decay powers.
    pub fn new(gpu: &Gpu, params: DocParams) -> Result<Self, GpuError> {
        validate_doc_params(&params)?;

        let gamma = (-1.0 / (DOC_ENV_TAU_SEC * params.fs_rf)).exp() as f32;
        let mut pow = (gamma as f64).powi(BLOCK_K as i32);
        let mut gamma_pows = [[0.0f32; 4]; NUM_POWS];
        for slot in &mut gamma_pows {
            let v = if pow < f32::MIN_POSITIVE as f64 {
                0.0
            } else {
                pow as f32
            };
            *slot = [v, 0.0, 0.0, 0.0];
            pow *= pow;
        }
        let ref_f32 = params.reference as f32;
        let trip_abs = (params.trip as f32) * ref_f32;
        let rel_abs = (params.release as f32) * ref_f32;

        let device = gpu.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("doc"),
            source: wgpu::ShaderSource::Wgsl(DOC_SHADER_SRC.into()),
        });

        let bgl_env_local = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doc_bgl_env_local"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(3, false),
                bgl_storage(4, false),
            ],
        });
        let bgl_env_wg = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doc_bgl_env_wg"),
            entries: &[bgl_uniform(0), bgl_storage(4, false), bgl_storage(5, false)],
        });
        let bgl_fsm_local = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doc_bgl_fsm_local"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(3, false),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
            ],
        });
        let bgl_fsm_wg = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doc_bgl_fsm_wg"),
            entries: &[bgl_uniform(0), bgl_storage(7, false), bgl_storage(8, false)],
        });
        let bgl_fsm_fin = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doc_bgl_fsm_fin"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(3, false),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(8, false),
                bgl_storage(9, false),
            ],
        });
        let bgl_recirc = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doc_bgl_recirc"),
            entries: &[bgl_uniform(0), bgl_storage(2, false), bgl_storage(10, true)],
        });
        let bgl_clear = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doc_bgl_clear"),
            entries: &[bgl_uniform(0), bgl_storage(9, false)],
        });
        let bgl_bb = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("doc_bgl_bb"),
            entries: &[bgl_uniform(0), bgl_storage(10, true), bgl_storage(11, false)],
        });

        let make_pipeline = |layout: &wgpu::BindGroupLayout, entry: &str, label: &str| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let env_local_pipeline = make_pipeline(&bgl_env_local, "env_local_scan", "doc_env_local");
        let env_wg_pipeline = make_pipeline(&bgl_env_wg, "env_wg_scan", "doc_env_wg");
        let fsm_local_pipeline = make_pipeline(&bgl_fsm_local, "fsm_local_scan", "doc_fsm_local");
        let fsm_wg_pipeline = make_pipeline(&bgl_fsm_wg, "fsm_wg_scan", "doc_fsm_wg");
        let fsm_fin_pipeline = make_pipeline(&bgl_fsm_fin, "fsm_finalize", "doc_fsm_fin");
        let recirc_pipeline = make_pipeline(&bgl_recirc, "recirculate", "doc_recirculate");
        let clear_mask_pipeline = make_pipeline(&bgl_clear, "clear_mask", "doc_clear_mask");
        let extract_bb_pipeline = make_pipeline(&bgl_bb, "extract_dropout_bb", "doc_extract_bb");

        Ok(Self {
            params,
            gamma,
            trip_abs,
            rel_abs,
            gamma_pows,
            bgl_env_local,
            bgl_env_wg,
            bgl_fsm_local,
            bgl_fsm_wg,
            bgl_fsm_fin,
            bgl_recirc,
            bgl_clear,
            bgl_bb,
            env_local_pipeline,
            env_wg_pipeline,
            fsm_local_pipeline,
            fsm_wg_pipeline,
            fsm_fin_pipeline,
            recirc_pipeline,
            clear_mask_pipeline,
            extract_bb_pipeline,
            uniform_cache: Mutex::new(Vec::new()),
        })
    }

    /// Returns the configuration parameters used by this kernel.
    pub fn params(&self) -> DocParams {
        self.params
    }

    fn build_gpu_params(&self, len: usize, bb_len: usize, os: usize) -> DocParamsGpu {
        let num_blocks = len.div_ceil(BLOCK_K);
        let num_wg = num_blocks.div_ceil(WG_SIZE);
        let (spine_chunk, spine_log2_chunk) = spine_chunk_for_wg(num_wg);
        let active_residues = self.params.line_len.min(len.saturating_sub(self.params.line_len));
        DocParamsGpu {
            n: len as u32,
            num_blocks: num_blocks as u32,
            num_wg: num_wg as u32,
            spine_chunk,
            spine_log2_chunk,
            line_len: self.params.line_len as u32,
            active_residues: active_residues as u32,
            bb_len: bb_len as u32,
            os: os as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            reference: self.params.reference as f32,
            gamma: self.gamma,
            trip: self.trip_abs,
            rel: self.rel_abs,
            recirculation: self.params.recirculation as f32,
            _fpad0: 0.0,
            _fpad1: 0.0,
            _fpad2: 0.0,
            gamma_pows: self.gamma_pows,
        }
    }

    /// Encodes in-place DOC on `buf` and writes `0u`/`1u` RF mask into `doc_mask_rf`.
    pub fn encode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        buf: &wgpu::Buffer,
        doc_mask_rf: &wgpu::Buffer,
        len: usize,
    ) -> Result<(), GpuError> {
        let ws = DocWorkspace::new(gpu, len)?;
        self.encode_with_workspace(gpu, encoder, &ws, buf, doc_mask_rf, len)
    }

    /// Encodes in-place DOC using a preallocated workspace.
    pub fn encode_with_workspace(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: &DocWorkspace,
        buf: &wgpu::Buffer,
        doc_mask_rf: &wgpu::Buffer,
        len: usize,
    ) -> Result<(), GpuError> {
        if len > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len,
                max: MAX_LEN,
            });
        }
        if len > ws.max_len {
            return Err(GpuError::InvalidInput(format!(
                "DOC workspace max_len ({}) is smaller than {len}",
                ws.max_len
            )));
        }
        if len == 0 {
            return Ok(());
        }
        if buf == doc_mask_rf {
            return Err(GpuError::InvalidInput(
                "DOC rf buffer and doc_mask_rf buffer must be distinct".into(),
            ));
        }

        let needed_rf = (len as u64) * F32_BYTES;
        let needed_mask = (len as u64) * U32_BYTES;
        if buf.size() < needed_rf || doc_mask_rf.size() < needed_mask {
            return Err(GpuError::InvalidInput(format!(
                "DOC buffer too small for {len} samples (need {needed_rf} RF / {needed_mask} mask bytes)"
            )));
        }

        let device = gpu.device();
        let gpu_params = self.build_gpu_params(len, 0, OS);
        let params_buf = cached_uniform(
            &self.uniform_cache,
            device,
            "doc_params",
            bytemuck::bytes_of(&gpu_params),
        );

        if !self.params.enabled {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("doc_clear_bg"),
                layout: &self.bgl_clear,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: doc_mask_rf.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("doc_clear_mask"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.clear_mask_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(len.div_ceil(WG_SIZE) as u32, 1, 1);
            return Ok(());
        }

        let wg_count = gpu_params.num_wg;

        // Stage A: tropical max-plus envelope scan.
        let env_local_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("doc_env_local_bg"),
            layout: &self.bgl_env_local,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ws.env_block_incl.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ws.env_wg_sum.as_entire_binding(),
                },
            ],
        });
        let env_wg_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("doc_env_wg_bg"),
            layout: &self.bgl_env_wg,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ws.env_wg_sum.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ws.env_wg_start.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("doc_env_local_scan"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.env_local_pipeline);
            pass.set_bind_group(0, &env_local_bg, &[]);
            pass.dispatch_workgroups(wg_count, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("doc_env_wg_scan"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.env_wg_pipeline);
            pass.set_bind_group(0, &env_wg_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        // Stage B: packed 7-state FSM composition scan.
        let fsm_local_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("doc_fsm_local_bg"),
            layout: &self.bgl_fsm_local,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ws.env_block_incl.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ws.env_wg_start.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: ws.fsm_block_incl.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: ws.fsm_wg_sum.as_entire_binding(),
                },
            ],
        });
        let fsm_wg_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("doc_fsm_wg_bg"),
            layout: &self.bgl_fsm_wg,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: ws.fsm_wg_sum.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: ws.fsm_wg_start.as_entire_binding(),
                },
            ],
        });
        let fsm_fin_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("doc_fsm_fin_bg"),
            layout: &self.bgl_fsm_fin,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ws.env_block_incl.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ws.env_wg_start.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: ws.fsm_block_incl.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: ws.fsm_wg_start.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: doc_mask_rf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("doc_fsm_local_scan"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.fsm_local_pipeline);
            pass.set_bind_group(0, &fsm_local_bg, &[]);
            pass.dispatch_workgroups(wg_count, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("doc_fsm_wg_scan"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.fsm_wg_pipeline);
            pass.set_bind_group(0, &fsm_wg_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("doc_fsm_finalize"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.fsm_fin_pipeline);
            pass.set_bind_group(0, &fsm_fin_bg, &[]);
            pass.dispatch_workgroups(wg_count, 1, 1);
        }

        // Stage C: coalesced 1H residue-line recirculation when at least one line follows.
        if gpu_params.active_residues > 0 {
            let recirc_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("doc_recirc_bg"),
                layout: &self.bgl_recirc,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: doc_mask_rf.as_entire_binding(),
                    },
                ],
            });
            let recirc_wgs = (gpu_params.active_residues as usize).div_ceil(RECIRC_WG_SIZE) as u32;
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("doc_recirculate"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.recirc_pipeline);
            pass.set_bind_group(0, &recirc_bg, &[]);
            pass.dispatch_workgroups(recirc_wgs, 1, 1);
        }

        Ok(())
    }

    /// Encodes out-of-place DOC (`src -> dst`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_to(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        doc_mask_rf: &wgpu::Buffer,
        len: usize,
    ) -> Result<(), GpuError> {
        let ws = DocWorkspace::new(gpu, len)?;
        self.encode_to_with_workspace(gpu, encoder, &ws, src, dst, doc_mask_rf, len)
    }

    /// Encodes out-of-place DOC (`src -> dst`) using a preallocated workspace.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_to_with_workspace(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: &DocWorkspace,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        doc_mask_rf: &wgpu::Buffer,
        len: usize,
    ) -> Result<(), GpuError> {
        if len > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len,
                max: MAX_LEN,
            });
        }
        if len > ws.max_len {
            return Err(GpuError::InvalidInput(format!(
                "DOC workspace max_len ({}) is smaller than {len}",
                ws.max_len
            )));
        }
        if len == 0 {
            return Ok(());
        }
        let needed_rf = (len as u64) * F32_BYTES;
        if src.size() < needed_rf || dst.size() < needed_rf {
            return Err(GpuError::InvalidInput(format!(
                "DOC buffer too small for {len} samples (need {needed_rf} RF bytes)"
            )));
        }
        if src != dst {
            encoder.copy_buffer_to_buffer(src, 0, dst, 0, needed_rf);
        }
        self.encode_with_workspace(gpu, encoder, ws, dst, doc_mask_rf, len)
    }

    /// Reduces RF-rate `doc_mask_rf` (`0u`/`1u`) to baseband `dropout_bb` over `OS = 3` windows.
    pub fn extract_dropout_bb(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        doc_mask_rf: &wgpu::Buffer,
        dropout_bb: &wgpu::Buffer,
        nb: usize,
    ) -> Result<(), GpuError> {
        self.extract_dropout_bb_with_os(gpu, encoder, doc_mask_rf, dropout_bb, nb, OS)
    }

    /// Reduces RF-rate `doc_mask_rf` (`0u`/`1u`) to baseband `dropout_bb` over `os`-sample windows.
    pub fn extract_dropout_bb_with_os(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        doc_mask_rf: &wgpu::Buffer,
        dropout_bb: &wgpu::Buffer,
        nb: usize,
        os: usize,
    ) -> Result<(), GpuError> {
        if os == 0 {
            return Err(GpuError::InvalidInput("oversampling factor os must be >= 1".into()));
        }
        let rf_len = nb.checked_mul(os).ok_or(GpuError::TooLarge {
            what: "samples",
            len: usize::MAX,
            max: MAX_LEN,
        })?;
        if rf_len > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len: rf_len,
                max: MAX_LEN,
            });
        }
        if nb == 0 {
            return Ok(());
        }
        if doc_mask_rf == dropout_bb {
            return Err(GpuError::InvalidInput(
                "doc_mask_rf and dropout_bb buffers must be distinct".into(),
            ));
        }

        let needed_rf = (rf_len as u64) * U32_BYTES;
        let needed_bb = (nb as u64) * U32_BYTES;
        if doc_mask_rf.size() < needed_rf || dropout_bb.size() < needed_bb {
            return Err(GpuError::InvalidInput(format!(
                "dropout extract buffer too small (need {needed_rf} RF / {needed_bb} BB mask bytes)"
            )));
        }

        let device = gpu.device();
        let gpu_params = self.build_gpu_params(rf_len, nb, os);
        let params_buf = cached_uniform(
            &self.uniform_cache,
            device,
            "doc_bb_params",
            bytemuck::bytes_of(&gpu_params),
        );
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("doc_bb_bg"),
            layout: &self.bgl_bb,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: doc_mask_rf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: dropout_bb.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("doc_extract_dropout_bb"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.extract_bb_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(nb.div_ceil(WG_SIZE) as u32, 1, 1);
        Ok(())
    }

    /// Uploads `input`, runs DOC on the GPU, and downloads `(recirculated_rf, doc_mask_rf)`.
    pub fn run(&self, gpu: &Gpu, input: &[f32]) -> Result<(Vec<f32>, Vec<u32>), GpuError> {
        if input.len() > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len: input.len(),
                max: MAX_LEN,
            });
        }
        if input.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        let rf_buf = gpu.upload_f32(input, "doc_input");
        let mask_buf = storage_u32(gpu, input.len(), "doc_mask");
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("doc_run"),
            });
        self.encode(gpu, &mut encoder, &rf_buf, &mask_buf, input.len())?;
        gpu.queue().submit(Some(encoder.finish()));

        let out_rf = gpu.download_f32(&rf_buf, input.len());
        let out_mask = download_u32(gpu, &mask_buf, input.len());
        Ok((out_rf, out_mask))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn agc_ref_f64(input: &[f32], p: AgcParams) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if !p.enabled {
            let g = p.fm_gain as f32;
            return input.iter().map(|&v| v * g).collect();
        }
        let decay = (-1.0 / (p.agc_ms * 1.0e-3 * p.fs_rf)).exp();
        let alpha = 1.0 - decay;
        let k = input.len().min(AGC_INIT_WINDOW);
        let sum: f64 = input[..k]
            .iter()
            .map(|&v| (v as f64 * p.fm_gain).abs())
            .sum();
        let mut avg = sum / k as f64;
        let mut out = Vec::with_capacity(input.len());
        for &v in input {
            let vx = v as f64 * p.fm_gain;
            let a = vx.abs();
            let denom = (avg * std::f64::consts::FRAC_PI_2).max(1.0e-6);
            let g = (p.reference / denom).clamp(p.min_gain, p.max_gain);
            avg = decay * avg + alpha * a;
            out.push((vx * g) as f32);
        }
        out
    }

    #[test]
    fn agc_f64_and_portable_match_core_ref() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let portable = Gpu::new_portable().expect("portable GPU context failed");

        let len = 65_543usize;
        let input: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f64;
                let env = 0.65 + 0.35 * (t * 0.00018).sin();
                (env * (0.9 * (t * 0.42).sin() + 0.3 * (t * 0.13).cos())) as f32
            })
            .collect();

        let cases = [
            (
                "nominal_0.5ms",
                AgcParams {
                    fm_gain: 1.35,
                    agc_ms: 0.5,
                    ..AgcParams::default()
                },
            ),
            (
                "fast_0.05ms",
                AgcParams {
                    fm_gain: 1.1,
                    agc_ms: 0.05,
                    ..AgcParams::default()
                },
            ),
            (
                "disabled_scale",
                AgcParams {
                    fm_gain: 1.75,
                    enabled: false,
                    ..AgcParams::default()
                },
            ),
        ];

        for (label, p) in cases {
            let cpu_ref = agc_ref_f64(&input, p);
            for (dev, expect_f64) in [(&gpu, gpu.has_shader_f64()), (&portable, false)] {
                let agc = AgcKernel::new(dev, p).expect("AgcKernel::new");
                assert_eq!(agc.uses_shader_f64(), expect_f64);

                let out = agc.run(dev, &input).expect("AgcKernel::run");
                let max_err = out
                    .iter()
                    .zip(cpu_ref.iter())
                    .map(|(&g, &c)| (g - c).abs())
                    .fold(0.0_f32, f32::max);
                eprintln!("[agc] f64={expect_f64} {label} max_err={max_err:.3e}");
                let tol = if expect_f64 { 2.0e-6 } else { 2.0e-5 };
                assert!(
                    max_err < tol,
                    "{label} (f64={expect_f64}) max_err={max_err:e}"
                );

                // Verify in-place execution path uses the same shader math.
                let buf = dev.upload_f32(&input, "agc_inplace_test");
                let mut enc = dev
                    .device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("agc_inplace_enc"),
                    });
                agc.encode_in_place(dev, &mut enc, &buf, len)
                    .expect("encode_in_place");
                dev.queue().submit(Some(enc.finish()));
                let out_inplace = dev.download_f32(&buf, len);
                assert_eq!(out_inplace, out, "{label} in-place mismatch");
            }
        }
    }
}

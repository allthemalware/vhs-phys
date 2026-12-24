//! IIR biquad cascade by state-space associative prefix scan.

use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::context::{Gpu, GpuError};
use crate::MAX_LEN;

/// Workgroup size matching `iir_scan.wgsl` (within default wgpu limits).
const WG_SIZE: usize = 128;

/// Samples processed sequentially by each thread block in local_scan and finalize.
const BLOCK_K: usize = 16;

/// Base-2 logarithm of `BLOCK_K` for repeated squaring of `A^BLOCK_K`.
const LOG2_K: usize = 4;

/// Workgroup size of `wg_scan` matching `iir_scan.wgsl`.
const WG_SCAN_SIZE: usize = 128;

/// Number of binary powers `A^(BLOCK_K * 2^p)` uploaded per group (`22 - LOG2_K` covers `MAX_LEN`).
const NUM_A_POWS: usize = 18;

/// Byte size of one f32 sample.
const F32_BYTES: u64 = std::mem::size_of::<f32>() as u64;

/// Byte size of one single-section double-f32 state vector `(z1.hi, z1.lo, z2.hi, z2.lo)`.
const STATE_BYTES: u64 = 4 * F32_BYTES;

/// Byte size of a fused two-section state pair (`2 * vec4<f32>`).
const PAIR_STATE_BYTES: u64 = 2 * STATE_BYTES;

/// Minimum storage buffer allocation in bytes so zero-length handles remain valid bindings.
const MIN_BUFFER_BYTES: u64 = 4;

/// Maximum number of immutable uniform parameter buffers cached per filter group.
const UNIFORM_CACHE_CAP: usize = 8;

const IIR_PARAMS_BYTES: usize = std::mem::size_of::<IirParams>();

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

/// Shader sources loaded at compile time (`df32` portable fallback and optional `SHADER_F64`).
const SHADER_SRC: &str = include_str!("shaders/iir_scan.wgsl");
const SHADER_F64_SRC: &str = include_str!("shaders/iir_scan_f64.wgsl");

/// Normalised biquad coefficients (`a0 = 1`) matching `vhsphys_core::dsp::Biquad`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiquadCoeffs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl BiquadCoeffs {
    /// Converts a normalised core biquad into GPU filter coefficients.
    pub fn from_core(biquad: &vhsphys_core::dsp::Biquad) -> Self {
        let (b0, b1, b2, a1, a2) = biquad.coeffs();
        Self { b0, b1, b2, a1, a2 }
    }

    /// Extracts every section of a core biquad cascade in execution order.
    pub fn cascade_from_core(cascade: &vhsphys_core::dsp::Cascade) -> Vec<Self> {
        cascade.sections().iter().map(Self::from_core).collect()
    }

    /// Unity pass-through biquad.
    pub fn identity() -> Self {
        Self::from_core(&vhsphys_core::dsp::Biquad::identity())
    }

    /// Normalises coefficients by `a0`, matching `Biquad::from_coeffs`.
    pub fn from_coeffs(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        Self::from_core(&vhsphys_core::dsp::Biquad::from_coeffs(b0, b1, b2, a0, a1, a2))
    }

    /// Computes settled TDF-II `(z1, z2)` state and DC output for constant input `x`.
    fn settle_state(&self, x: f64) -> ((f64, f64), f64) {
        let den = 1.0 + self.a1 + self.a2;
        if den == 0.0 {
            return ((0.0, 0.0), 0.0);
        }
        let dc = (self.b0 + self.b1 + self.b2) / den;
        let y = dc * x;
        let z2 = self.b2 * x - self.a2 * y;
        let z1 = self.b1 * x - self.a1 * y + z2;
        ((z1, z2), y)
    }

    /// Second-order low-pass section (RBJ bilinear transform).
    pub fn lowpass(fc: f64, q: f64, fs: f64) -> Self {
        Self::from_core(&vhsphys_core::dsp::Biquad::lowpass(fc, q, fs))
    }

    /// Second-order high-pass section (RBJ bilinear transform).
    pub fn highpass(fc: f64, q: f64, fs: f64) -> Self {
        Self::from_core(&vhsphys_core::dsp::Biquad::highpass(fc, q, fs))
    }

    /// Second-order notch section (RBJ bilinear transform).
    pub fn notch(fc: f64, q: f64, fs: f64) -> Self {
        Self::from_core(&vhsphys_core::dsp::Biquad::notch(fc, q, fs))
    }

    /// Peaking EQ: `gain_db` at `fc`, unity far away.
    pub fn peaking(fc: f64, q: f64, gain_db: f64, fs: f64) -> Self {
        Self::from_core(&vhsphys_core::dsp::Biquad::peaking(fc, q, gain_db, fs))
    }

    /// First-order section from `(1 + s/wz) / (1 + s/wp)` prewarped at geometric mean.
    pub fn first_order_pz(wz: f64, wp: f64, fs: f64) -> Self {
        Self::from_core(&vhsphys_core::dsp::Biquad::first_order_pz(wz, wp, fs))
    }

    /// One-pole bilinear low-pass filter.
    pub fn one_pole_lp(fc: f64, fs: f64) -> Self {
        Self::from_core(&vhsphys_core::dsp::Biquad::one_pole_lp(fc, fs))
    }

    /// One-pole bilinear high-pass filter.
    pub fn one_pole_hp(fc: f64, fs: f64) -> Self {
        Self::from_core(&vhsphys_core::dsp::Biquad::one_pole_hp(fc, fs))
    }
}

/// Butterworth low-pass cascade of even `order`.
pub fn butter_lp(order: usize, fc: f64, fs: f64) -> Vec<BiquadCoeffs> {
    BiquadCoeffs::cascade_from_core(&vhsphys_core::dsp::butter_lp(order, fc, fs))
}

/// Butterworth high-pass cascade of even `order`.
pub fn butter_hp(order: usize, fc: f64, fs: f64) -> Vec<BiquadCoeffs> {
    BiquadCoeffs::cascade_from_core(&vhsphys_core::dsp::butter_hp(order, fc, fs))
}

/// Initial filter state selection for `IirCascade`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Initial {
    Zero,
    Settled(f64),
}

/// Explicit transposed direct form II state `(z1, z2)` for one biquad section.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SectionState {
    pub z1: f64,
    pub z2: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Mat2Df {
    row0: [f32; 4],
    row1: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Mat4LowerDf {
    m00: Mat2Df,
    m10: Mat2Df,
    m11: Mat2Df,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Mat2F64 {
    row0: [f64; 2],
    row1: [f64; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Mat4LowerF64 {
    m00: Mat2F64,
    m10: Mat2F64,
    m11: Mat2F64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IirParams {
    n: u32,
    num_blocks: u32,
    num_wg: u32,
    spine_chunk: u32,
    spine_log2_chunk: u32,
    use_scalar_buf: u32,
    scalar_index: u32,
    zero_mask: u32,
    s0_b0_b1: [f32; 4],
    s0_b2_a1: [f32; 4],
    s0_a2_pad: [f32; 4],
    s0_z_init: [f32; 4],
    s0_z_unit: [f32; 4],
    s1_b0_b1: [f32; 4],
    s1_b2_a1: [f32; 4],
    s1_a2_pad: [f32; 4],
    s1_z_init: [f32; 4],
    s1_z_unit: [f32; 4],
    a_pows: [Mat4LowerDf; NUM_A_POWS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IirParamsF64 {
    n: u32,
    num_blocks: u32,
    num_wg: u32,
    spine_chunk: u32,
    spine_log2_chunk: u32,
    use_scalar_buf: u32,
    scalar_index: u32,
    _pad: u32,
    s0_b0_b1: [f64; 2],
    s0_b2_a1: [f64; 2],
    s0_a2_pad: [f64; 2],
    s0_z_init: [f64; 2],
    s0_z_unit: [f64; 2],
    s1_b0_b1: [f64; 2],
    s1_b2_a1: [f64; 2],
    s1_a2_pad: [f64; 2],
    s1_z_init: [f64; 2],
    s1_z_unit: [f64; 2],
    a_pows: [Mat4LowerF64; NUM_A_POWS],
}

const _: () = assert!(std::mem::size_of::<IirParamsF64>() == IIR_PARAMS_BYTES);

#[derive(Clone)]
struct SectionPrepared {
    coeffs: BiquadCoeffs,
    z_unit: [f32; 4],
    z_unit_f64: [f64; 2],
    b0_b1: [f32; 4],
    b2_a1: [f32; 4],
    a2_pad: [f32; 4],
}

#[allow(clippy::large_enum_variant)]
enum GroupPows {
    Df32([Mat4LowerDf; NUM_A_POWS]),
    F64([Mat4LowerF64; NUM_A_POWS]),
}

enum GroupData {
    Single {
        sec: SectionPrepared,
        a_pows: GroupPows,
    },
    FusedPair {
        sec0: SectionPrepared,
        sec1: SectionPrepared,
        a_pows: GroupPows,
    },
}

struct GroupGpu {
    data: GroupData,
    uniform_cache: UniformCache<IIR_PARAMS_BYTES>,
}

struct GroupPipelines {
    local_scan: wgpu::ComputePipeline,
    wg_scan: wgpu::ComputePipeline,
    finalize: wgpu::ComputePipeline,
}

/// Preallocated GPU scratch buffers reused across `IirCascade` dispatches.
pub struct IirWorkspace {
    max_len: usize,
    block_incl: wgpu::Buffer,
    wg_sum: wgpu::Buffer,
    wg_start: wgpu::Buffer,
    scratch_sig: Option<wgpu::Buffer>,
}

impl IirWorkspace {
    /// Allocates reusable scratch storage up to `max_len <= MAX_LEN` samples.
    ///
    /// Set `with_scratch` to `true` when reusing this workspace with cascades of more than two
    /// sections, which require an intermediate signal buffer between fused pairs.
    pub fn new(gpu: &Gpu, max_len: usize, with_scratch: bool) -> Result<Self, GpuError> {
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

        let block_incl = create_scratch_buf(device, "iir_ws_block_incl", num_blocks, PAIR_STATE_BYTES);
        let wg_sum = create_scratch_buf(device, "iir_ws_wg_sum", num_wg, PAIR_STATE_BYTES);
        let wg_start = create_scratch_buf(device, "iir_ws_wg_start", num_wg, PAIR_STATE_BYTES);
        let scratch_sig = if with_scratch {
            Some(gpu.storage_f32(max_len.max(1), "iir_ws_scratch"))
        } else {
            None
        };

        Ok(Self {
            max_len,
            block_incl,
            wg_sum,
            wg_start,
            scratch_sig,
        })
    }

    /// Maximum sample length supported by this workspace.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Whether this workspace includes an intermediate signal buffer for >2-section cascades.
    pub fn has_scratch(&self) -> bool {
        self.scratch_sig.is_some()
    }
}

enum InitMode<'a> {
    Zero,
    Settled(f64),
    States(&'a [SectionState]),
    SettledFrom {
        scalar_buf: &'a wgpu::Buffer,
        scalar_index: u32,
    },
}

struct ScratchRefs<'a> {
    block_incl: &'a wgpu::Buffer,
    wg_sum: &'a wgpu::Buffer,
    wg_start: &'a wgpu::Buffer,
    scratch_sig: Option<&'a wgpu::Buffer>,
}

fn create_scratch_buf(
    device: &wgpu::Device,
    label: &str,
    count: usize,
    elem_bytes: u64,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: ((count as u64) * elem_bytes).max(MIN_BUFFER_BYTES),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

fn split_df32(v: f64) -> [f32; 2] {
    let hi = v as f32;
    let lo = (v - hi as f64) as f32;
    [hi, lo]
}

fn pack_state(z1: f64, z2: f64) -> [f32; 4] {
    let [z1_hi, z1_lo] = split_df32(z1);
    let [z2_hi, z2_lo] = split_df32(z2);
    [z1_hi, z1_lo, z2_hi, z2_lo]
}

fn mul_2x2(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    ]
}

fn add_2x2(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

fn mat2_from_biquad(c: &BiquadCoeffs) -> [f64; 4] {
    [-c.a1, 1.0, -c.a2, 0.0]
}

fn coupling_c10(c1: &BiquadCoeffs) -> [f64; 4] {
    // Section 1 receives y0 = b0_0 * x + z1_0, coupling z1_0 into section 1's state update.
    [c1.b1 - c1.a1 * c1.b0, 0.0, c1.b2 - c1.a2 * c1.b0, 0.0]
}

fn square_lower_4x4(
    m00: [f64; 4],
    m10: [f64; 4],
    m11: [f64; 4],
) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let n00 = mul_2x2(m00, m00);
    let n10 = add_2x2(mul_2x2(m10, m00), mul_2x2(m11, m10));
    let n11 = mul_2x2(m11, m11);
    (n00, n10, n11)
}

fn pack_mat2(m: [f64; 4]) -> Mat2Df {
    let [m00_hi, m00_lo] = split_df32(m[0]);
    let [m01_hi, m01_lo] = split_df32(m[1]);
    let [m10_hi, m10_lo] = split_df32(m[2]);
    let [m11_hi, m11_lo] = split_df32(m[3]);
    Mat2Df {
        row0: [m00_hi, m00_lo, m01_hi, m01_lo],
        row1: [m10_hi, m10_lo, m11_hi, m11_lo],
    }
}

fn pack_mat2_f64(m: [f64; 4]) -> Mat2F64 {
    Mat2F64 {
        row0: [m[0], m[1]],
        row1: [m[2], m[3]],
    }
}

fn compute_a_pows_s1(c: &BiquadCoeffs, use_f64: bool) -> GroupPows {
    let mut m00 = mat2_from_biquad(c);
    for _ in 0..LOG2_K {
        m00 = mul_2x2(m00, m00);
    }
    let mut pows_m00 = [[0.0_f64; 4]; NUM_A_POWS];
    for slot in &mut pows_m00 {
        *slot = m00;
        m00 = mul_2x2(m00, m00);
    }
    if use_f64 {
        let mut out = [Mat4LowerF64::zeroed(); NUM_A_POWS];
        for (dst, src) in out.iter_mut().zip(pows_m00.iter()) {
            dst.m00 = pack_mat2_f64(*src);
        }
        GroupPows::F64(out)
    } else {
        let mut out = [Mat4LowerDf::zeroed(); NUM_A_POWS];
        for (dst, src) in out.iter_mut().zip(pows_m00.iter()) {
            dst.m00 = pack_mat2(*src);
        }
        GroupPows::Df32(out)
    }
}

fn compute_a_pows_s2(c0: &BiquadCoeffs, c1: &BiquadCoeffs, use_f64: bool) -> GroupPows {
    let mut m00 = mat2_from_biquad(c0);
    let mut m10 = coupling_c10(c1);
    let mut m11 = mat2_from_biquad(c1);
    for _ in 0..LOG2_K {
        (m00, m10, m11) = square_lower_4x4(m00, m10, m11);
    }
    let mut pows_raw = [([0.0_f64; 4], [0.0_f64; 4], [0.0_f64; 4]); NUM_A_POWS];
    for slot in &mut pows_raw {
        *slot = (m00, m10, m11);
        (m00, m10, m11) = square_lower_4x4(m00, m10, m11);
    }
    if use_f64 {
        let mut out = [Mat4LowerF64::zeroed(); NUM_A_POWS];
        for (dst, (a00, a10, a11)) in out.iter_mut().zip(pows_raw.iter()) {
            *dst = Mat4LowerF64 {
                m00: pack_mat2_f64(*a00),
                m10: pack_mat2_f64(*a10),
                m11: pack_mat2_f64(*a11),
            };
        }
        GroupPows::F64(out)
    } else {
        let mut out = [Mat4LowerDf::zeroed(); NUM_A_POWS];
        for (dst, (a00, a10, a11)) in out.iter_mut().zip(pows_raw.iter()) {
            *dst = Mat4LowerDf {
                m00: pack_mat2(*a00),
                m10: pack_mat2(*a10),
                m11: pack_mat2(*a11),
            };
        }
        GroupPows::Df32(out)
    }
}

fn prepare_section(coeffs: BiquadCoeffs, unit_dc: &mut f64) -> SectionPrepared {
    let ((z1_u, z2_u), next_dc) = coeffs.settle_state(*unit_dc);
    *unit_dc = next_dc;
    let [b0_hi, b0_lo] = split_df32(coeffs.b0);
    let [b1_hi, b1_lo] = split_df32(coeffs.b1);
    let [b2_hi, b2_lo] = split_df32(coeffs.b2);
    let [a1_hi, a1_lo] = split_df32(coeffs.a1);
    let [a2_hi, a2_lo] = split_df32(coeffs.a2);
    SectionPrepared {
        coeffs,
        z_unit: pack_state(z1_u, z2_u),
        z_unit_f64: [z1_u, z2_u],
        b0_b1: [b0_hi, b0_lo, b1_hi, b1_lo],
        b2_a1: [b2_hi, b2_lo, a1_hi, a1_lo],
        a2_pad: [a2_hi, a2_lo, 0.0, 0.0],
    }
}

fn make_group_pipelines(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    suffix: &str,
) -> GroupPipelines {
    let build = |prefix: &str| {
        let entry = format!("{prefix}_{suffix}");
        let label = format!("iir_{entry}");
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&label),
            layout: Some(layout),
            module: shader,
            entry_point: Some(&entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    };
    GroupPipelines {
        local_scan: build("local_scan"),
        wg_scan: build("wg_scan"),
        finalize: build("finalize"),
    }
}

/// GPU biquad cascade evaluated via associative state-space prefix scans.
pub struct IirCascade {
    s1_pipelines: Option<GroupPipelines>,
    s2_pipelines: Option<GroupPipelines>,
    bind_group_layout: wgpu::BindGroupLayout,
    dummy_scalar_buf: wgpu::Buffer,
    groups: Vec<GroupGpu>,
    num_sections: usize,
    use_f64: bool,
}

impl IirCascade {
    /// Builds pipelines and precomputes `f64` transition-matrix powers for all section groups.
    pub fn new(gpu: &Gpu, sections: &[BiquadCoeffs]) -> Result<Self, GpuError> {
        let device = gpu.device();
        let use_f64 = gpu.has_shader_f64();
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iir_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let mut unit_dc = 1.0_f64;
        let prepared: Vec<SectionPrepared> = sections
            .iter()
            .map(|&c| prepare_section(c, &mut unit_dc))
            .collect();

        let mut groups = Vec::with_capacity(prepared.len().div_ceil(2));
        let mut need_s1 = false;
        let mut need_s2 = false;
        let mut idx = 0;
        while idx + 1 < prepared.len() {
            let sec0 = prepared[idx].clone();
            let sec1 = prepared[idx + 1].clone();
            let a_pows = compute_a_pows_s2(&sec0.coeffs, &sec1.coeffs, use_f64);
            groups.push(GroupGpu {
                data: GroupData::FusedPair { sec0, sec1, a_pows },
                uniform_cache: Mutex::new(Vec::new()),
            });
            need_s2 = true;
            idx += 2;
        }
        if idx < prepared.len() {
            let sec = prepared[idx].clone();
            let a_pows = compute_a_pows_s1(&sec.coeffs, use_f64);
            groups.push(GroupGpu {
                data: GroupData::Single { sec, a_pows },
                uniform_cache: Mutex::new(Vec::new()),
            });
            need_s1 = true;
        }

        let (s1_pipelines, s2_pipelines) = if need_s1 || need_s2 {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(if use_f64 { "iir_scan_f64" } else { "iir_scan" }),
                source: wgpu::ShaderSource::Wgsl(if use_f64 {
                    SHADER_F64_SRC.into()
                } else {
                    SHADER_SRC.into()
                }),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("iir_pl"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });
            (
                need_s1.then(|| make_group_pipelines(device, &shader, &pipeline_layout, "s1")),
                need_s2.then(|| make_group_pipelines(device, &shader, &pipeline_layout, "s2")),
            )
        } else {
            (None, None)
        };

        let dummy_scalar_buf = gpu.storage_f32(1, "iir_dummy_scalar");

        Ok(Self {
            s1_pipelines,
            s2_pipelines,
            bind_group_layout,
            dummy_scalar_buf,
            groups,
            num_sections: sections.len(),
            use_f64,
        })
    }

    /// Number of biquad sections in this cascade.
    pub fn sections_len(&self) -> usize {
        self.num_sections
    }

    /// Whether this cascade executes using native `SHADER_F64` arithmetic.
    pub fn uses_shader_f64(&self) -> bool {
        self.use_f64
    }

    /// Encodes all cascade sections into `encoder` without submitting or waiting.
    pub fn encode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        len: usize,
        initial: Initial,
    ) -> Result<(), GpuError> {
        let mode = match initial {
            Initial::Zero => InitMode::Zero,
            Initial::Settled(x0) => InitMode::Settled(x0),
        };
        self.encode_inner(gpu, encoder, input, output, len, mode, None)
    }

    /// Encodes all cascade sections into `encoder` using a preallocated `IirWorkspace`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_workspace(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        len: usize,
        initial: Initial,
        ws: &IirWorkspace,
    ) -> Result<(), GpuError> {
        let mode = match initial {
            Initial::Zero => InitMode::Zero,
            Initial::Settled(x0) => InitMode::Settled(x0),
        };
        self.encode_inner(gpu, encoder, input, output, len, mode, Some(ws))
    }

    /// Encodes all cascade sections with explicit per-section initial TDF-II states.
    pub fn encode_with_state(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        len: usize,
        states: &[SectionState],
    ) -> Result<(), GpuError> {
        self.encode_inner(gpu, encoder, input, output, len, InitMode::States(states), None)
    }

    /// Encodes all cascade sections with explicit per-section states and a preallocated workspace.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_state_workspace(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        len: usize,
        states: &[SectionState],
        ws: &IirWorkspace,
    ) -> Result<(), GpuError> {
        self.encode_inner(
            gpu,
            encoder,
            input,
            output,
            len,
            InitMode::States(states),
            Some(ws),
        )
    }

    /// Encodes all cascade sections settled on-GPU from `scalar_buf[scalar_index]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_settled_from(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        len: usize,
        scalar_buf: &wgpu::Buffer,
        scalar_index: u32,
    ) -> Result<(), GpuError> {
        self.encode_inner(
            gpu,
            encoder,
            input,
            output,
            len,
            InitMode::SettledFrom {
                scalar_buf,
                scalar_index,
            },
            None,
        )
    }

    /// Encodes all cascade sections settled on-GPU from `scalar_buf[scalar_index]` using `ws`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_settled_from_with_workspace(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        len: usize,
        scalar_buf: &wgpu::Buffer,
        scalar_index: u32,
        ws: &IirWorkspace,
    ) -> Result<(), GpuError> {
        self.encode_inner(
            gpu,
            encoder,
            input,
            output,
            len,
            InitMode::SettledFrom {
                scalar_buf,
                scalar_index,
            },
            Some(ws),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_inner(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        len: usize,
        init: InitMode<'_>,
        ws: Option<&IirWorkspace>,
    ) -> Result<(), GpuError> {
        if len > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len,
                max: MAX_LEN,
            });
        }
        if let Some(workspace) = ws {
            if len > workspace.max_len {
                return Err(GpuError::TooLarge {
                    what: "samples",
                    len,
                    max: workspace.max_len,
                });
            }
        }
        if let InitMode::States(states) = init {
            if states.len() != self.num_sections {
                return Err(GpuError::InvalidInput(format!(
                    "expected {} section states, got {}",
                    self.num_sections,
                    states.len()
                )));
            }
        }
        if let InitMode::SettledFrom {
            scalar_buf,
            scalar_index,
        } = init
        {
            let needed_scalar_bytes = (u64::from(scalar_index) + 1) * F32_BYTES;
            if scalar_buf.size() < needed_scalar_bytes {
                return Err(GpuError::InvalidInput(format!(
                    "scalar_buf too small for index {scalar_index} (need {needed_scalar_bytes} bytes)"
                )));
            }
        }
        if len == 0 {
            return Ok(());
        }

        let needed_bytes = (len as u64) * F32_BYTES;
        if input.size() < needed_bytes || output.size() < needed_bytes {
            return Err(GpuError::InvalidInput(format!(
                "buffer too small for {len} samples (need {needed_bytes} bytes)"
            )));
        }
        if input == output {
            return Err(GpuError::InvalidInput(
                "input and output buffers must be distinct".to_string(),
            ));
        }
        if let InitMode::SettledFrom { scalar_buf, .. } = init {
            if scalar_buf == output {
                return Err(GpuError::InvalidInput(
                    "scalar_buf and output buffer must be distinct".to_string(),
                ));
            }
        }

        if self.groups.is_empty() {
            encoder.copy_buffer_to_buffer(input, 0, output, 0, needed_bytes);
            return Ok(());
        }

        if let Some(workspace) = ws {
            if self.groups.len() > 1 && workspace.scratch_sig.is_none() {
                return Err(GpuError::InvalidInput(
                    "IirWorkspace missing intermediate scratch buffer required for >2 sections"
                        .to_string(),
                ));
            }
        }

        let num_blocks = len.div_ceil(BLOCK_K);
        let num_wg = num_blocks.div_ceil(WG_SIZE);
        let spine_chunk = num_wg.div_ceil(WG_SCAN_SIZE).max(1).next_power_of_two();
        let spine_log2_chunk = spine_chunk.trailing_zeros();

        let owned_scratch = if ws.is_none() {
            let elem_bytes = if self.s2_pipelines.is_some() {
                PAIR_STATE_BYTES
            } else {
                STATE_BYTES
            };
            let device = gpu.device();
            Some((
                create_scratch_buf(device, "iir_block_incl", num_blocks, elem_bytes),
                create_scratch_buf(device, "iir_wg_sum", num_wg, elem_bytes),
                create_scratch_buf(device, "iir_wg_start", num_wg, elem_bytes),
                (self.groups.len() > 1).then(|| gpu.storage_f32(len, "iir_scratch")),
            ))
        } else {
            None
        };

        let scratch = match (ws, &owned_scratch) {
            (Some(w), _) => ScratchRefs {
                block_incl: &w.block_incl,
                wg_sum: &w.wg_sum,
                wg_start: &w.wg_start,
                scratch_sig: w.scratch_sig.as_ref(),
            },
            (None, Some((block_incl, wg_sum, wg_start, scratch_sig))) => ScratchRefs {
                block_incl,
                wg_sum,
                wg_start,
                scratch_sig: scratch_sig.as_ref(),
            },
            _ => unreachable!(),
        };

        self.encode_groups(
            gpu,
            encoder,
            input,
            output,
            len,
            num_blocks,
            num_wg,
            spine_chunk,
            spine_log2_chunk,
            init,
            &scratch,
        );

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_groups(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        len: usize,
        num_blocks: usize,
        num_wg: usize,
        spine_chunk: usize,
        spine_log2_chunk: u32,
        init: InitMode<'_>,
        scratch: &ScratchRefs<'_>,
    ) {
        let device = gpu.device();
        let num_groups = self.groups.len();
        let (use_scalar_buf, scalar_index, scalar_buf) = match init {
            InitMode::SettledFrom {
                scalar_buf,
                scalar_index,
            } => (1u32, scalar_index, scalar_buf),
            _ => (0u32, 0u32, &self.dummy_scalar_buf),
        };

        let mut settled_val = match init {
            InitMode::Settled(x0) => x0,
            _ => 0.0,
        };
        let mut sec_offset = 0usize;

        let next_init_f64 =
            |sec: &SectionPrepared, settled_dc: &mut f64, s_idx: usize| -> [f64; 2] {
                match init {
                    InitMode::Zero | InitMode::SettledFrom { .. } => [0.0; 2],
                    InitMode::Settled(_) => {
                        let ((z1, z2), next_dc) = sec.coeffs.settle_state(*settled_dc);
                        *settled_dc = next_dc;
                        [z1, z2]
                    }
                    InitMode::States(states) => {
                        let st = states[s_idx];
                        [st.z1, st.z2]
                    }
                }
            };

        for (grp_idx, group) in self.groups.iter().enumerate() {
            // Route intermediate buffers so the last group lands in `output` and `input` stays untouched.
            let remaining = num_groups - 1 - grp_idx;
            let grp_in: &wgpu::Buffer = if grp_idx == 0 {
                input
            } else if remaining.is_multiple_of(2) {
                scratch
                    .scratch_sig
                    .expect("scratch_sig exists for multi-group cascade")
            } else {
                output
            };
            let grp_out: &wgpu::Buffer = if remaining == 0 || remaining.is_multiple_of(2) {
                output
            } else {
                scratch
                    .scratch_sig
                    .expect("scratch_sig exists for multi-group cascade")
            };

            let (params_buf, pipelines) = match &group.data {
                GroupData::Single { sec, a_pows } => {
                    let s0_z = next_init_f64(sec, &mut settled_val, sec_offset);
                    sec_offset += 1;
                    let buf = match a_pows {
                        GroupPows::F64(pows) => {
                            let c = &sec.coeffs;
                            let params = IirParamsF64 {
                                n: len as u32,
                                num_blocks: num_blocks as u32,
                                num_wg: num_wg as u32,
                                spine_chunk: spine_chunk as u32,
                                spine_log2_chunk,
                                use_scalar_buf,
                                scalar_index,
                                _pad: 0,
                                s0_b0_b1: [c.b0, c.b1],
                                s0_b2_a1: [c.b2, c.a1],
                                s0_a2_pad: [c.a2, 0.0],
                                s0_z_init: s0_z,
                                s0_z_unit: sec.z_unit_f64,
                                s1_b0_b1: [0.0; 2],
                                s1_b2_a1: [0.0; 2],
                                s1_a2_pad: [0.0; 2],
                                s1_z_init: [0.0; 2],
                                s1_z_unit: [0.0; 2],
                                a_pows: *pows,
                            };
                            cached_uniform(
                                &group.uniform_cache,
                                device,
                                "iir_params_f64",
                                bytemuck::bytes_of(&params),
                            )
                        }
                        GroupPows::Df32(pows) => {
                            let params = IirParams {
                                n: len as u32,
                                num_blocks: num_blocks as u32,
                                num_wg: num_wg as u32,
                                spine_chunk: spine_chunk as u32,
                                spine_log2_chunk,
                                use_scalar_buf,
                                scalar_index,
                                zero_mask: 0,
                                s0_b0_b1: sec.b0_b1,
                                s0_b2_a1: sec.b2_a1,
                                s0_a2_pad: sec.a2_pad,
                                s0_z_init: pack_state(s0_z[0], s0_z[1]),
                                s0_z_unit: sec.z_unit,
                                s1_b0_b1: [0.0; 4],
                                s1_b2_a1: [0.0; 4],
                                s1_a2_pad: [0.0; 4],
                                s1_z_init: [0.0; 4],
                                s1_z_unit: [0.0; 4],
                                a_pows: *pows,
                            };
                            cached_uniform(
                                &group.uniform_cache,
                                device,
                                "iir_params",
                                bytemuck::bytes_of(&params),
                            )
                        }
                    };
                    (
                        buf,
                        self.s1_pipelines
                            .as_ref()
                            .expect("s1 pipelines built for single group"),
                    )
                }
                GroupData::FusedPair { sec0, sec1, a_pows } => {
                    let s0_z = next_init_f64(sec0, &mut settled_val, sec_offset);
                    let s1_z = next_init_f64(sec1, &mut settled_val, sec_offset + 1);
                    sec_offset += 2;
                    let buf = match a_pows {
                        GroupPows::F64(pows) => {
                            let c0 = &sec0.coeffs;
                            let c1 = &sec1.coeffs;
                            let params = IirParamsF64 {
                                n: len as u32,
                                num_blocks: num_blocks as u32,
                                num_wg: num_wg as u32,
                                spine_chunk: spine_chunk as u32,
                                spine_log2_chunk,
                                use_scalar_buf,
                                scalar_index,
                                _pad: 0,
                                s0_b0_b1: [c0.b0, c0.b1],
                                s0_b2_a1: [c0.b2, c0.a1],
                                s0_a2_pad: [c0.a2, 0.0],
                                s0_z_init: s0_z,
                                s0_z_unit: sec0.z_unit_f64,
                                s1_b0_b1: [c1.b0, c1.b1],
                                s1_b2_a1: [c1.b2, c1.a1],
                                s1_a2_pad: [c1.a2, 0.0],
                                s1_z_init: s1_z,
                                s1_z_unit: sec1.z_unit_f64,
                                a_pows: *pows,
                            };
                            cached_uniform(
                                &group.uniform_cache,
                                device,
                                "iir_params_f64",
                                bytemuck::bytes_of(&params),
                            )
                        }
                        GroupPows::Df32(pows) => {
                            let params = IirParams {
                                n: len as u32,
                                num_blocks: num_blocks as u32,
                                num_wg: num_wg as u32,
                                spine_chunk: spine_chunk as u32,
                                spine_log2_chunk,
                                use_scalar_buf,
                                scalar_index,
                                zero_mask: 0,
                                s0_b0_b1: sec0.b0_b1,
                                s0_b2_a1: sec0.b2_a1,
                                s0_a2_pad: sec0.a2_pad,
                                s0_z_init: pack_state(s0_z[0], s0_z[1]),
                                s0_z_unit: sec0.z_unit,
                                s1_b0_b1: sec1.b0_b1,
                                s1_b2_a1: sec1.b2_a1,
                                s1_a2_pad: sec1.a2_pad,
                                s1_z_init: pack_state(s1_z[0], s1_z[1]),
                                s1_z_unit: sec1.z_unit,
                                a_pows: *pows,
                            };
                            cached_uniform(
                                &group.uniform_cache,
                                device,
                                "iir_params",
                                bytemuck::bytes_of(&params),
                            )
                        }
                    };
                    (
                        buf,
                        self.s2_pipelines
                            .as_ref()
                            .expect("s2 pipelines built for paired group"),
                    )
                }
            };

            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iir_bg"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: grp_in.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: grp_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: scratch.block_incl.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: scratch.wg_sum.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: scratch.wg_start.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: scalar_buf.as_entire_binding(),
                    },
                ],
            });

            let wg_count = num_wg as u32;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("iir_local_scan"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipelines.local_scan);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(wg_count, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("iir_wg_scan"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipelines.wg_scan);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("iir_finalize"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipelines.finalize);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(wg_count, 1, 1);
            }
        }
    }

    /// Uploads `input`, runs the cascade on the GPU, and downloads the output.
    pub fn run(&self, gpu: &Gpu, input: &[f32], initial: Initial) -> Result<Vec<f32>, GpuError> {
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

        let in_buf = gpu.upload_f32(input, "iir_input");
        let out_buf = gpu.storage_f32(input.len(), "iir_output");
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("iir_run"),
            });
        self.encode(gpu, &mut encoder, &in_buf, &out_buf, input.len(), initial)?;
        gpu.queue().submit(Some(encoder.finish()));
        Ok(gpu.download_f32(&out_buf, input.len()))
    }

    /// Uploads `input`, runs the cascade from explicit per-section states, and downloads output.
    pub fn run_with_state(
        &self,
        gpu: &Gpu,
        input: &[f32],
        states: &[SectionState],
    ) -> Result<Vec<f32>, GpuError> {
        if input.len() > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len: input.len(),
                max: MAX_LEN,
            });
        }
        if states.len() != self.num_sections {
            return Err(GpuError::InvalidInput(format!(
                "expected {} section states, got {}",
                self.num_sections,
                states.len()
            )));
        }
        if input.is_empty() {
            return Ok(Vec::new());
        }

        let in_buf = gpu.upload_f32(input, "iir_input");
        let out_buf = gpu.storage_f32(input.len(), "iir_output");
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("iir_run_state"),
            });
        self.encode_with_state(gpu, &mut encoder, &in_buf, &out_buf, input.len(), states)?;
        gpu.queue().submit(Some(encoder.finish()));
        Ok(gpu.download_f32(&out_buf, input.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vhsphys_core::dsp::{butter_lp as core_butter_lp, Biquad, Cascade};

    fn run_parity(gpu: &Gpu, expected_f64: bool) {
        let len = 300_000usize;
        let input: Vec<f32> = (0..len)
            .map(|i| ((i as f64) * 0.017).sin() as f32 + 0.35 * ((i as f64) * 0.23).cos() as f32)
            .collect();

        // 15 Hz HPF @ 42.95 MHz (single-section extreme pole) + 4th-order Butterworth (3 sections: s2 + s1)
        let mut secs = vec![BiquadCoeffs::one_pole_hp(15.0, 42.95e6)];
        secs.extend(butter_lp(4, 3.0e6, 42.95e6));

        let mut core_secs = vec![Biquad::one_pole_hp(15.0, 42.95e6)];
        core_secs.extend(core_butter_lp(4, 3.0e6, 42.95e6).sections().iter().copied());
        let mut cpu = Cascade::new(core_secs);
        let mut cpu_out = input.clone();
        cpu.settle(f64::from(input[0]));
        cpu.process(&mut cpu_out);

        let gpu_cascade = IirCascade::new(gpu, &secs).expect("IirCascade::new");
        assert_eq!(gpu_cascade.uses_shader_f64(), expected_f64);
        let gpu_out = gpu_cascade
            .run(gpu, &input, Initial::Settled(f64::from(input[0])))
            .expect("IirCascade::run");

        let max_err = gpu_out
            .iter()
            .zip(cpu_out.iter())
            .map(|(&g, &c)| (f64::from(g) - f64::from(c)).abs())
            .fold(0.0_f64, f64::max);
        let tol = if expected_f64 { 2.0e-6 } else { 2.0e-5 };
        assert!(
            max_err < tol,
            "IIR parity error {max_err:e} >= {tol:e} (use_f64={expected_f64})"
        );
    }

    #[test]
    fn iir_f64_and_portable_fallback_match_core() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let has_f64 = gpu.has_shader_f64();
        run_parity(&gpu, has_f64);

        let portable = Gpu::new_portable().expect("portable GPU context failed");
        run_parity(&portable, false);
    }
}

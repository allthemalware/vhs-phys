//! Nonlinear VHS LP/EP/HQ sub-deemphasis solver via contraction-bounded Schwarz overlap-save.

use std::f64::consts::PI;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::context::{Gpu, GpuError};
use crate::iir::Initial;
use crate::MAX_LEN;

/// GCN wavefront width matching `WG_SIZE` in `sub_deemphasis.wgsl`.
const WG_SIZE: usize = 64;

/// LDS staging chunk width in samples per thread matching `CHUNK_M` in `sub_deemphasis.wgsl`.
const CHUNK_M: usize = 32;

/// Minimum Schwarz output block size in samples per thread (must be `>= WG_SIZE` and multiple of `CHUNK_M`).
const MIN_BLOCK_SIZE: usize = 64;

/// Target single-wave GPU workgroup budget (`4` wavefronts/CU across `20` CUs = `80` active WGs).
const TARGET_ACTIVE_WGS: usize = 80;

/// Nominal RF segment sample count used to initialize the default reported block size.
const NOMINAL_BENCH_LEN: usize = 727_545;

/// Hardware per-dimension compute dispatch limit (`num_wg <= 65_535`).
const MAX_WORKGROUPS_PER_DIM: usize = 65_535;

/// Minimum Schwarz warm-up overlap in samples (aligned to 64).
const W_MIN: usize = 256;

/// Maximum Schwarz warm-up overlap before switching to the sequential fallback pass.
const W_MAX: usize = 8192;

/// Overlap alignment granularity matching wavefront width.
const W_ALIGN: usize = 64;

/// Warm-up decay multiplier ensuring `exp(-16) ~= 1.13e-7` boundary error.
const OVERLAP_TAU_FACTOR: f64 = 16.0;

/// Contraction safety margin triggering sequential fallback when spectral radius nears 1.
const RHO_FALLBACK_EPS: f64 = 1.0e-6;

/// Sample count across `s in [1/(1 + D), 1]` for worst-case Jacobian spectral radius search.
const JACOBIAN_GRID_POINTS: usize = 256;

/// Upper bound on reported overlap when `rho_worst` nears or exceeds unity.
const MAX_REPORTED_OVERLAP: usize = 1 << 30;

/// Byte size of one f32 sample.
const F32_BYTES: u64 = std::mem::size_of::<f32>() as u64;

/// Initial state mode tags matching `sub_deemphasis.wgsl`.
const INIT_ZERO: u32 = 0;
const INIT_SETTLED_HOST: u32 = 1;
const INIT_SETTLED_FROM: u32 = 2;

/// Shader sources loaded at compile time (`df32` portable fallback and optional `SHADER_F64`).
const SHADER_SRC: &str = include_str!("shaders/sub_deemphasis.wgsl");
const SHADER_F64_SRC: &str = include_str!("shaders/sub_deemphasis_f64.wgsl");

/// Parameters defining the sub-deemphasis feedback network and RF sample rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubDeemphasisParams {
    pub hp_hz: f64,
    pub lp_hz: f64,
    pub gain: f64,
    pub clip_ire: f64,
    pub post_hp_hz: f64,
    pub fs_rf: f64,
}

impl SubDeemphasisParams {
    /// Converts NTSC `SubEmphasisParams` and RF sample rate into GPU solver parameters.
    pub fn from_ntsc(p: &vhsphys_core::ntsc::emphasis::SubEmphasisParams, fs_rf: f64) -> Self {
        Self {
            hp_hz: p.hp_hz,
            lp_hz: p.lp_hz,
            gain: p.gain,
            clip_ire: p.clip_ire,
            post_hp_hz: p.post_hp_hz,
            fs_rf,
        }
    }

    /// Converts PAL `SubEmphasisParams` and RF sample rate into GPU solver parameters.
    pub fn from_pal(p: &vhsphys_core::pal::emphasis::SubEmphasisParams, fs_rf: f64) -> Self {
        Self {
            hp_hz: p.hp_hz,
            lp_hz: p.lp_hz,
            gain: p.gain,
            clip_ire: p.clip_ire,
            post_hp_hz: p.post_hp_hz,
            fs_rf,
        }
    }

    /// Standard NTSC LP sub-deemphasis figures (SMPTE ST 32 slow-speed rules).
    pub fn lp_ntsc() -> Self {
        let p = vhsphys_core::ntsc::emphasis::SubEmphasisParams::for_speed(
            vhsphys_core::ntsc::format::TapeSpeed::Lp,
        )
        .expect("NTSC LP defines ST 32 sub-emphasis parameters");
        Self::from_ntsc(&p, vhsphys_core::ntsc::consts::FS_RF)
    }

    /// Standard NTSC EP sub-deemphasis figures (SMPTE ST 32 slow-speed rules).
    pub fn ep_ntsc() -> Self {
        let p = vhsphys_core::ntsc::emphasis::SubEmphasisParams::for_speed(
            vhsphys_core::ntsc::format::TapeSpeed::Ep,
        )
        .expect("NTSC EP defines ST 32 sub-emphasis parameters");
        Self::from_ntsc(&p, vhsphys_core::ntsc::consts::FS_RF)
    }

    /// Standard NTSC SP HQ luminance noise-reduction sub-deemphasis figures.
    pub fn hq_ntsc() -> Self {
        Self::from_ntsc(
            &vhsphys_core::ntsc::emphasis::HQ_FIGURES,
            vhsphys_core::ntsc::consts::FS_RF,
        )
    }

    /// Standard PAL SP HQ luminance noise-reduction sub-deemphasis figures.
    pub fn hq_pal() -> Self {
        Self::from_pal(
            &vhsphys_core::pal::emphasis::HQ_FIGURES,
            vhsphys_core::pal::consts::FS_RF,
        )
    }

    /// Returns true when the non-linear network is bypassed (non-positive or NaN gain/clip).
    pub fn is_off(&self) -> bool {
        !(self.gain > 0.0 && self.clip_ire > 0.0)
    }

    /// Validates parameters and computes the 3x3 Jacobian contraction analysis on the host.
    pub fn analyze(&self) -> Result<SubDeemphasisAnalysis, GpuError> {
        validate_params(self)?;
        let coeffs = NetworkCoeffs::new(self)?;
        Ok(coeffs.analyze(self.is_off()))
    }
}

/// Contraction-radius diagnostics and overlap configuration derived from the 3x3 Jacobian.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubDeemphasisAnalysis {
    pub rho_worst: f64,
    pub tau_worst: f64,
    pub overlap_w: usize,
    pub uses_sequential_fallback: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SubDeemphUniform {
    len: u32,
    num_blocks: u32,
    block_size: u32,
    overlap_w: u32,
    init_mode: u32,
    scalar_index: u32,
    has_lp: u32,
    has_post_hp: u32,
    zero_mask: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    clip_two_clip: [f32; 4],
    half_c1_half_d: [f32; 4],
    half_kappa_e0: [f32; 4],
    alpha_beta: [f32; 4],
    half_d_alpha_beta: [f32; 4],
    half_m0_m1: [f32; 4],
    at00_at01: [f32; 4],
    at10_at11: [f32; 4],
    bt0_bt1: [f32; 4],
    unit_z0_half_rest: [f32; 4],
    init_z0_half_rest: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SubDeemphUniformF64 {
    len: u32,
    num_blocks: u32,
    block_size: u32,
    overlap_w: u32,
    init_mode: u32,
    scalar_index: u32,
    has_lp: u32,
    has_post_hp: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
    clip_two_clip: [f64; 2],
    half_c1_half_d: [f64; 2],
    half_kappa_e0: [f64; 2],
    alpha_beta: [f64; 2],
    half_d_alpha_beta: [f64; 2],
    half_m0_m1: [f64; 2],
    at00_at01: [f64; 2],
    at10_at11: [f64; 2],
    bt0_bt1: [f64; 2],
    unit_z0_half_rest: [f64; 2],
    init_z0_half_rest: [f64; 2],
}

const _: () = assert!(
    std::mem::size_of::<SubDeemphUniformF64>() == std::mem::size_of::<SubDeemphUniform>()
);

#[derive(Clone, Copy)]
struct NetworkCoeffs {
    has_lp: bool,
    has_post_hp: bool,
    a: [[f64; 2]; 2],
    bx: [f64; 2],
    gc: [f64; 2],
    at: [[f64; 2]; 2],
    bt: [f64; 2],
    m: [f64; 2],
    kappa: f64,
    direct: f64,
    big_d: f64,
    hb0: f64,
    cz0: f64,
    e0: f64,
    alpha: f64,
    beta: f64,
    gain: f64,
    clip: f64,
}

struct Pipelines {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    dummy_scalar_buf: wgpu::Buffer,
}

enum InitMode<'a> {
    Zero,
    Settled(f64),
    SettledFrom {
        scalar_buf: &'a wgpu::Buffer,
        scalar_index: u32,
    },
}

fn split_df32(v: f64) -> [f32; 2] {
    let hi = v as f32;
    let lo = (v - hi as f64) as f32;
    [hi, lo]
}

fn pack_df32_pair(a: f64, b: f64) -> [f32; 4] {
    let [a_hi, a_lo] = split_df32(a);
    let [b_hi, b_lo] = split_df32(b);
    [a_hi, a_lo, b_hi, b_lo]
}

fn high_pass(fc: f64, fs: f64) -> (f64, f64) {
    let k = (PI * fc / fs).tan();
    (1.0 / (1.0 + k), (k - 1.0) / (k + 1.0))
}

fn validate_params(p: &SubDeemphasisParams) -> Result<(), GpuError> {
    let all = [
        ("hp_hz", p.hp_hz),
        ("lp_hz", p.lp_hz),
        ("gain", p.gain),
        ("clip_ire", p.clip_ire),
        ("post_hp_hz", p.post_hp_hz),
        ("fs_rf", p.fs_rf),
    ];
    for (name, val) in all {
        if !val.is_finite() {
            return Err(GpuError::InvalidInput(format!(
                "{name} must be finite, got {val}"
            )));
        }
    }
    if p.fs_rf <= 0.0 {
        return Err(GpuError::InvalidInput(format!(
            "fs_rf must be positive, got {}",
            p.fs_rf
        )));
    }
    let nyquist = 0.5 * p.fs_rf;
    for (name, freq) in [
        ("hp_hz", p.hp_hz),
        ("lp_hz", p.lp_hz),
        ("post_hp_hz", p.post_hp_hz),
    ] {
        if freq < 0.0 || freq >= nyquist {
            return Err(GpuError::InvalidInput(format!(
                "{name} must lie in [0, fs_rf / 2), got {freq} (fs_rf = {})",
                p.fs_rf
            )));
        }
    }
    Ok(())
}

impl NetworkCoeffs {
    fn new(p: &SubDeemphasisParams) -> Result<Self, GpuError> {
        let (hb0, ha1) = high_pass(p.hp_hz, p.fs_rf);
        let hs_row = ([-ha1, 0.0], -hb0 * (1.0 + ha1));
        let has_lp = p.lp_hz > 0.0;
        let (a, bx, cz, dx) = if has_lp {
            let k = (PI * p.lp_hz / p.fs_rf).tan();
            let (lb0, la1) = (k / (1.0 + k), (k - 1.0) / (k + 1.0));
            let g = lb0 * (1.0 - la1);
            (
                [hs_row.0, [g, -la1]],
                [hs_row.1, g * hb0],
                [lb0, 1.0],
                lb0 * hb0,
            )
        } else {
            ([hs_row.0, [0.0, 0.0]], [hs_row.1, 0.0], [1.0, 0.0], hb0)
        };
        let has_post_hp = p.post_hp_hz > 0.0;
        let (e0, alpha, beta) = if has_post_hp {
            let (e0, ea1) = high_pass(p.post_hp_hz, p.fs_rf);
            (e0, -e0 * (1.0 + ea1), -ea1)
        } else {
            (1.0, 0.0, 0.0)
        };

        let direct = p.gain * dx;
        let big_d = direct * e0;
        if !p.is_off() && (!direct.is_finite() || direct <= 0.0 || !big_d.is_finite() || big_d <= 0.0)
        {
            return Err(GpuError::InvalidInput(format!(
                "degenerate direct loop gain (direct={direct}, D={big_d})"
            )));
        }

        let inv_d = if p.is_off() { 0.0 } else { 1.0 / direct };
        let gc = [p.gain * cz[0], p.gain * cz[1]];
        let mut at = a;
        for (i, row) in at.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                *entry -= bx[i] * gc[j] * inv_d;
            }
        }
        let bt = [bx[0] * inv_d, bx[1] * inv_d];
        let m = [
            gc[0] * at[0][0] + gc[1] * at[1][0],
            gc[0] * at[0][1] + gc[1] * at[1][1],
        ];
        let kappa = gc[0] * bt[0] + gc[1] * bt[1];

        Ok(Self {
            has_lp,
            has_post_hp,
            a,
            bx,
            gc,
            at,
            bt,
            m,
            kappa,
            direct,
            big_d,
            hb0,
            cz0: cz[0],
            e0,
            alpha,
            beta,
            gain: p.gain,
            clip: p.clip_ire,
        })
    }

    fn jacobian_at(&self, s: f64) -> [[f64; 3]; 3] {
        let oms_d = (1.0 - s) / self.direct;
        let oms_big_d = (1.0 - s) / self.big_d;
        [
            [
                self.a[0][0] - oms_d * self.bx[0] * self.gc[0],
                self.a[0][1] - oms_d * self.bx[0] * self.gc[1],
                -s * self.bx[0],
            ],
            [
                self.a[1][0] - oms_d * self.bx[1] * self.gc[0],
                self.a[1][1] - oms_d * self.bx[1] * self.gc[1],
                -s * self.bx[1],
            ],
            [
                self.alpha * oms_big_d * self.gc[0],
                self.alpha * oms_big_d * self.gc[1],
                self.beta - self.alpha * oms_big_d * self.direct,
            ],
        ]
    }

    fn spectral_radius_at(&self, s: f64) -> f64 {
        let m = self.jacobian_at(s);
        match (self.has_lp, self.has_post_hp) {
            (false, false) => m[0][0].abs(),
            (false, true) => spectral_radius_2x2(m[0][0], m[0][2], m[2][0], m[2][2]),
            (true, false) => spectral_radius_2x2(m[0][0], m[0][1], m[1][0], m[1][1]),
            (true, true) => spectral_radius_3x3(m),
        }
    }

    fn analyze(&self, off: bool) -> SubDeemphasisAnalysis {
        if off {
            return SubDeemphasisAnalysis {
                rho_worst: 0.0,
                tau_worst: 0.0,
                overlap_w: 0,
                uses_sequential_fallback: false,
            };
        }

        let s_min = 1.0 / (1.0 + self.big_d);
        let s_max = 1.0;
        let mut rho_worst = 0.0_f64;
        for i in 0..=JACOBIAN_GRID_POINTS {
            let frac = i as f64 / JACOBIAN_GRID_POINTS as f64;
            let s = s_min + frac * (s_max - s_min);
            rho_worst = rho_worst.max(self.spectral_radius_at(s));
        }

        if !rho_worst.is_finite() {
            return SubDeemphasisAnalysis {
                rho_worst,
                tau_worst: f64::INFINITY,
                overlap_w: MAX_REPORTED_OVERLAP,
                uses_sequential_fallback: true,
            };
        }

        if rho_worst <= 0.0 {
            return SubDeemphasisAnalysis {
                rho_worst: 0.0,
                tau_worst: 0.0,
                overlap_w: W_MIN,
                uses_sequential_fallback: false,
            };
        }

        if rho_worst >= 1.0 {
            return SubDeemphasisAnalysis {
                rho_worst,
                tau_worst: f64::INFINITY,
                overlap_w: MAX_REPORTED_OVERLAP,
                uses_sequential_fallback: true,
            };
        }

        let tau_worst = -1.0 / rho_worst.ln();
        let raw_w = (OVERLAP_TAU_FACTOR * tau_worst).ceil();
        let clamped_w = raw_w.min(MAX_REPORTED_OVERLAP as f64) as usize;
        let overlap_w = clamped_w.max(W_MIN).div_ceil(W_ALIGN) * W_ALIGN;
        let uses_sequential_fallback =
            rho_worst >= 1.0 - RHO_FALLBACK_EPS || overlap_w > W_MAX;

        SubDeemphasisAnalysis {
            rho_worst,
            tau_worst,
            overlap_w,
            uses_sequential_fallback,
        }
    }
}

fn spectral_radius_2x2(m00: f64, m01: f64, m10: f64, m11: f64) -> f64 {
    let tr = m00 + m11;
    let det = m00 * m11 - m01 * m10;
    let disc = tr * tr - 4.0 * det;
    if disc >= 0.0 {
        0.5 * (tr.abs() + disc.sqrt())
    } else {
        det.max(0.0).sqrt()
    }
}

fn spectral_radius_3x3(m: [[f64; 3]; 3]) -> f64 {
    // Characteristic polynomial: lambda^3 - c2 * lambda^2 + c1 * lambda - c0 = 0.
    let c2 = m[0][0] + m[1][1] + m[2][2];
    let c1 = (m[0][0] * m[1][1] - m[0][1] * m[1][0])
        + (m[0][0] * m[2][2] - m[0][2] * m[2][0])
        + (m[1][1] * m[2][2] - m[1][2] * m[2][1]);
    let c0 = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);

    let third_c2 = c2 / 3.0;
    let p = c1 - c2 * third_c2;
    let q = (-2.0 * third_c2 * third_c2 + c1) * third_c2 - c0;

    let half_q = 0.5 * q;
    let third_p = p / 3.0;
    let disc = half_q * half_q + third_p * third_p * third_p;

    if disc > 0.0 {
        let s_disc = disc.sqrt();
        // Pick the non-cancelling root first and recover the other via u * v = -p / 3.
        let (u, v) = if half_q >= 0.0 {
            let v = -(half_q + s_disc).cbrt();
            let u = if v != 0.0 { -third_p / v } else { 0.0 };
            (u, v)
        } else {
            let u = (-half_q + s_disc).cbrt();
            let v = if u != 0.0 { -third_p / u } else { 0.0 };
            (u, v)
        };
        let sum = u + v;
        let diff = u - v;
        let r0 = third_c2 + sum;
        let re = third_c2 - 0.5 * sum;
        let im_sq = 0.75 * diff * diff;
        let mod_complex = (re * re + im_sq).sqrt();
        r0.abs().max(mod_complex)
    } else if p >= 0.0 {
        third_c2.abs()
    } else {
        let r = 2.0 * (-third_p).sqrt();
        let arg = ((3.0 * q) / (p * r)).clamp(-1.0, 1.0);
        let phi = arg.acos() / 3.0;
        let two_pi_over_3 = 2.0 * PI / 3.0;
        let r0 = third_c2 + r * phi.cos();
        let r1 = third_c2 + r * (phi - two_pi_over_3).cos();
        let r2 = third_c2 + r * (phi - 2.0 * two_pi_over_3).cos();
        r0.abs().max(r1.abs()).max(r2.abs())
    }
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

fn entry_point_for(coeffs: &NetworkCoeffs, uses_sequential_fallback: bool) -> &'static str {
    if uses_sequential_fallback {
        return "sequential_solve";
    }
    match (coeffs.has_lp, coeffs.has_post_hp) {
        (false, false) => "schwarz_s1",
        (true, false) => "schwarz_s2",
        (false, true) => "schwarz_s1_post",
        (true, true) => "schwarz_s2_post",
    }
}

fn build_pipelines(
    gpu: &Gpu,
    coeffs: &NetworkCoeffs,
    uses_sequential_fallback: bool,
    use_f64: bool,
) -> Pipelines {
    let device = gpu.device();
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sub_deemphasis_bgl"),
        entries: &[
            bgl_uniform(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
            bgl_storage(3, true),
        ],
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(if use_f64 {
            "sub_deemphasis_f64_shader"
        } else {
            "sub_deemphasis_shader"
        }),
        source: wgpu::ShaderSource::Wgsl(if use_f64 {
            SHADER_F64_SRC.into()
        } else {
            SHADER_SRC.into()
        }),
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("sub_deemphasis_pl"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let entry = entry_point_for(coeffs, uses_sequential_fallback);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    Pipelines {
        pipeline,
        bind_group_layout,
        dummy_scalar_buf: gpu.storage_f32(1, "sub_deemphasis_dummy_scalar"),
    }
}

/// Selects the smallest `CHUNK_M`-aligned block size (`>= MIN_BLOCK_SIZE`) that keeps
/// active Schwarz workgroups within a single GPU occupancy wave (`TARGET_ACTIVE_WGS`) and
/// respects the `MAX_WORKGROUPS_PER_DIM` dispatch limit.
fn choose_block_size(overlap_w: usize, len: usize) -> usize {
    if len == 0 || overlap_w == 0 {
        return MIN_BLOCK_SIZE;
    }
    let min_for_single_wave = len
        .div_ceil(WG_SIZE * TARGET_ACTIVE_WGS)
        .next_multiple_of(CHUNK_M)
        .max(MIN_BLOCK_SIZE);
    let min_for_dispatch_limit = len
        .div_ceil(WG_SIZE * MAX_WORKGROUPS_PER_DIM)
        .next_multiple_of(CHUNK_M)
        .max(MIN_BLOCK_SIZE);
    min_for_single_wave.max(min_for_dispatch_limit)
}

/// GPU solver for the nonlinear VHS sub-deemphasis feedback network.
pub struct SubDeemphasisGpu {
    params: SubDeemphasisParams,
    analysis: SubDeemphasisAnalysis,
    coeffs: NetworkCoeffs,
    block_size: usize,
    off: bool,
    use_f64: bool,
    pipelines: Option<Pipelines>,
}

impl SubDeemphasisGpu {
    /// Validates parameters, analyzes the 3x3 Jacobian contraction, and builds GPU pipelines.
    pub fn new(gpu: &Gpu, params: SubDeemphasisParams) -> Result<Self, GpuError> {
        validate_params(&params)?;
        let off = params.is_off();
        let coeffs = NetworkCoeffs::new(&params)?;
        let analysis = coeffs.analyze(off);
        let block_size = choose_block_size(analysis.overlap_w, NOMINAL_BENCH_LEN);
        debug_assert!(block_size >= WG_SIZE && block_size.is_multiple_of(CHUNK_M));
        debug_assert!(off || analysis.uses_sequential_fallback || analysis.overlap_w.is_multiple_of(CHUNK_M));
        let use_f64 = gpu.has_shader_f64();
        let pipelines = (!off)
            .then(|| build_pipelines(gpu, &coeffs, analysis.uses_sequential_fallback, use_f64));

        Ok(Self {
            params,
            analysis,
            coeffs,
            block_size,
            off,
            use_f64,
            pipelines,
        })
    }

    /// Whether this solver executes using native `SHADER_F64` arithmetic when active.
    pub fn uses_shader_f64(&self) -> bool {
        self.use_f64
    }

    /// Returns the solver configuration parameters.
    pub fn params(&self) -> SubDeemphasisParams {
        self.params
    }

    /// Returns the Jacobian contraction radius, time constant, overlap, and fallback flag.
    pub fn analysis(&self) -> SubDeemphasisAnalysis {
        self.analysis
    }

    /// Returns the output block size processed per Schwarz thread.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Encodes nonlinear sub-deemphasis from `src` into distinct `dst` without synchronizing.
    pub fn encode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        initial: Initial,
    ) -> Result<(), GpuError> {
        let mode = match initial {
            Initial::Zero => InitMode::Zero,
            Initial::Settled(x0) => InitMode::Settled(x0),
        };
        self.encode_inner(gpu, encoder, src, dst, len, mode)
    }

    /// Encodes nonlinear sub-deemphasis settled on-GPU from `scalar_buf[scalar_index]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_settled_from(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        scalar_buf: &wgpu::Buffer,
        scalar_index: u32,
    ) -> Result<(), GpuError> {
        self.encode_inner(
            gpu,
            encoder,
            src,
            dst,
            len,
            InitMode::SettledFrom {
                scalar_buf,
                scalar_index,
            },
        )
    }

    fn encode_inner(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        init: InitMode<'_>,
    ) -> Result<(), GpuError> {
        if len > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len,
                max: MAX_LEN,
            });
        }
        if let InitMode::Settled(x0) = init {
            if !x0.is_finite() {
                return Err(GpuError::InvalidInput(format!(
                    "Initial::Settled value must be finite, got {x0}"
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
        if src.size() < needed_bytes || dst.size() < needed_bytes {
            return Err(GpuError::InvalidInput(format!(
                "buffer too small for {len} samples (need {needed_bytes} bytes)"
            )));
        }
        if src == dst {
            return Err(GpuError::InvalidInput(
                "src and dst buffers must be distinct".to_string(),
            ));
        }
        if let InitMode::SettledFrom { scalar_buf, .. } = init {
            if scalar_buf == src || scalar_buf == dst {
                return Err(GpuError::InvalidInput(
                    "scalar_buf must be distinct from src and dst".to_string(),
                ));
            }
        }

        if self.off {
            encoder.copy_buffer_to_buffer(src, 0, dst, 0, needed_bytes);
            return Ok(());
        }

        let pipelines = self
            .pipelines
            .as_ref()
            .expect("pipelines constructed when network is enabled");

        let block_size = choose_block_size(self.analysis.overlap_w, len);
        let num_blocks = len.div_ceil(block_size);
        let num_wg = num_blocks.div_ceil(WG_SIZE);
        debug_assert!(self.analysis.uses_sequential_fallback || num_wg <= MAX_WORKGROUPS_PER_DIM);

        let (init_mode, scalar_index, scalar_buf, init_z0, init_half_rest) = match init {
            InitMode::Zero => (INIT_ZERO, 0u32, &pipelines.dummy_scalar_buf, 0.0, 0.0),
            InitMode::Settled(x0) => {
                let c = &self.coeffs;
                let z0 = -c.hb0 * x0;
                let half_rest = -0.5 * c.gain * c.cz0 * c.hb0 * x0;
                (
                    INIT_SETTLED_HOST,
                    0u32,
                    &pipelines.dummy_scalar_buf,
                    z0,
                    half_rest,
                )
            }
            InitMode::SettledFrom {
                scalar_buf,
                scalar_index,
            } => (INIT_SETTLED_FROM, scalar_index, scalar_buf, 0.0, 0.0),
        };

        let c = &self.coeffs;
        let device = gpu.device();
        let params_buf = if self.use_f64 {
            let uniform = SubDeemphUniformF64 {
                len: len as u32,
                num_blocks: num_blocks as u32,
                block_size: block_size as u32,
                overlap_w: self.analysis.overlap_w as u32,
                init_mode,
                scalar_index,
                has_lp: u32::from(c.has_lp),
                has_post_hp: u32::from(c.has_post_hp),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
                _pad3: 0,
                clip_two_clip: [c.clip, 2.0 * c.clip],
                half_c1_half_d: [0.5 * c.clip * (1.0 + c.big_d), 0.5 * c.direct],
                half_kappa_e0: [0.5 * c.kappa, c.e0],
                alpha_beta: [c.alpha, c.beta],
                half_d_alpha_beta: [0.5 * c.direct * c.alpha, 0.5 * c.direct * c.beta],
                half_m0_m1: [0.5 * c.m[0], 0.5 * c.m[1]],
                at00_at01: [c.at[0][0], c.at[0][1]],
                at10_at11: [c.at[1][0], c.at[1][1]],
                bt0_bt1: [c.bt[0], c.bt[1]],
                unit_z0_half_rest: [-c.hb0, -0.5 * c.gain * c.cz0 * c.hb0],
                init_z0_half_rest: [init_z0, init_half_rest],
            };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sub_deemphasis_params_f64"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        } else {
            let uniform = SubDeemphUniform {
                len: len as u32,
                num_blocks: num_blocks as u32,
                block_size: block_size as u32,
                overlap_w: self.analysis.overlap_w as u32,
                init_mode,
                scalar_index,
                has_lp: u32::from(c.has_lp),
                has_post_hp: u32::from(c.has_post_hp),
                zero_mask: 0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
                clip_two_clip: pack_df32_pair(c.clip, 2.0 * c.clip),
                half_c1_half_d: pack_df32_pair(0.5 * c.clip * (1.0 + c.big_d), 0.5 * c.direct),
                half_kappa_e0: pack_df32_pair(0.5 * c.kappa, c.e0),
                alpha_beta: pack_df32_pair(c.alpha, c.beta),
                half_d_alpha_beta: pack_df32_pair(0.5 * c.direct * c.alpha, 0.5 * c.direct * c.beta),
                half_m0_m1: pack_df32_pair(0.5 * c.m[0], 0.5 * c.m[1]),
                at00_at01: pack_df32_pair(c.at[0][0], c.at[0][1]),
                at10_at11: pack_df32_pair(c.at[1][0], c.at[1][1]),
                bt0_bt1: pack_df32_pair(c.bt[0], c.bt[1]),
                unit_z0_half_rest: pack_df32_pair(-c.hb0, -0.5 * c.gain * c.cz0 * c.hb0),
                init_z0_half_rest: pack_df32_pair(init_z0, init_half_rest),
            };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sub_deemphasis_params"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sub_deemphasis_bg"),
            layout: &pipelines.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scalar_buf.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sub_deemphasis_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipelines.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        if self.analysis.uses_sequential_fallback {
            pass.dispatch_workgroups(1, 1, 1);
        } else {
            pass.dispatch_workgroups(num_wg as u32, 1, 1);
        }

        Ok(())
    }

    /// Uploads `input`, runs sub-deemphasis on the GPU, and downloads the output.
    pub fn run(&self, gpu: &Gpu, input: &[f32], initial: Initial) -> Result<Vec<f32>, GpuError> {
        if input.len() > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len: input.len(),
                max: MAX_LEN,
            });
        }
        if let Initial::Settled(x0) = initial {
            if !x0.is_finite() {
                return Err(GpuError::InvalidInput(format!(
                    "Initial::Settled value must be finite, got {x0}"
                )));
            }
        }
        if input.is_empty() {
            return Ok(Vec::new());
        }

        let src_buf = gpu.upload_f32(input, "sub_deemphasis_src");
        let dst_buf = gpu.storage_f32(input.len(), "sub_deemphasis_dst");
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sub_deemphasis_run"),
            });
        self.encode(gpu, &mut encoder, &src_buf, &dst_buf, input.len(), initial)?;
        gpu.queue().submit(Some(encoder.finish()));
        Ok(gpu.download_f32(&dst_buf, input.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_solver_matches_reduced_and_complex_eigenvalues() {
        // Complex conjugate pair (modulus 0.9, angle 60 deg) plus real root -0.5.
        // Matrix with block [[0.45, -0.45*sqrt(3)], [0.45*sqrt(3), 0.45]] and [-0.5].
        let s3 = 3.0_f64.sqrt();
        let m_complex = [
            [0.45, -0.45 * s3, 0.12],
            [0.45 * s3, 0.45, -0.07],
            [0.0, 0.0, -0.5],
        ];
        let rho = spectral_radius_3x3(m_complex);
        assert!((rho - 0.9).abs() < 1e-12, "got {rho}");

        // Three distinct real roots: -0.95, 0.4, 0.85 via upper triangular perturbation.
        let m_real = [
            [-0.95, 0.3, -0.2],
            [0.0, 0.4, 0.5],
            [0.0, 0.0, 0.85],
        ];
        let rho_r = spectral_radius_3x3(m_real);
        assert!((rho_r - 0.95).abs() < 1e-12, "got {rho_r}");

        // Coupled 3-state LP+post_hp parameter set: 3x3 solver matches characteristic polynomial roots.
        let p = SubDeemphasisParams {
            hp_hz: 200.0e3,
            lp_hz: 1.8e6,
            gain: 2.5,
            clip_ire: 12.0,
            post_hp_hz: 600.0e3,
            fs_rf: vhsphys_core::ntsc::consts::FS_RF,
        };
        let c = NetworkCoeffs::new(&p).unwrap();
        let s_mid = 0.5 * (1.0 / (1.0 + c.big_d) + 1.0);
        let m = c.jacobian_at(s_mid);
        let rho_3 = spectral_radius_3x3(m);
        assert!(rho_3 > 0.0 && rho_3 < 1.0, "unexpected rho_3={rho_3}");

        // Reduced 2x2 parameter sets also agree with the 3x3 characteristic polynomial.
        for p_case in [
            SubDeemphasisParams::lp_ntsc(),
            SubDeemphasisParams::ep_ntsc(),
            SubDeemphasisParams::hq_ntsc(),
        ] {
            let cc = NetworkCoeffs::new(&p_case).unwrap();
            let s_min = 1.0 / (1.0 + cc.big_d);
            for s in [s_min, 0.5 * (s_min + 1.0), 1.0] {
                let r_red = cc.spectral_radius_at(s);
                let r_full = spectral_radius_3x3(cc.jacobian_at(s));
                assert!(
                    (r_red - r_full).abs() < 1e-12,
                    "mismatch at s={s}: reduced={r_red} vs full={r_full}"
                );
            }
        }
    }

    #[test]
    fn adaptive_block_size_fits_single_wave_and_dispatch_limits() {
        for overlap_w in [256usize, 384, 512, 1024, 2176, W_MAX] {
            for len in [1usize, 65_536, 727_545, 864_045, MAX_LEN, MAX_LEN * 16] {
                let b = choose_block_size(overlap_w, len);
                assert!(b >= MIN_BLOCK_SIZE);
                assert!(b.is_multiple_of(CHUNK_M));
                let num_wg = len.div_ceil(b).div_ceil(WG_SIZE);
                assert!(num_wg <= TARGET_ACTIVE_WGS);
                assert!(num_wg <= MAX_WORKGROUPS_PER_DIM);
            }
        }
        assert_eq!(choose_block_size(384, 65_536), 64);
        assert_eq!(choose_block_size(2176, 727_545), 160);
        assert_eq!(choose_block_size(2176, MAX_LEN), 832);
    }

    #[test]
    fn sub_deemphasis_f64_and_portable_match_core() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let portable = Gpu::new_portable().expect("portable GPU context failed");

        let len = 16_384usize;
        let input: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f64;
                (18.0 * (t * 0.008).sin() + 45.0 * (t * 0.09).cos()) as f32
            })
            .collect();

        let cases = [
            ("lp_ntsc_s1", SubDeemphasisParams::lp_ntsc()),
            ("ep_ntsc_s2", SubDeemphasisParams::ep_ntsc()),
            ("hq_ntsc_s1_post", SubDeemphasisParams::hq_ntsc()),
            (
                "lp_plus_post_s2_post",
                SubDeemphasisParams {
                    hp_hz: 120.0e3,
                    lp_hz: 1.5e6,
                    gain: 1.5,
                    clip_ire: 14.0,
                    post_hp_hz: 400.0e3,
                    fs_rf: vhsphys_core::ntsc::consts::FS_RF,
                },
            ),
        ];

        for (name, p) in cases {
            let core_p = vhsphys_core::ntsc::emphasis::SubEmphasisParams {
                hp_hz: p.hp_hz,
                lp_hz: p.lp_hz,
                gain: p.gain,
                clip_ire: p.clip_ire,
                post_hp_hz: p.post_hp_hz,
            };
            let mut cpu = vhsphys_core::ntsc::emphasis::SubDeemphasis::new(&core_p, p.fs_rf);
            cpu.settle(f64::from(input[0]));
            let mut cpu_out = input.clone();
            cpu.process(&mut cpu_out);

            for (dev, expect_f64) in [(&gpu, gpu.has_shader_f64()), (&portable, false)] {
                let solver = SubDeemphasisGpu::new(dev, p).expect("SubDeemphasisGpu::new");
                assert_eq!(solver.uses_shader_f64(), expect_f64);
                let out = solver
                    .run(dev, &input, Initial::Settled(f64::from(input[0])))
                    .expect("SubDeemphasisGpu::run");
                let max_err = out
                    .iter()
                    .zip(cpu_out.iter())
                    .map(|(&g, &c)| (g - c).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_err < 1.0e-4,
                    "{name} (f64={expect_f64}) max_err={max_err:e}"
                );
            }
        }
    }
}

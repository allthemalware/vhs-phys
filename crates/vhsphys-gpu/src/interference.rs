//! GPU RF interference pickup kernels and head magnet gain helper.

use std::borrow::Cow;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use vhsphys_core::interference_params::{InterferenceParams, MainsParams, RadioMod};
use vhsphys_core::ntsc::interference::{
    hash_unit, head_signal_gain as core_head_signal_gain, program_partials, radio_carrier_ratio,
};
use wgpu::util::DeviceExt;

use crate::context::{Gpu, GpuError};
use crate::MAX_LEN;

// Matches @workgroup_size in interference_rf.wgsl so MAX_LEN fits within 65,535 workgroups.
const WG_SIZE: u32 = 256;

// Shader entry points and sources embedded at compile time.
const SHADER_SRC: &str = include_str!("shaders/interference_rf.wgsl");
const SHADER_F64_SRC: &str = include_str!("shaders/interference_rf_f64.wgsl");

// Hash stream IDs and signal constants matching vhsphys_core::interference.
const STREAM_PROGRAM: u64 = 81;
const STREAM_CARRIER: u64 = 83;
const PROGRAM_PARTIALS: usize = 10;
const MAX_TONES: usize = 11;
const RF_PICKUP_LIMIT: f64 = 0.45;
const DIMMER_WINDOW_TAUS: f64 = 10.0;
const HALF_CYCLE_DEG: f64 = 180.0;

// Radio modulation mode selectors matching interference_rf.wgsl.
const RADIO_MODE_CW: u32 = 1;
const RADIO_MODE_AM: u32 = 2;
const RADIO_MODE_SSB: u32 = 3;

// Bottom 8 mantissa bits cleared so 8-bit chunk multipliers stay exact in f32.
const PHASE_SPLIT_MASK: u32 = 0xFFFF_FF00;
const RADIX_STEP_1: f64 = 128.0;
const RADIX_STEP_2: f64 = 16_384.0;
const LIMB_RADIX_24: f64 = 16_777_216.0;

// Sample margin when scanning around each dimmer firing boundary.
const EVENT_EDGE_PAD: i128 = 4;

// Upper bound on candidate events per call to guard against non-physical parameter extremes.
const MAX_DIMMER_CANDIDATES: i128 = 1_000_000;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SplitToneUniform {
    // (phi0_hi, phi0_lo, s0_hi, s0_lo)
    v0: [f32; 4],
    // (s1_hi, s1_lo, s2_hi, s2_lo)
    v1: [f32; 4],
    // (amp, 0.0, 0.0, 0.0)
    v2: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RadioUniform {
    len: u32,
    mode: u32,
    num_tones: u32,
    zero_mask: u32,
    amp_scale: f32,
    depth: f32,
    tau_hi: f32,
    tau_lo: f32,
    tones: [SplitToneUniform; MAX_TONES],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DimmerUniform {
    total_samples: u32,
    num_spans: u32,
    zero_mask: u32,
    _pad0: u32,
    dimmer_scale: f32,
    inv_tau_samples: f32,
    tau_hi: f32,
    tau_lo: f32,
    // (s0_hi, s0_lo, s1_hi, s1_lo)
    ring_s01: [f32; 4],
    // (s2_hi, s2_lo, 0.0, 0.0)
    ring_s2: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuDimmerSpan {
    lo_rel: u32,
    hi_rel: u32,
    prefix_start: u32,
    ev_start: u32,
    ev_end: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuDimmerEvent {
    lo_rel: u32,
    hi_rel: u32,
    sign_step: f32,
    _pad0: f32,
    neg_rel_hi: f32,
    neg_rel_lo: f32,
    ring_phi0_hi: f32,
    ring_phi0_lo: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ToneF64Uniform {
    v0: [f64; 2],
    v1: [f64; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RadioUniformF64 {
    len: u32,
    mode: u32,
    num_tones: u32,
    _pad0: u32,
    amp_scale: f64,
    depth: f64,
    tones: [ToneF64Uniform; MAX_TONES],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DimmerUniformF64 {
    total_samples: u32,
    num_spans: u32,
    _pad0: u32,
    _pad1: u32,
    dimmer_scale: f64,
    inv_tau_samples: f64,
    ring_step_hi: f64,
    ring_step_lo: f64,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuDimmerEventF64 {
    lo_rel: u32,
    hi_rel: u32,
    _pad0: u32,
    _pad1: u32,
    sign_step: f64,
    neg_rel: f64,
    ring_phi0: f64,
    _pad2: f64,
}

const _: () = assert!(std::mem::size_of::<ToneF64Uniform>() == 32);
const _: () = assert!(std::mem::size_of::<RadioUniformF64>() == 384);
const _: () = assert!(std::mem::size_of::<DimmerUniformF64>() == 48);
const _: () = assert!(std::mem::size_of::<GpuDimmerEventF64>() == 48);

/// Output of the playback head relative to normal while a magnet is near the drum at time `t_s`.
///
/// Independent of the RF sample rate (`FS_RF`), matching both NTSC and PAL core engines.
pub fn head_signal_gain(p: &InterferenceParams, t_s: f64) -> f64 {
    core_head_signal_gain(p, t_s)
}

/// Whether a lane moves something the head's pickup reads: the radio's field, carrier or shielding while the radio is
/// on, the dimmer's angle or the mains frequency it fires by while the dimmer is on. The kernels below hold those once
/// for a whole track, so such a track takes the pickup the host evaluates
/// (`RfPickupKernel::encode_add_host_pickup`).
pub fn pickup_lanes_move(p: &InterferenceParams) -> bool {
    p.lanes.as_deref().is_some_and(|l| {
        let radio = p.radio_on()
            && (l.radio_field_vpm.is_some() || l.radio_freq_mhz.is_some() || l.shielding_db.is_some());
        let dimmer = p.dimmer_on() && (l.dimmer_angle_deg.is_some() || l.mains_hz.is_some());
        radio || dimmer
    })
}

/// Precompiled GPU kernel for RF head-lead interference pickup (CW/AM/SSB radio and dimmer bursts).
pub struct RfPickupKernel {
    use_f64: bool,
    radio_bgl: wgpu::BindGroupLayout,
    radio_pipeline: wgpu::ComputePipeline,
    dimmer_bgl: wgpu::BindGroupLayout,
    dimmer_pipeline: wgpu::ComputePipeline,
    host_bgl: wgpu::BindGroupLayout,
    host_pipeline: wgpu::ComputePipeline,
}

impl RfPickupKernel {
    /// Compiles all RF interference pickup compute pipelines upfront.
    pub fn new(gpu: &Gpu) -> Result<Self, GpuError> {
        let use_f64 = gpu.has_shader_f64();
        let shader_src = if use_f64 {
            Cow::Owned(crate::math_f64::with_math_f64(SHADER_F64_SRC))
        } else {
            Cow::Borrowed(SHADER_SRC)
        };
        let device = gpu.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(if use_f64 {
                "interference_rf_f64.wgsl"
            } else {
                "interference_rf.wgsl"
            }),
            source: wgpu::ShaderSource::Wgsl(shader_src),
        });

        let radio_u_bytes = if use_f64 {
            std::mem::size_of::<RadioUniformF64>()
        } else {
            std::mem::size_of::<RadioUniform>()
        };
        let dimmer_u_bytes = if use_f64 {
            std::mem::size_of::<DimmerUniformF64>()
        } else {
            std::mem::size_of::<DimmerUniform>()
        };

        let radio_bgl = make_bgl(
            device,
            "interference_radio_bgl",
            &[
                bgl_uniform(0, radio_u_bytes),
                bgl_storage(1, false),
            ],
        );
        let dimmer_bgl = make_bgl(
            device,
            "interference_dimmer_bgl",
            &[
                bgl_storage(1, false),
                bgl_uniform(2, dimmer_u_bytes),
                bgl_storage(3, true),
                bgl_storage(4, true),
            ],
        );

        let host_bgl = make_bgl(
            device,
            "interference_host_bgl",
            &[
                bgl_storage(1, false),
                bgl_storage(5, true),
            ],
        );

        let radio_pipeline = make_pipeline(device, &radio_bgl, &shader, "radio_pickup");
        let dimmer_pipeline = make_pipeline(device, &dimmer_bgl, &shader, "dimmer_pickup");
        let host_pipeline = make_pipeline(device, &host_bgl, &shader, "add_host_pickup");

        Ok(Self {
            use_f64,
            radio_bgl,
            radio_pipeline,
            dimmer_bgl,
            dimmer_pipeline,
            host_bgl,
            host_pipeline,
        })
    }

    /// Reports whether this kernel executes its arithmetic in native `f64` (`SHADER_F64`).
    pub fn uses_shader_f64(&self) -> bool {
        self.use_f64
    }

    /// Encodes RF interference pickup (`+=`) onto `rf_buf[0..len]` starting at global RF index `g0`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rf_pickup_add(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        rf_buf: &wgpu::Buffer,
        p: &InterferenceParams,
        fs_rf: f64,
        g0: i64,
        len: usize,
        a_nom: f64,
    ) -> Result<(), GpuError> {
        validate_common_args(p, fs_rf, g0, len, a_nom)?;
        if len == 0 {
            return Ok(());
        }
        check_buf_bytes("rf_pickup_add.rf_buf", rf_buf, len * std::mem::size_of::<f32>())?;

        let radio_plan = build_radio_uniform(p, fs_rf, g0, len, a_nom, self.use_f64)?;
        let dimmer_plan = build_dimmer_plan(p, fs_rf, g0, len, a_nom, self.use_f64)?;

        if let Some(plan) = radio_plan {
            let uniform_buf = gpu.device().create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rf_pickup_radio_uniform"),
                contents: plan.as_bytes(),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rf_pickup_radio_bg"),
                layout: &self.radio_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: rf_buf.as_entire_binding() },
                ],
            });
            dispatch_1d(
                encoder,
                "rf_pickup_radio",
                &self.radio_pipeline,
                &bg,
                wg_count(len as u32),
            );
        }

        if let Some(plan) = dimmer_plan {
            let uniform_buf = gpu.device().create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rf_pickup_dimmer_uniform"),
                contents: plan.uniform.as_bytes(),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let spans_buf = gpu.device().create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rf_pickup_dimmer_spans"),
                contents: bytemuck::cast_slice(&plan.spans),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let events_buf = gpu.device().create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rf_pickup_dimmer_events"),
                contents: plan.events.as_bytes(),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rf_pickup_dimmer_bg"),
                layout: &self.dimmer_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 1, resource: rf_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: spans_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: events_buf.as_entire_binding() },
                ],
            });
            dispatch_1d(
                encoder,
                "rf_pickup_dimmer",
                &self.dimmer_pipeline,
                &bg,
                wg_count(plan.total_samples),
            );
        }

        Ok(())
    }

    /// Encodes `rf_buf[0..len] += host_pickup[0..len]`: the pickup the host evaluated for the track with the core's own
    /// functions (`rf_pickup_add` on a zeroed buffer), for a track on which a lane moves what the kernels read.
    pub fn encode_add_host_pickup(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        rf_buf: &wgpu::Buffer,
        host_pickup: &wgpu::Buffer,
        len: usize,
    ) -> Result<(), GpuError> {
        if len == 0 {
            return Ok(());
        }
        let bytes = len * std::mem::size_of::<f32>();
        check_buf_bytes("add_host_pickup.rf_buf", rf_buf, bytes)?;
        check_buf_bytes("add_host_pickup.host_pickup", host_pickup, bytes)?;
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rf_pickup_host_bg"),
            layout: &self.host_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 1, resource: rf_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: host_pickup.as_entire_binding() },
            ],
        });
        dispatch_1d(encoder, "rf_pickup_host", &self.host_pipeline, &bg, wg_count(len as u32));
        Ok(())
    }

    /// Uploads `data`, applies GPU RF interference pickup (`+=`) from global index `g0`, and writes back.
    pub fn run_rf_pickup_add(
        &self,
        gpu: &Gpu,
        data: &mut [f32],
        p: &InterferenceParams,
        fs_rf: f64,
        g0: i64,
        a_nom: f64,
    ) -> Result<(), GpuError> {
        let len = data.len();
        validate_common_args(p, fs_rf, g0, len, a_nom)?;
        if len == 0 {
            return Ok(());
        }

        let radio_uniform = build_radio_uniform(p, fs_rf, g0, len, a_nom, self.use_f64)?;
        let dimmer_plan = build_dimmer_plan(p, fs_rf, g0, len, a_nom, self.use_f64)?;
        if radio_uniform.is_none() && dimmer_plan.is_none() {
            return Ok(());
        }

        let rf_buf = gpu.upload_f32(data, "run_rf_pickup_buf");
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("run_rf_pickup_add") });
        self.encode_rf_pickup_add(gpu, &mut encoder, &rf_buf, p, fs_rf, g0, len, a_nom)?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        let out = gpu.download_f32(&rf_buf, len);
        data.copy_from_slice(&out);
        Ok(())
    }
}

#[allow(clippy::large_enum_variant)]
enum RadioPlan {
    Df32(RadioUniform),
    F64(RadioUniformF64),
}

impl RadioPlan {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Df32(u) => bytemuck::bytes_of(u),
            Self::F64(u) => bytemuck::bytes_of(u),
        }
    }
}

enum DimmerUniformPlan {
    Df32(DimmerUniform),
    F64(DimmerUniformF64),
}

impl DimmerUniformPlan {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Df32(u) => bytemuck::bytes_of(u),
            Self::F64(u) => bytemuck::bytes_of(u),
        }
    }
}

enum DimmerEventVec {
    Df32(Vec<GpuDimmerEvent>),
    F64(Vec<GpuDimmerEventF64>),
}

impl DimmerEventVec {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Df32(v) => bytemuck::cast_slice(v),
            Self::F64(v) => bytemuck::cast_slice(v),
        }
    }
}

struct DimmerPlan {
    uniform: DimmerUniformPlan,
    total_samples: u32,
    spans: Vec<GpuDimmerSpan>,
    events: DimmerEventVec,
}

struct DimmerEvents {
    freq_hz: f64,
    fraction: f64,
    shift_s: f64,
}

impl DimmerEvents {
    fn new(mains: &MainsParams) -> Option<Self> {
        if mains.dimmer_angle_deg <= 0.0 || mains.freq_hz <= 0.0 {
            return None;
        }
        Some(Self {
            freq_hz: mains.freq_hz,
            fraction: mains.dimmer_angle_deg / HALF_CYCLE_DEG,
            shift_s: mains.phase / (std::f64::consts::TAU * mains.freq_hz),
        })
    }

    fn event_s(&self, k: i64) -> f64 {
        (k as f64 + self.fraction) / (2.0 * self.freq_hz) - self.shift_s
    }

    fn index_at(&self, t_s: f64) -> f64 {
        (t_s + self.shift_s) * 2.0 * self.freq_hz - self.fraction
    }
}

// Double-double float pair used to eliminate precision loss for huge g0 and large frequencies.
#[derive(Clone, Copy, Debug)]
struct Dd {
    hi: f64,
    lo: f64,
}

fn two_sum_f64(a: f64, b: f64) -> Dd {
    let s = a + b;
    let v = s - a;
    let err = (a - (s - v)) + (b - v);
    Dd { hi: s, lo: err }
}

fn quick_two_sum_f64(a: f64, b: f64) -> Dd {
    let s = a + b;
    let err = b - (s - a);
    Dd { hi: s, lo: err }
}

fn two_prod_f64(a: f64, b: f64) -> Dd {
    let p = a * b;
    let err = a.mul_add(b, -p);
    Dd { hi: p, lo: err }
}

fn dd_add(a: Dd, b: Dd) -> Dd {
    let s = two_sum_f64(a.hi, b.hi);
    let t = two_sum_f64(a.lo, b.lo);
    let c = s.lo + t.hi;
    let v = quick_two_sum_f64(s.hi, c);
    let w = v.lo + t.lo;
    quick_two_sum_f64(v.hi, w)
}

fn dd_mul(a: Dd, b: Dd) -> Dd {
    let p = two_prod_f64(a.hi, b.hi);
    let err = a.hi.mul_add(b.lo, a.lo * b.hi) + p.lo;
    quick_two_sum_f64(p.hi, err)
}

fn dd_div_f64(num: f64, den: f64) -> Dd {
    let q1 = num / den;
    let p = two_prod_f64(q1, den);
    let r = (num - p.hi) - p.lo;
    let q2 = r / den;
    quick_two_sum_f64(q1, q2)
}

fn dd_mod1(mut x: Dd) -> Dd {
    let w = x.hi.round();
    x = dd_add(x, Dd { hi: -w, lo: 0.0 });
    let w2 = x.hi.round();
    if w2 != 0.0 {
        x = dd_add(x, Dd { hi: -w2, lo: 0.0 });
    }
    x
}

fn dd_rem_euclid_1(mut x: Dd) -> Dd {
    x = dd_mod1(x);
    if x.hi < 0.0 || (x.hi == 0.0 && x.lo < 0.0) {
        x = dd_add(x, Dd { hi: 1.0, lo: 0.0 });
    }
    if x.hi >= 1.0 {
        x = dd_add(x, Dd { hi: -1.0, lo: 0.0 });
    }
    x
}

fn mul_pow2_mod1(x: Dd, scale: f64) -> Dd {
    // Multiplying by an exact power of two shifts only the exponent (zero mantissa rounding).
    let hi_s = x.hi * scale;
    let lo_s = x.lo * scale;
    let w = hi_s.round();
    dd_mod1(dd_add(Dd { hi: hi_s - w, lo: 0.0 }, Dd { hi: lo_s, lo: 0.0 }))
}

fn reduce_i128_mul_dd_mod1(g: i128, q_mod1: Dd) -> Dd {
    let mut rem = g.unsigned_abs();
    let mut step = dd_mod1(q_mod1);
    let mut acc = Dd { hi: 0.0, lo: 0.0 };
    while rem != 0 {
        let limb = (rem & 0xFF_FFFF) as u32;
        if limb != 0 {
            let term = dd_mod1(dd_mul(Dd { hi: f64::from(limb), lo: 0.0 }, step));
            acc = dd_mod1(dd_add(acc, term));
        }
        rem >>= 24;
        if rem != 0 {
            step = mul_pow2_mod1(step, LIMB_RADIX_24);
        }
    }
    if g < 0 {
        dd_mod1(Dd { hi: -acc.hi, lo: -acc.lo })
    } else {
        acc
    }
}

fn i128_to_dd(v: i128) -> Dd {
    let neg = v < 0;
    let mag = v.unsigned_abs();
    let lo = (mag & 0xFFFF_FFFF) as f64;
    let mid = ((mag >> 32) & 0xFFFF_FFFF) as f64 * 4_294_967_296.0;
    let hi = (mag >> 64) as f64 * 18_446_744_073_709_551_616.0;
    let sum = dd_add(Dd { hi: hi + mid, lo: 0.0 }, Dd { hi: lo, lo: 0.0 });
    if neg {
        Dd { hi: -sum.hi, lo: -sum.lo }
    } else {
        sum
    }
}

fn split_df32(v: f64) -> (f32, f32) {
    let hi = v as f32;
    let lo = (v - f64::from(hi)) as f32;
    (hi, lo)
}

fn split_df32_dd(v: Dd) -> (f32, f32) {
    let hi = (v.hi + v.lo) as f32;
    let lo = ((v.hi - f64::from(hi)) + v.lo) as f32;
    (hi, lo)
}

fn split_phase_step_dd(v: Dd) -> (f32, f32) {
    let val = v.hi + v.lo;
    let hi = f32::from_bits((val as f32).to_bits() & PHASE_SPLIT_MASK);
    let lo = ((v.hi - f64::from(hi)) + v.lo) as f32;
    (hi, lo)
}

fn split_phase_step_f64_dd(v: Dd) -> (f64, f64) {
    let val = v.hi + v.lo;
    let hi = f64::from(val as f32);
    let lo = (v.hi - hi) + v.lo;
    (hi, lo)
}

#[derive(Clone, Copy)]
struct ToneSpec {
    phi0: Dd,
    step0: Dd,
    amp: f64,
}

impl ToneSpec {
    fn new(g0: i64, f_hz: f64, base_cycles: f64, amp: f64, fs_rf: f64) -> Self {
        let q = dd_div_f64(f_hz, fs_rf);
        let phi_g0 = reduce_i128_mul_dd_mod1(i128::from(g0), q);
        let phi0 = dd_mod1(dd_add(phi_g0, Dd { hi: base_cycles, lo: 0.0 }));
        let step0 = dd_rem_euclid_1(q);
        Self { phi0, step0, amp }
    }

    fn to_df32(self) -> SplitToneUniform {
        let step1 = dd_rem_euclid_1(mul_pow2_mod1(self.step0, RADIX_STEP_1));
        let step2 = dd_rem_euclid_1(mul_pow2_mod1(self.step0, RADIX_STEP_2));

        let (phi0_hi, phi0_lo) = split_df32_dd(self.phi0);
        let (s0_hi, s0_lo) = split_phase_step_dd(self.step0);
        let (s1_hi, s1_lo) = split_phase_step_dd(step1);
        let (s2_hi, s2_lo) = split_phase_step_dd(step2);

        SplitToneUniform {
            v0: [phi0_hi, phi0_lo, s0_hi, s0_lo],
            v1: [s1_hi, s1_lo, s2_hi, s2_lo],
            v2: [self.amp as f32, 0.0, 0.0, 0.0],
        }
    }

    fn to_f64(self) -> ToneF64Uniform {
        let (step_hi, step_lo) = split_phase_step_f64_dd(self.step0);
        ToneF64Uniform {
            v0: [self.phi0.hi + self.phi0.lo, step_hi],
            v1: [step_lo, self.amp],
        }
    }
}

fn validate_common_args(
    p: &InterferenceParams,
    fs_rf: f64,
    g0: i64,
    len: usize,
    a_nom: f64,
) -> Result<(), GpuError> {
    if len > MAX_LEN {
        return Err(GpuError::TooLarge {
            what: "rf_pickup_add",
            len,
            max: MAX_LEN,
        });
    }
    if !fs_rf.is_finite() || fs_rf <= 0.0 {
        return Err(GpuError::InvalidInput("fs_rf must be finite and positive".into()));
    }
    if !a_nom.is_finite() {
        return Err(GpuError::InvalidInput("a_nom must be finite".into()));
    }
    if !p.shielding_db.is_finite()
        || !p.radio.freq_hz.is_finite()
        || !p.radio.field_vpm.is_finite()
        || !p.radio.depth.is_finite()
        || !p.mains.freq_hz.is_finite()
        || !p.mains.phase.is_finite()
        || !p.mains.dimmer_angle_deg.is_finite()
    {
        return Err(GpuError::InvalidInput(
            "interference radio and mains parameters must be finite".into(),
        ));
    }
    if p.radio_on() && p.radio.freq_hz < 0.0 {
        return Err(GpuError::InvalidInput("radio carrier frequency must be non-negative".into()));
    }
    if len > 0 {
        let g_hi = i128::from(g0) + (len as i128 - 1);
        if i64::try_from(g_hi).is_err() {
            return Err(GpuError::InvalidInput("global sample span overflows i64".into()));
        }
    }
    Ok(())
}

fn build_radio_uniform(
    p: &InterferenceParams,
    fs_rf: f64,
    g0: i64,
    len: usize,
    a_nom: f64,
    use_f64: bool,
) -> Result<Option<RadioPlan>, GpuError> {
    if !p.radio_on() || p.radio.freq_hz >= RF_PICKUP_LIMIT * fs_rf {
        return Ok(None);
    }

    let c = &p.coupling;
    if !c.rf_loop_area_m2.is_finite()
        || !c.preamp_lpf_hz.is_finite()
        || c.preamp_lpf_hz <= 0.0
        || !c.head_signal_v.is_finite()
        || c.head_signal_v == 0.0
    {
        return Err(GpuError::InvalidInput("invalid radio coupling parameters".into()));
    }

    let amp = a_nom * radio_carrier_ratio(&p.radio, p.shielding_db, c);
    if !amp.is_finite() {
        return Err(GpuError::InvalidInput("radio carrier amplitude is non-finite".into()));
    }
    if amp == 0.0 {
        return Ok(None);
    }

    let mut specs = [ToneSpec {
        phi0: Dd { hi: 0.0, lo: 0.0 },
        step0: Dd { hi: 0.0, lo: 0.0 },
        amp: 0.0,
    }; MAX_TONES];
    let phi0_cycles = hash_unit(p.seed, STREAM_CARRIER, 0);
    let partials = program_partials(p.seed);

    let (mode, num_tones) = match p.radio.modulation {
        RadioMod::Cw => {
            specs[0] = ToneSpec::new(g0, p.radio.freq_hz, phi0_cycles, 1.0, fs_rf);
            (RADIO_MODE_CW, 1u32)
        }
        RadioMod::Am => {
            specs[0] = ToneSpec::new(g0, p.radio.freq_hz, phi0_cycles, 1.0, fs_rf);
            for (k, &(f_k, a_k, _)) in partials.iter().enumerate().take(PROGRAM_PARTIALS) {
                let phi_k = hash_unit(p.seed, STREAM_PROGRAM, k as u64);
                specs[1 + k] = ToneSpec::new(g0, f_k, phi_k, a_k, fs_rf);
            }
            (RADIO_MODE_AM, (1 + PROGRAM_PARTIALS) as u32)
        }
        RadioMod::Ssb => {
            // SSB uses only the programme phases shifted by the carrier frequency (no carrier phi0).
            for (k, &(f_k, a_k, _)) in partials.iter().enumerate().take(PROGRAM_PARTIALS) {
                let phi_k = hash_unit(p.seed, STREAM_PROGRAM, k as u64);
                specs[k] = ToneSpec::new(g0, p.radio.freq_hz + f_k, phi_k, a_k, fs_rf);
            }
            (RADIO_MODE_SSB, PROGRAM_PARTIALS as u32)
        }
        RadioMod::Off => return Ok(None),
    };

    if use_f64 {
        let mut tones = [ToneF64Uniform::zeroed(); MAX_TONES];
        for (dst, &spec) in tones.iter_mut().zip(specs.iter()) {
            *dst = spec.to_f64();
        }
        Ok(Some(RadioPlan::F64(RadioUniformF64 {
            len: len as u32,
            mode,
            num_tones,
            _pad0: 0,
            amp_scale: amp,
            depth: p.radio.depth,
            tones,
        })))
    } else {
        let (tau_hi, tau_lo) = split_df32(std::f64::consts::TAU);
        let mut tones = [SplitToneUniform::zeroed(); MAX_TONES];
        for (dst, &spec) in tones.iter_mut().zip(specs.iter()) {
            *dst = spec.to_df32();
        }
        Ok(Some(RadioPlan::Df32(RadioUniform {
            len: len as u32,
            mode,
            num_tones,
            zero_mask: 0,
            amp_scale: amp as f32,
            depth: p.radio.depth as f32,
            tau_hi,
            tau_lo,
            tones,
        })))
    }
}

fn build_dimmer_plan(
    p: &InterferenceParams,
    fs_rf: f64,
    g0: i64,
    len: usize,
    a_nom: f64,
    use_f64: bool,
) -> Result<Option<DimmerPlan>, GpuError> {
    let Some(events_iter) = DimmerEvents::new(&p.mains) else {
        return Ok(None);
    };

    let c = &p.coupling;
    if !c.dimmer_rf_ratio.is_finite()
        || !c.dimmer_rf_hz.is_finite()
        || !c.dimmer_rf_tau_s.is_finite()
        || c.dimmer_rf_tau_s <= 0.0
    {
        return Err(GpuError::InvalidInput("invalid dimmer coupling parameters".into()));
    }

    let scale = a_nom * c.dimmer_rf_ratio;
    if !scale.is_finite() {
        return Err(GpuError::InvalidInput("dimmer RF scale is non-finite".into()));
    }
    if scale == 0.0 {
        return Ok(None);
    }

    let g_lo = i128::from(g0);
    let g_hi = g_lo + (len as i128 - 1);
    let window_s = DIMMER_WINDOW_TAUS * c.dimmer_rf_tau_s;
    let t_lo = (g_lo as f64) / fs_rf;
    let t_hi = (g_hi as f64) / fs_rf;

    let first_f = events_iter.index_at(t_lo - window_s).floor() - 2.0;
    let last_f = events_iter.index_at(t_hi).ceil() + 2.0;
    if !first_f.is_finite() || !last_f.is_finite() {
        return Err(GpuError::InvalidInput("dimmer event range is non-finite".into()));
    }
    if first_f < (i64::MIN / 2) as f64 || last_f > (i64::MAX / 2) as f64 {
        return Err(GpuError::InvalidInput("dimmer event indices out of i64 range".into()));
    }

    let first = first_f as i64;
    let last = last_f as i64;
    if i128::from(last) - i128::from(first) > MAX_DIMMER_CANDIDATES {
        return Err(GpuError::InvalidInput("too many dimmer firing events in window".into()));
    }

    let step = p.mains.dimmer_angle_deg.to_radians().sin();
    let ring_q = dd_div_f64(c.dimmer_rf_hz, fs_rf);
    let ring_q_mod1 = dd_mod1(ring_q);

    let step0 = dd_rem_euclid_1(ring_q);
    let step1 = dd_rem_euclid_1(mul_pow2_mod1(step0, RADIX_STEP_1));
    let step2 = dd_rem_euclid_1(mul_pow2_mod1(step0, RADIX_STEP_2));
    let (s0_hi, s0_lo) = split_phase_step_dd(step0);
    let (s1_hi, s1_lo) = split_phase_step_dd(step1);
    let (s2_hi, s2_lo) = split_phase_step_dd(step2);

    let mut gpu_events_df32: Vec<GpuDimmerEvent> = Vec::new();
    let mut gpu_events_f64: Vec<GpuDimmerEventF64> = Vec::new();
    let mut spans: Vec<GpuDimmerSpan> = Vec::new();

    for k in first..=last {
        let fired_s = events_iter.event_s(k);
        let prod = two_prod_f64(fired_s, fs_rf);
        let fired_samples = prod.hi + prod.lo;
        let window_samples = window_s * fs_rf;

        let approx_lo_f = fired_samples.floor() - EVENT_EDGE_PAD as f64;
        let approx_hi_f = (fired_samples + window_samples).ceil() + EVENT_EDGE_PAD as f64;
        if !approx_lo_f.is_finite() || !approx_hi_f.is_finite() {
            return Err(GpuError::InvalidInput("dimmer sample bounds overflowed".into()));
        }

        let approx_lo = (approx_lo_f as i128).max(g_lo);
        let approx_hi = (approx_hi_f as i128).min(g_hi);
        if approx_lo > approx_hi {
            continue;
        }

        let scan_lo_end = (approx_lo + 2 * EVENT_EDGE_PAD).min(approx_hi);
        let g_min = (approx_lo..=scan_lo_end).find(|&g| {
            let age = (g as f64) / fs_rf - fired_s;
            (0.0..=window_s).contains(&age)
        });
        let Some(g_min) = g_min else {
            continue;
        };

        let scan_hi_start = (approx_hi - 2 * EVENT_EDGE_PAD).max(g_min);
        let g_max = (scan_hi_start..=approx_hi).rev().find(|&g| {
            let age = (g as f64) / fs_rf - fired_s;
            (0.0..=window_s).contains(&age)
        });
        let Some(g_max) = g_max else {
            continue;
        };

        let lo_rel = (g_min - g_lo) as u32;
        let hi_rel = (g_max - g_lo) as u32;

        // Split firing sample index relative to g0 so WGSL subtracts O(1..MAX_LEN) quantities.
        let p_int = prod.hi.floor() as i128;
        let p_frac = (prod.hi - p_int as f64) + prod.lo;
        let d_int = p_int - g_lo;
        let ev_rel_dd = dd_add(i128_to_dd(d_int), Dd { hi: p_frac, lo: 0.0 });
        let neg_rel_dd = Dd { hi: -ev_rel_dd.hi, lo: -ev_rel_dd.lo };

        let phi_int = reduce_i128_mul_dd_mod1(-d_int, ring_q_mod1);
        let phi_frac = dd_mod1(dd_mul(Dd { hi: -p_frac, lo: 0.0 }, ring_q));
        let ring_phi0 = dd_mod1(dd_add(phi_int, phi_frac));

        let sign = if k.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let ev_idx = if use_f64 {
            let idx = gpu_events_f64.len() as u32;
            gpu_events_f64.push(GpuDimmerEventF64 {
                lo_rel,
                hi_rel,
                _pad0: 0,
                _pad1: 0,
                sign_step: sign * step,
                neg_rel: neg_rel_dd.hi + neg_rel_dd.lo,
                ring_phi0: ring_phi0.hi + ring_phi0.lo,
                _pad2: 0.0,
            });
            idx
        } else {
            let (neg_rel_hi, neg_rel_lo) = split_df32_dd(neg_rel_dd);
            let (ring_phi0_hi, ring_phi0_lo) = split_df32_dd(ring_phi0);
            let idx = gpu_events_df32.len() as u32;
            gpu_events_df32.push(GpuDimmerEvent {
                lo_rel,
                hi_rel,
                sign_step: (sign * step) as f32,
                _pad0: 0.0,
                neg_rel_hi,
                neg_rel_lo,
                ring_phi0_hi,
                ring_phi0_lo,
            });
            idx
        };

        match spans.last_mut() {
            Some(prev) if lo_rel <= prev.hi_rel + 1 => {
                prev.hi_rel = prev.hi_rel.max(hi_rel);
                prev.ev_end = ev_idx + 1;
            }
            _ => {
                spans.push(GpuDimmerSpan {
                    lo_rel,
                    hi_rel,
                    prefix_start: 0,
                    ev_start: ev_idx,
                    ev_end: ev_idx + 1,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                });
            }
        }
    }

    if spans.is_empty() {
        return Ok(None);
    }

    let mut total_samples: u32 = 0;
    for sp in &mut spans {
        sp.prefix_start = total_samples;
        total_samples += sp.hi_rel - sp.lo_rel + 1;
    }

    let inv_tau_samples = 1.0 / (c.dimmer_rf_tau_s * fs_rf);
    if use_f64 {
        let (ring_step_hi, ring_step_lo) = split_phase_step_f64_dd(step0);
        Ok(Some(DimmerPlan {
            uniform: DimmerUniformPlan::F64(DimmerUniformF64 {
                total_samples,
                num_spans: spans.len() as u32,
                _pad0: 0,
                _pad1: 0,
                dimmer_scale: scale,
                inv_tau_samples,
                ring_step_hi,
                ring_step_lo,
            }),
            total_samples,
            spans,
            events: DimmerEventVec::F64(gpu_events_f64),
        }))
    } else {
        let (tau_hi, tau_lo) = split_df32(std::f64::consts::TAU);
        Ok(Some(DimmerPlan {
            uniform: DimmerUniformPlan::Df32(DimmerUniform {
                total_samples,
                num_spans: spans.len() as u32,
                zero_mask: 0,
                _pad0: 0,
                dimmer_scale: scale as f32,
                inv_tau_samples: inv_tau_samples as f32,
                tau_hi,
                tau_lo,
                ring_s01: [s0_hi, s0_lo, s1_hi, s1_lo],
                ring_s2: [s2_hi, s2_lo, 0.0, 0.0],
            }),
            total_samples,
            spans,
            events: DimmerEventVec::Df32(gpu_events_df32),
        }))
    }
}

fn wg_count(len: u32) -> u32 {
    len.div_ceil(WG_SIZE)
}

fn check_buf_bytes(what: &str, buf: &wgpu::Buffer, min_bytes: usize) -> Result<(), GpuError> {
    if buf.size() < min_bytes as u64 {
        return Err(GpuError::InvalidInput(format!(
            "{what} buffer too small: {} bytes < required {min_bytes} bytes",
            buf.size()
        )));
    }
    Ok(())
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
    use vhsphys_core::interference_params::RadioParams;
    use vhsphys_core::ntsc::consts::FS_RF;
    use vhsphys_core::ntsc::interference::rf_pickup_add as core_rf_pickup_add;

    #[test]
    fn interference_f64_and_portable_match_core() {
        let Ok(gpu_default) = Gpu::new() else {
            return;
        };
        let gpu_portable = Gpu::new_portable().expect("portable GPU context failed");

        let g0 = 10_000_000_000i64;
        let len = 65_536usize;
        let a_nom = 1.0;

        for mode in [RadioMod::Cw, RadioMod::Am, RadioMod::Ssb] {
            let p = InterferenceParams {
                seed: 42,
                shielding_db: 12.0,
                radio: RadioParams {
                    modulation: mode,
                    freq_hz: 1_850_000.0,
                    field_vpm: 4.5,
                    depth: 0.75,
                },
                mains: MainsParams {
                    dimmer_angle_deg: 68.0,
                    ..MainsParams::default()
                },
                ..InterferenceParams::default()
            };

            let base: Vec<f32> = (0..len).map(|i| 0.1 * ((i as f32 * 0.013).sin())).collect();
            let mut cpu = base.clone();
            core_rf_pickup_add(&p, g0, &mut cpu, a_nom);
            let peak = cpu.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-6);

            for (label, gpu, expect_f64) in [
                ("default", &gpu_default, gpu_default.has_shader_f64()),
                ("portable", &gpu_portable, false),
            ] {
                let kernel = RfPickupKernel::new(gpu).expect("RfPickupKernel::new");
                assert_eq!(kernel.uses_shader_f64(), expect_f64);
                let mut got = base.clone();
                kernel
                    .run_rf_pickup_add(gpu, &mut got, &p, FS_RF, g0, a_nom)
                    .expect("run_rf_pickup_add");
                let max_err = got
                    .iter()
                    .zip(cpu.iter())
                    .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
                let rel = max_err / peak;
                eprintln!("interference {mode:?} {label} (f64={expect_f64}): rel={rel:.3e}");
                assert!(rel <= 1e-5, "{mode:?} {label} rel={rel} > 1e-5");
            }
        }
    }
}

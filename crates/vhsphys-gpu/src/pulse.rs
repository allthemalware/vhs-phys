//! Lorentzian pulse superposition by tiled spatial gather.

use bytemuck::{Pod, Zeroable};
use vhsphys_core::head::Controls;
use vhsphys_core::record::Transition;
use wgpu::util::DeviceExt;

use crate::context::{Gpu, GpuError};
use crate::MAX_LEN;

/// Compute workgroup width and candidate chunk length; fits well inside 16 KiB workgroup memory.
const WG_SIZE: usize = 128;

/// Minimum length of any `Controls` or lateral array because `Controls::at` reads `v[i]` and `v[i + 1]`.
const MIN_CONTROL_LEN: usize = 2;

/// Symmetric bound on integer sample positions so `t_int + shift_int +/- w_ceil` cannot overflow `i32`.
const MAX_POSITION_ABS: f64 = (i32::MAX / 4) as f64;

/// Maximum supported `|warp|` magnitude for the same `i32` search-bound safety margin.
const MAX_WARP_ABS: f32 = (i32::MAX / 4) as f32;

/// Size in bytes of one f32 sample.
const F32_BYTES: u64 = std::mem::size_of::<f32>() as u64;

/// Size in bytes of one u32 transition counter.
const U32_BYTES: u64 = std::mem::size_of::<u32>() as u64;

/// Size in bytes of one packed GPU transition.
const TRANSITION_BYTES: u64 = std::mem::size_of::<GpuTransition>() as u64;

/// Shader sources loaded at compile time.
const SHADER_SRC: &str = include_str!("shaders/pulse_gather.wgsl");
const SHADER_F64_SRC: &str = include_str!("shaders/pulse_gather_f64.wgsl");

/// Parameters controlling pulse rendering for one track pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PulseParams {
    /// Time offset added to every transition before rendering, in RF samples.
    pub shift: f64,
    /// Nominal pulse half-width in RF samples.
    pub h0: f64,
    /// Tape distance travelled by the head per RF sample, in micrometres.
    pub um_per_sample: f64,
}

/// GPU-side transition record with `t` split into integer and `[0, 1)` fractional parts.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuTransition {
    t_int: i32,
    t_frac: f32,
    s: i32,
    _pad: i32,
}

impl GpuTransition {
    /// Converts a CPU `Transition` into the split `(i32, f32)` position representation.
    pub fn from_transition(tr: Transition) -> Result<Self, GpuError> {
        let (t_int, t_frac) = split_f64(tr.t)?;
        Ok(Self {
            t_int,
            t_frac,
            s: i32::from(tr.s),
            _pad: 0,
        })
    }
}

/// Device-resident control arrays (`warp`, `dd`, `mag`) and the host-computed `max |warp|`.
pub struct PulseControls {
    pub warp: wgpu::Buffer,
    pub dd: wgpu::Buffer,
    pub mag: wgpu::Buffer,
    pub warp_len: usize,
    pub dd_len: usize,
    pub mag_len: usize,
    pub max_abs_warp: f32,
    /// Lowest and highest warp a transition can see, in samples. The search for the
    /// transitions that reach a tile only has to cover this range; it defaults to
    /// `-max_abs_warp ..= max_abs_warp`.
    pub warp_range: (f32, f32),
}

impl PulseControls {
    /// Uploads `Controls` slices to device storage buffers and computes `W = max |warp|`.
    pub fn upload(gpu: &Gpu, ctl: &Controls) -> Result<Self, GpuError> {
        validate_control_slices(ctl)?;
        let max_abs_warp = max_abs_warp(&ctl.warp)?;
        let warp = gpu.upload_f32(&ctl.warp, "pulse_ctl_warp");
        let dd = gpu.upload_f32(&ctl.dd, "pulse_ctl_dd");
        let mag = gpu.upload_f32(&ctl.mag, "pulse_ctl_mag");
        Ok(Self {
            warp,
            dd,
            mag,
            warp_len: ctl.warp.len(),
            dd_len: ctl.dd.len(),
            mag_len: ctl.mag.len(),
            max_abs_warp,
            warp_range: warp_range(&ctl.warp).unwrap_or((-max_abs_warp, max_abs_warp)),
        })
    }

    /// Wraps pre-existing device control buffers after validating lengths and warp bound.
    pub fn from_buffers(
        warp: wgpu::Buffer,
        warp_len: usize,
        dd: wgpu::Buffer,
        dd_len: usize,
        mag: wgpu::Buffer,
        mag_len: usize,
        max_abs_warp: f32,
    ) -> Result<Self, GpuError> {
        if warp_len < MIN_CONTROL_LEN || dd_len < MIN_CONTROL_LEN || mag_len < MIN_CONTROL_LEN {
            return Err(GpuError::InvalidInput(format!(
                "control buffer lengths must be at least {MIN_CONTROL_LEN}, got ({warp_len}, {dd_len}, {mag_len})"
            )));
        }
        if !max_abs_warp.is_finite() || !(0.0..=MAX_WARP_ABS).contains(&max_abs_warp) {
            return Err(GpuError::InvalidInput(format!(
                "max_abs_warp {max_abs_warp} is invalid or exceeds {MAX_WARP_ABS}"
            )));
        }
        let ctl = Self {
            warp,
            dd,
            mag,
            warp_len,
            dd_len,
            mag_len,
            max_abs_warp,
            warp_range: (-max_abs_warp, max_abs_warp),
        };
        ctl.validate_sizes()?;
        Ok(ctl)
    }

    /// Narrows the transition search to the warp range of the host copy of the `warp`
    /// control array (see [`warp_range`]). A range that is not inside
    /// `-max_abs_warp ..= max_abs_warp` is ignored.
    pub fn with_warp_range(mut self, range: Option<(f32, f32)>) -> Self {
        if let Some((lo, hi)) = range {
            if lo <= hi && lo >= -self.max_abs_warp && hi <= self.max_abs_warp {
                self.warp_range = (lo, hi);
            }
        }
        self
    }

    fn validate_sizes(&self) -> Result<(), GpuError> {
        if self.warp_len < MIN_CONTROL_LEN
            || self.dd_len < MIN_CONTROL_LEN
            || self.mag_len < MIN_CONTROL_LEN
        {
            return Err(GpuError::InvalidInput(format!(
                "control lengths must be at least {MIN_CONTROL_LEN}, got ({}, {}, {})",
                self.warp_len, self.dd_len, self.mag_len
            )));
        }
        if !self.max_abs_warp.is_finite() || !(0.0..=MAX_WARP_ABS).contains(&self.max_abs_warp) {
            return Err(GpuError::InvalidInput(format!(
                "max_abs_warp {} is invalid or exceeds {MAX_WARP_ABS}",
                self.max_abs_warp
            )));
        }
        check_f32_buf_size("ctl.warp", &self.warp, self.warp_len)?;
        check_f32_buf_size("ctl.dd", &self.dd, self.dd_len)?;
        check_f32_buf_size("ctl.mag", &self.mag, self.mag_len)?;
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShaderParams {
    n: u32,
    tr_len: u32,
    shift_int: i32,
    shift_frac: f32,
    h0_hi: f32,
    h0_lo: f32,
    inv_um_hi: f32,
    inv_um_lo: f32,
    w_hi: i32,
    has_lateral: u32,
    warp_max_i: u32,
    dd_max_i: u32,
    mag_max_i: u32,
    lat_max_i: u32,
    _pad0: u32,
    w_lo: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShaderParamsF64 {
    n: u32,
    tr_len: u32,
    shift_int: i32,
    w_hi: i32,
    has_lateral: u32,
    warp_max_i: u32,
    dd_max_i: u32,
    mag_max_i: u32,
    lat_max_i: u32,
    w_lo: i32,
    shift_frac: f64,
    h0: f64,
    inv_um: f64,
}

const _: () = assert!(
    std::mem::size_of::<ShaderParamsF64>() == 64
        && std::mem::offset_of!(ShaderParamsF64, tr_len) == 4
);

/// Reusable GPU kernel for Lorentzian pulse superposition matching `vhsphys_core::head::render_pulses`.
pub struct PulseRenderer {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    dummy_lateral: wgpu::Buffer,
    use_f64: bool,
}

impl PulseRenderer {
    /// Builds the pulse-gather compute pipeline and shared dummy bindings once.
    pub fn new(gpu: &Gpu) -> Self {
        Self::build(gpu, gpu.has_shader_f64())
    }

    /// Builds the single-precision kernel even where the device offers `f64`.
    ///
    /// The pulse position is carried as an integer sample plus a fraction, so the distance
    /// to each sample is exact in `f32` and the sum lands in an `f32` buffer either way.
    /// This path is closer to the exact-position reference than the CPU renderer (which
    /// rounds the pulse centre to `f32`), and costs a quarter of the `f64` path on cards
    /// with slow double arithmetic.
    pub fn new_single(gpu: &Gpu) -> Self {
        Self::build(gpu, false)
    }

    fn build(gpu: &Gpu, use_f64: bool) -> Self {
        let device = gpu.device();
        let dummy_lateral = gpu.upload_f32(&[1.0, 1.0], "pulse_dummy_lateral");

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(if use_f64 {
                "pulse_gather_f64"
            } else {
                "pulse_gather"
            }),
            source: wgpu::ShaderSource::Wgsl(
                if use_f64 { SHADER_F64_SRC } else { SHADER_SRC }.into(),
            ),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pulse_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pulse_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pulse_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            pipeline,
            bind_group_layout,
            dummy_lateral,
            use_f64,
        }
    }

    /// Returns `true` when this kernel executes on the native `f64` shader path.
    pub fn uses_shader_f64(&self) -> bool {
        self.use_f64
    }

    /// Converts and uploads sorted transitions to a device storage buffer.
    pub fn upload_transitions(gpu: &Gpu, tr: &[Transition]) -> Result<wgpu::Buffer, GpuError> {
        debug_assert!(
            tr.windows(2).all(|w| w[0].t <= w[1].t),
            "transitions must be sorted by t"
        );
        if tr.is_empty() {
            return Ok(gpu.storage_f32(0, "pulse_transitions_empty"));
        }
        if tr.len() > u32::MAX as usize {
            return Err(GpuError::TooLarge {
                what: "transitions",
                len: tr.len(),
                max: u32::MAX as usize,
            });
        }

        let mut packed = Vec::with_capacity(tr.len());
        for &item in tr {
            packed.push(GpuTransition::from_transition(item)?);
        }

        Ok(gpu
            .device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pulse_transitions"),
                contents: bytemuck::cast_slice(&packed),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            }))
    }

    /// Encodes a pulse superposition pass that accumulates into `out` without submitting or waiting.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        tr_buf: &wgpu::Buffer,
        tr_len: usize,
        ctl: &PulseControls,
        lateral: Option<(&wgpu::Buffer, usize)>,
        out: &wgpu::Buffer,
        len: usize,
        params: PulseParams,
    ) -> Result<(), GpuError> {
        self.encode_with_mode(
            gpu,
            encoder,
            tr_buf,
            TransitionCountMode::Host(tr_len),
            ctl,
            lateral,
            out,
            len,
            params,
        )
    }

    /// Encodes a pulse superposition pass reading the active transition count `tr_len` from a
    /// 4-byte GPU `count_buf` (`STORAGE | COPY_SRC`), avoiding host readback between recording and
    /// playback.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_from_count_buf(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        tr_buf: &wgpu::Buffer,
        count_buf: &wgpu::Buffer,
        ctl: &PulseControls,
        lateral: Option<(&wgpu::Buffer, usize)>,
        out: &wgpu::Buffer,
        len: usize,
        params: PulseParams,
    ) -> Result<(), GpuError> {
        self.encode_with_mode(
            gpu,
            encoder,
            tr_buf,
            TransitionCountMode::CountBuf(count_buf),
            ctl,
            lateral,
            out,
            len,
            params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_with_mode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        tr_buf: &wgpu::Buffer,
        count_mode: TransitionCountMode<'_>,
        ctl: &PulseControls,
        lateral: Option<(&wgpu::Buffer, usize)>,
        out: &wgpu::Buffer,
        len: usize,
        params: PulseParams,
    ) -> Result<(), GpuError> {
        if len > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len,
                max: MAX_LEN,
            });
        }
        validate_params(params)?;
        ctl.validate_sizes()?;
        if let Some((lat_buf, lat_len)) = lateral {
            if lat_len < MIN_CONTROL_LEN {
                return Err(GpuError::InvalidInput(format!(
                    "lateral length must be at least {MIN_CONTROL_LEN}, got {lat_len}"
                )));
            }
            check_f32_buf_size("lateral", lat_buf, lat_len)?;
            if lat_buf == out {
                return Err(GpuError::InvalidInput(
                    "lateral and out must not alias".to_string(),
                ));
            }
        }
        if tr_buf == out || ctl.warp == *out || ctl.dd == *out || ctl.mag == *out {
            return Err(GpuError::InvalidInput(
                "pulse input and control buffers must not alias out".to_string(),
            ));
        }

        let host_tr_len = match count_mode {
            TransitionCountMode::Host(tr_len) => {
                if tr_len > u32::MAX as usize {
                    return Err(GpuError::TooLarge {
                        what: "transitions",
                        len: tr_len,
                        max: u32::MAX as usize,
                    });
                }
                let needed_tr_bytes = (tr_len as u64) * TRANSITION_BYTES;
                if tr_buf.size() < needed_tr_bytes {
                    return Err(GpuError::InvalidInput(format!(
                        "transition buffer too small for {tr_len} transitions (need {needed_tr_bytes} bytes, got {})",
                        tr_buf.size()
                    )));
                }
                tr_len
            }
            TransitionCountMode::CountBuf(count_buf) => {
                if count_buf == tr_buf || count_buf == out {
                    return Err(GpuError::InvalidInput(
                        "count_buf must not alias tr_buf or out".to_string(),
                    ));
                }
                if count_buf.size() < U32_BYTES {
                    return Err(GpuError::InvalidInput(format!(
                        "count_buf too small: need at least {U32_BYTES} bytes, got {}",
                        count_buf.size()
                    )));
                }
                if !count_buf.usage().contains(wgpu::BufferUsages::COPY_SRC) {
                    return Err(GpuError::InvalidInput(
                        "count_buf must include COPY_SRC usage".to_string(),
                    ));
                }
                if !tr_buf.usage().contains(wgpu::BufferUsages::STORAGE) {
                    return Err(GpuError::InvalidInput(
                        "tr_buf must include STORAGE usage".to_string(),
                    ));
                }
                if len > 0 && tr_buf.size() < TRANSITION_BYTES {
                    return Err(GpuError::InvalidInput(format!(
                        "transition buffer too small for device count binding (need at least {TRANSITION_BYTES} bytes, got {})",
                        tr_buf.size()
                    )));
                }
                0
            }
        };

        if len == 0 {
            return Ok(());
        }
        check_f32_buf_size("out", out, len)?;
        if !out.usage().contains(wgpu::BufferUsages::STORAGE) {
            return Err(GpuError::InvalidInput(
                "out buffer must include STORAGE usage".to_string(),
            ));
        }
        if matches!(count_mode, TransitionCountMode::Host(0)) {
            return Ok(());
        }

        let (lat_buf, has_lateral, lat_max_i) = match lateral {
            Some((buf, lat_len)) => (buf, 1u32, (lat_len - 2) as u32),
            None => (&self.dummy_lateral, 0u32, 0u32),
        };
        let (shift_int, shift_frac_f64) = split_f64_parts(params.shift)?;
        let uniform_usage = match count_mode {
            TransitionCountMode::Host(_) => wgpu::BufferUsages::UNIFORM,
            TransitionCountMode::CountBuf(_) => {
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST
            }
        };

        // Per-encode uniform buffer keeps multiple dispatches in the same command encoder isolated.
        let params_buf = if self.use_f64 {
            let shader_params = ShaderParamsF64 {
                n: len as u32,
                tr_len: host_tr_len as u32,
                shift_int,
                w_hi: ctl.warp_range.1.ceil() as i32,
                has_lateral,
                warp_max_i: (ctl.warp_len - 2) as u32,
                dd_max_i: (ctl.dd_len - 2) as u32,
                mag_max_i: (ctl.mag_len - 2) as u32,
                lat_max_i,
                w_lo: ctl.warp_range.0.floor() as i32,
                shift_frac: shift_frac_f64,
                h0: params.h0,
                inv_um: 1.0 / params.um_per_sample,
            };
            gpu.device()
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("pulse_params_f64"),
                    contents: bytemuck::bytes_of(&shader_params),
                    usage: uniform_usage,
                })
        } else {
            let (_, shift_frac) = split_f64(params.shift)?;
            let (h0_hi, h0_lo) = split_f64_to_f32_pair(params.h0);
            let (inv_um_hi, inv_um_lo) = split_f64_to_f32_pair(1.0 / params.um_per_sample);
            let shader_params = ShaderParams {
                n: len as u32,
                tr_len: host_tr_len as u32,
                shift_int,
                shift_frac,
                h0_hi,
                h0_lo,
                inv_um_hi,
                inv_um_lo,
                w_hi: ctl.warp_range.1.ceil() as i32,
                has_lateral,
                warp_max_i: (ctl.warp_len - 2) as u32,
                dd_max_i: (ctl.dd_len - 2) as u32,
                mag_max_i: (ctl.mag_len - 2) as u32,
                lat_max_i,
                _pad0: 0,
                w_lo: ctl.warp_range.0.floor() as i32,
            };
            gpu.device()
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("pulse_params"),
                    contents: bytemuck::bytes_of(&shader_params),
                    usage: uniform_usage,
                })
        };

        if let TransitionCountMode::CountBuf(count_buf) = count_mode {
            const {
                assert!(std::mem::offset_of!(ShaderParams, tr_len) == 4);
            }
            // Populate params.tr_len on device before the compute pass so workgroups binary-search
            // the recorded count with zero CPU readback.
            encoder.copy_buffer_to_buffer(
                count_buf,
                0,
                &params_buf,
                std::mem::offset_of!(ShaderParams, tr_len) as u64,
                U32_BYTES,
            );
        }

        let bind_group = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pulse_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ctl.warp.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ctl.dd.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ctl.mag.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: lat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out.as_entire_binding(),
                },
            ],
        });

        let workgroups = len.div_ceil(WG_SIZE) as u32;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("pulse_gather"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);

        Ok(())
    }

    /// Uploads inputs and `out`, runs pulse superposition on the GPU, and returns the updated `out`.
    pub fn run(
        &self,
        gpu: &Gpu,
        tr: &[Transition],
        params: PulseParams,
        ctl: &Controls,
        lateral: Option<&[f32]>,
        out: &[f32],
    ) -> Result<Vec<f32>, GpuError> {
        if out.len() > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len: out.len(),
                max: MAX_LEN,
            });
        }
        validate_params(params)?;
        validate_control_slices(ctl)?;
        if let Some(lat) = lateral {
            if lat.len() < MIN_CONTROL_LEN {
                return Err(GpuError::InvalidInput(format!(
                    "lateral length must be at least {MIN_CONTROL_LEN}, got {}",
                    lat.len()
                )));
            }
        }
        if out.is_empty() {
            return Ok(Vec::new());
        }
        if tr.is_empty() {
            // Still validate warp values before short-circuiting so invalid controls fail consistently.
            let _ = max_abs_warp(&ctl.warp)?;
            return Ok(out.to_vec());
        }

        let tr_buf = Self::upload_transitions(gpu, tr)?;
        let gpu_ctl = PulseControls::upload(gpu, ctl)?;
        let lat_buf = lateral.map(|lat| gpu.upload_f32(lat, "pulse_lateral"));
        let lat_arg = lat_buf
            .as_ref()
            .zip(lateral)
            .map(|(buf, slice)| (buf, slice.len()));
        let out_buf = gpu.upload_f32(out, "pulse_out");

        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pulse_run"),
            });
        self.encode(
            gpu,
            &mut encoder,
            &tr_buf,
            tr.len(),
            &gpu_ctl,
            lat_arg,
            &out_buf,
            out.len(),
            params,
        )?;
        gpu.queue().submit(Some(encoder.finish()));

        Ok(gpu.download_f32(&out_buf, out.len()))
    }
}

enum TransitionCountMode<'a> {
    Host(usize),
    CountBuf(&'a wgpu::Buffer),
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

fn split_f64_to_f32_pair(val: f64) -> (f32, f32) {
    let hi = val as f32;
    let lo = (val - f64::from(hi)) as f32;
    (hi, lo)
}

fn split_f64_parts(val: f64) -> Result<(i32, f64), GpuError> {
    if !val.is_finite() || val.abs() > MAX_POSITION_ABS {
        return Err(GpuError::InvalidInput(format!(
            "position {val} is non-finite or exceeds supported i32 range"
        )));
    }
    let f = val.floor();
    let mut i = f as i32;
    let mut frac = val - f;
    if frac >= 1.0 {
        i += 1;
        frac = 0.0;
    } else if frac < 0.0 {
        frac = 0.0;
    }
    Ok((i, frac))
}

fn split_f64(val: f64) -> Result<(i32, f32), GpuError> {
    let (mut i, frac_f64) = split_f64_parts(val)?;
    let mut frac = frac_f64 as f32;
    // Clamp rounding at the upper boundary so the GPU always receives frac in [0, 1).
    if frac >= 1.0 {
        i += 1;
        frac = 0.0;
    } else if frac < 0.0 {
        frac = 0.0;
    }
    Ok((i, frac))
}

fn validate_params(params: PulseParams) -> Result<(), GpuError> {
    if !params.shift.is_finite() || params.shift.abs() > MAX_POSITION_ABS {
        return Err(GpuError::InvalidInput(format!(
            "shift {} is non-finite or exceeds supported range",
            params.shift
        )));
    }
    if !params.h0.is_finite() {
        return Err(GpuError::InvalidInput(format!(
            "h0 {} must be finite",
            params.h0
        )));
    }
    if !params.um_per_sample.is_finite() || params.um_per_sample <= 0.0 {
        return Err(GpuError::InvalidInput(format!(
            "um_per_sample {} must be finite and positive",
            params.um_per_sample
        )));
    }
    Ok(())
}

fn validate_control_slices(ctl: &Controls) -> Result<(), GpuError> {
    if ctl.warp.len() < MIN_CONTROL_LEN
        || ctl.dd.len() < MIN_CONTROL_LEN
        || ctl.mag.len() < MIN_CONTROL_LEN
    {
        return Err(GpuError::InvalidInput(format!(
            "control slice lengths must be at least {MIN_CONTROL_LEN}, got ({}, {}, {})",
            ctl.warp.len(),
            ctl.dd.len(),
            ctl.mag.len()
        )));
    }
    Ok(())
}

/// Control strides past the last control point that the linear extension of the warp is
/// allowed for. Transitions up to 60 samples past the track end are rendered and the
/// control arrays end at least 32 samples past it, so the extension stays under two
/// strides; eight leaves a wide margin.
const WARP_EXTENSION_STRIDES: f32 = 8.0;

/// Lowest and highest value the interpolated warp can take, including its linear
/// extension past the last control point. `None` when the array is too short or the
/// range is not finite.
pub fn warp_range(warp: &[f32]) -> Option<(f32, f32)> {
    let n = warp.len();
    if n < 2 {
        return None;
    }
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &w in warp {
        lo = lo.min(w);
        hi = hi.max(w);
    }
    let extended = warp[n - 2] + (warp[n - 1] - warp[n - 2]) * (1.0 + WARP_EXTENSION_STRIDES);
    lo = lo.min(extended);
    hi = hi.max(extended);
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

fn max_abs_warp(warp: &[f32]) -> Result<f32, GpuError> {
    let mut max_w = 0.0f32;
    for &w in warp {
        if !w.is_finite() || w.abs() > MAX_WARP_ABS {
            return Err(GpuError::InvalidInput(format!(
                "warp sample {w} is non-finite or exceeds {MAX_WARP_ABS}"
            )));
        }
        let a = w.abs();
        if a > max_w {
            max_w = a;
        }
    }
    Ok(max_w)
}

fn check_f32_buf_size(label: &str, buf: &wgpu::Buffer, len: usize) -> Result<(), GpuError> {
    let needed = (len as u64) * F32_BYTES;
    if buf.size() < needed {
        return Err(GpuError::InvalidInput(format!(
            "{label} buffer too small for {len} samples (need {needed} bytes, got {})",
            buf.size()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vhsphys_core::ntsc::consts::UM_PER_SAMPLE;
    use vhsphys_core::ntsc::head::STRIDE;

    fn pulse_ref_f64(
        tr: &[Transition],
        shift: f64,
        ctl: &Controls,
        lateral: Option<&[f32]>,
        h0: f64,
        um_per_sample: f64,
        out: &mut [f32],
    ) {
        let n = out.len() as i64;
        let mut acc: Vec<f64> = out.iter().map(|&v| f64::from(v)).collect();
        for t in tr {
            let tt = t.t + shift;
            if tt < -60.0 || tt > (n + 60) as f64 {
                continue;
            }
            let mag = f64::from(Controls::at(&ctl.mag, tt));
            let w = lateral.map_or(1.0, |l| f64::from(Controls::at(l, tt)));
            let amp = 2.0 * f64::from(t.s) * mag * w;
            if amp == 0.0 {
                continue;
            }
            let tc = tt + f64::from(Controls::at(&ctl.warp, tt));
            let h = h0 + f64::from(Controls::at(&ctl.dd, tt)) / um_per_sample;
            let r = ((8.0 * h) as i64).clamp(16, 56);
            let i0 = tc.floor() as i64 - r;
            let c = (amp * h) / std::f64::consts::PI;
            let h2 = h * h;
            let lo = i0.max(0);
            let hi = (i0 + 2 * r).min(n - 1);
            let r_f = r as f64;
            for i in lo..=hi {
                let x = i as f64 - tc;
                // the core's window: weight 1 inside 3/4 r, smoothstep to 0 at r
                let u = ((r_f - x.abs()) / (0.25 * r_f)).clamp(0.0, 1.0);
                acc[i as usize] += c / (h2 + x * x) * (u * u * (3.0 - 2.0 * u));
            }
        }
        for (dst, &src) in out.iter_mut().zip(acc.iter()) {
            *dst = src as f32;
        }
    }

    #[test]
    fn pulse_f64_and_portable_match_core() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let portable = Gpu::new_portable().expect("portable GPU context failed");

        let len = 8_192usize;
        let ctl_len = len / STRIDE + 4;
        let mut ctl = Controls::new(len);
        for i in 0..ctl.warp.len() {
            let t = i as f64 * 0.07;
            ctl.warp[i] = (3.5 * t.sin()) as f32;
            ctl.dd[i] = (0.12 + 0.06 * (t * 0.5).cos()) as f32;
            ctl.mag[i] = (0.9 + 0.1 * (t * 0.3).sin()) as f32;
        }
        let lateral: Vec<f32> = (0..ctl_len)
            .map(|i| (0.8 + 0.15 * (i as f64 * 0.04).cos()) as f32)
            .collect();

        let tr: Vec<Transition> = (0..900)
            .map(|k| Transition {
                t: -20.0 + k as f64 * 9.137,
                s: if k % 2 == 0 { 1 } else { -1 },
            })
            .collect();
        let initial_out: Vec<f32> = (0..len)
            .map(|i| (0.05 * (i as f64 * 0.01).sin()) as f32)
            .collect();
        let params = PulseParams {
            shift: 12.345_678,
            h0: 3.1,
            um_per_sample: UM_PER_SAMPLE,
        };

        let mut cpu_ref = initial_out.clone();
        pulse_ref_f64(
            &tr,
            params.shift,
            &ctl,
            Some(&lateral),
            params.h0,
            params.um_per_sample,
            &mut cpu_ref,
        );

        for (dev, expect_f64) in [(&gpu, gpu.has_shader_f64()), (&portable, false)] {
            let renderer = PulseRenderer::new(dev);
            assert_eq!(renderer.uses_shader_f64(), expect_f64);

            let out = renderer
                .run(dev, &tr, params, &ctl, Some(&lateral), &initial_out)
                .expect("PulseRenderer::run");
            let max_err = out
                .iter()
                .zip(cpu_ref.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0_f32, f32::max);
            eprintln!("[pulse] f64={expect_f64} max_err={max_err:.3e}");
            assert!(
                max_err < 1.0e-4,
                "pulse (f64={expect_f64}) max_err={max_err:e}"
            );

            // Verify device-count bind path writes tr_len at offset 4 cleanly.
            let tr_buf = PulseRenderer::upload_transitions(dev, &tr).expect("upload_transitions");
            let gpu_ctl = PulseControls::upload(dev, &ctl).expect("PulseControls::upload");
            let lat_buf = dev.upload_f32(&lateral, "pulse_test_lat");
            let count_buf = dev.device().create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pulse_test_count"),
                contents: bytemuck::bytes_of(&(tr.len() as u32)),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let out_buf = dev.upload_f32(&initial_out, "pulse_test_dev_cnt_out");
            let mut enc = dev
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pulse_dev_cnt_enc"),
                });
            renderer
                .encode_from_count_buf(
                    dev,
                    &mut enc,
                    &tr_buf,
                    &count_buf,
                    &gpu_ctl,
                    Some((&lat_buf, lateral.len())),
                    &out_buf,
                    len,
                    params,
                )
                .expect("encode_from_count_buf");
            dev.queue().submit(Some(enc.finish()));
            let out_dev = dev.download_f32(&out_buf, len);
            assert_eq!(out_dev, out, "device-count mismatch for f64={expect_f64}");
        }
    }
}

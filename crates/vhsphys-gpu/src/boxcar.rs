//! GPU moving-average boxcar filter and centred azimuth smoothing kernels.

use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::context::{Gpu, GpuError};
use crate::MAX_LEN;

/// Workgroup size matching `boxcar_scan.wgsl` within default wgpu limits.
const WG_SIZE: usize = 256;

/// Samples processed sequentially per thread in each scan block.
const BLOCK_K: usize = 8;

/// Total samples spanned by one workgroup (`WG_SIZE * BLOCK_K`).
const WG_LEN: usize = WG_SIZE * BLOCK_K;

/// Byte size of one f32 sample.
const F32_BYTES: u64 = std::mem::size_of::<f32>() as u64;

/// Byte size of one compensated double-f32 (`vec2<f32>`) prefix sum entry.
const DF32_BYTES: u64 = 2 * F32_BYTES;

/// Minimum boxcar window width that triggers azimuth smoothing rather than passthrough.
const MIN_AZIMUTH_WINDOW: usize = 2;

/// Azimuth angle bound in degrees where `tan(theta)` remains finite.
const RIGHT_ANGLE_DEG: f64 = 90.0;

/// Shader mode flag for overwriting `dst` with filtered values.
const MODE_OVERWRITE: u32 = 0;

/// Shader mode flag for accumulating `dst[i] += filtered[i]`.
const MODE_ADD: u32 = 1;

/// Shader sources loaded at compile time.
const SHADER_SRC: &str = include_str!("shaders/boxcar_scan.wgsl");
const SHADER_F64_SRC: &str = include_str!("shaders/boxcar_scan_f64.wgsl");

/// Maximum number of immutable uniform parameter buffers cached per `Boxcar`.
const UNIFORM_CACHE_CAP: usize = 8;

const BOXCAR_PARAMS_BYTES: usize = std::mem::size_of::<BoxcarParams>();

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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BoxcarParams {
    n: u32,
    w: u32,
    d: u32,
    mode: u32,
    num_blocks: u32,
    num_wg: u32,
    spine_chunk: u32,
    _pad0: u32,
}

/// Computes the boxcar window width in RF samples for azimuth loss smoothing.
pub fn azimuth_window(width_um: f64, theta_deg: f64, um_per_sample: f64) -> usize {
    (width_um * theta_deg.to_radians().tan() / um_per_sample).round() as usize
}

/// Preallocated intermediate device buffers reused across `Boxcar` dispatches.
pub struct BoxcarWorkspace {
    max_len: usize,
    block_incl: wgpu::Buffer,
    wg_sum: wgpu::Buffer,
    wg_start: wgpu::Buffer,
}

impl BoxcarWorkspace {
    /// Allocates reusable prefix-scan buffers sized for up to `max_len` samples.
    pub fn new(gpu: &Gpu, max_len: usize) -> Result<Self, GpuError> {
        if max_len > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len: max_len,
                max: MAX_LEN,
            });
        }

        let max_blocks = max_len.div_ceil(BLOCK_K);
        let max_wg = max_blocks.div_ceil(WG_SIZE);
        let device = gpu.device();

        let make_df32_buf = |count: usize, label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: ((count as u64) * DF32_BYTES).max(DF32_BYTES),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };

        Ok(Self {
            max_len,
            block_incl: make_df32_buf(max_blocks, "boxcar_block_incl"),
            wg_sum: make_df32_buf(max_wg, "boxcar_wg_sum"),
            wg_start: make_df32_buf(max_wg, "boxcar_wg_start"),
        })
    }

    /// Returns the maximum sample length supported by this workspace.
    pub fn max_len(&self) -> usize {
        self.max_len
    }
}

/// Moving-average boxcar filter and azimuth-smoothing GPU kernel.
pub struct Boxcar {
    local_scan_pipeline: wgpu::ComputePipeline,
    wg_scan_pipeline: wgpu::ComputePipeline,
    finalize_pipeline: wgpu::ComputePipeline,
    vec_add_pipeline: wgpu::ComputePipeline,
    scan_bind_group_layout: wgpu::BindGroupLayout,
    add_bind_group_layout: wgpu::BindGroupLayout,
    uniform_cache: UniformCache<BOXCAR_PARAMS_BYTES>,
    use_f64: bool,
}

impl Boxcar {
    /// Compiles the boxcar and azimuth-smoothing compute pipelines once.
    pub fn new(gpu: &Gpu) -> Result<Self, GpuError> {
        let device = gpu.device();
        let use_f64 = gpu.has_shader_f64();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(if use_f64 {
                "boxcar_scan_f64"
            } else {
                "boxcar_scan"
            }),
            source: wgpu::ShaderSource::Wgsl(
                if use_f64 { SHADER_F64_SRC } else { SHADER_SRC }.into(),
            ),
        });

        let scan_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("boxcar_scan_bgl"),
                entries: &[
                    uniform_entry(0),
                    storage_entry(1, true),
                    storage_entry(2, false),
                    storage_entry(3, false),
                    storage_entry(4, false),
                    storage_entry(5, false),
                ],
            });

        let add_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("boxcar_add_bgl"),
                entries: &[
                    uniform_entry(0),
                    storage_entry(1, true),
                    storage_entry(2, false),
                ],
            });

        let scan_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("boxcar_scan_pl"),
            bind_group_layouts: &[Some(&scan_bind_group_layout)],
            immediate_size: 0,
        });

        let add_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("boxcar_add_pl"),
            bind_group_layouts: &[Some(&add_bind_group_layout)],
            immediate_size: 0,
        });

        let make_pipeline = |layout: &wgpu::PipelineLayout, entry: &str, label: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        Ok(Self {
            local_scan_pipeline: make_pipeline(&scan_layout, "local_scan", "boxcar_local_scan"),
            wg_scan_pipeline: make_pipeline(&scan_layout, "wg_scan", "boxcar_wg_scan"),
            finalize_pipeline: make_pipeline(&scan_layout, "finalize", "boxcar_finalize"),
            vec_add_pipeline: make_pipeline(&add_layout, "vec_add", "boxcar_vec_add"),
            scan_bind_group_layout,
            add_bind_group_layout,
            uniform_cache: Mutex::new(Vec::new()),
            use_f64,
        })
    }

    /// Returns `true` when this kernel executes on the native `f64` shader path.
    pub fn uses_shader_f64(&self) -> bool {
        self.use_f64
    }

    /// Encodes causal moving-average `boxcar(src, w)` into `dst` without submitting.
    pub fn encode_boxcar(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        w: usize,
    ) -> Result<(), GpuError> {
        self.encode_boxcar_inner(gpu, encoder, None, src, dst, len, w)
    }

    /// Encodes `boxcar(src, w)` using caller-supplied preallocated `ws` scratch buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_boxcar_with_workspace(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: &BoxcarWorkspace,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        w: usize,
    ) -> Result<(), GpuError> {
        self.encode_boxcar_inner(gpu, encoder, Some(ws), src, dst, len, w)
    }

    /// Uploads `input`, runs `boxcar(input, w)` on the GPU, and downloads the result.
    pub fn run_boxcar(&self, gpu: &Gpu, input: &[f32], w: usize) -> Result<Vec<f32>, GpuError> {
        if input.len() > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len: input.len(),
                max: MAX_LEN,
            });
        }
        if w == 0 {
            return Err(GpuError::InvalidInput(
                "boxcar window width must be at least 1".to_string(),
            ));
        }
        if input.is_empty() {
            return Ok(Vec::new());
        }

        let in_buf = gpu.upload_f32(input, "boxcar_input");
        let out_buf = gpu.storage_f32(input.len(), "boxcar_output");
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("boxcar_run"),
            });
        self.encode_boxcar(gpu, &mut encoder, &in_buf, &out_buf, input.len(), w)?;
        gpu.queue().submit(Some(encoder.finish()));
        Ok(gpu.download_f32(&out_buf, input.len()))
    }

    /// Encodes centred azimuth smoothing (`dst[i] = smoothed[i]`) without submitting.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_azimuth(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        width_um: f64,
        theta_deg: f64,
        um_per_sample: f64,
    ) -> Result<(), GpuError> {
        self.encode_azimuth_inner(
            gpu,
            encoder,
            None,
            src,
            dst,
            len,
            width_um,
            theta_deg,
            um_per_sample,
            false,
        )
    }

    /// Encodes centred azimuth smoothing using preallocated `ws` scratch buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_azimuth_with_workspace(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: &BoxcarWorkspace,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        width_um: f64,
        theta_deg: f64,
        um_per_sample: f64,
    ) -> Result<(), GpuError> {
        self.encode_azimuth_inner(
            gpu,
            encoder,
            Some(ws),
            src,
            dst,
            len,
            width_um,
            theta_deg,
            um_per_sample,
            false,
        )
    }

    /// Encodes centred azimuth smoothing accumulating into `dst` (`dst[i] += smoothed[i]`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_azimuth_add(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        width_um: f64,
        theta_deg: f64,
        um_per_sample: f64,
    ) -> Result<(), GpuError> {
        self.encode_azimuth_inner(
            gpu,
            encoder,
            None,
            src,
            dst,
            len,
            width_um,
            theta_deg,
            um_per_sample,
            true,
        )
    }

    /// Encodes accumulating azimuth smoothing using preallocated `ws` scratch buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_azimuth_add_with_workspace(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: &BoxcarWorkspace,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        width_um: f64,
        theta_deg: f64,
        um_per_sample: f64,
    ) -> Result<(), GpuError> {
        self.encode_azimuth_inner(
            gpu,
            encoder,
            Some(ws),
            src,
            dst,
            len,
            width_um,
            theta_deg,
            um_per_sample,
            true,
        )
    }

    /// Uploads `input`, runs centred azimuth smoothing on the GPU, and downloads the result.
    pub fn run_azimuth(
        &self,
        gpu: &Gpu,
        input: &[f32],
        width_um: f64,
        theta_deg: f64,
        um_per_sample: f64,
    ) -> Result<Vec<f32>, GpuError> {
        if input.len() > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len: input.len(),
                max: MAX_LEN,
            });
        }
        let _ = validate_azimuth_args(width_um, theta_deg, um_per_sample)?;
        if input.is_empty() {
            return Ok(Vec::new());
        }

        let in_buf = gpu.upload_f32(input, "azimuth_input");
        let out_buf = gpu.storage_f32(input.len(), "azimuth_output");
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("azimuth_run"),
            });
        self.encode_azimuth(
            gpu,
            &mut encoder,
            &in_buf,
            &out_buf,
            input.len(),
            width_um,
            theta_deg,
            um_per_sample,
        )?;
        gpu.queue().submit(Some(encoder.finish()));
        Ok(gpu.download_f32(&out_buf, input.len()))
    }

    /// Uploads `src` and `dst`, adds centred azimuth-smoothed `src` into `dst`, and downloads `dst`.
    pub fn run_azimuth_add(
        &self,
        gpu: &Gpu,
        src: &[f32],
        dst: &[f32],
        width_um: f64,
        theta_deg: f64,
        um_per_sample: f64,
    ) -> Result<Vec<f32>, GpuError> {
        if src.len() != dst.len() {
            return Err(GpuError::InvalidInput(format!(
                "src length {} does not match dst length {}",
                src.len(),
                dst.len()
            )));
        }
        if src.len() > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len: src.len(),
                max: MAX_LEN,
            });
        }
        let _ = validate_azimuth_args(width_um, theta_deg, um_per_sample)?;
        if src.is_empty() {
            return Ok(Vec::new());
        }

        let src_buf = gpu.upload_f32(src, "azimuth_add_src");
        let dst_buf = gpu.upload_f32(dst, "azimuth_add_dst");
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("azimuth_add_run"),
            });
        self.encode_azimuth_add(
            gpu,
            &mut encoder,
            &src_buf,
            &dst_buf,
            src.len(),
            width_um,
            theta_deg,
            um_per_sample,
        )?;
        gpu.queue().submit(Some(encoder.finish()));
        Ok(gpu.download_f32(&dst_buf, dst.len()))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_boxcar_inner(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: Option<&BoxcarWorkspace>,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        w: usize,
    ) -> Result<(), GpuError> {
        if len > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len,
                max: MAX_LEN,
            });
        }
        if w == 0 {
            return Err(GpuError::InvalidInput(
                "boxcar window width must be at least 1".to_string(),
            ));
        }
        if len == 0 {
            return Ok(());
        }

        validate_buffers(ws, src, dst, len)?;

        if w == 1 {
            if src != dst {
                let needed_bytes = (len as u64) * F32_BYTES;
                encoder.copy_buffer_to_buffer(src, 0, dst, 0, needed_bytes);
            }
            return Ok(());
        }

        // Any width > len only ever uses prefix indices up to len - 1, so clamping keeps u32 safe.
        let w_eff = w.min(len + 1) as u32;
        self.encode_scan_window(gpu, encoder, ws, src, dst, len, w_eff, 0, MODE_OVERWRITE)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_azimuth_inner(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: Option<&BoxcarWorkspace>,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        width_um: f64,
        theta_deg: f64,
        um_per_sample: f64,
        accumulate: bool,
    ) -> Result<(), GpuError> {
        if len > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len,
                max: MAX_LEN,
            });
        }
        let w = validate_azimuth_args(width_um, theta_deg, um_per_sample)?;
        if len == 0 {
            return Ok(());
        }

        validate_buffers(ws, src, dst, len)?;
        let needed_bytes = (len as u64) * F32_BYTES;

        if w < MIN_AZIMUTH_WINDOW {
            if accumulate {
                self.encode_vec_add(gpu, encoder, src, dst, len);
            } else if src != dst {
                encoder.copy_buffer_to_buffer(src, 0, dst, 0, needed_bytes);
            }
            return Ok(());
        }

        let d = (w - 1) / 2;
        if d >= len {
            if !accumulate {
                encoder.clear_buffer(dst, 0, Some(needed_bytes));
            }
            return Ok(());
        }

        let mode = if accumulate { MODE_ADD } else { MODE_OVERWRITE };
        self.encode_scan_window(gpu, encoder, ws, src, dst, len, w as u32, d as u32, mode)
    }

    fn encode_vec_add(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
    ) {
        // Stage src into a scratch copy if aliasing dst so storage read and read_write stay distinct.
        let src_copy = if src == dst {
            let copy_buf = gpu.storage_f32(len, "boxcar_add_src_copy");
            encoder.copy_buffer_to_buffer(src, 0, &copy_buf, 0, (len as u64) * F32_BYTES);
            Some(copy_buf)
        } else {
            None
        };
        let read_src = src_copy.as_ref().unwrap_or(src);

        let params = BoxcarParams {
            n: len as u32,
            w: 1,
            d: 0,
            mode: MODE_ADD,
            num_blocks: 0,
            num_wg: 0,
            spine_chunk: 0,
            _pad0: 0,
        };
        let params_buf = cached_uniform(
            &self.uniform_cache,
            gpu.device(),
            "boxcar_add_params",
            bytemuck::bytes_of(&params),
        );

        let bind_group = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("boxcar_add_bg"),
            layout: &self.add_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: read_src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst.as_entire_binding(),
                },
            ],
        });

        let wg_count = len.div_ceil(WG_SIZE) as u32;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("boxcar_vec_add"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.vec_add_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(wg_count, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_scan_window(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: Option<&BoxcarWorkspace>,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        w: u32,
        d: u32,
        mode: u32,
    ) -> Result<(), GpuError> {
        let device = gpu.device();

        // Copy aliased src == dst so compute passes never bind the same buffer read and read_write.
        let src_copy = if src == dst {
            let copy_buf = gpu.storage_f32(len, "boxcar_src_copy");
            encoder.copy_buffer_to_buffer(src, 0, &copy_buf, 0, (len as u64) * F32_BYTES);
            Some(copy_buf)
        } else {
            None
        };
        let read_src = src_copy.as_ref().unwrap_or(src);

        let owned_ws = match ws {
            Some(_) => None,
            None => Some(BoxcarWorkspace::new(gpu, len)?),
        };
        let active_ws = ws.or(owned_ws.as_ref()).expect("workspace initialized");

        let num_blocks = len.div_ceil(BLOCK_K);
        let num_wg = len.div_ceil(WG_LEN);
        let spine_chunk = num_wg.div_ceil(WG_SIZE);

        let params = BoxcarParams {
            n: len as u32,
            w,
            d,
            mode,
            num_blocks: num_blocks as u32,
            num_wg: num_wg as u32,
            spine_chunk: spine_chunk as u32,
            _pad0: 0,
        };
        let params_buf = cached_uniform(
            &self.uniform_cache,
            device,
            "boxcar_params",
            bytemuck::bytes_of(&params),
        );

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("boxcar_scan_bg"),
            layout: &self.scan_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: read_src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: active_ws.block_incl.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: active_ws.wg_sum.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: active_ws.wg_start.as_entire_binding(),
                },
            ],
        });

        let wg_count = num_wg as u32;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("boxcar_local_scan"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.local_scan_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(wg_count, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("boxcar_wg_scan"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.wg_scan_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("boxcar_finalize"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.finalize_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(wg_count, 1, 1);
        }

        Ok(())
    }
}

fn validate_azimuth_args(
    width_um: f64,
    theta_deg: f64,
    um_per_sample: f64,
) -> Result<usize, GpuError> {
    if !width_um.is_finite() || width_um < 0.0 {
        return Err(GpuError::InvalidInput(format!(
            "azimuth width_um must be finite and non-negative, got {width_um}"
        )));
    }
    if !theta_deg.is_finite() || theta_deg.abs() >= RIGHT_ANGLE_DEG {
        return Err(GpuError::InvalidInput(format!(
            "azimuth theta_deg must be finite and within (-90, 90), got {theta_deg}"
        )));
    }
    if !um_per_sample.is_finite() || um_per_sample <= 0.0 {
        return Err(GpuError::InvalidInput(format!(
            "um_per_sample must be finite and positive, got {um_per_sample}"
        )));
    }
    let raw = width_um * theta_deg.to_radians().tan() / um_per_sample;
    if !raw.is_finite() {
        return Err(GpuError::InvalidInput(format!(
            "azimuth window calculation overflowed: {raw}"
        )));
    }
    Ok(raw.round() as usize)
}

fn validate_buffers(
    ws: Option<&BoxcarWorkspace>,
    src: &wgpu::Buffer,
    dst: &wgpu::Buffer,
    len: usize,
) -> Result<(), GpuError> {
    if let Some(workspace) = ws {
        if len > workspace.max_len {
            return Err(GpuError::TooLarge {
                what: "workspace",
                len,
                max: workspace.max_len,
            });
        }
    }
    let needed_bytes = (len as u64) * F32_BYTES;
    if src.size() < needed_bytes || dst.size() < needed_bytes {
        return Err(GpuError::InvalidInput(format!(
            "buffer too small for {len} samples (need {needed_bytes} bytes)"
        )));
    }
    Ok(())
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

    #[test]
    fn boxcar_f64_and_portable_match_core() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let portable = Gpu::new_portable().expect("portable GPU context failed");

        let len = 131_077usize;
        let input: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f64;
                (100.0 + 1.5 * (t * 0.013).sin() + 0.7 * (t * 0.071).cos()) as f32
            })
            .collect();
        let dst_init: Vec<f32> = (0..len)
            .map(|i| ((i as f64 * 0.009).cos() * 0.25) as f32)
            .collect();

        let cpu_box_91 = vhsphys_core::dsp::boxcar(&input, 91);
        let cpu_box_4097 = vhsphys_core::dsp::boxcar(&input, 4097);

        let um = vhsphys_core::ntsc::consts::UM_PER_SAMPLE;
        let mut cpu_az = input.clone();
        vhsphys_core::ntsc::head::azimuth_smooth(&mut cpu_az, 58.0, 12.0);
        let cpu_az_add: Vec<f32> = dst_init
            .iter()
            .zip(cpu_az.iter())
            .map(|(&d, &s)| d + s)
            .collect();
        let mut cpu_pass = input.clone();
        vhsphys_core::ntsc::head::azimuth_smooth(&mut cpu_pass, 58.0, 0.0);
        let cpu_pass_add: Vec<f32> = dst_init
            .iter()
            .zip(cpu_pass.iter())
            .map(|(&d, &s)| d + s)
            .collect();

        for (dev, expect_f64) in [(&gpu, gpu.has_shader_f64()), (&portable, false)] {
            let boxcar = Boxcar::new(dev).expect("Boxcar::new");
            assert_eq!(boxcar.uses_shader_f64(), expect_f64);

            for (label, w, cpu_ref) in [
                ("boxcar_w91", 91usize, &cpu_box_91),
                ("boxcar_w4097", 4097usize, &cpu_box_4097),
            ] {
                let gpu_out = boxcar.run_boxcar(dev, &input, w).expect("run_boxcar");
                let max_err = gpu_out
                    .iter()
                    .zip(cpu_ref.iter())
                    .map(|(&g, &c)| (g - c).abs())
                    .fold(0.0_f32, f32::max);
                eprintln!("[boxcar] f64={expect_f64} {label} max_err={max_err:.3e}");
                assert!(
                    max_err < 2.0e-4,
                    "{label} (f64={expect_f64}) max_err={max_err:e}"
                );
            }

            let gpu_az = boxcar
                .run_azimuth(dev, &input, 58.0, 12.0, um)
                .expect("run_azimuth");
            let max_err_az = gpu_az
                .iter()
                .zip(cpu_az.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0_f32, f32::max);
            eprintln!("[boxcar] f64={expect_f64} azimuth_w91 max_err={max_err_az:.3e}");
            assert!(
                max_err_az < 2.0e-4,
                "azimuth_w91 (f64={expect_f64}) max_err={max_err_az:e}"
            );

            let gpu_az_add = boxcar
                .run_azimuth_add(dev, &input, &dst_init, 58.0, 12.0, um)
                .expect("run_azimuth_add");
            let max_err_add = gpu_az_add
                .iter()
                .zip(cpu_az_add.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err_add < 2.0e-4,
                "azimuth_add_w91 (f64={expect_f64}) max_err={max_err_add:e}"
            );

            let gpu_pass_add = boxcar
                .run_azimuth_add(dev, &input, &dst_init, 58.0, 0.0, um)
                .expect("run_azimuth_add passthrough");
            let max_err_pass = gpu_pass_add
                .iter()
                .zip(cpu_pass_add.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err_pass < 1.0e-5,
                "azimuth_add_pass (f64={expect_f64}) max_err={max_err_pass:e}"
            );
        }
    }
}

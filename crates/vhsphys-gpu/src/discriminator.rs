//! Continuous-time FM limiter and delay-line discriminator kernel.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::context::{Gpu, GpuError};
use crate::MAX_LEN;

/// Compute workgroup width matching `discriminator.wgsl`.
const WG_SIZE: usize = 256;

/// Samples scanned sequentially per thread in the limiter state passes.
const SCAN_ITEMS_PER_THREAD: usize = 4;

/// Total samples covered by one scan workgroup (`WG_SIZE * SCAN_ITEMS_PER_THREAD`).
const SCAN_BLOCK_SIZE: usize = WG_SIZE * SCAN_ITEMS_PER_THREAD;

/// Minimum supported discriminator delay in samples.
const MIN_DELAY: f64 = 0.5;

/// Maximum supported discriminator delay in samples.
const MAX_DELAY: f64 = 16.0;

/// Byte size of one f32 sample.
const F32_BYTES: u64 = std::mem::size_of::<f32>() as u64;

/// Byte size of one u32 word.
const U32_BYTES: u64 = std::mem::size_of::<u32>() as u64;

/// Minimum storage buffer size in bytes.
const MIN_BUFFER_BYTES: u64 = 4;

/// Shader source loaded at compile time.
const SHADER_SRC: &str = include_str!("shaders/discriminator.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DiscrimParams {
    n: u32,
    num_blocks: u32,
    delay_int: i32,
    _pad0: u32,
    th: f32,
    delay_frac: f32,
    _pad1: f32,
    _pad2: f32,
}

/// Preallocated GPU scratch and uniform buffers reused across `Discriminator` dispatches.
pub struct DiscriminatorWorkspace {
    max_len: usize,
    state_buf: wgpu::Buffer,
    block_max_buf: wgpu::Buffer,
    params_buf: wgpu::Buffer,
}

impl DiscriminatorWorkspace {
    /// Allocates reusable scratch and uniform buffers up to `max_len <= MAX_LEN` samples.
    pub fn new(gpu: &Gpu, max_len: usize) -> Result<Self, GpuError> {
        if max_len > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len: max_len,
                max: MAX_LEN,
            });
        }
        let num_blocks = max_len.div_ceil(SCAN_BLOCK_SIZE);
        let device = gpu.device();

        let state_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("discrim_ws_state"),
            size: ((max_len as u64) * U32_BYTES).max(MIN_BUFFER_BYTES),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let block_max_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("discrim_ws_block_max"),
            size: ((num_blocks as u64) * U32_BYTES).max(MIN_BUFFER_BYTES),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("discrim_ws_params"),
            size: std::mem::size_of::<DiscrimParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            max_len,
            state_buf,
            block_max_buf,
            params_buf,
        })
    }

    /// Maximum sample length supported by this workspace.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Total GPU device buffer footprint owned by this workspace in bytes.
    pub fn size_bytes(&self) -> usize {
        (self.state_buf.size() + self.block_max_buf.size() + self.params_buf.size()) as usize
    }
}

/// Continuous-time Schmitt limiter and delay-line FM discriminator kernel.
pub struct Discriminator {
    reduce_pipeline: wgpu::ComputePipeline,
    scan_blocks_pipeline: wgpu::ComputePipeline,
    resolve_pipeline: wgpu::ComputePipeline,
    integrate_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl Discriminator {
    /// Compiles the discriminator compute pipelines once for the given GPU context.
    pub fn new(gpu: &Gpu) -> Result<Self, GpuError> {
        let device = gpu.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("discriminator"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("discriminator_bgl"),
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
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("discriminator_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let make_pipeline = |entry: &str, label: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let reduce_pipeline = make_pipeline("limiter_reduce", "discrim_limiter_reduce");
        let scan_blocks_pipeline = make_pipeline("limiter_scan_blocks", "discrim_scan_blocks");
        let resolve_pipeline = make_pipeline("limiter_resolve", "discrim_limiter_resolve");
        let integrate_pipeline = make_pipeline("discriminate_integrate", "discrim_integrate");

        Ok(Self {
            reduce_pipeline,
            scan_blocks_pipeline,
            resolve_pipeline,
            integrate_pipeline,
            bind_group_layout,
        })
    }

    /// Encodes all discriminator passes into `encoder` without submitting or waiting.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        len: usize,
        th: f32,
        delay: f64,
    ) -> Result<(), GpuError> {
        self.encode_inner(gpu, encoder, None, input, output, len, th, delay)
    }

    /// Encodes all discriminator passes into `encoder` reusing preallocated scratch/uniform buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_workspace(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: &DiscriminatorWorkspace,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        len: usize,
        th: f32,
        delay: f64,
    ) -> Result<(), GpuError> {
        self.encode_inner(gpu, encoder, Some(ws), input, output, len, th, delay)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_inner(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: Option<&DiscriminatorWorkspace>,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        len: usize,
        th: f32,
        delay: f64,
    ) -> Result<(), GpuError> {
        if len > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len,
                max: MAX_LEN,
            });
        }
        if let Some(workspace) = ws {
            if len > workspace.max_len() {
                return Err(GpuError::TooLarge {
                    what: "samples",
                    len,
                    max: workspace.max_len(),
                });
            }
        }
        if !th.is_finite() || th < 0.0 {
            return Err(GpuError::InvalidInput(format!(
                "threshold must be finite and non-negative, got {th}"
            )));
        }
        if !delay.is_finite() || !(MIN_DELAY..=MAX_DELAY).contains(&delay) {
            return Err(GpuError::InvalidInput(format!(
                "delay must be finite and in {MIN_DELAY}..={MAX_DELAY}, got {delay}"
            )));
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

        // Split delay into integer + [0, 1) fraction so GPU timing offsets stay near zero.
        let mut delay_int = delay.floor() as i32;
        let mut delay_frac = (delay - delay_int as f64) as f32;
        if delay_frac >= 1.0 {
            delay_int += 1;
            delay_frac = 0.0;
        }

        let num_blocks = len.div_ceil(SCAN_BLOCK_SIZE);
        let device = gpu.device();

        let params = DiscrimParams {
            n: len as u32,
            num_blocks: num_blocks as u32,
            delay_int,
            _pad0: 0,
            th,
            delay_frac,
            _pad1: 0.0,
            _pad2: 0.0,
        };

        let owned = match ws {
            Some(workspace) => {
                gpu.queue()
                    .write_buffer(&workspace.params_buf, 0, bytemuck::bytes_of(&params));
                None
            }
            None => {
                // Allocate scratch and uniform buffers per encode so chained calls remain independent.
                let state_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("discrim_state"),
                    size: ((len as u64) * U32_BYTES).max(MIN_BUFFER_BYTES),
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let block_max_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("discrim_block_max"),
                    size: ((num_blocks as u64) * U32_BYTES).max(MIN_BUFFER_BYTES),
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("discrim_params"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                Some((state_buf, block_max_buf, params_buf))
            }
        };

        let (state_buf, block_max_buf, params_buf) = if let Some(workspace) = ws {
            (&workspace.state_buf, &workspace.block_max_buf, &workspace.params_buf)
        } else {
            let (s, b, p) = owned
                .as_ref()
                .expect("owned buffers allocated when workspace is None");
            (s, b, p)
        };

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("discrim_bg"),
            layout: &self.bind_group_layout,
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
                    resource: output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: block_max_buf.as_entire_binding(),
                },
            ],
        });

        let scan_wgs = num_blocks as u32;
        let out_wgs = len.div_ceil(WG_SIZE) as u32;

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("discrim_limiter_reduce"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.reduce_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(scan_wgs, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("discrim_scan_blocks"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.scan_blocks_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("discrim_limiter_resolve"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(scan_wgs, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("discrim_integrate"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.integrate_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(out_wgs, 1, 1);
        }

        Ok(())
    }

    /// Uploads `x`, runs the FM discriminator on the GPU, and downloads the result.
    pub fn run(&self, gpu: &Gpu, x: &[f32], th: f32, delay: f64) -> Result<Vec<f32>, GpuError> {
        if x.len() > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len: x.len(),
                max: MAX_LEN,
            });
        }
        if !th.is_finite() || th < 0.0 {
            return Err(GpuError::InvalidInput(format!(
                "threshold must be finite and non-negative, got {th}"
            )));
        }
        if !delay.is_finite() || !(MIN_DELAY..=MAX_DELAY).contains(&delay) {
            return Err(GpuError::InvalidInput(format!(
                "delay must be finite and in {MIN_DELAY}..={MAX_DELAY}, got {delay}"
            )));
        }
        if x.is_empty() {
            return Ok(Vec::new());
        }

        let in_buf = gpu.upload_f32(x, "discrim_input");
        let out_buf = gpu.storage_f32(x.len(), "discrim_output");
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("discrim_run"),
            });
        self.encode(gpu, &mut encoder, &in_buf, &out_buf, x.len(), th, delay)?;
        gpu.queue().submit(Some(encoder.finish()));
        Ok(gpu.download_f32(&out_buf, x.len()))
    }
}

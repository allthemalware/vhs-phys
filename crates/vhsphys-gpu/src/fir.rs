//! Tiled centred FIR convolution kernel.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::context::{Gpu, GpuError};
use crate::MAX_LEN;

/// Compute workgroup width; keeps 1D dispatch counts within default wgpu limits up to MAX_LEN.
const WG_SIZE: usize = 256;

/// Maximum supported odd tap count so the tile plus halo fits comfortably in 16 KiB shared memory.
const MAX_TAPS: usize = 511;

/// Size in bytes of one f32 sample.
const F32_BYTES: u64 = std::mem::size_of::<f32>() as u64;

/// Shader source loaded at compile time.
const SHADER_SRC: &str = include_str!("shaders/fir_tiled.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FirParams {
    n: u32,
    taps_len: u32,
    half: u32,
    _pad: u32,
}

/// Centred FIR convolution kernel with edge-clamped boundaries.
pub struct Fir {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    taps_buf: wgpu::Buffer,
    taps_len: usize,
}

impl Fir {
    /// Builds a reusable FIR kernel for an odd number of taps in `1..=511`.
    pub fn new(gpu: &Gpu, taps: &[f32]) -> Result<Self, GpuError> {
        if taps.is_empty() || taps.len() > MAX_TAPS || taps.len().is_multiple_of(2) {
            return Err(GpuError::InvalidInput(format!(
                "FIR tap count must be odd and in 1..={MAX_TAPS}, got {}",
                taps.len()
            )));
        }

        let device = gpu.device();
        let taps_buf = gpu.upload_f32(taps, "fir_taps");

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fir_tiled"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fir_bgl"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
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
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fir_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fir_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok(Self {
            pipeline,
            bind_group_layout,
            taps_buf,
            taps_len: taps.len(),
        })
    }

    /// Encodes the FIR dispatch into `encoder` without submitting or waiting.
    pub fn encode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        len: usize,
    ) -> Result<(), GpuError> {
        if len > MAX_LEN {
            return Err(GpuError::TooLarge {
                what: "samples",
                len,
                max: MAX_LEN,
            });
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

        // Allocate per-encode uniform parameters so multiple encodes in one command buffer stay isolated.
        let params = FirParams {
            n: len as u32,
            taps_len: self.taps_len as u32,
            half: (self.taps_len / 2) as u32,
            _pad: 0,
        };
        let params_buf = gpu
            .device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("fir_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let bind_group = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fir_bg"),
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
                    resource: self.taps_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output.as_entire_binding(),
                },
            ],
        });

        let workgroups = len.div_ceil(WG_SIZE) as u32;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fir_tiled"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);

        Ok(())
    }

    /// Uploads `input`, runs the FIR filter on the GPU, and downloads the result.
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

        let in_buf = gpu.upload_f32(input, "fir_input");
        let out_buf = gpu.storage_f32(input.len(), "fir_output");
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fir_run"),
            });
        self.encode(gpu, &mut encoder, &in_buf, &out_buf, input.len())?;
        gpu.queue().submit(Some(encoder.finish()));
        Ok(gpu.download_f32(&out_buf, input.len()))
    }
}

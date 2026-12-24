//! Picture-tube electron beam deflection, purity, and final RGB rasterization on GPU.

use std::num::NonZeroU64;
use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use vhsphys_core::frame::Frame;
use vhsphys_core::interference_params::{CrtMagnet, CrtParams, InterferenceParams};
use vhsphys_core::ntsc::interference::{
    E_CHARGE, approach_scale, dipole_field, electron_momentum, mains_waveform_at_angle,
};
use vhsphys_core::{ntsc, pal};
use wgpu::util::DeviceExt;

use crate::context::{Gpu, GpuError};
use crate::playback::VideoStandard;

// Matches @workgroup_size(256, 1, 1) in shaders/crt_scan.wgsl.
const WG_SIZE: u32 = 256;

// Coarse screen displacement grid dimensions matching vhsphys_core::crt.
const GRID_W: usize = 48;
const GRID_H: usize = 36;
const GRID_NODES: usize = GRID_W * GRID_H;

// Composite Simpson intervals along the neck and screen-run beam path.
const PATH_INTERVALS: usize = 256;

// Radial threshold below which a CRT magnet is treated as sitting on the tube neck (+z axis).
const ON_AXIS_RHO_M: f64 = 0.05;

// Maximum clamped beam shift in multiples of active screen width.
const MAX_SHIFT_SCREENS: f64 = 4.0;

// Finite ceiling applied to unclamped per-node magnet displacements before f32 upload
// so near-singular dipole nodes cannot turn into +/-inf prior to per-row clamping.
const MAX_NODE_MAG_PX: f64 = 1.0e15;

// Shader source embedded at compile time.
const SHADER_SRC: &str = include_str!("shaders/crt_scan.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CrtUniforms {
    active_w: u32,
    active_h: u32,
    active_start: u32,
    bb_per_line: u32,

    frame_bb: u32,
    field0_first_line: u32,
    field1_first_line: u32,
    _pad0: u32,

    setup_ire: f32,
    video_span_ire: f32,
    cells_per_px_x: f32,
    cells_per_px_y: f32,

    stripes_per_px: f32,
    limit_px: f32,
    _pad1: f32,
    _pad2: f32,
}

#[derive(Clone, Copy)]
struct StandardGeom {
    active_w: usize,
    active_h: usize,
    active_start: usize,
    bb_per_line: usize,
    lines: usize,
    frame_bb: usize,
    field_first_line: [usize; 2],
    fh: f64,
    setup_ire: f32,
    video_span_ire: f32,
}

impl StandardGeom {
    const fn from_standard(std: VideoStandard) -> Self {
        match std {
            VideoStandard::Ntsc => Self {
                active_w: ntsc::consts::ACTIVE_W,
                active_h: ntsc::consts::ACTIVE_H,
                active_start: ntsc::consts::ACTIVE_START,
                bb_per_line: ntsc::consts::BB_PER_LINE,
                lines: ntsc::consts::LINES,
                frame_bb: ntsc::consts::FRAME_BB,
                field_first_line: ntsc::consts::FIELD_FIRST_LINE,
                fh: ntsc::consts::FH,
                setup_ire: ntsc::consts::SETUP_IRE,
                video_span_ire: ntsc::consts::VIDEO_SPAN_IRE,
            },
            VideoStandard::Pal => Self {
                active_w: pal::consts::ACTIVE_W,
                active_h: pal::consts::ACTIVE_H,
                active_start: pal::consts::ACTIVE_START,
                bb_per_line: pal::consts::BB_PER_LINE,
                lines: pal::consts::LINES,
                frame_bb: pal::consts::FRAME_BB,
                field_first_line: pal::consts::FIELD_FIRST_LINE,
                fh: pal::consts::FH,
                setup_ire: pal::consts::SETUP_IRE,
                video_span_ire: pal::consts::VIDEO_SPAN_IRE,
            },
        }
    }

    const fn row_to_line(&self, row: usize) -> (usize, usize) {
        let field = row % 2;
        (self.field_first_line[field] + row / 2, field)
    }

    fn line_time_s(&self, frame_idx: i64, row: usize) -> f64 {
        let (line, _) = self.row_to_line(row);
        (frame_idx as f64 * self.lines as f64 + line as f64) / self.fh
    }
}

/// Configuration for the GPU CRT scan kernel.
#[derive(Clone, Debug, PartialEq)]
pub struct CrtConfig {
    pub standard: VideoStandard,
    pub interference: InterferenceParams,
}

impl CrtConfig {
    /// Creates a CRT configuration for `standard` and `interference`.
    pub fn new(standard: VideoStandard, interference: InterferenceParams) -> Self {
        Self {
            standard,
            interference,
        }
    }

    /// Creates an NTSC (525-line) CRT configuration.
    pub fn ntsc(interference: InterferenceParams) -> Self {
        Self::new(VideoStandard::Ntsc, interference)
    }

    /// Creates a PAL (625-line) CRT configuration.
    pub fn pal(interference: InterferenceParams) -> Self {
        Self::new(VideoStandard::Pal, interference)
    }
}

impl Default for CrtConfig {
    fn default() -> Self {
        Self::ntsc(InterferenceParams::default())
    }
}

/// Preallocated GPU output and readback staging buffers for `CrtKernel`.
pub struct CrtWorkspace {
    standard: VideoStandard,
    out_rgb_u32: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
}

impl CrtWorkspace {
    /// Allocates packed RGB output and host-readable staging buffers for `standard`.
    pub fn new(gpu: &Gpu, standard: VideoStandard) -> Result<Self, GpuError> {
        let geom = StandardGeom::from_standard(standard);
        let pixel_count = geom.active_w * geom.active_h;
        let byte_len = (pixel_count * std::mem::size_of::<u32>()) as u64;
        let device = gpu.device();

        let out_rgb_u32 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crt_out_rgb_u32"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crt_staging_rgb_u32"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            standard,
            out_rgb_u32,
            staging_buf,
        })
    }

    /// Television standard this workspace is sized for.
    pub fn standard(&self) -> VideoStandard {
        self.standard
    }

    /// Number of packed `u32` pixels (`active_w * active_h`) in the output buffer.
    pub fn output_u32_len(standard: VideoStandard) -> usize {
        let geom = StandardGeom::from_standard(standard);
        geom.active_w * geom.active_h
    }

    /// Preallocated packed `u32` RGB output buffer (`r | (g << 8) | (b << 16)` per pixel).
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.out_rgb_u32
    }

    /// Downloads the workspace's own output buffer into an unpacked RGB `Frame`.
    pub fn download_frame(&self, gpu: &Gpu) -> Result<Frame, GpuError> {
        self.download_frame_from(gpu, &self.out_rgb_u32)
    }

    /// Downloads `out_rgb_u32` via this workspace's staging buffer into an unpacked RGB `Frame`.
    pub fn download_frame_from(
        &self,
        gpu: &Gpu,
        out_rgb_u32: &wgpu::Buffer,
    ) -> Result<Frame, GpuError> {
        let geom = StandardGeom::from_standard(self.standard);
        let pixel_count = geom.active_w * geom.active_h;
        let byte_len = (pixel_count * std::mem::size_of::<u32>()) as u64;
        check_buf_bytes("crt.out_rgb_u32", out_rgb_u32, byte_len as usize)?;

        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("crt_download_frame"),
            });
        encoder.copy_buffer_to_buffer(out_rgb_u32, 0, &self.staging_buf, 0, byte_len);
        gpu.queue().submit(std::iter::once(encoder.finish()));

        let (tx, rx) = mpsc::channel();
        self.staging_buf
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        gpu.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::Device(e.to_string()))?;
        rx.recv()
            .map_err(|e| GpuError::Device(e.to_string()))?
            .map_err(|e| GpuError::Device(e.to_string()))?;

        let mut frame = Frame::new(geom.active_w, geom.active_h);
        {
            let view = self
                .staging_buf
                .slice(..)
                .get_mapped_range()
                .map_err(|e| GpuError::Device(e.to_string()))?;
            let packed = bytemuck::cast_slice::<u8, u32>(&view);
            for (dst, &word) in frame.rgb.as_chunks_mut::<3>().0.iter_mut().zip(packed.iter()) {
                dst[0] = (word & 0xFF) as u8;
                dst[1] = ((word >> 8) & 0xFF) as u8;
                dst[2] = ((word >> 16) & 0xFF) as u8;
            }
        }
        self.staging_buf.unmap();
        Ok(frame)
    }
}

/// Compiled GPU kernel for CRT beam deflection, brightness Jacobian modulation, and RGB scanout.
pub struct CrtKernel {
    cfg: CrtConfig,
    geom: StandardGeom,
    ideal_bgl: wgpu::BindGroupLayout,
    ideal_pipeline: wgpu::ComputePipeline,
    scan_bgl: wgpu::BindGroupLayout,
    scan_pipeline: wgpu::ComputePipeline,
    static_magnet_buf: Option<wgpu::Buffer>,
    unit_xy_buf: Option<wgpu::Buffer>,
}

impl CrtKernel {
    /// Compiles CRT scanout pipelines and precomputes static `48 x 36` `f64` displacement grids.
    pub fn new(gpu: &Gpu, cfg: CrtConfig) -> Result<Self, GpuError> {
        validate_config(&cfg)?;
        let geom = StandardGeom::from_standard(cfg.standard);
        let device = gpu.device();

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crt_scan.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
        });

        let ideal_bgl = make_bgl(
            device,
            "crt_ideal_bgl",
            &[
                bgl_uniform(0, std::mem::size_of::<CrtUniforms>()),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ],
        );
        let scan_bgl = make_bgl(
            device,
            "crt_scan_bgl",
            &[
                bgl_uniform(0, std::mem::size_of::<CrtUniforms>()),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, true),
                bgl_storage(6, true),
                bgl_storage(7, true),
            ],
        );

        let ideal_pipeline = make_pipeline(device, &ideal_bgl, &shader, "crt_ideal");
        let scan_pipeline = make_pipeline(device, &scan_bgl, &shader, "crt_scan");

        let (static_magnet_buf, unit_xy_buf) = static_grids(device, &geom, &cfg);

        Ok(Self {
            cfg,
            geom,
            ideal_bgl,
            ideal_pipeline,
            scan_bgl,
            scan_pipeline,
            static_magnet_buf,
            unit_xy_buf,
        })
    }

    /// Returns the configuration this kernel was compiled with.
    pub fn config(&self) -> &CrtConfig {
        &self.cfg
    }

    /// Takes other interference settings for the same tube (the lanes of the outside world, say) without compiling the
    /// pipelines again: the static displacement grids are made again for the new settings, since a lane can switch the
    /// stray field on in a tube that had none.
    pub fn set_interference(&mut self, gpu: &Gpu, interference: InterferenceParams) -> Result<(), GpuError> {
        let cfg = CrtConfig { standard: self.cfg.standard, interference };
        validate_config(&cfg)?;
        let (static_magnet_buf, unit_xy_buf) = static_grids(gpu.device(), &self.geom, &cfg);
        self.cfg = cfg;
        self.static_magnet_buf = static_magnet_buf;
        self.unit_xy_buf = unit_xy_buf;
        Ok(())
    }

    /// Encodes CRT beam deflection and RGB rasterization into `encoder`.
    ///
    /// Output pixels are written into `out_rgb_u32` packed as `r | (g << 8) | (b << 16)` (`u32`
    /// per pixel, length `active_w * active_h`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_workspace(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        ws: &CrtWorkspace,
        bb_y: &wgpu::Buffer,
        bb_cu: &wgpu::Buffer,
        bb_cv: &wgpu::Buffer,
        frame_idx: i64,
        out_rgb_u32: &wgpu::Buffer,
    ) -> Result<(), GpuError> {
        if ws.standard != self.cfg.standard {
            return Err(GpuError::InvalidInput(format!(
                "workspace standard {:?} does not match kernel standard {:?}",
                ws.standard, self.cfg.standard
            )));
        }

        let bb_bytes = self.geom.frame_bb * std::mem::size_of::<f32>();
        check_buf_bytes("crt.bb_y", bb_y, bb_bytes)?;
        check_buf_bytes("crt.bb_cu", bb_cu, bb_bytes)?;
        check_buf_bytes("crt.bb_cv", bb_cv, bb_bytes)?;
        let out_bytes = self.geom.active_w * self.geom.active_h * std::mem::size_of::<u32>();
        check_buf_bytes("crt.out_rgb_u32", out_rgb_u32, out_bytes)?;

        let screen = Screen::new(
            self.geom.active_w,
            self.geom.active_h,
            &self.cfg.interference.crt,
        );
        let cell = screen.cell_px();
        let uniforms = CrtUniforms {
            active_w: self.geom.active_w as u32,
            active_h: self.geom.active_h as u32,
            active_start: self.geom.active_start as u32,
            bb_per_line: self.geom.bb_per_line as u32,
            frame_bb: self.geom.frame_bb as u32,
            field0_first_line: self.geom.field_first_line[0] as u32,
            field1_first_line: self.geom.field_first_line[1] as u32,
            _pad0: 0,
            setup_ire: self.geom.setup_ire,
            video_span_ire: self.geom.video_span_ire,
            cells_per_px_x: 1.0 / cell[0] as f32,
            cells_per_px_y: 1.0 / cell[1] as f32,
            stripes_per_px: 1.0 / screen.px_per_stripe as f32,
            limit_px: (MAX_SHIFT_SCREENS * self.geom.active_w as f64) as f32,
            _pad1: 0.0,
            _pad2: 0.0,
        };

        let device = gpu.device();
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("crt_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let wg_x = (self.geom.active_w as u32).div_ceil(WG_SIZE);
        let wg_y = self.geom.active_h as u32;

        if !self.cfg.interference.crt_on() {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("crt_ideal_bg"),
                layout: &self.ideal_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: bb_y.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: bb_cu.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: bb_cv.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out_rgb_u32.as_entire_binding(),
                    },
                ],
            });
            dispatch_2d(encoder, "crt_ideal", &self.ideal_pipeline, &bg, wg_x, wg_y);
            return Ok(());
        }

        let row_stray: Vec<[f32; 2]> = (0..self.geom.active_h)
            .map(|row| {
                let s = stray_field_t(&self.cfg.interference, self.geom.line_time_s(frame_idx, row));
                [s[0] as f32, s[1] as f32]
            })
            .collect();
        let row_stray_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("crt_row_stray"),
            contents: bytemuck::cast_slice(&row_stray),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let t_mid = self.geom.line_time_s(frame_idx, self.geom.active_h / 2);
        let dynamic_magnet_buf = if self.cfg.interference.crt_magnet_on()
            && self.cfg.interference.approach_s > 0.0
            && t_mid < self.cfg.interference.approach_s
        {
            let tube = Tube::new(&self.cfg.interference.crt);
            let magnet = compute_magnet_grid(&self.cfg.interference, &tube, &screen, t_mid);
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("crt_dynamic_magnet_grid"),
                    contents: bytemuck::cast_slice(&magnet),
                    usage: wgpu::BufferUsages::STORAGE,
                }),
            )
        } else {
            None
        };

        let magnet_buf = dynamic_magnet_buf.as_ref().unwrap_or_else(|| {
            self.static_magnet_buf
                .as_ref()
                .expect("static magnet buffer initialized when crt_on")
        });
        let unit_xy_buf = self
            .unit_xy_buf
            .as_ref()
            .expect("unit_xy buffer initialized when crt_on");

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("crt_scan_bg"),
            layout: &self.scan_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bb_y.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bb_cu.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bb_cv.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_rgb_u32.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: magnet_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: unit_xy_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: row_stray_buf.as_entire_binding(),
                },
            ],
        });
        dispatch_2d(encoder, "crt_scan", &self.scan_pipeline, &bg, wg_x, wg_y);
        Ok(())
    }

    /// Uploads an NTSC `Baseband` frame, scans it through the GPU CRT pipeline, and returns `Frame`.
    pub fn run_ntsc(
        &self,
        gpu: &Gpu,
        bb: &ntsc::video::Baseband,
        frame_idx: i64,
    ) -> Result<ntsc::video::Frame, GpuError> {
        if self.cfg.standard != VideoStandard::Ntsc {
            return Err(GpuError::InvalidInput(format!(
                "run_ntsc requires VideoStandard::Ntsc kernel, got {:?}",
                self.cfg.standard
            )));
        }
        self.run_baseband(gpu, &bb.y, &bb.cu, &bb.cv, frame_idx)
    }

    /// Uploads a PAL `Baseband` frame, scans it through the GPU CRT pipeline, and returns `Frame`.
    pub fn run_pal(
        &self,
        gpu: &Gpu,
        bb: &pal::video::Baseband,
        frame_idx: i64,
    ) -> Result<pal::video::Frame, GpuError> {
        if self.cfg.standard != VideoStandard::Pal {
            return Err(GpuError::InvalidInput(format!(
                "run_pal requires VideoStandard::Pal kernel, got {:?}",
                self.cfg.standard
            )));
        }
        self.run_baseband(gpu, &bb.y, &bb.cu, &bb.cv, frame_idx)
    }

    fn run_baseband(
        &self,
        gpu: &Gpu,
        y: &[f32],
        cu: &[f32],
        cv: &[f32],
        frame_idx: i64,
    ) -> Result<Frame, GpuError> {
        let expected = self.geom.frame_bb;
        if y.len() != expected || cu.len() != expected || cv.len() != expected {
            return Err(GpuError::InvalidInput(format!(
                "baseband plane lengths ({}, {}, {}) != expected {expected}",
                y.len(),
                cu.len(),
                cv.len()
            )));
        }

        let ws = CrtWorkspace::new(gpu, self.cfg.standard)?;
        let bb_y = gpu.upload_f32(y, "crt_bb_y");
        let bb_cu = gpu.upload_f32(cu, "crt_bb_cu");
        let bb_cv = gpu.upload_f32(cv, "crt_bb_cv");

        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("crt_run_baseband"),
            });
        self.encode_with_workspace(
            gpu,
            &mut encoder,
            &ws,
            &bb_y,
            &bb_cu,
            &bb_cv,
            frame_idx,
            ws.output_buffer(),
        )?;
        gpu.queue().submit(std::iter::once(encoder.finish()));
        ws.download_frame(gpu)
    }
}

fn validate_config(cfg: &CrtConfig) -> Result<(), GpuError> {
    let c = &cfg.interference.crt;
    if !c.anode_kv.is_finite() || c.anode_kv <= 0.0 {
        return Err(GpuError::InvalidInput(format!(
            "crt.anode_kv must be finite and positive, got {}",
            c.anode_kv
        )));
    }
    if !c.depth_m.is_finite() || c.depth_m <= 0.0 {
        return Err(GpuError::InvalidInput(format!(
            "crt.depth_m must be finite and positive, got {}",
            c.depth_m
        )));
    }
    if !c.deflection_z_m.is_finite() || c.deflection_z_m < 0.0 || c.deflection_z_m > c.depth_m {
        return Err(GpuError::InvalidInput(format!(
            "crt.deflection_z_m must be in [0, depth_m], got {}",
            c.deflection_z_m
        )));
    }
    if !c.screen_w_m.is_finite()
        || c.screen_w_m <= 0.0
        || !c.screen_h_m.is_finite()
        || c.screen_h_m <= 0.0
    {
        return Err(GpuError::InvalidInput(
            "crt screen dimensions must be finite and positive".into(),
        ));
    }
    if !c.stripe_mm.is_finite() || c.stripe_mm <= 0.0 {
        return Err(GpuError::InvalidInput(format!(
            "crt.stripe_mm must be finite and positive, got {}",
            c.stripe_mm
        )));
    }
    if !cfg.interference.approach_s.is_finite() {
        return Err(GpuError::InvalidInput(
            "interference.approach_s must be finite".into(),
        ));
    }
    if !c.magnet.z_m.is_finite()
        || !c.magnet.rho_m.is_finite()
        || !c.magnet.angle_deg.is_finite()
    {
        return Err(GpuError::InvalidInput(
            "crt.magnet coordinates must be finite".into(),
        ));
    }
    let m = &cfg.interference.mains;
    if !m.freq_hz.is_finite()
        || !m.phase.is_finite()
        || !m.stray_field_ut.is_finite()
        || !m.stray_angle_deg.is_finite()
    {
        return Err(GpuError::InvalidInput(
            "mains stray-field parameters must be finite".into(),
        ));
    }
    Ok(())
}

// ------------------------------------------------------------------------- f64 physics helpers

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn simpson_weight(i: usize, n: usize) -> f64 {
    if i == 0 || i == n {
        1.0
    } else if !i.is_multiple_of(2) {
        4.0
    } else {
        2.0
    }
}

fn magnet_axis(m: &CrtMagnet) -> [f64; 3] {
    if m.rho_m < ON_AXIS_RHO_M {
        return [0.0, 0.0, 1.0];
    }
    let (sin, cos) = m.angle_deg.to_radians().sin_cos();
    [-cos, -sin, 0.0]
}

/// The stray field across the tube at time `t_s`, tesla, as the core evaluates it: the field and the mains' phase angle
/// are read through their lanes, so a row is scanned with the field it has at its own time.
fn stray_field_t(p: &InterferenceParams, t_s: f64) -> [f64; 3] {
    if !p.stray_on() {
        return [0.0; 3];
    }
    let m = &p.mains;
    let b = p.stray_field_ut_at(t_s) * 1.0e-6 * mains_waveform_at_angle(p.mains_angle_at(t_s));
    let (sin, cos) = m.stray_angle_deg.to_radians().sin_cos();
    [b * cos, b * sin, 0.0]
}

struct PlacedMagnet {
    moment_am2: f64,
    axis: [f64; 3],
    position: [f64; 3],
}

impl PlacedMagnet {
    fn new(p: &InterferenceParams, t_s: f64) -> Self {
        let m = &p.crt.magnet;
        let rho = m.rho_m * approach_scale(p.approach_s, t_s);
        let (sin, cos) = m.angle_deg.to_radians().sin_cos();
        Self {
            moment_am2: m.kind.moment_am2(),
            axis: magnet_axis(m),
            position: [rho * cos, rho * sin, m.z_m],
        }
    }

    fn field(&self, point: [f64; 3]) -> [f64; 3] {
        let r = [
            point[0] - self.position[0],
            point[1] - self.position[1],
            point[2] - self.position[2],
        ];
        dipole_field(self.moment_am2, self.axis, r)
    }
}

struct NeckBending {
    weighted: [f64; 3],
    plain: [f64; 3],
}

struct Tube {
    depth_m: f64,
    deflection_z_m: f64,
    e_over_p: f64,
}

impl Tube {
    fn new(c: &CrtParams) -> Self {
        Self {
            depth_m: c.depth_m,
            deflection_z_m: c.deflection_z_m,
            e_over_p: E_CHARGE / electron_momentum(c.anode_kv),
        }
    }

    fn kick(&self, v: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        scale3(cross(v, b), -self.e_over_p)
    }

    fn neck_bending(&self, field: &impl Fn([f64; 3]) -> [f64; 3]) -> NeckBending {
        let n = PATH_INTERVALS;
        let len = self.deflection_z_m;
        let along_z = [0.0, 0.0, 1.0];
        let (mut weighted, mut plain) = ([0.0; 3], [0.0; 3]);
        for i in 0..=n {
            let z = len * i as f64 / n as f64;
            let kick = scale3(self.kick(along_z, field([0.0, 0.0, z])), simpson_weight(i, n));
            weighted = add3(weighted, scale3(kick, len - z));
            plain = add3(plain, kick);
        }
        let h = len / n as f64 / 3.0;
        NeckBending {
            weighted: scale3(weighted, h),
            plain: scale3(plain, h),
        }
    }

    fn landing_shift(
        &self,
        x_m: f64,
        y_m: f64,
        neck: &NeckBending,
        field: &impl Fn([f64; 3]) -> [f64; 3],
    ) -> [f64; 2] {
        let run = [x_m, y_m, self.depth_m - self.deflection_z_m];
        let len = (run[0] * run[0] + run[1] * run[1] + run[2] * run[2]).sqrt();
        let mut total = add3(neck.weighted, scale3(neck.plain, len));
        if len > 0.0 {
            let v = scale3(run, 1.0 / len);
            let n = PATH_INTERVALS;
            let mut acc = [0.0; 3];
            for i in 0..=n {
                let l = len * i as f64 / n as f64;
                let point = [v[0] * l, v[1] * l, self.deflection_z_m + v[2] * l];
                let kick = self.kick(v, field(point));
                acc = add3(acc, scale3(kick, simpson_weight(i, n) * (len - l)));
            }
            total = add3(total, scale3(acc, len / n as f64 / 3.0));
        }
        [total[0], total[1]]
    }
}

struct Screen {
    w: usize,
    h: usize,
    m_per_px: [f64; 2],
    px_per_stripe: f64,
}

impl Screen {
    fn new(w: usize, h: usize, c: &CrtParams) -> Self {
        let m_per_px = [c.screen_w_m / w as f64, c.screen_h_m / h as f64];
        Self {
            w,
            h,
            m_per_px,
            px_per_stripe: c.stripe_mm * 1.0e-3 / m_per_px[0],
        }
    }

    fn pixel_to_m(&self, col: f64, row: f64) -> [f64; 2] {
        [
            (col + 0.5 - self.w as f64 / 2.0) * self.m_per_px[0],
            (self.h as f64 / 2.0 - row - 0.5) * self.m_per_px[1],
        ]
    }

    fn shift_to_px(&self, d: [f64; 2]) -> [f64; 2] {
        [d[0] / self.m_per_px[0], -d[1] / self.m_per_px[1]]
    }

    fn cell_px(&self) -> [f64; 2] {
        [
            (self.w - 1) as f64 / (GRID_W - 1) as f64,
            (self.h - 1) as f64 / (GRID_H - 1) as f64,
        ]
    }

    fn node_pixel(&self, i: usize, j: usize) -> [f64; 2] {
        let cell = self.cell_px();
        [i as f64 * cell[0], j as f64 * cell[1]]
    }
}

fn grid_of(tube: &Tube, screen: &Screen, field: &impl Fn([f64; 3]) -> [f64; 3]) -> Vec<[f64; 2]> {
    let neck = tube.neck_bending(field);
    let mut grid = Vec::with_capacity(GRID_NODES);
    for j in 0..GRID_H {
        for i in 0..GRID_W {
            let [col, row] = screen.node_pixel(i, j);
            let [x, y] = screen.pixel_to_m(col, row);
            grid.push(screen.shift_to_px(tube.landing_shift(x, y, &neck, field)));
        }
    }
    grid
}

fn compute_magnet_grid(
    p: &InterferenceParams,
    tube: &Tube,
    screen: &Screen,
    t_s: f64,
) -> Vec<[f32; 2]> {
    let magnet = PlacedMagnet::new(p, t_s);
    let field = |point: [f64; 3]| magnet.field(point);
    grid_of(tube, screen, &field)
        .into_iter()
        .map(|[dx, dy]| {
            [
                dx.clamp(-MAX_NODE_MAG_PX, MAX_NODE_MAG_PX) as f32,
                dy.clamp(-MAX_NODE_MAG_PX, MAX_NODE_MAG_PX) as f32,
            ]
        })
        .collect()
}

/// The magnet's displacement grid at its settled position and the displacement grids per tesla of a unit stray field
/// along x and along y, uploaded for `cfg`; `None` for both when nothing acts on the tube.
fn static_grids(
    device: &wgpu::Device,
    geom: &StandardGeom,
    cfg: &CrtConfig,
) -> (Option<wgpu::Buffer>, Option<wgpu::Buffer>) {
    if !cfg.interference.crt_on() {
        return (None, None);
    }
    let screen = Screen::new(geom.active_w, geom.active_h, &cfg.interference.crt);
    let tube = Tube::new(&cfg.interference.crt);

    let unit_xy: Vec<[f32; 4]> = if cfg.interference.stray_on() {
        let ux = grid_of(&tube, &screen, &|_| [1.0, 0.0, 0.0]);
        let uy = grid_of(&tube, &screen, &|_| [0.0, 1.0, 0.0]);
        ux.into_iter()
            .zip(uy)
            .map(|(x, y)| [x[0] as f32, x[1] as f32, y[0] as f32, y[1] as f32])
            .collect()
    } else {
        vec![[0.0; 4]; GRID_NODES]
    };

    let unit_xy_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("crt_unit_xy_grid"),
        contents: bytemuck::cast_slice(&unit_xy),
        usage: wgpu::BufferUsages::STORAGE,
    });

    // When approach_s <= 0 or no magnet is active, the magnet grid is frame-invariant.
    // When approach_s > 0, precompute the final settled (approach_scale == 1) grid so
    // frames at t_mid >= approach_s still reuse it with zero host grid work.
    let settled_magnet = if cfg.interference.crt_magnet_on() {
        let t_settled = cfg.interference.approach_s.max(0.0);
        compute_magnet_grid(&cfg.interference, &tube, &screen, t_settled)
    } else {
        vec![[0.0; 2]; GRID_NODES]
    };
    let static_magnet_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("crt_static_magnet_grid"),
        contents: bytemuck::cast_slice(&settled_magnet),
        usage: wgpu::BufferUsages::STORAGE,
    });

    (Some(static_magnet_buf), Some(unit_xy_buf))
}

// ------------------------------------------------------------------------- wgpu helpers

fn check_buf_bytes(what: &str, buf: &wgpu::Buffer, min_bytes: usize) -> Result<(), GpuError> {
    if buf.size() < min_bytes as u64 {
        return Err(GpuError::InvalidInput(format!(
            "{what} buffer too small: {} bytes < required {min_bytes} bytes",
            buf.size()
        )));
    }
    Ok(())
}

fn dispatch_2d(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bg: &wgpu::BindGroup,
    wg_x: u32,
    wg_y: u32,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(wg_x, wg_y, 1);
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

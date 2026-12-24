//! GPU device initialization and f32/f64 storage buffer helpers.

use std::fmt;
use std::sync::mpsc;

use wgpu::util::DeviceExt;

/// Minimum buffer size in bytes so empty storage buffers remain valid bindings.
const MIN_BUFFER_BYTES: u64 = 4;

/// Size in bytes of a single f32 sample.
const F32_BYTES: usize = std::mem::size_of::<f32>();

/// Size in bytes of a single f64 sample.
const F64_BYTES: usize = std::mem::size_of::<f64>();

/// Environment variable that, set to `0`, keeps native doubles off.
const F64_ENV: &str = "VHSPHYS_GPU_F64";

/// Errors returned by GPU initialization and kernel validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuError {
    NoAdapter,
    Device(String),
    TooLarge {
        what: &'static str,
        len: usize,
        max: usize,
    },
    InvalidInput(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter => write!(f, "no suitable GPU adapter found"),
            Self::Device(msg) => write!(f, "GPU device error: {msg}"),
            Self::TooLarge { what, len, max } => {
                write!(f, "{what} length {len} exceeds maximum {max}")
            }
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Shared GPU context holding the device, queue, and adapter metadata.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
}

impl Gpu {
    /// Initializes a high-performance adapter and device with optional `SHADER_F64` enabled when supported.
    ///
    /// Setting `VHSPHYS_GPU_F64=0` keeps `SHADER_F64` off, which selects the portable
    /// f32/df32 kernels on a device that does offer doubles (for comparing the two paths).
    pub fn new() -> Result<Gpu, GpuError> {
        if std::env::var(F64_ENV).is_ok_and(|v| v == "0") {
            return Self::new_portable();
        }
        Self::new_with_optional_features(wgpu::Features::SHADER_F64)
    }

    /// Initializes a high-performance adapter and device with no optional features (f32/df32 path).
    pub fn new_portable() -> Result<Gpu, GpuError> {
        Self::new_with_optional_features(wgpu::Features::empty())
    }

    /// Initializes a high-performance adapter and device enabling any supported subset of `optional`.
    pub fn new_with_optional_features(optional: wgpu::Features) -> Result<Gpu, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|_| GpuError::NoAdapter)?;

        let adapter_info = adapter.get_info();
        let required_features = adapter.features() & optional;
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("vhsphys-gpu"),
            required_features,
            required_limits: limits,
            experimental_features: wgpu::ExperimentalFeatures::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::default(),
        }))
        .map_err(|err| GpuError::Device(err.to_string()))?;

        Ok(Gpu {
            device,
            queue,
            adapter_info,
        })
    }

    /// Returns whether `wgpu::Features::SHADER_F64` is enabled on this device.
    pub fn has_shader_f64(&self) -> bool {
        self.device.features().contains(wgpu::Features::SHADER_F64)
    }

    /// Returns metadata for the selected adapter.
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    /// Returns the underlying wgpu device.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Returns the underlying wgpu command queue.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    fn storage_bytes(&self, byte_len: u64, min_bytes: u64, label: &str) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: byte_len.max(min_bytes),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn upload_slice<T: bytemuck::Pod>(
        &self,
        data: &[T],
        min_bytes: u64,
        label: &str,
    ) -> wgpu::Buffer {
        if data.is_empty() {
            return self.storage_bytes(0, min_bytes, label);
        }
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
    }

    fn download_vec<T: bytemuck::Pod>(
        &self,
        buf: &wgpu::Buffer,
        len: usize,
        elem_bytes: usize,
        label: &str,
    ) -> Vec<T> {
        if len == 0 {
            return Vec::new();
        }
        let byte_len = len
            .checked_mul(elem_bytes)
            .expect("download byte length overflow") as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("download_staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        encoder.copy_buffer_to_buffer(buf, 0, &staging, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

        let (tx, rx) = mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll failed during buffer download");
        rx.recv()
            .expect("buffer map callback dropped")
            .expect("failed to map staging buffer for read");

        let data = {
            let view = staging
                .slice(..)
                .get_mapped_range()
                .expect("failed to get mapped buffer range");
            bytemuck::cast_slice::<u8, T>(&view).to_vec()
        };
        staging.unmap();
        data
    }

    /// Allocates a zeroed storage buffer sized for `len` f32 samples.
    pub fn storage_f32(&self, len: usize, label: &str) -> wgpu::Buffer {
        let byte_len = len
            .checked_mul(F32_BYTES)
            .expect("buffer byte length overflow") as u64;
        self.storage_bytes(byte_len, MIN_BUFFER_BYTES, label)
    }

    /// Allocates a storage buffer initialized with `data`.
    pub fn upload_f32(&self, data: &[f32], label: &str) -> wgpu::Buffer {
        self.upload_slice(data, MIN_BUFFER_BYTES, label)
    }

    /// Blocks until `len` f32 samples are copied from `buf` and returned on the host.
    pub fn download_f32(&self, buf: &wgpu::Buffer, len: usize) -> Vec<f32> {
        self.download_vec(buf, len, F32_BYTES, "download_f32")
    }

    /// Allocates a zeroed storage buffer sized for `len` f64 samples.
    pub fn storage_f64(&self, len: usize, label: &str) -> wgpu::Buffer {
        let byte_len = len
            .checked_mul(F64_BYTES)
            .expect("buffer byte length overflow") as u64;
        self.storage_bytes(byte_len, MIN_BUFFER_BYTES.max(F64_BYTES as u64), label)
    }

    /// Allocates a storage buffer initialized with `data`.
    pub fn upload_f64(&self, data: &[f64], label: &str) -> wgpu::Buffer {
        self.upload_slice(data, MIN_BUFFER_BYTES.max(F64_BYTES as u64), label)
    }

    /// Blocks until `len` f64 samples are copied from `buf` and returned on the host.
    pub fn download_f64(&self, buf: &wgpu::Buffer, len: usize) -> Vec<f64> {
        self.download_vec(buf, len, F64_BYTES, "download_f64")
    }
}

#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]
//! C-ABI host plugin wrapper around `vhsphys-core` with optional `vhsphys-gpu` acceleration.
//!
//! # Thread safety
//! Individual opaque handles (`VhsphysSession`, `VhsphysChain`, `VhsphysAudio`) are **not**
//! thread-safe for concurrent access. Host plugins must either:
//! - serialize access to a long-lived handle per effect instance (sequential cache model), or
//! - create independent short-lived handles on each render thread (stateless per-frame model).
//!
//! Independent handles may be created, driven, and destroyed concurrently on separate threads.

use std::ffi::{c_char, c_int, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

#[cfg(feature = "gpu")]
use std::sync::{Arc, Mutex, Weak};

use vhsphys_core::frame::Frame;
use vhsphys_core::{ntsc, pal};

#[cfg(feature = "gpu")]
use vhsphys_gpu::playback::GpuPlaybackAccel;
#[cfg(feature = "gpu")]
use vhsphys_gpu::Gpu;

/// Default deterministic seed used when TOML configuration omits `seed`.
const DEFAULT_SEED: u64 = 1;

/// Fallback NUL-terminated error message if formatting an interior-NUL-free string fails.
const FALLBACK_ERR_CSTR: &CStr = c"vhsphys error";

/// Status codes returned by fallible C ABI entry points.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VhsphysStatus {
    /// Operation completed without error.
    Ok = 0,
    /// A required pointer argument was null.
    NullPointer = 1,
    /// A string or configuration buffer contained invalid UTF-8.
    InvalidUtf8 = 2,
    /// A scalar argument or parameter was outside its valid domain.
    InvalidArgument = 3,
    /// Preset resolution or TOML configuration parsing failed.
    Config = 4,
    /// Input frame dimensions did not match the configured standard's `ACTIVE_W x ACTIVE_H`.
    DimensionMismatch = 5,
    /// Provided row stride or output buffer capacity was smaller than required.
    BufferTooSmall = 6,
    /// GPU backend was explicitly requested but is unavailable or disabled at compile time.
    BackendUnavailable = 7,
    /// Signal-processing execution failed.
    Processing = 8,
    /// An unexpected internal panic occurred across the FFI boundary.
    Panic = 9,
}

/// Execution backend preference for tape-playback simulation.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VhsphysBackend {
    /// Use GPU acceleration when compiled with `gpu` and an adapter is available; fall back to CPU.
    Auto = 0,
    /// Always run tape-playback simulation on CPU.
    Cpu = 1,
    /// Require GPU acceleration and fail if unavailable or built without `gpu`.
    Gpu = 2,
}

enum BuiltParams {
    Ntsc(Box<ntsc::pipeline::Params>),
    Pal(Box<pal::pipeline::Params>),
}

enum BuiltGenerations {
    Ntsc(Vec<ntsc::pipeline::Params>),
    Pal(Vec<pal::pipeline::Params>),
}

enum SessionInner {
    Ntsc(Box<ntsc::pipeline::Session>),
    Pal(Box<pal::pipeline::Session>),
}

enum ChainInner {
    Ntsc(Box<ntsc::pipeline::Chain>),
    Pal(Box<pal::pipeline::Chain>),
}

enum AudioInner {
    Ntsc(Box<ntsc::audio::AudioProcessor>),
    Pal(Box<pal::audio::AudioProcessor>),
}

/// Opaque handle wrapping a single-generation `vhsphys-core` streaming [`Session`](ntsc::pipeline::Session).
///
/// # Thread safety
/// Not safe for concurrent calls on the same handle; synchronize per instance or use one handle
/// per worker thread.
pub struct VhsphysSession {
    inner: SessionInner,
    active_w: usize,
    active_h: usize,
    active_backend: VhsphysBackend,
    last_error: Option<CString>,
}

/// Opaque handle wrapping a multi-generation `vhsphys-core` dubbing [`Chain`](ntsc::pipeline::Chain).
///
/// # Thread safety
/// Not safe for concurrent calls on the same handle; synchronize per instance or use one handle
/// per worker thread.
pub struct VhsphysChain {
    inner: ChainInner,
    active_w: usize,
    active_h: usize,
    generations: usize,
    active_backend: VhsphysBackend,
    last_error: Option<CString>,
}

/// Opaque handle wrapping a `vhsphys-core` [`AudioProcessor`](ntsc::audio::AudioProcessor).
///
/// # Thread safety
/// Not safe for concurrent calls on the same handle; synchronize per instance or use one handle
/// per worker thread.
pub struct VhsphysAudio {
    inner: AudioInner,
    channels: usize,
    last_error: Option<CString>,
}

impl SessionInner {
    fn push(&mut self, frame: &Frame) {
        match self {
            Self::Ntsc(s) => s.push(frame),
            Self::Pal(s) => s.push(frame),
        }
    }

    fn ready(&self) -> i64 {
        match self {
            Self::Ntsc(s) => s.ready(),
            Self::Pal(s) => s.ready(),
        }
    }

    fn try_process(&mut self, max_frames: usize) -> Result<Vec<Frame>, String> {
        match self {
            Self::Ntsc(s) => s.try_process(max_frames),
            Self::Pal(s) => s.try_process(max_frames),
        }
    }

    fn finish(&mut self) {
        match self {
            Self::Ntsc(s) => s.finish(),
            Self::Pal(s) => s.finish(),
        }
    }
}

impl ChainInner {
    fn push(&mut self, frame: &Frame) {
        match self {
            Self::Ntsc(c) => c.push(frame),
            Self::Pal(c) => c.push(frame),
        }
    }

    fn ready(&self) -> i64 {
        match self {
            Self::Ntsc(c) => c.ready(),
            Self::Pal(c) => c.ready(),
        }
    }

    fn try_process(&mut self, max_frames: usize) -> Result<Vec<Frame>, String> {
        match self {
            Self::Ntsc(c) => c.try_process(max_frames),
            Self::Pal(c) => c.try_process(max_frames),
        }
    }

    fn try_finish(&mut self) -> Result<(), String> {
        match self {
            Self::Ntsc(c) => c.try_finish(),
            Self::Pal(c) => c.try_finish(),
        }
    }
}

impl AudioInner {
    fn latency(&self) -> usize {
        match self {
            Self::Ntsc(a) => a.latency(),
            Self::Pal(a) => a.latency(),
        }
    }

    fn process(&mut self, interleaved: &[f32], start: i64) -> Vec<f32> {
        match self {
            Self::Ntsc(a) => a.process(interleaved, start),
            Self::Pal(a) => a.process(interleaved, start),
        }
    }
}

fn to_c_string(msg: &str) -> CString {
    CString::new(msg).unwrap_or_else(|_| {
        let sanitized = msg.replace('\0', " ");
        CString::new(sanitized).unwrap_or_else(|_| FALLBACK_ERR_CSTR.to_owned())
    })
}

fn set_last_error(slot: &mut Option<CString>, msg: &str) {
    *slot = Some(to_c_string(msg));
}

fn last_error_ptr(slot: &Option<CString>) -> *const c_char {
    slot.as_ref().map_or(ptr::null(), |s| s.as_ptr())
}

/// # Safety
/// If `out_err` is non-null, it must be valid for writes and aligned for `*mut c_char`.
unsafe fn clear_out_err(out_err: *mut *mut c_char) {
    if !out_err.is_null() {
        // SAFETY: Caller guarantees `out_err` is valid for writes when non-null.
        unsafe {
            *out_err = ptr::null_mut();
        }
    }
}

/// # Safety
/// If `out_err` is non-null, it must be valid for writes and aligned for `*mut c_char`.
unsafe fn write_out_err(out_err: *mut *mut c_char, msg: &str) {
    if !out_err.is_null() {
        let raw = to_c_string(msg).into_raw();
        // SAFETY: Caller guarantees `out_err` is valid for writes when non-null.
        unsafe {
            *out_err = raw;
        }
    }
}

fn parse_backend(code: c_int) -> Result<VhsphysBackend, String> {
    match code {
        0 => Ok(VhsphysBackend::Auto),
        1 => Ok(VhsphysBackend::Cpu),
        2 => Ok(VhsphysBackend::Gpu),
        _ => Err(format!("invalid backend code {code} (expected 0=auto, 1=cpu, 2=gpu)")),
    }
}

/// # Safety
/// - If `preset` is non-null, it must point to a valid NUL-terminated C string.
/// - If `toml_len > 0`, `toml_ptr` must be valid for reads of `toml_len` bytes.
unsafe fn parse_config_inputs(
    preset: *const c_char,
    toml_ptr: *const c_char,
    toml_len: usize,
) -> Result<(Option<String>, String), String> {
    let preset_opt = if preset.is_null() {
        None
    } else {
        // SAFETY: Caller guarantees `preset` points to a valid NUL-terminated string.
        let cstr = unsafe { CStr::from_ptr(preset) };
        let s = cstr.to_str().map_err(|e| format!("preset is not valid UTF-8: {e}"))?;
        Some(s.to_owned())
    };

    let toml_str = if toml_len == 0 {
        String::new()
    } else if toml_ptr.is_null() {
        return Err("toml_ptr is null with non-zero toml_len".to_owned());
    } else if toml_len > isize::MAX as usize {
        return Err(format!("toml_len {toml_len} exceeds addressable slice limit"));
    } else {
        // SAFETY: Caller guarantees `toml_ptr` is valid for reads of `toml_len` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(toml_ptr.cast::<u8>(), toml_len) };
        std::str::from_utf8(bytes)
            .map_err(|e| format!("toml config is not valid UTF-8: {e}"))?
            .to_owned()
    };

    Ok((preset_opt, toml_str))
}

fn is_pal_engine_error(msg: &str) -> bool {
    msg.contains("625-line engine")
}

fn build_params(preset: Option<&str>, toml_text: &str) -> Result<BuiltParams, String> {
    match ntsc::config::build(preset, toml_text, DEFAULT_SEED) {
        Ok(p) => Ok(BuiltParams::Ntsc(Box::new(p))),
        Err(e) if is_pal_engine_error(&e) => {
            pal::config::build(preset, toml_text, DEFAULT_SEED).map(|p| BuiltParams::Pal(Box::new(p)))
        }
        Err(e) => Err(e),
    }
}

fn build_generations(
    preset: Option<&str>,
    toml_text: &str,
    generations: usize,
) -> Result<BuiltGenerations, String> {
    match ntsc::config::generation_params(preset, toml_text, DEFAULT_SEED, generations) {
        Ok(gens) => Ok(BuiltGenerations::Ntsc(gens)),
        Err(e) if is_pal_engine_error(&e) => {
            pal::config::generation_params(preset, toml_text, DEFAULT_SEED, generations)
                .map(BuiltGenerations::Pal)
        }
        Err(e) => Err(e),
    }
}

#[cfg(feature = "gpu")]
fn acquire_shared_gpu() -> Result<Arc<Gpu>, String> {
    static SHARED_GPU: Mutex<Option<Weak<Gpu>>> = Mutex::new(None);
    let mut guard = SHARED_GPU.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = guard.as_ref().and_then(Weak::upgrade) {
        return Ok(existing);
    }
    let gpu = Arc::new(Gpu::new().map_err(|e| e.to_string())?);
    *guard = Some(Arc::downgrade(&gpu));
    Ok(gpu)
}

macro_rules! configure_session_impl {
    ($fn_name:ident, $core:ident, $accel_ctor:ident) => {
        fn $fn_name(
            session: &mut $core::pipeline::Session,
            backend: VhsphysBackend,
        ) -> Result<VhsphysBackend, String> {
            match backend {
                VhsphysBackend::Cpu => {
                    session.set_backend($core::pipeline::ComputeBackend::Cpu);
                    Ok(VhsphysBackend::Cpu)
                }
                VhsphysBackend::Auto => {
                    #[cfg(feature = "gpu")]
                    {
                        if let Ok(gpu) = acquire_shared_gpu() {
                            if let Ok(accel) =
                                GpuPlaybackAccel::$accel_ctor(gpu, &session.params)
                            {
                                session.set_playback_accel(Some(Box::new(accel)));
                                session.set_backend($core::pipeline::ComputeBackend::Auto);
                                return Ok(VhsphysBackend::Gpu);
                            }
                        }
                    }
                    session.set_backend($core::pipeline::ComputeBackend::Cpu);
                    Ok(VhsphysBackend::Cpu)
                }
                VhsphysBackend::Gpu => {
                    #[cfg(feature = "gpu")]
                    {
                        let gpu = acquire_shared_gpu()?;
                        let accel = GpuPlaybackAccel::$accel_ctor(gpu, &session.params)
                            .map_err(|e| e.to_string())?;
                        session.set_playback_accel(Some(Box::new(accel)));
                        session.set_backend($core::pipeline::ComputeBackend::Gpu);
                        Ok(VhsphysBackend::Gpu)
                    }
                    #[cfg(not(feature = "gpu"))]
                    {
                        Err("GPU backend requested, but vhsphys-ffi was built without the `gpu` feature".to_owned())
                    }
                }
            }
        }
    };
}

configure_session_impl!(configure_ntsc_session, ntsc, from_ntsc_params);
configure_session_impl!(configure_pal_session, pal, from_pal_params);

macro_rules! configure_chain_impl {
    ($fn_name:ident, $core:ident, $factory_fn:ident) => {
        fn $fn_name(
            chain: &mut $core::pipeline::Chain,
            backend: VhsphysBackend,
        ) -> Result<VhsphysBackend, String> {
            match backend {
                VhsphysBackend::Cpu => {
                    chain.set_backend($core::pipeline::ComputeBackend::Cpu);
                    Ok(VhsphysBackend::Cpu)
                }
                VhsphysBackend::Auto => {
                    #[cfg(feature = "gpu")]
                    {
                        if let Ok(gpu) = acquire_shared_gpu() {
                            if chain
                                .set_playback_accel(GpuPlaybackAccel::$factory_fn(gpu))
                                .is_ok()
                            {
                                chain.set_backend($core::pipeline::ComputeBackend::Auto);
                                return Ok(VhsphysBackend::Gpu);
                            }
                            for stage in chain.stages_mut() {
                                stage.set_playback_accel(None);
                            }
                        }
                    }
                    chain.set_backend($core::pipeline::ComputeBackend::Cpu);
                    Ok(VhsphysBackend::Cpu)
                }
                VhsphysBackend::Gpu => {
                    #[cfg(feature = "gpu")]
                    {
                        let gpu = acquire_shared_gpu()?;
                        chain.set_playback_accel(GpuPlaybackAccel::$factory_fn(gpu))?;
                        chain.set_backend($core::pipeline::ComputeBackend::Gpu);
                        Ok(VhsphysBackend::Gpu)
                    }
                    #[cfg(not(feature = "gpu"))]
                    {
                        Err("GPU backend requested, but vhsphys-ffi was built without the `gpu` feature".to_owned())
                    }
                }
            }
        }
    };
}

configure_chain_impl!(configure_ntsc_chain, ntsc, ntsc_factory);
configure_chain_impl!(configure_pal_chain, pal, pal_factory);

/// # Safety
/// If `rgb_ptr` is non-null and dimensions/stride validate, it must be valid for reads covering
/// `(expected_h - 1) * effective_stride + expected_w * 3` bytes.
unsafe fn read_rgb8_frame(
    width: u32,
    height: u32,
    expected_w: usize,
    expected_h: usize,
    rgb_ptr: *const u8,
    stride: usize,
) -> Result<Frame, (VhsphysStatus, String)> {
    if rgb_ptr.is_null() {
        return Err((VhsphysStatus::NullPointer, "rgb_ptr is null".to_owned()));
    }
    if width as usize != expected_w || height as usize != expected_h {
        return Err((
            VhsphysStatus::DimensionMismatch,
            format!(
                "frame dimensions must be {expected_w}x{expected_h}, got {width}x{height}"
            ),
        ));
    }
    let row_bytes = expected_w * 3;
    let effective_stride = if stride == 0 { row_bytes } else { stride };
    if effective_stride < row_bytes {
        return Err((
            VhsphysStatus::BufferTooSmall,
            format!(
                "stride ({effective_stride}) is smaller than row byte width ({row_bytes})"
            ),
        ));
    }
    let total_bytes = effective_stride
        .checked_mul(expected_h - 1)
        .and_then(|n| n.checked_add(row_bytes))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| {
            (
                VhsphysStatus::InvalidArgument,
                "stride causes byte-size overflow".to_owned(),
            )
        })?;

    // SAFETY: Caller guarantees `rgb_ptr` is valid for reads of `total_bytes` bytes.
    let src = unsafe { std::slice::from_raw_parts(rgb_ptr, total_bytes) };
    let mut frame = Frame::new(expected_w, expected_h);
    if effective_stride == row_bytes {
        frame.rgb.copy_from_slice(src);
    } else {
        for (row_idx, dst_row) in frame.rgb.chunks_exact_mut(row_bytes).enumerate() {
            let off = row_idx * effective_stride;
            dst_row.copy_from_slice(&src[off..off + row_bytes]);
        }
    }
    Ok(frame)
}

/// # Safety
/// - `out_frames_count` must be non-null, aligned, and valid for writes.
/// - When `max_frames > 0`, `out_rgb_ptr` must be non-null and valid for writes of at least
///   `max_frames * expected_frame_bytes` bytes.
unsafe fn process_into_rgb8(
    max_frames: usize,
    expected_frame_bytes: usize,
    out_rgb_ptr: *mut u8,
    out_frames_count: *mut usize,
    produce: impl FnOnce(usize) -> Result<Vec<Frame>, String>,
) -> Result<(), (VhsphysStatus, String)> {
    if out_frames_count.is_null() {
        return Err((
            VhsphysStatus::NullPointer,
            "out_frames_count is null".to_owned(),
        ));
    }
    // SAFETY: Checked non-null above; caller guarantees alignment and write validity.
    unsafe {
        *out_frames_count = 0;
    }
    if max_frames == 0 {
        return Ok(());
    }
    if out_rgb_ptr.is_null() {
        return Err((VhsphysStatus::NullPointer, "out_rgb_ptr is null".to_owned()));
    }
    let max_bytes = max_frames
        .checked_mul(expected_frame_bytes)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| {
            (
                VhsphysStatus::InvalidArgument,
                "max_frames causes output buffer size overflow".to_owned(),
            )
        })?;
    let _ = max_bytes;

    let frames = produce(max_frames).map_err(|e| (VhsphysStatus::Processing, e))?;
    let count = frames.len();
    if count > max_frames {
        return Err((
            VhsphysStatus::Processing,
            format!("produced {count} frames exceeding max_frames ({max_frames})"),
        ));
    }
    if count > 0 {
        let total_out_bytes = count * expected_frame_bytes;
        // SAFETY: `count <= max_frames` and caller guarantees `out_rgb_ptr` has capacity for
        // `max_frames * expected_frame_bytes` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(out_rgb_ptr, total_out_bytes) };
        for (idx, frame) in frames.iter().enumerate() {
            if frame.rgb.len() != expected_frame_bytes {
                return Err((
                    VhsphysStatus::Processing,
                    format!(
                        "internal frame size mismatch: expected {expected_frame_bytes} bytes, got {}",
                        frame.rgb.len()
                    ),
                ));
            }
            let off = idx * expected_frame_bytes;
            dst[off..off + expected_frame_bytes].copy_from_slice(&frame.rgb);
        }
    }
    // SAFETY: Checked non-null above; caller guarantees alignment and write validity.
    unsafe {
        *out_frames_count = count;
    }
    Ok(())
}

// ------------------------------------------------------------------ Utility FFI

/// Frees a NUL-terminated error string previously returned via `out_err`.
///
/// # Safety
/// `s` must either be null or a pointer previously written to `out_err` by this library and not yet
/// freed.
#[no_mangle]
pub unsafe extern "C" fn vhsphys_string_free(s: *mut c_char) {
    if !s.is_null() {
        // SAFETY: Caller guarantees `s` came from `CString::into_raw` in this library.
        let _ = unsafe { CString::from_raw(s) };
    }
}

/// Returns a static NUL-terminated human-readable message for a [`VhsphysStatus`] code.
#[no_mangle]
pub extern "C" fn vhsphys_status_message(status: c_int) -> *const c_char {
    let msg: &'static CStr = match status {
        0 => c"ok",
        1 => c"null pointer",
        2 => c"invalid UTF-8",
        3 => c"invalid argument",
        4 => c"configuration error",
        5 => c"frame dimensions do not match active picture size",
        6 => c"buffer or stride too small",
        7 => c"requested compute backend unavailable",
        8 => c"processing error",
        9 => c"internal panic",
        _ => c"unknown status",
    };
    msg.as_ptr()
}

/// Returns `1` if built with the `gpu` feature and a GPU adapter can be initialized, or `0`
/// otherwise.
#[no_mangle]
pub extern "C" fn vhsphys_gpu_available() -> i32 {
    #[cfg(feature = "gpu")]
    {
        catch_unwind(AssertUnwindSafe(|| i32::from(acquire_shared_gpu().is_ok()))).unwrap_or(0)
    }
    #[cfg(not(feature = "gpu"))]
    {
        0
    }
}

// ------------------------------------------------------------------ Session FFI

/// Creates a streaming VHS simulation session anchored at absolute timeline frame `start_frame`.
///
/// # Safety
/// - If `preset` is non-null, it must point to a valid NUL-terminated UTF-8 C string.
/// - If `toml_len > 0`, `toml_ptr` must be valid for reads of `toml_len` bytes.
/// - If `out_err` is non-null, it must be valid for writes and aligned for `*mut c_char`.
#[no_mangle]
pub unsafe extern "C" fn vhsphys_session_create(
    preset: *const c_char,
    toml_ptr: *const c_char,
    toml_len: usize,
    start_frame: i64,
    backend: c_int,
    out_err: *mut *mut c_char,
) -> *mut VhsphysSession {
    // SAFETY: Caller guarantees `out_err` is valid for writes if non-null.
    unsafe { clear_out_err(out_err) };
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<VhsphysSession, String> {
        let backend_pref = parse_backend(backend)?;
        // SAFETY: Caller guarantees `preset` and `toml_ptr`/`toml_len` satisfy pointer preconditions.
        let (preset_opt, toml_text) = unsafe { parse_config_inputs(preset, toml_ptr, toml_len)? };
        match build_params(preset_opt.as_deref(), &toml_text)? {
            BuiltParams::Ntsc(p) => {
                let mut session = ntsc::pipeline::Session::with_start(*p, start_frame);
                let active_backend = configure_ntsc_session(&mut session, backend_pref)?;
                Ok(VhsphysSession {
                    inner: SessionInner::Ntsc(Box::new(session)),
                    active_w: ntsc::consts::ACTIVE_W,
                    active_h: ntsc::consts::ACTIVE_H,
                    active_backend,
                    last_error: None,
                })
            }
            BuiltParams::Pal(p) => {
                let mut session = pal::pipeline::Session::with_start(*p, start_frame);
                let active_backend = configure_pal_session(&mut session, backend_pref)?;
                Ok(VhsphysSession {
                    inner: SessionInner::Pal(Box::new(session)),
                    active_w: pal::consts::ACTIVE_W,
                    active_h: pal::consts::ACTIVE_H,
                    active_backend,
                    last_error: None,
                })
            }
        }
    }));

    match res {
        Ok(Ok(session)) => Box::into_raw(Box::new(session)),
        Ok(Err(msg)) => {
            // SAFETY: Caller guarantees `out_err` is valid for writes if non-null.
            unsafe { write_out_err(out_err, &msg) };
            ptr::null_mut()
        }
        Err(_) => {
            // SAFETY: Caller guarantees `out_err` is valid for writes if non-null.
            unsafe { write_out_err(out_err, "internal panic during vhsphys_session_create") };
            ptr::null_mut()
        }
    }
}

/// Pushes one `ACTIVE_W x ACTIVE_H` RGB8 input frame into the session.
///
/// `stride` is the row byte stride; pass `0` for tightly packed `width * 3` bytes.
///
/// # Safety
/// - `handle` must be null or a valid, exclusively borrowed pointer returned by
///   [`vhsphys_session_create`].
/// - `rgb_ptr` must be valid for reads covering the input image buffer.
#[no_mangle]
pub unsafe extern "C" fn vhsphys_session_push_rgb8(
    handle: *mut VhsphysSession,
    width: u32,
    height: u32,
    rgb_ptr: *const u8,
    stride: usize,
) -> VhsphysStatus {
    if handle.is_null() {
        return VhsphysStatus::NullPointer;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently accessed.
    let session = unsafe { &mut *handle };
    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `rgb_ptr` is valid for reads covering the frame buffer.
        let frame = unsafe {
            read_rgb8_frame(
                width,
                height,
                session.active_w,
                session.active_h,
                rgb_ptr,
                stride,
            )?
        };
        session.inner.push(&frame);
        Ok::<(), (VhsphysStatus, String)>(())
    }));

    match res {
        Ok(Ok(())) => {
            session.last_error = None;
            VhsphysStatus::Ok
        }
        Ok(Err((code, msg))) => {
            set_last_error(&mut session.last_error, &msg);
            code
        }
        Err(_) => {
            set_last_error(&mut session.last_error, "internal panic during push_rgb8");
            VhsphysStatus::Panic
        }
    }
}

/// Returns the number of output frames currently ready, or `-1` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_session_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_session_ready(handle: *const VhsphysSession) -> i64 {
    if handle.is_null() {
        return -1;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    let session = unsafe { &*handle };
    catch_unwind(AssertUnwindSafe(|| session.inner.ready())).unwrap_or(-1)
}

/// Processes up to `max_frames` ready output frames into `out_rgb_ptr` as packed RGB8.
///
/// # Safety
/// - `handle` must be null or a valid, exclusively borrowed pointer returned by
///   [`vhsphys_session_create`].
/// - `out_frames_count` must be non-null and valid for writes.
/// - If `max_frames > 0`, `out_rgb_ptr` must be valid for writes of at least
///   `max_frames * vhsphys_session_frame_bytes(handle)` bytes.
#[no_mangle]
pub unsafe extern "C" fn vhsphys_session_process_rgb8(
    handle: *mut VhsphysSession,
    max_frames: usize,
    out_rgb_ptr: *mut u8,
    out_frames_count: *mut usize,
) -> VhsphysStatus {
    if handle.is_null() {
        return VhsphysStatus::NullPointer;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently accessed.
    let session = unsafe { &mut *handle };
    let frame_bytes = session.active_w * session.active_h * 3;
    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `out_rgb_ptr` and `out_frames_count` satisfy buffer preconditions.
        unsafe {
            process_into_rgb8(
                max_frames,
                frame_bytes,
                out_rgb_ptr,
                out_frames_count,
                |n| session.inner.try_process(n),
            )
        }
    }));

    match res {
        Ok(Ok(())) => {
            session.last_error = None;
            VhsphysStatus::Ok
        }
        Ok(Err((code, msg))) => {
            set_last_error(&mut session.last_error, &msg);
            code
        }
        Err(_) => {
            set_last_error(&mut session.last_error, "internal panic during process_rgb8");
            VhsphysStatus::Panic
        }
    }
}

/// Signals end-of-stream on the session so the remaining lookahead tail becomes ready.
///
/// # Safety
/// `handle` must be null or a valid, exclusively borrowed pointer returned by
/// [`vhsphys_session_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_session_finish(handle: *mut VhsphysSession) -> VhsphysStatus {
    if handle.is_null() {
        return VhsphysStatus::NullPointer;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently accessed.
    let session = unsafe { &mut *handle };
    match catch_unwind(AssertUnwindSafe(|| session.inner.finish())) {
        Ok(()) => {
            session.last_error = None;
            VhsphysStatus::Ok
        }
        Err(_) => {
            set_last_error(&mut session.last_error, "internal panic during finish");
            VhsphysStatus::Panic
        }
    }
}

/// Destroys a [`VhsphysSession`] handle. Passing null is a safe no-op.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_session_create`] that has not
/// already been destroyed.
#[no_mangle]
pub unsafe extern "C" fn vhsphys_session_destroy(handle: *mut VhsphysSession) {
    if !handle.is_null() {
        // SAFETY: Caller guarantees ownership transfer from `Box::into_raw` once.
        let _ = unsafe { Box::from_raw(handle) };
    }
}

/// Returns the expected active picture width in pixels, or `0` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_session_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_session_width(handle: *const VhsphysSession) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    unsafe { (*handle).active_w as u32 }
}

/// Returns the expected active picture height in pixels, or `0` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_session_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_session_height(handle: *const VhsphysSession) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    unsafe { (*handle).active_h as u32 }
}

/// Returns the tightly packed RGB8 frame byte size (`width * height * 3`), or `0` if `handle` is
/// null.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_session_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_session_frame_bytes(handle: *const VhsphysSession) -> usize {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    let session = unsafe { &*handle };
    session.active_w * session.active_h * 3
}

/// Returns the active execution backend selected for this session.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_session_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_session_active_backend(
    handle: *const VhsphysSession,
) -> VhsphysBackend {
    if handle.is_null() {
        return VhsphysBackend::Cpu;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    unsafe { (*handle).active_backend }
}

/// Returns the last error string recorded on `handle`, or null if none occurred.
///
/// The returned pointer remains valid until the next call on `handle` or `vhsphys_session_destroy`.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_session_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_session_last_error(
    handle: *const VhsphysSession,
) -> *const c_char {
    if handle.is_null() {
        return ptr::null();
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    last_error_ptr(&unsafe { &*handle }.last_error)
}

// ------------------------------------------------------------------ Chain FFI

/// Creates a multi-generation dubbing chain (`Chain::with_start`) with `generations` decks.
///
/// # Safety
/// - If `preset` is non-null, it must point to a valid NUL-terminated UTF-8 C string.
/// - If `toml_len > 0`, `toml_ptr` must be valid for reads of `toml_len` bytes.
/// - If `out_err` is non-null, it must be valid for writes and aligned for `*mut c_char`.
#[no_mangle]
pub unsafe extern "C" fn vhsphys_chain_create(
    preset: *const c_char,
    toml_ptr: *const c_char,
    toml_len: usize,
    generations: usize,
    start_frame: i64,
    backend: c_int,
    out_err: *mut *mut c_char,
) -> *mut VhsphysChain {
    // SAFETY: Caller guarantees `out_err` is valid for writes if non-null.
    unsafe { clear_out_err(out_err) };
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<VhsphysChain, String> {
        let backend_pref = parse_backend(backend)?;
        // SAFETY: Caller guarantees `preset` and `toml_ptr`/`toml_len` satisfy pointer preconditions.
        let (preset_opt, toml_text) = unsafe { parse_config_inputs(preset, toml_ptr, toml_len)? };
        match build_generations(preset_opt.as_deref(), &toml_text, generations)? {
            BuiltGenerations::Ntsc(stages) => {
                let mut chain = ntsc::pipeline::Chain::with_start(stages, start_frame);
                let active_backend = configure_ntsc_chain(&mut chain, backend_pref)?;
                Ok(VhsphysChain {
                    inner: ChainInner::Ntsc(Box::new(chain)),
                    active_w: ntsc::consts::ACTIVE_W,
                    active_h: ntsc::consts::ACTIVE_H,
                    generations,
                    active_backend,
                    last_error: None,
                })
            }
            BuiltGenerations::Pal(stages) => {
                let mut chain = pal::pipeline::Chain::with_start(stages, start_frame);
                let active_backend = configure_pal_chain(&mut chain, backend_pref)?;
                Ok(VhsphysChain {
                    inner: ChainInner::Pal(Box::new(chain)),
                    active_w: pal::consts::ACTIVE_W,
                    active_h: pal::consts::ACTIVE_H,
                    generations,
                    active_backend,
                    last_error: None,
                })
            }
        }
    }));

    match res {
        Ok(Ok(chain)) => Box::into_raw(Box::new(chain)),
        Ok(Err(msg)) => {
            // SAFETY: Caller guarantees `out_err` is valid for writes if non-null.
            unsafe { write_out_err(out_err, &msg) };
            ptr::null_mut()
        }
        Err(_) => {
            // SAFETY: Caller guarantees `out_err` is valid for writes if non-null.
            unsafe { write_out_err(out_err, "internal panic during vhsphys_chain_create") };
            ptr::null_mut()
        }
    }
}

/// Pushes one `ACTIVE_W x ACTIVE_H` RGB8 input frame into the first generation of the chain.
///
/// # Safety
/// - `handle` must be null or a valid, exclusively borrowed pointer returned by
///   [`vhsphys_chain_create`].
/// - `rgb_ptr` must be valid for reads covering the input image buffer.
#[no_mangle]
pub unsafe extern "C" fn vhsphys_chain_push_rgb8(
    handle: *mut VhsphysChain,
    width: u32,
    height: u32,
    rgb_ptr: *const u8,
    stride: usize,
) -> VhsphysStatus {
    if handle.is_null() {
        return VhsphysStatus::NullPointer;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently accessed.
    let chain = unsafe { &mut *handle };
    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `rgb_ptr` is valid for reads covering the frame buffer.
        let frame = unsafe {
            read_rgb8_frame(
                width,
                height,
                chain.active_w,
                chain.active_h,
                rgb_ptr,
                stride,
            )?
        };
        chain.inner.push(&frame);
        Ok::<(), (VhsphysStatus, String)>(())
    }));

    match res {
        Ok(Ok(())) => {
            chain.last_error = None;
            VhsphysStatus::Ok
        }
        Ok(Err((code, msg))) => {
            set_last_error(&mut chain.last_error, &msg);
            code
        }
        Err(_) => {
            set_last_error(&mut chain.last_error, "internal panic during chain push_rgb8");
            VhsphysStatus::Panic
        }
    }
}

/// Returns the number of output frames currently ready from the final generation, or `-1` if
/// `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_chain_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_chain_ready(handle: *const VhsphysChain) -> i64 {
    if handle.is_null() {
        return -1;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    let chain = unsafe { &*handle };
    catch_unwind(AssertUnwindSafe(|| chain.inner.ready())).unwrap_or(-1)
}

/// Processes up to `max_frames` ready output frames from the chain into `out_rgb_ptr`.
///
/// # Safety
/// - `handle` must be null or a valid, exclusively borrowed pointer returned by
///   [`vhsphys_chain_create`].
/// - `out_frames_count` must be non-null and valid for writes.
/// - If `max_frames > 0`, `out_rgb_ptr` must be valid for writes of at least
///   `max_frames * vhsphys_chain_frame_bytes(handle)` bytes.
#[no_mangle]
pub unsafe extern "C" fn vhsphys_chain_process_rgb8(
    handle: *mut VhsphysChain,
    max_frames: usize,
    out_rgb_ptr: *mut u8,
    out_frames_count: *mut usize,
) -> VhsphysStatus {
    if handle.is_null() {
        return VhsphysStatus::NullPointer;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently accessed.
    let chain = unsafe { &mut *handle };
    let frame_bytes = chain.active_w * chain.active_h * 3;
    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `out_rgb_ptr` and `out_frames_count` satisfy buffer preconditions.
        unsafe {
            process_into_rgb8(
                max_frames,
                frame_bytes,
                out_rgb_ptr,
                out_frames_count,
                |n| chain.inner.try_process(n),
            )
        }
    }));

    match res {
        Ok(Ok(())) => {
            chain.last_error = None;
            VhsphysStatus::Ok
        }
        Ok(Err((code, msg))) => {
            set_last_error(&mut chain.last_error, &msg);
            code
        }
        Err(_) => {
            set_last_error(
                &mut chain.last_error,
                "internal panic during chain process_rgb8",
            );
            VhsphysStatus::Panic
        }
    }
}

/// Signals end-of-stream on the chain and drains earlier generations into the final stage.
///
/// # Safety
/// `handle` must be null or a valid, exclusively borrowed pointer returned by
/// [`vhsphys_chain_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_chain_finish(handle: *mut VhsphysChain) -> VhsphysStatus {
    if handle.is_null() {
        return VhsphysStatus::NullPointer;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently accessed.
    let chain = unsafe { &mut *handle };
    match catch_unwind(AssertUnwindSafe(|| chain.inner.try_finish())) {
        Ok(Ok(())) => {
            chain.last_error = None;
            VhsphysStatus::Ok
        }
        Ok(Err(msg)) => {
            set_last_error(&mut chain.last_error, &msg);
            VhsphysStatus::Processing
        }
        Err(_) => {
            set_last_error(&mut chain.last_error, "internal panic during chain finish");
            VhsphysStatus::Panic
        }
    }
}

/// Destroys a [`VhsphysChain`] handle. Passing null is a safe no-op.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_chain_create`] that has not
/// already been destroyed.
#[no_mangle]
pub unsafe extern "C" fn vhsphys_chain_destroy(handle: *mut VhsphysChain) {
    if !handle.is_null() {
        // SAFETY: Caller guarantees ownership transfer from `Box::into_raw` once.
        let _ = unsafe { Box::from_raw(handle) };
    }
}

/// Returns the expected active picture width in pixels, or `0` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_chain_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_chain_width(handle: *const VhsphysChain) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    unsafe { (*handle).active_w as u32 }
}

/// Returns the expected active picture height in pixels, or `0` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_chain_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_chain_height(handle: *const VhsphysChain) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    unsafe { (*handle).active_h as u32 }
}

/// Returns the tightly packed RGB8 frame byte size (`width * height * 3`), or `0` if `handle` is
/// null.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_chain_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_chain_frame_bytes(handle: *const VhsphysChain) -> usize {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    let chain = unsafe { &*handle };
    chain.active_w * chain.active_h * 3
}

/// Returns the number of generations configured in the chain, or `0` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_chain_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_chain_generations(handle: *const VhsphysChain) -> usize {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    unsafe { (*handle).generations }
}

/// Returns the active execution backend selected for this chain.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_chain_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_chain_active_backend(
    handle: *const VhsphysChain,
) -> VhsphysBackend {
    if handle.is_null() {
        return VhsphysBackend::Cpu;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    unsafe { (*handle).active_backend }
}

/// Returns the last error string recorded on `handle`, or null if none occurred.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_chain_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_chain_last_error(
    handle: *const VhsphysChain,
) -> *const c_char {
    if handle.is_null() {
        return ptr::null();
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    last_error_ptr(&unsafe { &*handle }.last_error)
}

// ------------------------------------------------------------------ Audio FFI

/// Creates a VHS audio processor (`audio::AudioProcessor::new`) at `sample_rate` Hz and `channels`
/// interleaved channels.
///
/// # Safety
/// - If `preset` is non-null, it must point to a valid NUL-terminated UTF-8 C string.
/// - If `toml_len > 0`, `toml_ptr` must be valid for reads of `toml_len` bytes.
/// - If `out_err` is non-null, it must be valid for writes and aligned for `*mut c_char`.
#[no_mangle]
pub unsafe extern "C" fn vhsphys_audio_create(
    preset: *const c_char,
    toml_ptr: *const c_char,
    toml_len: usize,
    sample_rate: f64,
    channels: usize,
    out_err: *mut *mut c_char,
) -> *mut VhsphysAudio {
    // SAFETY: Caller guarantees `out_err` is valid for writes if non-null.
    unsafe { clear_out_err(out_err) };
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<VhsphysAudio, String> {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return Err(format!("sample_rate must be finite and > 0, got {sample_rate}"));
        }
        if channels == 0 {
            return Err("channels must be at least 1".to_owned());
        }
        // SAFETY: Caller guarantees `preset` and `toml_ptr`/`toml_len` satisfy pointer preconditions.
        let (preset_opt, toml_text) = unsafe { parse_config_inputs(preset, toml_ptr, toml_len)? };
        let inner = match build_params(preset_opt.as_deref(), &toml_text)? {
            BuiltParams::Ntsc(p) => {
                AudioInner::Ntsc(Box::new(ntsc::audio::AudioProcessor::new(&p, sample_rate, channels)))
            }
            BuiltParams::Pal(p) => {
                AudioInner::Pal(Box::new(pal::audio::AudioProcessor::new(&p, sample_rate, channels)))
            }
        };
        Ok(VhsphysAudio {
            inner,
            channels,
            last_error: None,
        })
    }));

    match res {
        Ok(Ok(audio)) => Box::into_raw(Box::new(audio)),
        Ok(Err(msg)) => {
            // SAFETY: Caller guarantees `out_err` is valid for writes if non-null.
            unsafe { write_out_err(out_err, &msg) };
            ptr::null_mut()
        }
        Err(_) => {
            // SAFETY: Caller guarantees `out_err` is valid for writes if non-null.
            unsafe { write_out_err(out_err, "internal panic during vhsphys_audio_create") };
            ptr::null_mut()
        }
    }
}

/// Returns the processing latency in sample frames, or `0` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_audio_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_audio_latency(handle: *const VhsphysAudio) -> usize {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    let audio = unsafe { &*handle };
    catch_unwind(AssertUnwindSafe(|| audio.inner.latency())).unwrap_or(0)
}

/// Returns the channel count configured on `handle`, or `0` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_audio_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_audio_channels(handle: *const VhsphysAudio) -> usize {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    unsafe { (*handle).channels }
}

/// Processes `frame_count` interleaved `f32` audio frames starting at `start_sample`.
///
/// `in_interleaved` and `out_interleaved` may alias for in-place processing.
///
/// # Safety
/// - `handle` must be null or a valid, exclusively borrowed pointer returned by
///   [`vhsphys_audio_create`].
/// - If `frame_count > 0`, both `in_interleaved` and `out_interleaved` must be valid for
///   `frame_count * vhsphys_audio_channels(handle)` `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn vhsphys_audio_process_f32(
    handle: *mut VhsphysAudio,
    in_interleaved: *const f32,
    frame_count: usize,
    start_sample: i64,
    out_interleaved: *mut f32,
) -> VhsphysStatus {
    if handle.is_null() {
        return VhsphysStatus::NullPointer;
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently accessed.
    let audio = unsafe { &mut *handle };
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<(), (VhsphysStatus, String)> {
        if frame_count == 0 {
            return Ok(());
        }
        if in_interleaved.is_null() || out_interleaved.is_null() {
            return Err((
                VhsphysStatus::NullPointer,
                "in_interleaved or out_interleaved is null".to_owned(),
            ));
        }
        let sample_count = frame_count
            .checked_mul(audio.channels)
            .filter(|&n| n.checked_mul(std::mem::size_of::<f32>()).is_some_and(|b| b <= isize::MAX as usize))
            .ok_or_else(|| {
                (
                    VhsphysStatus::InvalidArgument,
                    "audio buffer size overflow".to_owned(),
                )
            })?;

        // Copy input first so `in_interleaved` and `out_interleaved` never coexist as Rust borrows,
        // allowing safe in-place processing when callers pass the same pointer.
        // SAFETY: Caller guarantees `in_interleaved` is valid for `sample_count` floats.
        let input_copy = unsafe { std::slice::from_raw_parts(in_interleaved, sample_count) }.to_vec();
        let processed = audio.inner.process(&input_copy, start_sample);
        if processed.len() != sample_count {
            return Err((
                VhsphysStatus::Processing,
                format!(
                    "audio output length mismatch: expected {sample_count}, got {}",
                    processed.len()
                ),
            ));
        }
        // SAFETY: Caller guarantees `out_interleaved` is valid for writes of `sample_count` floats.
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out_interleaved, sample_count) };
        out_slice.copy_from_slice(&processed);
        Ok(())
    }));

    match res {
        Ok(Ok(())) => {
            audio.last_error = None;
            VhsphysStatus::Ok
        }
        Ok(Err((code, msg))) => {
            set_last_error(&mut audio.last_error, &msg);
            code
        }
        Err(_) => {
            set_last_error(&mut audio.last_error, "internal panic during audio_process_f32");
            VhsphysStatus::Panic
        }
    }
}

/// Returns the last error string recorded on `handle`, or null if none occurred.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_audio_create`].
#[no_mangle]
pub unsafe extern "C" fn vhsphys_audio_last_error(handle: *const VhsphysAudio) -> *const c_char {
    if handle.is_null() {
        return ptr::null();
    }
    // SAFETY: Caller guarantees `handle` is valid and not concurrently mutated.
    last_error_ptr(&unsafe { &*handle }.last_error)
}

/// Destroys a [`VhsphysAudio`] handle. Passing null is a safe no-op.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`vhsphys_audio_create`] that has not
/// already been destroyed.
#[no_mangle]
pub unsafe extern "C" fn vhsphys_audio_destroy(handle: *mut VhsphysAudio) {
    if !handle.is_null() {
        // SAFETY: Caller guarantees ownership transfer from `Box::into_raw` once.
        let _ = unsafe { Box::from_raw(handle) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn take_c_err(err: *mut c_char) -> String {
        assert!(!err.is_null(), "expected non-null error string");
        // SAFETY: `err` was allocated by `vhsphys_*_create`.
        let msg = unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned();
        // SAFETY: `err` came from `CString::into_raw` in this crate.
        unsafe { vhsphys_string_free(err) };
        msg
    }

    fn drain_session(handle: *mut VhsphysSession, frames: &[Frame], stride: usize) -> Vec<u8> {
        // SAFETY: `handle` is valid for this test.
        let frame_bytes = unsafe { vhsphys_session_frame_bytes(handle) };
        // SAFETY: `handle` is valid for this test.
        let w = unsafe { vhsphys_session_width(handle) };
        // SAFETY: `handle` is valid for this test.
        let h = unsafe { vhsphys_session_height(handle) };
        let mut out = Vec::new();
        let mut batch = vec![0u8; 4 * frame_bytes];

        for frame in frames {
            let push_buf = if stride == 0 {
                frame.rgb.clone()
            } else {
                let row_bytes = w as usize * 3;
                let mut padded = vec![0xAAu8; (h as usize - 1) * stride + row_bytes];
                for (r, src) in frame.rgb.chunks_exact(row_bytes).enumerate() {
                    let off = r * stride;
                    padded[off..off + row_bytes].copy_from_slice(src);
                }
                padded
            };
            // SAFETY: `handle` and `push_buf` are valid for the frame's dimensions/stride.
            let st = unsafe {
                vhsphys_session_push_rgb8(handle, w, h, push_buf.as_ptr(), stride)
            };
            assert_eq!(st, VhsphysStatus::Ok);
            // SAFETY: `handle` is valid.
            while unsafe { vhsphys_session_ready(handle) } > 0 {
                let mut count = 0usize;
                // SAFETY: `batch` holds up to 4 frames and `count` is valid for writes.
                let st = unsafe {
                    vhsphys_session_process_rgb8(handle, 4, batch.as_mut_ptr(), &mut count)
                };
                assert_eq!(st, VhsphysStatus::Ok);
                out.extend_from_slice(&batch[..count * frame_bytes]);
            }
        }

        // SAFETY: `handle` is valid.
        assert_eq!(unsafe { vhsphys_session_finish(handle) }, VhsphysStatus::Ok);
        // SAFETY: `handle` is valid.
        while unsafe { vhsphys_session_ready(handle) } > 0 {
            let mut count = 0usize;
            // SAFETY: `batch` holds up to 4 frames and `count` is valid for writes.
            let st = unsafe {
                vhsphys_session_process_rgb8(handle, 4, batch.as_mut_ptr(), &mut count)
            };
            assert_eq!(st, VhsphysStatus::Ok);
            out.extend_from_slice(&batch[..count * frame_bytes]);
        }
        out
    }

    #[test]
    fn null_safety_and_error_strings_across_entry_points() {
        // SAFETY: Null pointers are explicitly guarded by all FFI entry points.
        unsafe {
            vhsphys_string_free(ptr::null_mut());
            vhsphys_session_destroy(ptr::null_mut());
            vhsphys_chain_destroy(ptr::null_mut());
            vhsphys_audio_destroy(ptr::null_mut());

            assert_eq!(vhsphys_session_ready(ptr::null()), -1);
            assert_eq!(vhsphys_chain_ready(ptr::null()), -1);
            assert_eq!(vhsphys_session_width(ptr::null()), 0);
            assert_eq!(vhsphys_session_height(ptr::null()), 0);
            assert_eq!(vhsphys_session_frame_bytes(ptr::null()), 0);
            assert!(vhsphys_session_last_error(ptr::null()).is_null());
            assert_eq!(vhsphys_chain_width(ptr::null()), 0);
            assert_eq!(vhsphys_chain_height(ptr::null()), 0);
            assert_eq!(vhsphys_chain_frame_bytes(ptr::null()), 0);
            assert_eq!(vhsphys_chain_generations(ptr::null()), 0);
            assert!(vhsphys_chain_last_error(ptr::null()).is_null());
            assert_eq!(vhsphys_audio_latency(ptr::null()), 0);
            assert_eq!(vhsphys_audio_channels(ptr::null()), 0);
            assert!(vhsphys_audio_last_error(ptr::null()).is_null());

            assert_eq!(
                vhsphys_session_push_rgb8(ptr::null_mut(), 754, 480, ptr::null(), 0),
                VhsphysStatus::NullPointer
            );
            let mut count = 99usize;
            assert_eq!(
                vhsphys_session_process_rgb8(ptr::null_mut(), 1, ptr::null_mut(), &mut count),
                VhsphysStatus::NullPointer
            );
            assert_eq!(vhsphys_session_finish(ptr::null_mut()), VhsphysStatus::NullPointer);

            assert_eq!(
                vhsphys_chain_push_rgb8(ptr::null_mut(), 754, 480, ptr::null(), 0),
                VhsphysStatus::NullPointer
            );
            assert_eq!(
                vhsphys_chain_process_rgb8(ptr::null_mut(), 1, ptr::null_mut(), &mut count),
                VhsphysStatus::NullPointer
            );
            assert_eq!(vhsphys_chain_finish(ptr::null_mut()), VhsphysStatus::NullPointer);
            assert_eq!(
                vhsphys_audio_process_f32(ptr::null_mut(), ptr::null(), 4, 0, ptr::null_mut()),
                VhsphysStatus::NullPointer
            );

            for code in 0..=10 {
                let msg = CStr::from_ptr(vhsphys_status_message(code)).to_str().unwrap();
                assert!(!msg.is_empty());
            }

            let mut err: *mut c_char = ptr::null_mut();
            let bad_preset = c"no-such-preset";
            assert!(vhsphys_session_create(bad_preset.as_ptr(), ptr::null(), 0, 0, 1, &mut err).is_null());
            let msg = take_c_err(err);
            assert!(msg.contains("unknown preset"), "{msg}");

            let mut err: *mut c_char = ptr::null_mut();
            assert!(vhsphys_session_create(ptr::null(), ptr::null(), 5, 0, 1, &mut err).is_null());
            assert!(take_c_err(err).contains("toml_ptr is null"));

            let mut err: *mut c_char = ptr::null_mut();
            let bad_utf8 = [0xFFu8, 0xFEu8];
            assert!(
                vhsphys_session_create(
                    ptr::null(),
                    bad_utf8.as_ptr().cast::<c_char>(),
                    bad_utf8.len(),
                    0,
                    1,
                    &mut err
                )
                .is_null()
            );
            assert!(take_c_err(err).contains("UTF-8"));

            let mut err: *mut c_char = ptr::null_mut();
            assert!(vhsphys_session_create(ptr::null(), ptr::null(), 0, 0, 99, &mut err).is_null());
            assert!(take_c_err(err).contains("invalid backend"));

            let mut err: *mut c_char = ptr::null_mut();
            assert!(vhsphys_chain_create(ptr::null(), ptr::null(), 0, 0, 0, 1, &mut err).is_null());
            assert!(take_c_err(err).contains("generations"));

            let mut err: *mut c_char = ptr::null_mut();
            assert!(vhsphys_audio_create(ptr::null(), ptr::null(), 0, 0.0, 2, &mut err).is_null());
            assert!(take_c_err(err).contains("sample_rate"));

            let mut err: *mut c_char = ptr::null_mut();
            assert!(vhsphys_audio_create(ptr::null(), ptr::null(), 0, 48_000.0, 0, &mut err).is_null());
            assert!(take_c_err(err).contains("channels"));

            // Valid session checking push/process argument validation and last_error.
            let mut err: *mut c_char = ptr::null_mut();
            let s = vhsphys_session_create(c"pristine".as_ptr(), ptr::null(), 0, 0, 1, &mut err);
            assert!(!s.is_null());
            assert!(err.is_null());
            assert_eq!(vhsphys_session_width(s), 754);
            assert_eq!(vhsphys_session_height(s), 480);
            assert_eq!(vhsphys_session_frame_bytes(s), 754 * 480 * 3);

            assert_eq!(
                vhsphys_session_push_rgb8(s, 754, 480, ptr::null(), 0),
                VhsphysStatus::NullPointer
            );
            assert!(!vhsphys_session_last_error(s).is_null());

            let dummy = vec![0u8; 320 * 240 * 3];
            assert_eq!(
                vhsphys_session_push_rgb8(s, 320, 240, dummy.as_ptr(), 0),
                VhsphysStatus::DimensionMismatch
            );
            let dim_msg = CStr::from_ptr(vhsphys_session_last_error(s)).to_str().unwrap();
            assert!(dim_msg.contains("754x480"), "{dim_msg}");

            let valid = vec![0u8; 754 * 480 * 3];
            assert_eq!(
                vhsphys_session_push_rgb8(s, 754, 480, valid.as_ptr(), 100),
                VhsphysStatus::BufferTooSmall
            );

            assert_eq!(
                vhsphys_session_process_rgb8(s, 1, ptr::null_mut(), ptr::null_mut()),
                VhsphysStatus::NullPointer
            );
            let mut out_cnt = 5usize;
            assert_eq!(
                vhsphys_session_process_rgb8(s, 1, ptr::null_mut(), &mut out_cnt),
                VhsphysStatus::NullPointer
            );
            assert_eq!(out_cnt, 0);

            vhsphys_session_destroy(s);
        }
    }

    #[test]
    fn session_754x480_rgb8_parity_and_stride_roundtrip() {
        let toml_cfg = b"seed = 7\n";
        let params = ntsc::config::build(Some("worn"), "seed = 7\n", 1).unwrap();
        let input: Vec<Frame> = (0..6).map(|_| ntsc::video::test_pattern()).collect();
        let expected = ntsc::pipeline::Session::run(params, &input);
        let expected_bytes: Vec<u8> = expected.iter().flat_map(|f| f.rgb.iter().copied()).collect();

        // SAFETY: Arguments and buffer pointers are valid for the lifetime of the test.
        unsafe {
            let mut err: *mut c_char = ptr::null_mut();
            let s = vhsphys_session_create(
                c"worn".as_ptr(),
                toml_cfg.as_ptr().cast::<c_char>(),
                toml_cfg.len(),
                0,
                VhsphysBackend::Cpu as c_int,
                &mut err,
            );
            assert!(!s.is_null(), "unexpected error");
            assert!(err.is_null());
            assert_eq!(vhsphys_session_active_backend(s), VhsphysBackend::Cpu);

            let got_packed = drain_session(s, &input, 0);
            assert_eq!(got_packed.len(), 6 * 754 * 480 * 3);
            assert_eq!(got_packed, expected_bytes);
            vhsphys_session_destroy(s);

            // Padded row stride must produce identical bytes.
            let s_padded = vhsphys_session_create(
                c"worn".as_ptr(),
                toml_cfg.as_ptr().cast::<c_char>(),
                toml_cfg.len(),
                0,
                VhsphysBackend::Cpu as c_int,
                &mut err,
            );
            assert!(!s_padded.is_null());
            let got_padded = drain_session(s_padded, &input, 754 * 3 + 64);
            assert_eq!(got_padded, expected_bytes);
            vhsphys_session_destroy(s_padded);
        }
    }

    #[test]
    fn session_with_start_seek_window_determinism() {
        let toml_cfg = b"seed = 9\n";
        let input: Vec<Frame> = (0..10).map(|_| ntsc::video::test_pattern()).collect();
        let frame_bytes = 754 * 480 * 3;

        // SAFETY: Arguments and buffer pointers are valid for the lifetime of the test.
        unsafe {
            let mut err: *mut c_char = ptr::null_mut();
            let full_h = vhsphys_session_create(
                c"worn".as_ptr(),
                toml_cfg.as_ptr().cast::<c_char>(),
                toml_cfg.len(),
                0,
                VhsphysBackend::Cpu as c_int,
                &mut err,
            );
            assert!(!full_h.is_null());
            let full = drain_session(full_h, &input, 0);
            vhsphys_session_destroy(full_h);

            let part_h1 = vhsphys_session_create(
                c"worn".as_ptr(),
                toml_cfg.as_ptr().cast::<c_char>(),
                toml_cfg.len(),
                4,
                VhsphysBackend::Cpu as c_int,
                &mut err,
            );
            assert!(!part_h1.is_null());
            let part1 = drain_session(part_h1, &input[4..], 0);
            vhsphys_session_destroy(part_h1);

            let part_h2 = vhsphys_session_create(
                c"worn".as_ptr(),
                toml_cfg.as_ptr().cast::<c_char>(),
                toml_cfg.len(),
                4,
                VhsphysBackend::Cpu as c_int,
                &mut err,
            );
            assert!(!part_h2.is_null());
            let part2 = drain_session(part_h2, &input[4..], 0);
            vhsphys_session_destroy(part_h2);

            assert_eq!(part1.len(), 6 * frame_bytes);
            assert_eq!(part1, part2);

            let full_f7 = &full[7 * frame_bytes..8 * frame_bytes];
            let part_f3 = &part1[3 * frame_bytes..4 * frame_bytes];
            let diff: f64 = full_f7
                .iter()
                .zip(part_f3.iter())
                .map(|(a, b)| (*a as f64 - *b as f64).abs())
                .sum::<f64>()
                / frame_bytes as f64;
            assert!(diff < 1.0, "mean abs difference {diff}");
        }
    }

    #[test]
    fn backend_auto_and_gpu_selection_behave_cleanly() {
        let input: Vec<Frame> = (0..5).map(|_| ntsc::video::test_pattern()).collect();
        // CPU uses a sequential PRNG and GPU uses counter-based Philox for head
        // white/AM noise, so deterministic CPU-vs-GPU pixel parity requires
        // silencing those stochastic head noise sources (just like vhsphys-gpu).
        let quiet_toml = "[head]\ncnr_db = 400.0\nmedia_am_noise = 0.0\n";
        let params = ntsc::config::build(Some("pristine"), quiet_toml, 1).unwrap();
        let cpu_ref: Vec<u8> = ntsc::pipeline::Session::run(params, &input)
            .into_iter()
            .flat_map(|f| f.rgb)
            .collect();

        // SAFETY: Arguments and buffer pointers are valid for the lifetime of the test.
        unsafe {
            let mut err: *mut c_char = ptr::null_mut();
            let auto_s = vhsphys_session_create(
                c"pristine".as_ptr(),
                ptr::null(),
                0,
                0,
                VhsphysBackend::Auto as c_int,
                &mut err,
            );
            assert!(!auto_s.is_null());
            assert!(err.is_null());
            let expected_backend = if vhsphys_gpu_available() == 1 {
                VhsphysBackend::Gpu
            } else {
                VhsphysBackend::Cpu
            };
            assert_eq!(vhsphys_session_active_backend(auto_s), expected_backend);
            let auto_out = drain_session(auto_s, &input, 0);
            assert_eq!(auto_out.len(), cpu_ref.len());
            assert!(auto_out.iter().any(|&b| b > 0));
            vhsphys_session_destroy(auto_s);

            let mut gpu_err: *mut c_char = ptr::null_mut();
            let gpu_s = vhsphys_session_create(
                c"pristine".as_ptr(),
                quiet_toml.as_ptr().cast::<c_char>(),
                quiet_toml.len(),
                0,
                VhsphysBackend::Gpu as c_int,
                &mut gpu_err,
            );
            if vhsphys_gpu_available() == 1 {
                assert!(!gpu_s.is_null(), "gpu_available()==1 yet create failed");
                assert!(gpu_err.is_null());
                assert_eq!(vhsphys_session_active_backend(gpu_s), VhsphysBackend::Gpu);
                let gpu_out = drain_session(gpu_s, &input, 0);
                assert_eq!(gpu_out.len(), cpu_ref.len());
                let mean_diff: f64 = gpu_out
                    .iter()
                    .zip(cpu_ref.iter())
                    .map(|(a, b)| (*a as f64 - *b as f64).abs())
                    .sum::<f64>()
                    / cpu_ref.len() as f64;
                assert!(mean_diff < 2.0, "GPU vs CPU mean diff {mean_diff}");
                vhsphys_session_destroy(gpu_s);
            } else {
                assert!(gpu_s.is_null());
                let msg = take_c_err(gpu_err);
                assert!(!msg.is_empty());
            }
        }
    }

    #[test]
    fn chain_and_audio_roundtrip_parity() {
        let toml_cfg = b"seed = 11\n";
        let gens = ntsc::config::generation_params(Some("good"), "seed = 11\n", 1, 2).unwrap();
        let input: Vec<Frame> = (0..5).map(|_| ntsc::video::test_pattern()).collect();
        let expected_chain: Vec<u8> = ntsc::pipeline::Chain::run(gens, &input)
            .into_iter()
            .flat_map(|f| f.rgb)
            .collect();

        // SAFETY: Arguments and buffer pointers are valid for the lifetime of the test.
        unsafe {
            let mut err: *mut c_char = ptr::null_mut();
            let chain = vhsphys_chain_create(
                c"good".as_ptr(),
                toml_cfg.as_ptr().cast::<c_char>(),
                toml_cfg.len(),
                2,
                0,
                VhsphysBackend::Cpu as c_int,
                &mut err,
            );
            assert!(!chain.is_null());
            assert!(err.is_null());
            assert_eq!(vhsphys_chain_generations(chain), 2);
            assert_eq!(vhsphys_chain_width(chain), 754);
            assert_eq!(vhsphys_chain_height(chain), 480);

            let frame_bytes = vhsphys_chain_frame_bytes(chain);
            let mut got = Vec::new();
            let mut batch = vec![0u8; 4 * frame_bytes];
            for f in &input {
                assert_eq!(
                    vhsphys_chain_push_rgb8(chain, 754, 480, f.rgb.as_ptr(), 0),
                    VhsphysStatus::Ok
                );
                while vhsphys_chain_ready(chain) > 0 {
                    let mut n = 0usize;
                    assert_eq!(
                        vhsphys_chain_process_rgb8(chain, 4, batch.as_mut_ptr(), &mut n),
                        VhsphysStatus::Ok
                    );
                    got.extend_from_slice(&batch[..n * frame_bytes]);
                }
            }
            assert_eq!(vhsphys_chain_finish(chain), VhsphysStatus::Ok);
            while vhsphys_chain_ready(chain) > 0 {
                let mut n = 0usize;
                assert_eq!(
                    vhsphys_chain_process_rgb8(chain, 4, batch.as_mut_ptr(), &mut n),
                    VhsphysStatus::Ok
                );
                got.extend_from_slice(&batch[..n * frame_bytes]);
            }
            assert_eq!(got, expected_chain);
            vhsphys_chain_destroy(chain);

            // Audio roundtrip parity (including split calls and in-place processing).
            let audio_params = ntsc::config::build(Some("worn"), "seed = 5\n", 1).unwrap();
            let mut core_audio = ntsc::audio::AudioProcessor::new(&audio_params, 48_000.0, 2);
            let samples: Vec<f32> = (0..1024 * 2)
                .map(|i| 0.25 * ((i as f32) * 0.03).sin())
                .collect();
            let mut expected_audio = core_audio.process(&samples[..512 * 2], 0);
            expected_audio.extend(core_audio.process(&samples[512 * 2..], 512));

            let mut aerr: *mut c_char = ptr::null_mut();
            let audio = vhsphys_audio_create(
                c"worn".as_ptr(),
                b"seed = 5\n".as_ptr().cast::<c_char>(),
                9,
                48_000.0,
                2,
                &mut aerr,
            );
            assert!(!audio.is_null());
            assert!(aerr.is_null());
            assert_eq!(vhsphys_audio_latency(audio), core_audio.latency());
            assert_eq!(vhsphys_audio_channels(audio), 2);

            let mut out_a = vec![0.0f32; 512 * 2];
            assert_eq!(
                vhsphys_audio_process_f32(audio, samples.as_ptr(), 512, 0, out_a.as_mut_ptr()),
                VhsphysStatus::Ok
            );
            let mut inplace = samples[512 * 2..].to_vec();
            assert_eq!(
                vhsphys_audio_process_f32(audio, inplace.as_ptr(), 512, 512, inplace.as_mut_ptr()),
                VhsphysStatus::Ok
            );
            out_a.extend(inplace);
            assert_eq!(out_a, expected_audio);
            vhsphys_audio_destroy(audio);
        }
    }

    #[test]
    fn pal_standard_enforces_740x576_dimensions() {
        let pal_toml = b"standard = \"pal\"\n";
        let pal_input: Vec<Frame> = (0..5).map(|_| pal::video::test_pattern()).collect();
        // SAFETY: Arguments and buffer pointers are valid for the lifetime of the test.
        unsafe {
            let mut err: *mut c_char = ptr::null_mut();
            let s = vhsphys_session_create(
                c"pristine".as_ptr(),
                pal_toml.as_ptr().cast::<c_char>(),
                pal_toml.len(),
                0,
                VhsphysBackend::Cpu as c_int,
                &mut err,
            );
            assert!(!s.is_null());
            assert!(err.is_null());
            assert_eq!(vhsphys_session_width(s), 740);
            assert_eq!(vhsphys_session_height(s), 576);
            assert_eq!(vhsphys_session_frame_bytes(s), 740 * 576 * 3);

            let ntsc_frame = ntsc::video::test_pattern();
            assert_eq!(
                vhsphys_session_push_rgb8(s, 754, 480, ntsc_frame.rgb.as_ptr(), 0),
                VhsphysStatus::DimensionMismatch
            );

            let out = drain_session(s, &pal_input, 0);
            assert_eq!(out.len(), 5 * 740 * 576 * 3);
            vhsphys_session_destroy(s);
        }
    }
}

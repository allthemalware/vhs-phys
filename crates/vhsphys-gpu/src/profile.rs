//! Opt-in wall-clock timing of the playback stages on the device.
//!
//! With `VHSPHYS_GPU_PROFILE=1` every stage boundary submits the work encoded so far and
//! waits for it, so the time between two marks is the device time of one stage. That
//! serialises the pipeline and slows the run a little; the totals are for comparing
//! stages, the frame rate is measured with profiling off. The report goes to stderr when
//! the engine is dropped.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::context::Gpu;

/// Environment variable that switches stage timing on (any non-empty value except `0`).
const PROFILE_ENV: &str = "VHSPHYS_GPU_PROFILE";

/// Milliseconds per second, for the report.
const MS_PER_S: f64 = 1.0e3;

struct Totals {
    last: Instant,
    stages: BTreeMap<&'static str, (Duration, u64)>,
}

fn totals() -> Option<&'static Mutex<Totals>> {
    static TOTALS: OnceLock<Option<Mutex<Totals>>> = OnceLock::new();
    TOTALS
        .get_or_init(|| {
            let on = std::env::var(PROFILE_ENV).is_ok_and(|v| !v.is_empty() && v != "0");
            on.then(|| {
                Mutex::new(Totals {
                    last: Instant::now(),
                    stages: BTreeMap::new(),
                })
            })
        })
        .as_ref()
}

/// Whether stage timing is switched on for this process.
pub fn enabled() -> bool {
    totals().is_some()
}

/// Restarts the stage clock: time spent on the host since the last mark is not charged
/// to the next stage.
pub fn restart() {
    if let Some(t) = totals() {
        t.lock().expect("profile lock").last = Instant::now();
    }
}

/// Charges the time since the last mark to `stage` without touching the device.
pub fn charge(stage: &'static str) {
    if let Some(t) = totals() {
        let mut t = t.lock().expect("profile lock");
        let now = Instant::now();
        let dt = now - t.last;
        t.last = now;
        let e = t.stages.entry(stage).or_insert((Duration::ZERO, 0));
        e.0 += dt;
        e.1 += 1;
    }
}

/// Ends `stage`: submits what `encoder` holds, waits for the device, charges the elapsed
/// time and leaves a fresh encoder in its place. Does nothing when profiling is off.
pub fn mark(gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, stage: &'static str) {
    if !enabled() {
        return;
    }
    let fresh = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("profile_stage"),
        });
    let done = std::mem::replace(encoder, fresh);
    let index = gpu.queue().submit(Some(done.finish()));
    let _ = gpu.device().poll(wgpu::PollType::Wait {
        submission_index: Some(index),
        timeout: None,
    });
    charge(stage);
}

/// Like [`mark`], for the passes inside a stage. Only active at level 2
/// (`VHSPHYS_GPU_PROFILE=2`), where the coarse stage marks then hold just the remainder.
pub fn mark_fine(gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, stage: &'static str) {
    if fine() {
        mark(gpu, encoder, stage);
    }
}

fn fine() -> bool {
    static FINE: OnceLock<bool> = OnceLock::new();
    *FINE.get_or_init(|| enabled() && std::env::var(PROFILE_ENV).is_ok_and(|v| v == "2"))
}

/// Prints the per-stage totals to stderr. Does nothing when profiling is off.
pub fn report() {
    let Some(t) = totals() else {
        return;
    };
    let t = t.lock().expect("profile lock");
    let sum: f64 = t.stages.values().map(|(d, _)| d.as_secs_f64()).sum();
    if sum <= 0.0 {
        return;
    }
    eprintln!("\nGPU stage times (serialised, wall clock):");
    for (name, (d, calls)) in &t.stages {
        let s = d.as_secs_f64();
        eprintln!(
            "  {name:<28} {:>9.1} ms  {:>5.1} %  {calls:>6} calls  {:>7.2} ms each",
            s * MS_PER_S,
            100.0 * s / sum,
            s * MS_PER_S / (*calls as f64),
        );
    }
    eprintln!("  {:<28} {:>9.1} ms", "total", sum * MS_PER_S);
}

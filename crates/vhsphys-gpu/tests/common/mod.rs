//! Shared test harness utilities: adapter selection, deterministic signals, and error metrics.

#![allow(dead_code)]

use std::f64::consts::PI;
use std::sync::Once;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use vhsphys_gpu::Gpu;

/// Environment variable that turns missing hardware adapters into a hard test failure.
const ENV_REQUIRE_ADAPTER: &str = "VHSGPU_REQUIRE_ADAPTER";

/// Environment variable that allows software adapters (e.g. llvmpipe) to satisfy tests.
const ENV_ALLOW_SOFTWARE: &str = "VHSGPU_ALLOW_SOFTWARE";

/// Default sample rate (Hz) for mixed test signals.
const DEFAULT_FS: f64 = 42.95e6;

/// Default low-frequency tone (Hz) for mixed test signals.
const DEFAULT_F1: f64 = 500.0e3;

/// Default high-frequency tone (Hz) for mixed test signals.
const DEFAULT_F2: f64 = 5.0e6;

/// Default Gaussian noise standard deviation for mixed test signals.
const DEFAULT_NOISE_STD: f32 = 0.15;

/// Baseline before the step transition in mixed test signals.
const STEP_LOW: f64 = 0.25;

/// Baseline after the step transition in mixed test signals.
const STEP_HIGH: f64 = 0.85;

/// Tone amplitudes in mixed test signals.
const SINE1_AMP: f64 = 0.50;
const SINE2_AMP: f64 = 0.30;

/// Guard floor for Box-Muller log argument so `ln(0)` cannot occur.
const MIN_UNIFORM: f64 = 1.0e-12;

static ADAPTER_PRINTED: Once = Once::new();

fn is_software_adapter(info: &wgpu::AdapterInfo) -> bool {
    info.device_type == wgpu::DeviceType::Cpu
        || info.name.to_ascii_lowercase().contains("llvmpipe")
}

/// Acquires the GPU device, printing the adapter name once per test binary.
pub fn get_gpu() -> Option<Gpu> {
    let require = std::env::var(ENV_REQUIRE_ADAPTER).as_deref() == Ok("1");
    let allow_sw = std::env::var(ENV_ALLOW_SOFTWARE).as_deref() == Ok("1");

    let gpu = match Gpu::new() {
        Ok(gpu) => gpu,
        Err(err) => {
            if require {
                panic!("GPU adapter required ({ENV_REQUIRE_ADAPTER}=1): {err}");
            }
            println!("skipping GPU test: {err}");
            return None;
        }
    };

    let info = gpu.adapter_info();
    if is_software_adapter(info) && !allow_sw {
        if require {
            panic!(
                "hardware GPU adapter required ({ENV_REQUIRE_ADAPTER}=1), but only software adapter '{}' was found (set {ENV_ALLOW_SOFTWARE}=1 to allow)",
                info.name
            );
        }
        println!(
            "skipping GPU test: software adapter '{}' ignored without {ENV_ALLOW_SOFTWARE}=1",
            info.name
        );
        return None;
    }

    ADAPTER_PRINTED.call_once(|| {
        println!(
            "GPU adapter: {} ({:?}, {:?})",
            info.name, info.backend, info.device_type
        );
    });

    Some(gpu)
}

/// Generates deterministic zero-mean Gaussian noise using Box-Muller.
pub fn gaussian_noise(len: usize, seed: u64, std_dev: f32) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(len);
    let sigma = std_dev as f64;
    let mut i = 0;
    while i < len {
        let u1 = (1.0 - rng.random::<f64>()).max(MIN_UNIFORM);
        let u2 = rng.random::<f64>();
        let r = (-2.0 * u1.ln()).sqrt() * sigma;
        let theta = 2.0 * PI * u2;
        out.push((r * theta.cos()) as f32);
        if i + 1 < len {
            out.push((r * theta.sin()) as f32);
        }
        i += 2;
    }
    out
}

/// Generates a deterministic signal with a step, two sines, and seeded Gaussian noise.
pub fn mixed_signal(
    len: usize,
    fs: f64,
    f1: f64,
    f2: f64,
    noise_std: f32,
    seed: u64,
) -> Vec<f32> {
    let noise = gaussian_noise(len, seed, noise_std);
    let step_idx = len / 3;
    (0..len)
        .map(|i| {
            let step = if i < step_idx { STEP_LOW } else { STEP_HIGH };
            let t = i as f64 / fs;
            let s1 = SINE1_AMP * (2.0 * PI * f1 * t).sin();
            let s2 = SINE2_AMP * (2.0 * PI * f2 * t).sin();
            (step + s1 + s2) as f32 + noise[i]
        })
        .collect()
}

/// Generates the default step + two-sine + Gaussian noise signal at 42.95 MS/s.
pub fn default_test_signal(len: usize, seed: u64) -> Vec<f32> {
    mixed_signal(
        len,
        DEFAULT_FS,
        DEFAULT_F1,
        DEFAULT_F2,
        DEFAULT_NOISE_STD,
        seed,
    )
}

/// Returns `max |x[i]|`, panicking if any sample is NaN.
pub fn max_abs(x: &[f32]) -> f32 {
    let mut m = 0.0f32;
    for (i, &v) in x.iter().enumerate() {
        assert!(!v.is_nan(), "NaN encountered at index {i}");
        let a = v.abs();
        if a > m {
            m = a;
        }
    }
    m
}

/// Returns `max |a[i] - b[i]|`, panicking on length mismatch or NaN.
pub fn max_abs_error(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice lengths differ");
    let mut max_err = 0.0f32;
    for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        let diff = (va - vb).abs();
        assert!(!diff.is_nan(), "NaN error at index {i}: a={va}, b={vb}");
        if diff > max_err {
            max_err = diff;
        }
    }
    max_err
}

/// Returns `max |a[i] - b[i]| / peak`, guarding zero peak when both slices match exactly.
pub fn max_rel_error(a: &[f32], b: &[f32], peak: f32) -> f32 {
    let err = max_abs_error(a, b);
    if err == 0.0 && peak == 0.0 {
        return 0.0;
    }
    assert!(peak > 0.0, "peak must be positive when error is non-zero");
    err / peak
}

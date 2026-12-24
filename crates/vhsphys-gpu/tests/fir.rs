//! Acceptance and edge-case tests for the tiled FIR kernel.

mod common;

use vhsphys_core::dsp::{fir_centred, kaiser_lowpass};
use vhsphys_gpu::{Fir, GpuError, MAX_LEN};

/// Acceptance signal lengths specified in S3.
const ACCEPTANCE_LENGTHS: &[usize] = &[1, 2, 255, 1000, 716_625];

/// Relative error tolerance against `fir_centred` specified in S3.
const FIR_TOL: f32 = 1.0e-6;

/// Deterministic RNG seed for FIR input generation.
const SIGNAL_SEED: u64 = 0x5648_535F_4649_5231;

/// Transition width tuned so `kaiser_lowpass` at 60 dB / 42.95 MS/s yields exactly 511 taps.
const TRANSITION_511_HZ: f64 = 305_500.0;

#[test]
fn fir_rejects_invalid_tap_counts() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    for invalid_len in [0usize, 2, 4, 510, 512, 513] {
        let taps = vec![1.0f32; invalid_len];
        match Fir::new(&gpu, &taps) {
            Err(GpuError::InvalidInput(_)) => {}
            Err(other) => panic!("expected InvalidInput for len={invalid_len}, got {other:?}"),
            Ok(_) => panic!("expected error for invalid tap len={invalid_len}"),
        }
    }
}

#[test]
fn fir_empty_and_too_large() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let fir = Fir::new(&gpu, &[1.0]).expect("1-tap identity should build");
    let empty = fir.run(&gpu, &[]).expect("empty input should succeed");
    assert!(empty.is_empty());

    // encode with len == 0 must succeed without touching buffers or waiting.
    let dummy = gpu.storage_f32(0, "dummy");
    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("empty_encode"),
        });
    fir.encode(&gpu, &mut encoder, &dummy, &dummy, 0)
        .expect("len=0 encode should succeed");
    gpu.queue().submit(Some(encoder.finish()));

    let too_big = MAX_LEN + 1;
    let big_input = vec![0.0f32; too_big];
    assert_eq!(
        fir.run(&gpu, &big_input),
        Err(GpuError::TooLarge {
            what: "samples",
            len: too_big,
            max: MAX_LEN,
        })
    );
    assert_eq!(
        fir.encode(&gpu, &mut gpu.device().create_command_encoder(&Default::default()), &dummy, &dummy, too_big),
        Err(GpuError::TooLarge {
            what: "samples",
            len: too_big,
            max: MAX_LEN,
        })
    );
}

#[test]
fn fir_matches_cpu_acceptance() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let taps_511 = kaiser_lowpass(1.5e6, TRANSITION_511_HZ, 60.0, 42.95e6);
    assert_eq!(taps_511.len(), 511, "expected 511 taps for max-tap case");

    let cases: [(&str, Vec<f32>, f64); 4] = [
        (
            "kaiser_1mhz_14m",
            kaiser_lowpass(1.0e6, 0.6e6, 50.0, 14.318e6),
            14.318e6,
        ),
        (
            "kaiser_3mhz_43m",
            kaiser_lowpass(3.0e6, 2.0e6, 55.0, 42.95e6),
            42.95e6,
        ),
        ("identity_1tap", vec![1.0], 42.95e6),
        ("kaiser_511tap", taps_511, 42.95e6),
    ];

    for (name, taps, fs) in &cases {
        let fir = Fir::new(&gpu, taps).expect("valid taps should compile");
        let sum_abs_h: f32 = taps.iter().map(|c| c.abs()).sum();

        for &n in ACCEPTANCE_LENGTHS {
            let x = common::mixed_signal(n, *fs, 500.0e3, 4.0e6, 0.15, SIGNAL_SEED ^ n as u64);
            let cpu = fir_centred(&x, taps);
            let gpu_out = fir.run(&gpu, &x).expect("FIR run should succeed");

            let max_x = common::max_abs(&x);
            assert!(max_x > 0.0, "test input must be non-zero");
            let norm = sum_abs_h * max_x;
            let err = common::max_abs_error(&gpu_out, &cpu);
            let rel = common::max_rel_error(&gpu_out, &cpu, norm);
            let limit = FIR_TOL * norm;
            assert!(
                common::max_abs(&gpu_out) > 0.0,
                "FIR {name} (n={n}) produced all-zero output"
            );

            if n == 716_625 {
                println!(
                    "FIR {name} (L={}, n={n}): max_abs_err={err:.3e}, rel_err={rel:.3e} (limit {FIR_TOL:.1e})",
                    taps.len()
                );
            }
            assert!(
                err <= limit,
                "FIR {name} (L={}, n={n}) exceeded tolerance: err={err:.3e} > limit={limit:.3e} (rel={rel:.3e})",
                taps.len()
            );
        }
    }
}

#[test]
fn fir_chained_encode_single_submit() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let taps_a = kaiser_lowpass(3.0e6, 2.0e6, 55.0, 42.95e6);
    let taps_b = kaiser_lowpass(1.0e6, 0.6e6, 50.0, 14.318e6);
    let fir_a = Fir::new(&gpu, &taps_a).expect("fir_a");
    let fir_b = Fir::new(&gpu, &taps_b).expect("fir_b");

    let n = 4099;
    let x = common::default_test_signal(n, SIGNAL_SEED + 1);
    let cpu_mid = fir_centred(&x, &taps_a);
    let cpu_out = fir_centred(&cpu_mid, &taps_b);

    let in_buf = gpu.upload_f32(&x, "chain_in");
    let mid_buf = gpu.storage_f32(n, "chain_mid");
    let out_buf = gpu.storage_f32(n, "chain_out");

    // Also test encoding the same Fir twice in one encoder with different non-multiple lengths.
    let x_short = common::default_test_signal(257, SIGNAL_SEED + 2);
    let cpu_short = fir_centred(&x_short, &taps_a);
    let short_in = gpu.upload_f32(&x_short, "short_in");
    let short_out = gpu.storage_f32(257, "short_out");

    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fir_chain"),
        });
    fir_a
        .encode(&gpu, &mut encoder, &in_buf, &mid_buf, n)
        .expect("encode a");
    fir_b
        .encode(&gpu, &mut encoder, &mid_buf, &out_buf, n)
        .expect("encode b");
    fir_a
        .encode(&gpu, &mut encoder, &short_in, &short_out, 257)
        .expect("encode short");
    gpu.queue().submit(Some(encoder.finish()));

    let gpu_out = gpu.download_f32(&out_buf, n);
    let gpu_short = gpu.download_f32(&short_out, 257);

    let sum_a: f32 = taps_a.iter().map(|c| c.abs()).sum();
    let sum_b: f32 = taps_b.iter().map(|c| c.abs()).sum();
    let chain_limit = 2.0 * FIR_TOL * sum_a * sum_b * common::max_abs(&x);
    let chain_err = common::max_abs_error(&gpu_out, &cpu_out);
    assert!(
        chain_err <= chain_limit,
        "chained FIR error {chain_err:.3e} > {chain_limit:.3e}"
    );

    let short_limit = FIR_TOL * sum_a * common::max_abs(&x_short);
    let short_err = common::max_abs_error(&gpu_short, &cpu_short);
    assert!(
        short_err <= short_limit,
        "second encode in same encoder error {short_err:.3e} > {short_limit:.3e}"
    );
}

#[test]
fn fir_max_len_matches_cpu() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let taps = kaiser_lowpass(3.0e6, 2.0e6, 55.0, 42.95e6);
    let fir = Fir::new(&gpu, &taps).expect("kaiser taps should build");
    let x = common::default_test_signal(MAX_LEN, SIGNAL_SEED + 3);
    let cpu = fir_centred(&x, &taps);
    let gpu_out = fir.run(&gpu, &x).expect("MAX_LEN FIR run should succeed");

    let sum_abs_h: f32 = taps.iter().map(|c| c.abs()).sum();
    let max_x = common::max_abs(&x);
    let norm = sum_abs_h * max_x;
    let err = common::max_abs_error(&gpu_out, &cpu);
    let rel = common::max_rel_error(&gpu_out, &cpu, norm);
    let limit = FIR_TOL * norm;
    println!(
        "FIR max_len (L={}, n={MAX_LEN}): max_abs_err={err:.3e}, rel_err={rel:.3e} (limit {FIR_TOL:.1e})",
        taps.len()
    );
    assert!(
        err <= limit,
        "FIR at MAX_LEN exceeded tolerance: err={err:.3e} > limit={limit:.3e}"
    );
}

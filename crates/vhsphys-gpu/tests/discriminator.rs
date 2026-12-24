//! Acceptance and edge-case tests for the continuous-time FM discriminator.

mod common;

use std::f64::consts::PI;

use vhsphys_core::ntsc::consts::FS_RF;
use vhsphys_core::ntsc::electronics::discriminate;
use vhsphys_gpu::discriminator::{Discriminator, DiscriminatorWorkspace};
use vhsphys_gpu::{Fir, GpuError, MAX_LEN};

/// Nominal acceptance length (one NTSC field at 12 * f_sc).
const FIELD_LEN: usize = 716_625;

/// Swept FM carrier start frequency (Hz).
const FM_START_HZ: f64 = 3.4e6;

/// Swept FM carrier end frequency (Hz).
const FM_END_HZ: f64 = 4.4e6;

/// Default Schmitt comparator hysteresis threshold.
const DEFAULT_TH: f32 = 0.03;

/// Delay values the tests cover.
const TEST_DELAYS: &[f64] = &[3.0, 2.7, 3.35];

/// Short and non-multiple test lengths.
const SHORT_LENGTHS: &[usize] = &[1, 2, 3, 5, 1000];

/// Maximum absolute error tolerance against CPU `discriminate`.
const DISCRIM_TOL: f32 = 1.0e-5;

/// Deterministic RNG seed for low-CNR FM noise.
const LOW_CNR_SEED: u64 = 0x5648_535F_4449_5343;

/// Noise standard deviation for ~8 dB CNR on a unit-amplitude carrier (`sqrt(0.5 / 10^0.8)`).
const LOW_CNR_STD: f32 = 0.2815;

/// Amplitude scale for the sub-threshold hold stretch (below `DEFAULT_TH = 0.03`).
const SUB_TH_AMP: f32 = 0.02;

/// Generates a swept FM carrier from `FM_START_HZ` to `FM_END_HZ` with initial phase `phase0`.
fn swept_fm_carrier(len: usize, phase0: f64, use_sin: bool) -> Vec<f32> {
    let span = (len.max(1) as f64) / FS_RF;
    let df = FM_END_HZ - FM_START_HZ;
    (0..len)
        .map(|i| {
            let t = i as f64 / FS_RF;
            let phase = phase0 + 2.0 * PI * (FM_START_HZ * t + 0.5 * df * t * t / span);
            let s = if use_sin { phase.sin() } else { phase.cos() };
            s as f32
        })
        .collect()
}

fn check_case(
    gpu: &vhsphys_gpu::Gpu,
    discrim: &Discriminator,
    label: &str,
    x: &[f32],
    th: f32,
    delay: f64,
) {
    let cpu = discriminate(x, th, delay);
    let gpu_out = discrim
        .run(gpu, x, th, delay)
        .expect("discriminator run should succeed");
    let err = common::max_abs_error(&gpu_out, &cpu);
    println!(
        "Discriminator {label} (n={}, th={th}, delay={delay}): max_abs_err={err:.3e} (limit {DISCRIM_TOL:.1e})",
        x.len()
    );
    assert!(
        err <= DISCRIM_TOL,
        "Discriminator {label} (n={}, th={th}, delay={delay}) exceeded tolerance: {err:.3e} > {DISCRIM_TOL:.1e}",
        x.len()
    );
}

#[test]
fn discriminator_validates_inputs() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let discrim = Discriminator::new(&gpu).expect("discriminator pipeline should compile");

    for bad_delay in [0.0, 0.499, 16.001, -3.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        match discrim.run(&gpu, &[0.5, -0.5], DEFAULT_TH, bad_delay) {
            Err(GpuError::InvalidInput(_)) => {}
            other => panic!("expected InvalidInput for delay={bad_delay}, got {other:?}"),
        }
    }

    for bad_th in [-0.01f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        match discrim.run(&gpu, &[0.5, -0.5], bad_th, 3.0) {
            Err(GpuError::InvalidInput(_)) => {}
            other => panic!("expected InvalidInput for th={bad_th}, got {other:?}"),
        }
    }

    let empty = discrim
        .run(&gpu, &[], DEFAULT_TH, 3.0)
        .expect("empty input should return empty vec");
    assert!(empty.is_empty());

    let dummy = gpu.storage_f32(0, "discrim_dummy");
    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("discrim_empty_encode"),
        });
    discrim
        .encode(&gpu, &mut encoder, &dummy, &dummy, 0, DEFAULT_TH, 3.0)
        .expect("len=0 encode should succeed");
    gpu.queue().submit(Some(encoder.finish()));

    // Verify undersized buffers are rejected without submitting invalid GPU commands.
    let small = gpu.storage_f32(4, "discrim_small");
    let mut enc2 = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("discrim_small_encode"),
        });
    match discrim.encode(&gpu, &mut enc2, &small, &small, 8, DEFAULT_TH, 3.0) {
        Err(GpuError::InvalidInput(_)) => {}
        other => panic!("expected InvalidInput for undersized buffer, got {other:?}"),
    }

    let too_big = MAX_LEN + 1;
    let big_input = vec![0.0f32; too_big];
    assert_eq!(
        discrim.run(&gpu, &big_input, DEFAULT_TH, 3.0),
        Err(GpuError::TooLarge {
            what: "samples",
            len: too_big,
            max: MAX_LEN,
        })
    );
    assert_eq!(
        discrim.encode(
            &gpu,
            &mut gpu.device().create_command_encoder(&Default::default()),
            &dummy,
            &dummy,
            too_big,
            DEFAULT_TH,
            3.0,
        ),
        Err(GpuError::TooLarge {
            what: "samples",
            len: too_big,
            max: MAX_LEN,
        })
    );
}

#[test]
fn discriminator_swept_carrier_and_low_cnr_acceptance() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let discrim = Discriminator::new(&gpu).expect("discriminator pipeline should compile");

    let clean = swept_fm_carrier(FIELD_LEN, 0.0, false);
    for &delay in TEST_DELAYS {
        check_case(&gpu, &discrim, "swept_clean", &clean, DEFAULT_TH, delay);
    }

    // Also verify the exact delay range endpoints (0.5 and 16.0) and zero hysteresis.
    for &(label, th, delay) in &[
        ("delay_min_0.5", DEFAULT_TH, 0.5),
        ("delay_max_16.0", DEFAULT_TH, 16.0),
        ("zero_hysteresis", 0.0, 2.7),
    ] {
        check_case(&gpu, &discrim, label, &clean, th, delay);
    }

    // Add ~8 dB CNR Gaussian noise so limiter phase slips / FM clicks occur.
    let noise = common::gaussian_noise(FIELD_LEN, LOW_CNR_SEED, LOW_CNR_STD);
    let noisy: Vec<f32> = clean.iter().zip(noise.iter()).map(|(c, n)| c + n).collect();
    let noisy_cpu = discriminate(&noisy, DEFAULT_TH, 3.0);
    // A clean 3.4-4.4 MHz carrier stays positive in product detector (~0.05..0.37); clicks drive it negative.
    let min_noisy = noisy_cpu.iter().copied().fold(f32::INFINITY, f32::min);
    assert!(min_noisy < -0.2, "expected FM threshold clicks in low-CNR signal, min={min_noisy}");
    for &delay in TEST_DELAYS {
        check_case(&gpu, &discrim, "swept_low_cnr_8db", &noisy, DEFAULT_TH, delay);
    }
}

#[test]
fn discriminator_dropouts_and_starts_acceptance() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let discrim = Discriminator::new(&gpu).expect("discriminator pipeline should compile");

    // Three zero-amplitude dropouts (40, 400, 4,000 samples) plus a 0.02-amplitude sub-threshold hold.
    let mut dropout_sig = swept_fm_carrier(FIELD_LEN, 0.0, false);
    for v in &mut dropout_sig[100_000..100_040] {
        *v = 0.0;
    }
    for v in &mut dropout_sig[200_000..200_400] {
        *v = 0.0;
    }
    // Ensure the 4,000-sample dropout starts cleanly on a negative-polarity sample to test holding -1 across blocks.
    let mut neg_idx = 300_000;
    while dropout_sig[neg_idx - 1] >= -DEFAULT_TH {
        neg_idx += 1;
    }
    for v in &mut dropout_sig[neg_idx..neg_idx + 4_000] {
        *v = 0.0;
    }
    for v in &mut dropout_sig[450_000..452_000] {
        *v *= SUB_TH_AMP;
    }

    for &delay in TEST_DELAYS {
        check_case(
            &gpu,
            &discrim,
            "dropouts_and_0p02_hold",
            &dropout_sig,
            DEFAULT_TH,
            delay,
        );
    }

    // Signal starting negative (and another starting negative below threshold).
    let neg_start: Vec<f32> = swept_fm_carrier(FIELD_LEN, 0.0, false)
        .into_iter()
        .map(|v| -v)
        .collect();
    assert!(neg_start[0] < 0.0);
    let mut neg_sub_start = swept_fm_carrier(FIELD_LEN, 0.0, true);
    neg_sub_start[0] = -0.01;
    neg_sub_start[1] = 0.015;
    neg_sub_start[2] = -0.02;

    // Signal starting at exact 0.0 (and another holding below threshold after 0.0).
    let zero_start = swept_fm_carrier(FIELD_LEN, 0.0, true);
    assert_eq!(zero_start[0], 0.0);
    let mut zero_sub_start = swept_fm_carrier(FIELD_LEN, 0.0, true);
    zero_sub_start[0] = 0.0;
    zero_sub_start[1] = -0.02;
    zero_sub_start[2] = 0.01;

    for &delay in TEST_DELAYS {
        check_case(&gpu, &discrim, "neg_start", &neg_start, DEFAULT_TH, delay);
        check_case(&gpu, &discrim, "neg_sub_th_start", &neg_sub_start, DEFAULT_TH, delay);
        check_case(&gpu, &discrim, "zero_start", &zero_start, DEFAULT_TH, delay);
        check_case(&gpu, &discrim, "zero_sub_th_start", &zero_sub_start, DEFAULT_TH, delay);
    }
}

#[test]
fn discriminator_short_boundary_and_max_len() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let discrim = Discriminator::new(&gpu).expect("discriminator pipeline should compile");

    for &n in SHORT_LENGTHS {
        let pos = swept_fm_carrier(n, 0.3, false);
        let neg: Vec<f32> = pos.iter().map(|v| -v).collect();
        for &delay in TEST_DELAYS {
            check_case(&gpu, &discrim, "short_pos", &pos, DEFAULT_TH, delay);
            check_case(&gpu, &discrim, "short_neg", &neg, DEFAULT_TH, delay);
        }
    }

    // Exact threshold hits (== +-th must hold) and f32 fraction rounding to 1.0.
    let exact_th = vec![
        0.0f32, 0.03, -0.03, 0.03, -0.031, 0.03, -0.03, 0.031, -10.0, 0.030_000_02, -0.5, 0.5,
    ];
    for &delay in TEST_DELAYS {
        check_case(&gpu, &discrim, "exact_th_and_frac1", &exact_th, DEFAULT_TH, delay);
    }

    // Scan block boundary lengths (1024, 1025) and MAX_LEN.
    for &n in &[1024usize, 1025usize] {
        let sig = swept_fm_carrier(n, 0.1, false);
        check_case(&gpu, &discrim, "scan_boundary", &sig, DEFAULT_TH, 2.7);
    }

    let max_sig = swept_fm_carrier(MAX_LEN, 0.0, false);
    check_case(&gpu, &discrim, "max_len", &max_sig, DEFAULT_TH, 3.35);
}

#[test]
fn discriminator_chained_encode_single_submit() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let discrim = Discriminator::new(&gpu).expect("discriminator pipeline should compile");
    let fir = Fir::new(&gpu, &[0.25, 0.5, 0.25]).expect("3-tap FIR should compile");

    let n1 = 4099;
    let n2 = 257;
    let x1 = swept_fm_carrier(n1, 0.0, false);
    let x2: Vec<f32> = swept_fm_carrier(n2, 0.5, false)
        .into_iter()
        .map(|v| -v)
        .collect();

    let cpu_mid = vhsphys_core::dsp::fir_centred(&x1, &[0.25, 0.5, 0.25]);
    let cpu_out1 = discriminate(&cpu_mid, DEFAULT_TH, 2.7);
    let cpu_out2 = discriminate(&x2, DEFAULT_TH, 3.35);

    let in1 = gpu.upload_f32(&x1, "chain_in1");
    let mid1 = gpu.storage_f32(n1, "chain_mid1");
    let out1 = gpu.storage_f32(n1, "chain_out1");
    let in2 = gpu.upload_f32(&x2, "chain_in2");
    let out2 = gpu.storage_f32(n2, "chain_out2");

    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("discrim_chain"),
        });
    fir.encode(&gpu, &mut encoder, &in1, &mid1, n1)
        .expect("fir encode");
    discrim
        .encode(&gpu, &mut encoder, &mid1, &out1, n1, DEFAULT_TH, 2.7)
        .expect("discrim encode 1");
    discrim
        .encode(&gpu, &mut encoder, &in2, &out2, n2, DEFAULT_TH, 3.35)
        .expect("discrim encode 2");
    gpu.queue().submit(Some(encoder.finish()));

    let gpu_out1 = gpu.download_f32(&out1, n1);
    let gpu_out2 = gpu.download_f32(&out2, n2);

    let err1 = common::max_abs_error(&gpu_out1, &cpu_out1);
    let err2 = common::max_abs_error(&gpu_out2, &cpu_out2);
    println!(
        "Discriminator chained_encode: fir->discrim (n={n1}, delay=2.7) max_abs_err={err1:.3e}; second encode (n={n2}, delay=3.35) max_abs_err={err2:.3e}"
    );
    assert!(err1 <= DISCRIM_TOL, "chained err1={err1:.3e} > {DISCRIM_TOL:.1e}");
    assert!(err2 <= DISCRIM_TOL, "chained err2={err2:.3e} > {DISCRIM_TOL:.1e}");
}

#[test]
fn discriminator_workspace_reuse_and_bounds() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let discrim = Discriminator::new(&gpu).expect("discriminator pipeline should compile");

    assert!(matches!(
        DiscriminatorWorkspace::new(&gpu, MAX_LEN + 1),
        Err(GpuError::TooLarge {
            what: "samples",
            len,
            max: MAX_LEN,
        }) if len == MAX_LEN + 1
    ));

    let max_len = 727_545usize;
    let ws = DiscriminatorWorkspace::new(&gpu, max_len).expect("workspace allocation");
    assert_eq!(ws.max_len(), max_len);
    assert_eq!(
        ws.size_bytes(),
        max_len * 4 + max_len.div_ceil(1024) * 4 + 32
    );

    let dummy = gpu.storage_f32(1, "discrim_ws_dummy");
    let mut enc_err = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("discrim_ws_too_large"),
        });
    assert_eq!(
        discrim.encode_with_workspace(
            &gpu,
            &mut enc_err,
            &ws,
            &dummy,
            &dummy,
            max_len + 1,
            DEFAULT_TH,
            3.0,
        ),
        Err(GpuError::TooLarge {
            what: "samples",
            len: max_len + 1,
            max: max_len,
        })
    );

    let in_buf = gpu.storage_f32(max_len, "discrim_ws_in");
    let out_buf = gpu.storage_f32(max_len, "discrim_ws_out");

    for &(cycle, len, th, delay, phase0) in &[
        (0usize, 0usize, DEFAULT_TH, 3.0f64, 0.0f64),
        (1, 1000, DEFAULT_TH, 2.7, 0.1),
        (2, 727_545, DEFAULT_TH, 3.35, 0.25),
        (3, 1000, 0.0, 2.5, 0.4),
        (4, 0, DEFAULT_TH, 3.0, 0.0),
        (5, 727_545, DEFAULT_TH, 3.0, 0.55),
    ] {
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(&format!("discrim_ws_cycle_{cycle}")),
            });
        if len == 0 {
            discrim
                .encode_with_workspace(&gpu, &mut encoder, &ws, &in_buf, &out_buf, 0, th, delay)
                .expect("len=0 encode_with_workspace should succeed");
            gpu.queue().submit(Some(encoder.finish()));
            continue;
        }

        let x = swept_fm_carrier(len, phase0, false);
        let cpu = discriminate(&x, th, delay);
        gpu.queue()
            .write_buffer(&in_buf, 0, bytemuck::cast_slice(&x));
        discrim
            .encode_with_workspace(&gpu, &mut encoder, &ws, &in_buf, &out_buf, len, th, delay)
            .expect("encode_with_workspace should succeed");
        gpu.queue().submit(Some(encoder.finish()));

        let gpu_out = gpu.download_f32(&out_buf, len);
        let err = common::max_abs_error(&gpu_out, &cpu);
        println!(
            "DiscriminatorWorkspace cycle {cycle} (len={len}, th={th}, delay={delay}): max_abs_err={err:.3e}"
        );
        assert!(
            err <= DISCRIM_TOL,
            "workspace cycle {cycle} (len={len}) exceeded tolerance: {err:.3e} > {DISCRIM_TOL:.1e}"
        );
    }
}

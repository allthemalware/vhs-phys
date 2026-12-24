#![forbid(unsafe_code)]

mod common;

use std::f32::consts::PI as PI32;

use vhsphys_core::dsp::butter_lp as core_butter_lp;
use vhsphys_core::ntsc::consts::{FS_RF, F_SYNC_TIP, HZ_PER_IRE, OS, RF_PER_LINE, SYNC_IRE, UM_PER_SAMPLE};
use vhsphys_core::ntsc::electronics::{supply_disturbance as core_supply_disturbance, SupplyParams, DEMOD_DELAY_NOMINAL};
use vhsphys_core::ntsc::head::HeadParams;
use vhsphys_core::pal::consts as pal_consts;
use vhsphys_core::pal::electronics::{
    supply_disturbance as core_pal_supply_disturbance, SupplyParams as PalSupplyParams,
    DEMOD_DELAY_NOMINAL as PAL_DEMOD_DELAY_NOMINAL,
};
use vhsphys_core::pal::head::HeadParams as PalHeadParams;

use vhsphys_gpu::deck_ops::{
    contour_delay_samples, contour_fade_len, contour_is_active, storage_u32, upload_u32, DeckOps,
    HeadNoiseParams, NoiseKey, ProdToIreParams, ReduceOp, SupplyDisturbanceParams,
};
use vhsphys_gpu::iir::{butter_lp as gpu_butter_lp, IirCascade, Initial};
use vhsphys_gpu::{GpuError, MAX_LEN};

// Standard Random123 Philox-4x32-10 constants used for exact u64 host verification.
const PHILOX_MUL0: u32 = 0xD251_1F53;
const PHILOX_MUL1: u32 = 0xCD9E_8D57;
const PHILOX_WEYL0: u32 = 0x9E37_79B9;
const PHILOX_WEYL1: u32 = 0xBB67_AE85;

// Track window and segment lengths from core simulation schedules.
const TRACK_WINDOW_LEN: usize = 738_465;
const SEGMENT_RF_LEN: usize = 727_545;
const SEGMENT_WARM_START_G0: i64 = -23_205;
const MID_TAPE_G0: i64 = 716_625;
const EXTREME_TAPE_G0: i64 = 10_000_000_000;

// Contour filter parameters matching vhsphys_core::head.
const CONTOUR_CORNER_HZ: f64 = 1.2e6;
const CONTOUR_ORDER: usize = 2;

// Statistical moment and lag-autocorrelation tolerances for n = 738,465 normal samples.
const MAX_ABS_MEAN: f64 = 0.01;
const MAX_VAR_ERR: f64 = 0.02;
const MAX_ABS_SKEW: f64 = 0.05;
const MAX_ABS_EXCESS_KURT: f64 = 0.1;
const MAX_ABS_ACF: f64 = 0.015;
const MAX_ABS_CROSS_CORR: f64 = 0.01;
const ACF_LAGS: usize = 8;

// Exactness tolerances matching GPU single-precision pipeline contracts.
const PARITY_TOL: f32 = 1.0e-5;
const CONTOUR_TOL: f32 = 2.0e-5;
const SUPPLY_TOL_IRE: f32 = 1.0e-4;

fn philox4x32_10_cpu_u64(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let p0 = u64::from(PHILOX_MUL0) * u64::from(ctr[0]);
        let p1 = u64::from(PHILOX_MUL1) * u64::from(ctr[2]);
        let hi0 = (p0 >> 32) as u32;
        let lo0 = p0 as u32;
        let hi1 = (p1 >> 32) as u32;
        let lo1 = p1 as u32;
        ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
        key = [key[0].wrapping_add(PHILOX_WEYL0), key[1].wrapping_add(PHILOX_WEYL1)];
    }
    ctr
}

fn cpu_contour_add(rf: &mut [f32], pole_length_um: f64, contour_amp: f64) {
    let d = (pole_length_um / UM_PER_SAMPLE).round() as usize;
    if contour_amp <= 0.0 || d < 2 || d >= rf.len() / 4 {
        return;
    }
    let mut low = rf.to_vec();
    core_butter_lp(CONTOUR_ORDER, CONTOUR_CORNER_HZ, FS_RF).process(&mut low);
    low.reverse();
    core_butter_lp(CONTOUR_ORDER, CONTOUR_CORNER_HZ, FS_RF).process(&mut low);
    low.reverse();
    let fade = contour_fade_len(low.len());
    for k in 0..fade {
        let w = 0.5 * (1.0 - (PI32 * k as f32 / fade as f32).cos());
        let end = low.len() - 1 - k;
        low[k] *= w;
        low[end] *= w;
    }
    let half_amp = (0.5 * contour_amp) as f32;
    for i in d..rf.len() - d {
        rf[i] += half_amp * (low[i - d] + low[i + d]);
    }
}

fn compute_moments_and_acf(x: &[f32]) -> (f64, f64, f64, f64, f64) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mut m2 = 0.0f64;
    let mut m3 = 0.0f64;
    let mut m4 = 0.0f64;
    for &v in x {
        let d = f64::from(v) - mean;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    let var = m2 / n;
    let sd = var.sqrt();
    let skew = (m3 / n) / (sd * sd * sd);
    let excess_kurt = (m4 / n) / (var * var) - 3.0;

    let mut max_acf = 0.0f64;
    for lag in 1..=ACF_LAGS {
        let mut cov = 0.0f64;
        for i in 0..(x.len() - lag) {
            cov += (f64::from(x[i]) - mean) * (f64::from(x[i + lag]) - mean);
        }
        let acf = cov / (x.len() - lag) as f64 / var;
        max_acf = max_acf.max(acf.abs());
    }
    (mean, var, skew, excess_kurt, max_acf)
}

#[test]
fn philox_raw_matches_cpu_u64_reference() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let ops = DeckOps::new(&gpu).expect("DeckOps::new");

    // Verify canonical Random123 test vector (zero counter, zero key) when offset/ctr_hi are zero.
    let raw0 = ops
        .run_philox_raw(&gpu, &NoiseKey::new(0, 0, 0), 0, 4)
        .expect("run_philox_raw zero key");
    let ([kx0, ky0], [cy0, cz0, cw0]) = NoiseKey::new(0, 0, 0).philox_key_and_ctr_hi();
    for (i, &got) in raw0.iter().enumerate() {
        let expected = philox4x32_10_cpu_u64([i as u32, cy0, cz0, cw0], [kx0, ky0]);
        assert_eq!(got, expected, "mismatch at zero-key index {i}");
    }

    // Exercise 16-bit half carry boundaries and wrapped counter offsets across diverse keys & lengths.
    let cases = [
        (NoiseKey::new(0x1234_5678_9ABC_DEF0, 1, 0), 0xFFFF_FFF0u32, 32usize),
        (NoiseKey::new(u64::MAX, 0xDEAD_BEEF_CAFE_BABE, -23_205), 0x7FFF_FFFEu32, 17),
        (NoiseKey::new(42, 99, EXTREME_TAPE_G0), 100, 1000),
        (NoiseKey::new(7, 3, -1), 0, 1),
        (NoiseKey::new(7, 3, 1), 0, 2),
        (NoiseKey::new(0xA5A5_5A5A_1111_2222, 0xF00D_F00D_0000_0003, 555), 0, SEGMENT_RF_LEN),
    ];

    for (key, offset, len) in cases {
        let gpu_words = ops.run_philox_raw(&gpu, &key, offset, len).expect("run_philox_raw");
        let (k, ctr_hi) = key.philox_key_and_ctr_hi();
        assert_eq!(gpu_words.len(), len);
        for (i, &got) in gpu_words.iter().enumerate() {
            let expected =
                philox4x32_10_cpu_u64([offset.wrapping_add(i as u32), ctr_hi[0], ctr_hi[1], ctr_hi[2]], k);
            assert_eq!(got, expected, "bit mismatch for key={key:?}, offset={offset}, i={i}");
        }
    }

    // Explicitly verify Random123 canonical reference constants directly through mul_hi_lo vector check:
    // counter=[0,0,0,0], key=[0,0] -> [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8].
    assert_eq!(
        philox4x32_10_cpu_u64([0, 0, 0, 0], [0, 0]),
        [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
    );
    println!("philox_raw bit-exact match verified up to len={SEGMENT_RF_LEN}");
}

#[test]
fn head_noise_moments_whiteness_and_orthogonality() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let ops = DeckOps::new(&gpu).expect("DeckOps::new");
    let key = NoiseKey::new(0x9E37_79B9_1234_5678, 17, 42);

    let z0 = ops
        .run_am_noise(&gpu, &key, 1.0, TRACK_WINDOW_LEN)
        .expect("run_am_noise");
    assert!(z0.iter().all(|v| v.is_finite()), "am_noise produced non-finite value");
    let (mean0, var0, skew0, kurt0, acf0) = compute_moments_and_acf(&z0);
    println!(
        "am_noise (z0, n={TRACK_WINDOW_LEN}): mean={mean0:+.5}, var={var0:.5}, skew={skew0:+.5}, kurt={kurt0:+.5}, max_acf={acf0:.5}"
    );
    assert!(mean0.abs() < MAX_ABS_MEAN, "z0 mean {mean0}");
    assert!((var0 - 1.0).abs() < MAX_VAR_ERR, "z0 var {var0}");
    assert!(skew0.abs() < MAX_ABS_SKEW, "z0 skew {skew0}");
    assert!(kurt0.abs() < MAX_ABS_EXCESS_KURT, "z0 kurt {kurt0}");
    assert!(acf0 < MAX_ABS_ACF, "z0 acf {acf0}");

    // Isolate z1 with zeros in rf & am_env, same NoiseKey.
    let zeros = vec![0.0f32; TRACK_WINDOW_LEN];
    let z1 = ops
        .run_head_mix(
            &gpu,
            &zeros,
            &zeros,
            &key,
            HeadNoiseParams::new(1.0, 1.0, 1.0).expect("valid params"),
        )
        .expect("run_head_mix");
    assert!(z1.iter().all(|v| v.is_finite()), "head_mix produced non-finite value");
    let (mean1, var1, skew1, kurt1, acf1) = compute_moments_and_acf(&z1);
    println!(
        "head_mix (z1, n={TRACK_WINDOW_LEN}): mean={mean1:+.5}, var={var1:.5}, skew={skew1:+.5}, kurt={kurt1:+.5}, max_acf={acf1:.5}"
    );
    assert!(mean1.abs() < MAX_ABS_MEAN, "z1 mean {mean1}");
    assert!((var1 - 1.0).abs() < MAX_VAR_ERR, "z1 var {var1}");
    assert!(skew1.abs() < MAX_ABS_SKEW, "z1 skew {skew1}");
    assert!(kurt1.abs() < MAX_ABS_EXCESS_KURT, "z1 kurt {kurt1}");
    assert!(acf1 < MAX_ABS_ACF, "z1 acf {acf1}");

    let cross = z0
        .iter()
        .zip(z1.iter())
        .map(|(&a, &b)| (f64::from(a) - mean0) * (f64::from(b) - mean1))
        .sum::<f64>()
        / TRACK_WINDOW_LEN as f64
        / (var0 * var1).sqrt();
    println!("cross-correlation corr(z0, z1)={cross:+.5}");
    assert!(cross.abs() < MAX_ABS_CROSS_CORR, "z0/z1 correlation too large: {cross}");

    // Check full head_mix formula rf * (1 + env) * gain_total + z1 * sigma.
    let n_mix = 65_537;
    let rf = common::default_test_signal(n_mix, 101);
    let env: Vec<f32> = (0..n_mix).map(|i| 0.03 * ((i as f32) * 0.001).sin()).collect();
    let hp_ntsc = HeadParams::default();
    let params = HeadNoiseParams::from_ntsc_head(&hp_ntsc).expect("from_ntsc_head");
    let mixed = ops.run_head_mix(&gpu, &rf, &env, &key, params).expect("full head_mix");
    for i in 0..n_mix {
        let expected = rf[i] * (1.0 + env[i]) * params.gain_total + z1[i] * params.sigma;
        let err = (mixed[i] - expected).abs();
        assert!(err <= 1.0e-6, "head_mix formula mismatch at {i}: got={}, exp={expected}", mixed[i]);
    }

    // Smoke-check PAL head conversion too.
    let hp_pal = PalHeadParams::default();
    let pal_params = HeadNoiseParams::from_pal_head(&hp_pal).expect("from_pal_head");
    assert!(pal_params.sigma > 0.0 && pal_params.am_gain > 0.0 && pal_params.gain_total == 1.0);
}

#[test]
fn contour_low_band_parity_with_core() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let ops = DeckOps::new(&gpu).expect("DeckOps::new");
    let contour_coeffs = gpu_butter_lp(CONTOUR_ORDER, CONTOUR_CORNER_HZ, FS_RF);
    let iir = IirCascade::new(&gpu, &contour_coeffs).expect("IirCascade::new");

    let pole_length_um = 60.0;
    let contour_amp = 0.08;
    let d = contour_delay_samples(pole_length_um, UM_PER_SAMPLE);
    assert!(d >= 2);

    for &len in &[17usize, 1000, SEGMENT_RF_LEN] {
        let mut cpu_rf = common::default_test_signal(len, 777 + len as u64);
        let input_rf = cpu_rf.clone();
        cpu_contour_add(&mut cpu_rf, pole_length_um, contour_amp);

        let rf_buf = gpu.upload_f32(&input_rf, "contour_rf");
        let buf_a = gpu.storage_f32(len, "contour_buf_a");
        let buf_b = gpu.storage_f32(len, "contour_buf_b");

        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("contour_chain"),
        });
        if contour_is_active(contour_amp, d, len) {
            iir.encode(&gpu, &mut encoder, &rf_buf, &buf_a, len, Initial::Zero)
                .expect("forward iir");
            ops.encode_reverse_f32(&gpu, &mut encoder, &buf_a, &buf_b, len)
                .expect("rev 1");
            iir.encode(&gpu, &mut encoder, &buf_b, &buf_a, len, Initial::Zero)
                .expect("reverse iir");
            ops.encode_reverse_f32(&gpu, &mut encoder, &buf_a, &buf_b, len)
                .expect("rev 2");
            ops.encode_contour_fade_add(
                &gpu,
                &mut encoder,
                &buf_b,
                &rf_buf,
                d,
                (0.5 * contour_amp) as f32,
                contour_fade_len(len),
                len,
            )
            .expect("contour_fade_add");
        }
        gpu.queue().submit(std::iter::once(encoder.finish()));

        let gpu_rf = gpu.download_f32(&rf_buf, len);
        let abs_err = common::max_abs_error(&gpu_rf, &cpu_rf);
        let rel_err = common::max_rel_error(&gpu_rf, &cpu_rf, common::max_abs(&cpu_rf));
        println!("contour_low_band len={len}: max_abs={abs_err:.3e}, max_rel={rel_err:.3e}");
        assert!(abs_err <= CONTOUR_TOL, "contour len={len} abs_err={abs_err}");
    }
}

#[test]
fn reverse_and_scale_exact() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let ops = DeckOps::new(&gpu).expect("DeckOps::new");

    for &len in &[1usize, 2, 17, 255, 256, 257, 1000, SEGMENT_RF_LEN] {
        let input = common::default_test_signal(len, 11 + len as u64);
        let gpu_rev = ops.run_reverse_f32(&gpu, &input).expect("run_reverse_f32");
        let mut cpu_rev = input.clone();
        cpu_rev.reverse();
        assert_eq!(gpu_rev, cpu_rev, "reverse_f32 mismatch at len={len}");

        let noop = ops.run_scale(&gpu, &input, 1.0).expect("scale 1.0");
        assert_eq!(noop, input);

        let scale = -1.75f32;
        let scaled = ops.run_scale(&gpu, &input, scale).expect("scale");
        let cpu_scaled: Vec<f32> = input.iter().map(|&v| v * scale).collect();
        let err = common::max_abs_error(&scaled, &cpu_scaled);
        assert!(err <= 1.0e-6, "scale mismatch at len={len}: err={err}");
    }
}

#[test]
fn chroma_extract_and_dropout_kill_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let ops = DeckOps::new(&gpu).expect("DeckOps::new");

    for &rf_len in &[0usize, 1, 2, 3, 17, 768, 1000, SEGMENT_RF_LEN] {
        let rf = common::default_test_signal(rf_len, 303 + rf_len as u64);
        let nb = rf_len / OS;
        let cpu_cu: Vec<f32> = (0..nb)
            .map(|k| (rf[OS * k] + rf[OS * k + 1] + rf[OS * k + 2]) / 3.0)
            .collect();
        let gpu_cu = ops.run_chroma_extract_box3(&gpu, &rf).expect("chroma_extract_box3");
        assert_eq!(gpu_cu.len(), nb);
        if nb > 0 {
            let err = common::max_abs_error(&gpu_cu, &cpu_cu);
            assert!(err <= 1.0e-6, "chroma_extract_box3 rf_len={rf_len}: err={err}");
        }

        // Exercise single-sample hits in each of the 3 positions plus multi-bit non-1 mask values.
        let doc_mask: Vec<u32> = (0..rf_len)
            .map(|i| {
                let b = i / OS;
                match b % 7 {
                    1 if i % OS == 0 => 1,
                    2 if i % OS == 1 => 1,
                    3 if i % OS == 2 => 2,
                    5 => 1,
                    _ => 0,
                }
            })
            .collect();
        let mut cpu_cu_killed = gpu_cu.clone();
        let mut cpu_bb = vec![0u32; nb];
        for k in 0..nb {
            if (doc_mask[OS * k] | doc_mask[OS * k + 1] | doc_mask[OS * k + 2]) != 0 {
                cpu_bb[k] = 1;
                cpu_cu_killed[k] = 0.0;
            }
        }
        let (gpu_cu_killed, gpu_bb) = ops
            .run_chroma_kill_dropout(&gpu, &doc_mask, &gpu_cu)
            .expect("chroma_kill_dropout");
        assert_eq!(gpu_bb, cpu_bb, "dropout_bb mismatch at rf_len={rf_len}");
        assert_eq!(gpu_cu_killed, cpu_cu_killed, "cu_killed mismatch at rf_len={rf_len}");
    }
}

#[test]
fn reduce_stats_all_modes_and_precision() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let ops = DeckOps::new(&gpu).expect("DeckOps::new");

    for &len in &[1usize, 17, 255, 256, 257, RF_PER_LINE, 1000, SEGMENT_RF_LEN] {
        let sig = common::default_test_signal(len, 505 + len as u64);
        let first = ops
            .run_reduce_stats_f32(&gpu, &sig, ReduceOp::FirstScalar, 0, len)
            .expect("first");
        assert_eq!(first, sig[0]);

        let sub_start = len / 3;
        let sub_count = (len - sub_start).max(1);
        let sub_first = ops
            .run_reduce_stats_f32(&gpu, &sig, ReduceOp::FirstScalar, sub_start, sub_count)
            .expect("sub first");
        assert_eq!(sub_first, sig[sub_start]);

        let gpu_mean = ops
            .run_reduce_stats_f32(&gpu, &sig, ReduceOp::MeanF32, sub_start, sub_count)
            .expect("mean");
        let cpu_mean = (sig[sub_start..sub_start + sub_count]
            .iter()
            .map(|&v| f64::from(v))
            .sum::<f64>()
            / sub_count as f64) as f32;
        assert!(
            (gpu_mean - cpu_mean).abs() <= 1.0e-6,
            "MeanF32 len={len}: gpu={gpu_mean}, cpu={cpu_mean}"
        );

        let gpu_rms = ops
            .run_reduce_stats_f32(&gpu, &sig, ReduceOp::RmsF32, 0, len)
            .expect("rms");
        let cpu_rms = (sig.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / len as f64)
            .sqrt() as f32;
        assert!(
            (gpu_rms - cpu_rms).abs() <= 1.0e-6,
            "RmsF32 len={len}: gpu={gpu_rms}, cpu={cpu_rms}"
        );

        let mask: Vec<u32> = (0..len)
            .map(|i| if i % 11 == 0 { 1 } else if i % 29 == 0 { 3 } else { 0 })
            .collect();
        let gpu_frac = ops
            .run_reduce_stats_u32_mask(&gpu, &mask, sub_start, sub_count)
            .expect("u32 mask mean");
        let cpu_ones = mask[sub_start..sub_start + sub_count]
            .iter()
            .filter(|&&m| m != 0)
            .count();
        let cpu_frac = (cpu_ones as f64 / sub_count as f64) as f32;
        assert!(
            (gpu_frac - cpu_frac).abs() <= 1.0e-7,
            "MeanU32Mask len={len}: gpu={gpu_frac}, cpu={cpu_frac}"
        );
    }

    // Stress-test df32 compensation against heavy DC cancellation (10,000 + small sinusoid).
    let n_stress = 120_000;
    let dc_stress: Vec<f32> = (0..n_stress)
        .map(|i| 10_000.0 + 0.01 * ((i as f64) * 0.017).sin() as f32)
        .collect();
    let gpu_mean = ops
        .run_reduce_stats_f32(&gpu, &dc_stress, ReduceOp::MeanF32, 0, n_stress)
        .expect("dc stress mean");
    let cpu_mean_f64 =
        (dc_stress.iter().map(|&v| f64::from(v)).sum::<f64>() / n_stress as f64) as f32;
    let dc_err = (gpu_mean - cpu_mean_f64).abs();
    println!("df32 heavy-DC mean error (n={n_stress}): err={dc_err:.3e}");
    assert!(dc_err <= 1.0e-3, "heavy-DC df32 mean drift={dc_err}");
}

#[test]
fn prod_to_ire_and_decimate3_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let ops = DeckOps::new(&gpu).expect("DeckOps::new");

    // NTSC + PAL parity: <= 1e-5 abs over [-40, +100] IRE and <= 1e-6 rel over wide sweeps.
    for &len in &[1usize, 2, 17, 1000, SEGMENT_RF_LEN] {
        let tau_ntsc = DEMOD_DELAY_NOMINAL / FS_RF;
        let prod_ire: Vec<f32> = (0..len)
            .map(|i| {
                let ire = -40.0 + 140.0 * ((i as f64 * 0.013).sin() * 0.5 + 0.5);
                let f = F_SYNC_TIP + (ire - f64::from(SYNC_IRE)) * HZ_PER_IRE;
                (1.0 - 4.0 * tau_ntsc * f) as f32
            })
            .collect();
        let gpu_ire = ops
            .run_prod_to_ire(&gpu, &prod_ire, ProdToIreParams::ntsc())
            .expect("ntsc nominal ire prod_to_ire");
        let cpu_ire: Vec<f32> = prod_ire
            .iter()
            .map(|&p| {
                let f = (1.0 - f64::from(p)) / (4.0 * tau_ntsc);
                ((f - F_SYNC_TIP) / HZ_PER_IRE + f64::from(SYNC_IRE)) as f32
            })
            .collect();
        let err_ire = common::max_abs_error(&gpu_ire, &cpu_ire);
        if len == SEGMENT_RF_LEN {
            println!("prod_to_ire NTSC [-40..+100 IRE] len={len}: max_abs={err_ire:.3e} IRE");
        }
        assert!(err_ire <= PARITY_TOL, "NTSC [-40..+100] prod_to_ire len={len}: err={err_ire}");

        // Wide discriminator product sweep [-0.95, +0.20].
        let prod: Vec<f32> = (0..len)
            .map(|i| -0.95 + 1.15 * ((i as f32 * 0.013).sin() * 0.5 + 0.5))
            .collect();
        let gpu_ntsc = ops
            .run_prod_to_ire(&gpu, &prod, ProdToIreParams::ntsc())
            .expect("ntsc prod_to_ire");
        let cpu_ntsc: Vec<f32> = prod
            .iter()
            .map(|&p| {
                let f = (1.0 - f64::from(p)) / (4.0 * tau_ntsc);
                ((f - F_SYNC_TIP) / HZ_PER_IRE + f64::from(SYNC_IRE)) as f32
            })
            .collect();
        let peak_ntsc = common::max_abs(&cpu_ntsc);
        let err_ntsc = common::max_abs_error(&gpu_ntsc, &cpu_ntsc);
        let rel_ntsc = common::max_rel_error(&gpu_ntsc, &cpu_ntsc, peak_ntsc);
        if len == SEGMENT_RF_LEN {
            println!(
                "prod_to_ire NTSC wide len={len}: peak={peak_ntsc:.1}, max_abs={err_ntsc:.3e} IRE, max_rel={rel_ntsc:.3e}"
            );
        }
        assert!(rel_ntsc <= 1.0e-6, "NTSC prod_to_ire len={len}: rel={rel_ntsc}");

        let gpu_pal = ops
            .run_prod_to_ire(&gpu, &prod, ProdToIreParams::pal())
            .expect("pal prod_to_ire");
        let tau_pal = PAL_DEMOD_DELAY_NOMINAL / pal_consts::FS_RF;
        let cpu_pal: Vec<f32> = prod
            .iter()
            .map(|&p| {
                let f = (1.0 - f64::from(p)) / (4.0 * tau_pal);
                ((f - pal_consts::F_SYNC_TIP) / pal_consts::HZ_PER_IRE
                    + f64::from(pal_consts::SYNC_IRE)) as f32
            })
            .collect();
        let peak_pal = common::max_abs(&cpu_pal);
        let err_pal = common::max_abs_error(&gpu_pal, &cpu_pal);
        let rel_pal = common::max_rel_error(&gpu_pal, &cpu_pal, peak_pal);
        if len == SEGMENT_RF_LEN {
            println!(
                "prod_to_ire PAL  wide len={len}: peak={peak_pal:.1}, max_abs={err_pal:.3e} IRE, max_rel={rel_pal:.3e}"
            );
        }
        assert!(rel_pal <= 1.0e-6, "PAL prod_to_ire len={len}: rel={rel_pal}");
    }

    // Chained zero-readback pipeline: prod_to_ire -> reduce_stats(MeanF32 into stats[1]) -> add_scalar_and_decimate3.
    let rf_len = SEGMENT_RF_LEN;
    let nb = rf_len / OS;
    let tau_ntsc = DEMOD_DELAY_NOMINAL / FS_RF;
    let prod: Vec<f32> = (0..rf_len)
        .map(|i| {
            let ire = -40.0 + 140.0 * ((i as f64 * 0.0041).cos() * 0.5 + 0.5);
            let f = F_SYNC_TIP + (ire - f64::from(SYNC_IRE)) * HZ_PER_IRE;
            (1.0 - 4.0 * tau_ntsc * f) as f32
        })
        .collect();
    let cpu_y: Vec<f32> = prod
        .iter()
        .map(|&p| {
            let f = (1.0 - f64::from(p)) / (4.0 * tau_ntsc);
            ((f - F_SYNC_TIP) / HZ_PER_IRE + f64::from(SYNC_IRE)) as f32
        })
        .collect();
    let mid_len = rf_len.min(RF_PER_LINE);
    let cpu_mid = (cpu_y[..mid_len].iter().map(|&v| f64::from(v)).sum::<f64>() / mid_len as f64) as f32;
    let cpu_lb: Vec<f32> = (0..nb).map(|k| cpu_y[OS * k + 1] + cpu_mid).collect();

    let prod_buf = gpu.upload_f32(&prod, "chain_prod");
    let y_buf = gpu.storage_f32(rf_len, "chain_y");
    let stats_buf = gpu.storage_f32(4, "chain_stats");
    let lb_buf = gpu.storage_f32(nb, "chain_lb");

    let mut enc = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("prod_mid_decimate_chain"),
    });
    ops.encode_prod_to_ire(&gpu, &mut enc, &prod_buf, &y_buf, ProdToIreParams::ntsc(), rf_len)
        .expect("prod_to_ire");
    ops.encode_reduce_stats(&gpu, &mut enc, &y_buf, &stats_buf, ReduceOp::MeanF32, 0, mid_len, 1)
        .expect("reduce mid");
    ops.encode_add_scalar_and_decimate3(&gpu, &mut enc, &y_buf, &stats_buf, &lb_buf, 1, rf_len)
        .expect("add_scalar_and_decimate3");
    gpu.queue().submit(std::iter::once(enc.finish()));

    let gpu_lb = gpu.download_f32(&lb_buf, nb);
    let chain_err = common::max_abs_error(&gpu_lb, &cpu_lb);
    let chain_rel = common::max_rel_error(&gpu_lb, &cpu_lb, common::max_abs(&cpu_lb));
    println!("chained prod_to_ire + mid + decimate3 max_abs={chain_err:.3e}, max_rel={chain_rel:.3e}");
    assert!(chain_err <= 2.0e-5 && chain_rel <= 1.0e-6, "chained decimate3 err={chain_err}");
}

#[test]
fn supply_disturbance_split_phase_parity_and_extreme_g0() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let ops = DeckOps::new(&gpu).expect("DeckOps::new");

    let supply = SupplyParams {
        hum_ire: 12.0,
        mains_hz: 59.94,
        ripple_peakiness: 0.85,
        smps_hz: 62_500.0,
        smps_ire: 8.0,
        phase: 1.234_567,
        lanes: None,
    };
    let dc_error_ire = -3.75;
    let nb = SEGMENT_RF_LEN / OS;
    let input_luma: Vec<f32> = (0..nb)
        .map(|k| 40.0 + 50.0 * ((k as f32) * 0.0023).sin())
        .collect();

    for &g0 in &[SEGMENT_WARM_START_G0, 0i64, MID_TAPE_G0, EXTREME_TAPE_G0] {
        let params = SupplyDisturbanceParams::from_ntsc_supply(&supply, dc_error_ire, g0)
            .expect("SupplyDisturbanceParams");
        let gpu_out = ops
            .run_supply_disturbance(&gpu, &input_luma, &params)
            .expect("run_supply_disturbance");

        let mut max_err = 0.0f32;
        for (k, &vin) in input_luma.iter().enumerate() {
            let (add, gm) = core_supply_disturbance(&supply, g0 + (OS * k + 1) as i64);
            let cpu_out = vin * (1.0 + gm) + add + dc_error_ire as f32;
            max_err = max_err.max((gpu_out[k] - cpu_out).abs());
        }
        println!("supply_disturbance g0={g0:>11}, nb={nb}: max_abs_err={max_err:.3e} IRE");
        assert!(
            max_err <= SUPPLY_TOL_IRE,
            "supply_disturbance g0={g0} exceeded tolerance: {max_err} > {SUPPLY_TOL_IRE}"
        );
    }

    // Check DC-only path and full MAX_LEN indexing of the 7/7/8-bit radix split.
    let dc_only = SupplyParams::default();
    let dc_params = SupplyDisturbanceParams::from_ntsc_supply(&dc_only, 2.25, 0).expect("dc only");
    let small_in = [10.0f32; 17];
    let dc_out = ops
        .run_supply_disturbance(&gpu, &small_in, &dc_params)
        .expect("dc only run");
    assert_eq!(dc_out, [12.25f32; 17]);

    // Exercise k up to MAX_LEN - 1 (all 22 bits populated) at g0 = EXTREME_TAPE_G0.
    let max_params =
        SupplyDisturbanceParams::from_ntsc_supply(&supply, dc_error_ire, EXTREME_TAPE_G0)
            .expect("max_len supply");
    let max_in = vec![50.0f32; MAX_LEN];
    let max_out = ops
        .run_supply_disturbance(&gpu, &max_in, &max_params)
        .expect("max_len supply_disturbance");
    let mut tail_err = 0.0f32;
    for k in [0usize, 127, 128, 16_383, 16_384, MAX_LEN / 2, MAX_LEN - 1] {
        let (add, gm) = core_supply_disturbance(&supply, EXTREME_TAPE_G0 + (OS * k + 1) as i64);
        let cpu = max_in[k] * (1.0 + gm) + add + dc_error_ire as f32;
        tail_err = tail_err.max((max_out[k] - cpu).abs());
    }
    println!("supply_disturbance MAX_LEN={MAX_LEN} tail_max_err={tail_err:.3e} IRE");
    assert!(tail_err <= SUPPLY_TOL_IRE, "MAX_LEN tail_err={tail_err}");

    // PAL supply constants parity check.
    let pal_s = PalSupplyParams {
        hum_ire: 7.5,
        mains_hz: 50.0,
        ripple_peakiness: 0.4,
        smps_hz: 48_000.0,
        smps_ire: 4.0,
        phase: 0.77,
        lanes: None,
    };
    let pal_params =
        SupplyDisturbanceParams::from_pal_supply(&pal_s, 1.5, EXTREME_TAPE_G0).expect("pal supply");
    let pal_in = [60.0f32; 1000];
    let pal_out = ops
        .run_supply_disturbance(&gpu, &pal_in, &pal_params)
        .expect("pal run");
    let mut pal_err = 0.0f32;
    for (k, &v) in pal_in.iter().enumerate() {
        let (add, gm) = core_pal_supply_disturbance(&pal_s, EXTREME_TAPE_G0 + (OS * k + 1) as i64);
        let cpu = v * (1.0 + gm) + add + 1.5;
        pal_err = pal_err.max((pal_out[k] - cpu).abs());
    }
    assert!(pal_err <= SUPPLY_TOL_IRE, "PAL supply err={pal_err}");
}

#[test]
fn edge_cases_zero_max_len_and_errors() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let ops = DeckOps::new(&gpu).expect("DeckOps::new");
    let key = NoiseKey::new(1, 2, 3);
    let head_p = HeadNoiseParams::new(0.02, 1.0, 0.01).expect("head_p");
    let supply_p = SupplyDisturbanceParams::from_ntsc_supply(&SupplyParams::default(), 0.0, 0)
        .expect("supply_p");

    // len == 0 must succeed cleanly as no-op across all run helpers.
    assert!(ops.run_philox_raw(&gpu, &key, 0, 0).expect("zero philox").is_empty());
    assert!(ops.run_am_noise(&gpu, &key, 1.0, 0).expect("zero am").is_empty());
    assert!(ops.run_head_mix(&gpu, &[], &[], &key, head_p).expect("zero mix").is_empty());
    assert!(ops.run_reverse_f32(&gpu, &[]).expect("zero rev").is_empty());
    assert!(ops.run_contour_fade_add(&gpu, &[], &[], 4, 0.1, 128).expect("zero contour").is_empty());
    assert!(ops.run_scale(&gpu, &[], 2.0).expect("zero scale").is_empty());
    assert!(ops.run_chroma_extract_box3(&gpu, &[]).expect("zero extract").is_empty());
    assert_eq!(
        ops.run_chroma_kill_dropout(&gpu, &[], &[]).expect("zero kill"),
        (Vec::new(), Vec::new())
    );
    assert_eq!(ops.run_reduce_stats_f32(&gpu, &[], ReduceOp::MeanF32, 0, 0).expect("zero red"), 0.0);
    assert_eq!(ops.run_reduce_stats_u32_mask(&gpu, &[], 0, 0).expect("zero u32 red"), 0.0);
    assert!(ops.run_prod_to_ire(&gpu, &[], ProdToIreParams::ntsc()).expect("zero ire").is_empty());
    assert!(ops.run_add_scalar_and_decimate3(&gpu, &[], 5.0).expect("zero decimate").is_empty());
    assert!(ops.run_supply_disturbance(&gpu, &[], &supply_p).expect("zero supply").is_empty());

    // len == MAX_LEN must succeed without workgroup or index overflow.
    let big = gpu.storage_f32(MAX_LEN, "max_len_buf");
    let mut enc = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("max_len_smoke"),
    });
    ops.encode_am_noise(&gpu, &mut enc, &big, &key, 1.0, MAX_LEN)
        .expect("max_len am_noise");
    ops.encode_scale(&gpu, &mut enc, &big, 0.5, MAX_LEN)
        .expect("max_len scale");
    let big_dst = gpu.storage_f32(MAX_LEN, "max_len_dst");
    ops.encode_reverse_f32(&gpu, &mut enc, &big, &big_dst, MAX_LEN)
        .expect("max_len reverse");
    gpu.queue().submit(std::iter::once(enc.finish()));
    let _ = gpu.device().poll(wgpu::PollType::wait_indefinitely());

    // len == MAX_LEN + 1 must return GpuError::TooLarge.
    let mut dummy_enc = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("too_large"),
    });
    assert!(matches!(
        ops.encode_am_noise(&gpu, &mut dummy_enc, &big, &key, 1.0, MAX_LEN + 1),
        Err(GpuError::TooLarge { len, max, .. }) if len == MAX_LEN + 1 && max == MAX_LEN
    ));
    assert!(matches!(
        ops.encode_scale(&gpu, &mut dummy_enc, &big, 2.0, MAX_LEN + 1),
        Err(GpuError::TooLarge { .. })
    ));
    assert!(matches!(
        ops.run_philox_raw(&gpu, &key, 0, MAX_LEN + 1),
        Err(GpuError::TooLarge { .. })
    ));

    // Distinct buffer (including cloned wgpu::Buffer handles) and invalid parameter checks.
    let big_alias = big.clone();
    assert!(matches!(
        ops.encode_reverse_f32(&gpu, &mut dummy_enc, &big, &big_alias, 16),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        ops.encode_head_mix(&gpu, &mut dummy_enc, &big, &big_alias, &key, head_p, 16),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        ops.encode_contour_fade_add(&gpu, &mut dummy_enc, &big, &big_alias, 4, 0.1, 128, 32),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        ops.encode_chroma_extract_box3(&gpu, &mut dummy_enc, &big, &big_alias, 30),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        ops.encode_chroma_kill_dropout(&gpu, &mut dummy_enc, &big, &big_alias, &big_dst, 30),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        ops.encode_reduce_stats(&gpu, &mut dummy_enc, &big, &big_alias, ReduceOp::MeanF32, 0, 16, 0),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        ops.encode_prod_to_ire(&gpu, &mut dummy_enc, &big, &big_alias, ProdToIreParams::ntsc(), 16),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        ops.encode_add_scalar_and_decimate3(&gpu, &mut dummy_enc, &big, &big_dst, &big_alias, 0, 30),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        ops.encode_scale(&gpu, &mut dummy_enc, &big, f32::NAN, 16),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        HeadNoiseParams::new(0.1, 1.0, -0.01),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        ops.run_reduce_stats_f32(&gpu, &[1.0, 2.0], ReduceOp::MeanF32, 1, 2),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        ops.run_reduce_stats_f32(&gpu, &[1.0, 2.0], ReduceOp::MeanU32Mask, 0, 2),
        Err(GpuError::InvalidInput(_))
    ));

    // Also test upload_u32 helper and storage_u32 edge cases.
    let empty_u = upload_u32(&gpu, &[]);
    let small_u = storage_u32(&gpu, 4);
    assert!(empty_u.size() >= 4 && small_u.size() >= 16);
}

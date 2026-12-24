//! Hardware parity and edge-case tests for GPU AGC and DOC kernels.

mod common;

use std::f64::consts::PI;

use vhsphys_core::consts::{FS_RF as NTSC_FS_RF, OS, RF_PER_LINE};
use vhsphys_core::electronics::{process_segment as ntsc_process_segment, DeckParams};
use vhsphys_core::pal::consts::FS_RF as PAL_FS_RF;
use vhsphys_core::pal::electronics::{
    process_segment as pal_process_segment, DeckParams as PalDeckParams,
};
use vhsphys_gpu::agc_doc::{
    download_u32, storage_u32, AgcKernel, AgcParams, AgcWorkspace, DocKernel, DocParams,
    DocWorkspace,
};
use vhsphys_gpu::{GpuError, MAX_LEN};

/// Realistic NTSC segment length (`FIELD_RF + 4 * RF_PER_LINE`).
const SEGMENT_LEN: usize = 727_545;

/// Relative tolerance against the `f64` AGC reference across all time constants.
const AGC_F64_TOL: f32 = 1.0e-5;

/// Relative tolerance against the `f32` CPU AGC loop at nominal time constants
/// (dominated by CPU `f32` `avg += alpha * (a - avg)` rounding drift vs `f64`/`df32`).
const AGC_CPU_TOL: f32 = 2.0e-4;

/// Relative tolerance on DOC recirculated RF output against the CPU reference.
const DOC_RF_TOL: f32 = 1.0e-6;

/// Maximum samples averaged at startup by AGC (`electronics.rs`).
const AGC_INIT_WINDOW: usize = 4000;

/// Envelope decay time constant in seconds for DOC (`electronics.rs`).
const DOC_ENV_TAU_SEC: f64 = 0.35e-6;

/// Consecutive high samples above `rel` required to release DOC (`electronics.rs`).
const DOC_HOLD_SAMPLES: usize = 6;

/// Deterministic RNG seed for AGC/DOC test waveforms.
const TEST_SEED: u64 = 0x5648_535F_4147_4332;

fn agc_cpu_f32(input: &[f32], p: AgcParams) -> Vec<f32> {
    let mut x: Vec<f32> = input.iter().map(|&v| v * (p.fm_gain as f32)).collect();
    if !p.enabled || x.is_empty() {
        return x;
    }
    let alpha = (1.0 - (-1.0 / (p.agc_ms * 1.0e-3 * p.fs_rf)).exp()) as f32;
    let k = x.len().min(AGC_INIT_WINDOW);
    let mut avg = x[..k].iter().map(|v| v.abs()).sum::<f32>() / k as f32;
    let reference = p.reference as f32;
    let (gmin, gmax) = (p.min_gain as f32, p.max_gain as f32);
    for v in x.iter_mut() {
        let a = v.abs();
        let g = (reference / (avg * std::f32::consts::FRAC_PI_2).max(1.0e-6)).clamp(gmin, gmax);
        avg += alpha * (a - avg);
        *v *= g;
    }
    x
}

fn agc_ref_f64(input: &[f32], p: AgcParams) -> Vec<f32> {
    if input.is_empty() {
        return Vec::new();
    }
    if !p.enabled {
        return input
            .iter()
            .map(|&v| (v as f64 * p.fm_gain) as f32)
            .collect();
    }
    let decay = (-1.0 / (p.agc_ms * 1.0e-3 * p.fs_rf)).exp();
    let alpha = 1.0 - decay;
    let k = input.len().min(AGC_INIT_WINDOW);
    let mut sum = 0.0f64;
    for &v in &input[..k] {
        sum += (v as f64 * p.fm_gain).abs();
    }
    let mut avg = sum / k as f64;
    let mut out = Vec::with_capacity(input.len());
    for &v in input {
        let vx = v as f64 * p.fm_gain;
        let a = vx.abs();
        let denom = (avg * std::f64::consts::FRAC_PI_2).max(1.0e-6);
        let g = (p.reference / denom).clamp(p.min_gain, p.max_gain);
        avg = decay * avg + alpha * a;
        out.push((vx * g) as f32);
    }
    out
}

fn doc_cpu_ref(input: &[f32], p: DocParams) -> (Vec<f32>, Vec<u32>) {
    let n = input.len();
    let mut x = input.to_vec();
    let mut doc = vec![0u32; n];
    if !p.enabled || n == 0 {
        return (x, doc);
    }
    let decay = (-1.0 / (DOC_ENV_TAU_SEC * p.fs_rf)).exp() as f32;
    let reference = p.reference as f32;
    let mut env = reference;
    let mut active = false;
    let mut hold = 0usize;
    let (trip, rel) = (p.trip as f32 * reference, p.release as f32 * reference);
    let rec = p.recirculation as f32;
    for i in 0..n {
        env = x[i].abs().max(env * decay);
        if !active && env < trip {
            active = true;
        } else if active && env > rel {
            if hold == 0 {
                hold = DOC_HOLD_SAMPLES;
            }
            hold -= 1;
            if hold == 0 {
                active = false;
            }
        } else if active {
            hold = 0;
        }
        if active && i >= p.line_len {
            x[i] = x[i - p.line_len] * rec;
            doc[i] = 1;
        }
    }
    (x, doc)
}

fn agc_carrier_with_steps(len: usize, fs: f64, seed: u64) -> Vec<f32> {
    let noise = common::gaussian_noise(len, seed, 0.03);
    let s1 = len / 4;
    let s2 = len / 2;
    let s3 = (3 * len) / 4;
    (0..len)
        .map(|i| {
            let amp = if i < s1 {
                0.75
            } else if i < s2 {
                0.15
            } else if i < s3 {
                1.80
            } else {
                0.0
            };
            let phase = 2.0 * PI * 3.9e6 * (i as f64) / fs;
            (amp * phase.sin()) as f32 + if i >= s3 { 0.0 } else { noise[i] }
        })
        .collect()
}

fn doc_carrier_with_dropouts(len: usize, line_len: usize, fs: f64, seed: u64) -> Vec<f32> {
    let noise = common::gaussian_noise(len, seed, 0.01);
    let mut rf: Vec<f32> = (0..len)
        .map(|i| {
            let f = 3.4e6 + 1.0e6 * ((i as f64) / (len.max(1) as f64));
            let carrier = 0.65 * (2.0 * PI * f * (i as f64) / fs).sin();
            carrier as f32 + noise[i]
        })
        .collect();

    // Early dropout starting before line_len and crossing past line_len.
    if len > line_len + 400 {
        for v in &mut rf[120..(line_len + 300).min(len)] {
            *v *= 0.02;
        }
    }
    // Short dropout with a 6+ line cascade starting at line 3.
    let cascade_start = 3 * line_len + 500;
    let cascade_end = 9 * line_len + 900;
    if len > cascade_end {
        for v in &mut rf[cascade_start..cascade_end] {
            *v *= 0.01;
        }
    }
    // Brief recovery then re-dip inside another line.
    let pulse_start = 11 * line_len + 100;
    if len > pulse_start + 800 {
        for v in &mut rf[pulse_start..pulse_start + 400] {
            *v *= 0.01;
        }
    }
    rf
}

#[test]
fn agc_empty_too_large_and_validation() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let params = AgcParams::default();
    let kernel = AgcKernel::new(&gpu, params).expect("valid AGC params should build");

    let empty = kernel.run(&gpu, &[]).expect("empty AGC run should succeed");
    assert!(empty.is_empty());

    let ws0 = AgcWorkspace::new(&gpu, 0).expect("zero-length workspace should build");
    assert_eq!(ws0.max_len(), 0);
    let dummy = gpu.storage_f32(0, "agc_dummy");
    let mut enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("agc_empty"),
        });
    kernel
        .encode_with_workspace(&gpu, &mut enc, &ws0, &dummy, &dummy, 0)
        .expect("len=0 encode should succeed");
    kernel
        .encode_in_place(&gpu, &mut enc, &dummy, 0)
        .expect("len=0 in-place encode should succeed");
    gpu.queue().submit(Some(enc.finish()));

    let too_big = MAX_LEN + 1;
    assert_eq!(
        AgcWorkspace::new(&gpu, too_big).err(),
        Some(GpuError::TooLarge {
            what: "samples",
            len: too_big,
            max: MAX_LEN,
        })
    );
    let big_vec = vec![0.0f32; too_big];
    assert_eq!(
        kernel.run(&gpu, &big_vec),
        Err(GpuError::TooLarge {
            what: "samples",
            len: too_big,
            max: MAX_LEN,
        })
    );

    let ws_small = AgcWorkspace::new(&gpu, 64).expect("small workspace");
    let small_buf = gpu.storage_f32(64, "small_buf");
    let mut enc2 = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    assert!(matches!(
        kernel.encode_with_workspace(&gpu, &mut enc2, &ws_small, &small_buf, &small_buf, 65),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        kernel.encode(&gpu, &mut enc2, &small_buf, &small_buf, 128),
        Err(GpuError::InvalidInput(_))
    ));

    // Parameter validation errors.
    assert!(matches!(
        AgcKernel::new(
            &gpu,
            AgcParams {
                agc_ms: 0.0,
                ..params
            }
        )
        .err(),
        Some(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        AgcKernel::new(
            &gpu,
            AgcParams {
                max_gain: 0.1,
                min_gain: 0.25,
                ..params
            }
        )
        .err(),
        Some(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        AgcKernel::new(
            &gpu,
            AgcParams {
                fm_gain: f64::NAN,
                ..params
            }
        )
        .err(),
        Some(GpuError::InvalidInput(_))
    ));

    // Disabled AGC applies fm_gain only (both unity copy and scaled in-place/out-of-place).
    let sig = common::default_test_signal(4097, TEST_SEED);
    for &fm_gain in &[1.0, 2.35] {
        let p_off = AgcParams {
            fm_gain,
            enabled: false,
            ..params
        };
        let k_off = AgcKernel::new(&gpu, p_off).expect("disabled AGC should build");
        let gpu_out = k_off.run(&gpu, &sig).expect("disabled run");
        let cpu_out = agc_cpu_f32(&sig, p_off);
        assert_eq!(common::max_abs_error(&gpu_out, &cpu_out), 0.0);

        let inplace_buf = gpu.upload_f32(&sig, "agc_off_inplace");
        let mut enc_off = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        k_off
            .encode_in_place(&gpu, &mut enc_off, &inplace_buf, sig.len())
            .expect("disabled in-place");
        gpu.queue().submit(Some(enc_off.finish()));
        let gpu_in = gpu.download_f32(&inplace_buf, sig.len());
        assert_eq!(common::max_abs_error(&gpu_in, &cpu_out), 0.0);
    }
}

#[test]
fn agc_matches_f64_and_cpu_across_lengths_and_time_constants() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    for &agc_ms in &[0.2, 6.0, 50.0] {
        let p = AgcParams {
            fm_gain: 1.45,
            agc_ms,
            reference: 0.6,
            max_gain: 6.0,
            min_gain: 0.25,
            fs_rf: NTSC_FS_RF,
            enabled: true,
        };
        let kernel = AgcKernel::new(&gpu, p).expect("AGC kernel");
        for &n in &[1usize, 2, 7, 8, 9, 255, 2048, 2049, 4000, 4001, SEGMENT_LEN] {
            let x = agc_carrier_with_steps(n, p.fs_rf, TEST_SEED ^ (n as u64));
            let gpu_out = kernel.run(&gpu, &x).expect("AGC run");
            let ref64 = agc_ref_f64(&x, p);
            let cpu32 = agc_cpu_f32(&x, p);
            let peak64 = common::max_abs(&ref64);
            let rel64 = common::max_rel_error(&gpu_out, &ref64, peak64);
            let rel32 = common::max_rel_error(&gpu_out, &cpu32, common::max_abs(&cpu32));
            let cpu_vs_f64 = common::max_rel_error(&cpu32, &ref64, peak64);

            if n == SEGMENT_LEN {
                println!(
                    "AGC (agc_ms={agc_ms:.1}, n={n}): rel_vs_f64={rel64:.3e}, rel_vs_cpu_f32={rel32:.3e}, cpu_f32_vs_f64={cpu_vs_f64:.3e}"
                );
            }
            assert!(
                rel64 <= AGC_F64_TOL,
                "AGC agc_ms={agc_ms}, n={n}: rel_vs_f64={rel64:.3e} > {AGC_F64_TOL:.1e}"
            );
            if agc_ms <= 6.0 {
                assert!(
                    rel32 <= AGC_CPU_TOL,
                    "AGC agc_ms={agc_ms}, n={n}: rel_vs_cpu_f32={rel32:.3e} > {AGC_CPU_TOL:.1e}"
                );
            }
        }
    }

    // Verify slow-AGC stalling failure of naive f32 on a long small-step carrier vs df32 accuracy.
    let p_slow = AgcParams {
        fm_gain: 1.0,
        agc_ms: 50.0,
        reference: 0.6,
        max_gain: 6.0,
        min_gain: 0.25,
        fs_rf: NTSC_FS_RF,
        enabled: true,
    };
    let n_slow = SEGMENT_LEN;
    let mut x_slow = vec![0.0f32; n_slow];
    for (i, v) in x_slow.iter_mut().enumerate() {
        let amp = if i < 4000 { 1.0 } else { 0.85 };
        *v = (amp * (2.0 * PI * 3.9e6 * i as f64 / NTSC_FS_RF).sin()) as f32;
    }
    let k_slow = AgcKernel::new(&gpu, p_slow).expect("slow AGC");
    let gpu_slow = k_slow.run(&gpu, &x_slow).expect("slow AGC run");
    let ref64_slow = agc_ref_f64(&x_slow, p_slow);
    let cpu32_slow = agc_cpu_f32(&x_slow, p_slow);
    let gpu_err = common::max_rel_error(&gpu_slow, &ref64_slow, common::max_abs(&ref64_slow));
    let cpu_stall_err =
        common::max_rel_error(&cpu32_slow, &ref64_slow, common::max_abs(&ref64_slow));
    println!(
        "AGC slow-TC stall stress (agc_ms=50.0, n={n_slow}): gpu_df32_vs_f64={gpu_err:.3e}, cpu_f32_vs_f64={cpu_stall_err:.3e}"
    );
    assert!(gpu_err <= AGC_F64_TOL);
    assert!(
        cpu_stall_err > 1.0e-3,
        "expected naive f32 loop to stall/drift on 50ms slow step, got {cpu_stall_err:.3e}"
    );

    // Verify in-place, aliased `encode(buf, buf)`, and MAX_LEN.
    let p_max = AgcParams {
        fs_rf: PAL_FS_RF,
        ..AgcParams::default()
    };
    let k_max = AgcKernel::new(&gpu, p_max).expect("PAL AGC");
    let x_max = agc_carrier_with_steps(MAX_LEN, PAL_FS_RF, TEST_SEED + 77);
    let ref_max = agc_ref_f64(&x_max, p_max);
    let ws_max = AgcWorkspace::new(&gpu, MAX_LEN).expect("MAX_LEN AGC workspace");

    let buf_inplace = gpu.upload_f32(&x_max, "agc_max_inplace");
    let buf_aliased = gpu.upload_f32(&x_max, "agc_max_aliased");
    let mut enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("agc_max"),
        });
    k_max
        .encode_in_place_with_workspace(&gpu, &mut enc, &ws_max, &buf_inplace, MAX_LEN)
        .expect("MAX_LEN in-place");
    k_max
        .encode_with_workspace(&gpu, &mut enc, &ws_max, &buf_aliased, &buf_aliased, MAX_LEN)
        .expect("MAX_LEN aliased encode");
    gpu.queue().submit(Some(enc.finish()));

    let got_inplace = gpu.download_f32(&buf_inplace, MAX_LEN);
    let got_aliased = gpu.download_f32(&buf_aliased, MAX_LEN);
    let rel_max = common::max_rel_error(&got_inplace, &ref_max, common::max_abs(&ref_max));
    let diff_alias = common::max_abs_error(&got_inplace, &got_aliased);
    println!("AGC MAX_LEN (n={MAX_LEN}, PAL fs): rel_vs_f64={rel_max:.3e}, alias_diff={diff_alias:.3e}");
    assert!(rel_max <= AGC_F64_TOL);
    assert_eq!(diff_alias, 0.0);
}

#[test]
fn doc_empty_too_large_and_disabled() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let p = DocParams::default();
    let kernel = DocKernel::new(&gpu, p).expect("DOC kernel");

    let (empty_rf, empty_mask) = kernel.run(&gpu, &[]).expect("empty DOC run");
    assert!(empty_rf.is_empty());
    assert!(empty_mask.is_empty());

    let ws0 = DocWorkspace::new(&gpu, 0).expect("zero DOC workspace");
    let dummy_f = gpu.storage_f32(0, "doc_dummy_f");
    let dummy_u = storage_u32(&gpu, 0, "doc_dummy_u");
    let mut enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    kernel
        .encode_with_workspace(&gpu, &mut enc, &ws0, &dummy_f, &dummy_u, 0)
        .expect("len=0 DOC encode");
    kernel
        .extract_dropout_bb(&gpu, &mut enc, &dummy_u, &dummy_u, 0)
        .expect("nb=0 extract_dropout_bb");
    gpu.queue().submit(Some(enc.finish()));

    let too_big = MAX_LEN + 1;
    assert_eq!(
        DocWorkspace::new(&gpu, too_big).err(),
        Some(GpuError::TooLarge {
            what: "samples",
            len: too_big,
            max: MAX_LEN,
        })
    );
    let big_rf = vec![0.0f32; too_big];
    assert_eq!(
        kernel.run(&gpu, &big_rf),
        Err(GpuError::TooLarge {
            what: "samples",
            len: too_big,
            max: MAX_LEN,
        })
    );

    assert!(matches!(
        DocKernel::new(&gpu, DocParams { line_len: 0, ..p }).err(),
        Some(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        DocKernel::new(&gpu, DocParams { fs_rf: -1.0, ..p }).err(),
        Some(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        DocKernel::new(&gpu, DocParams { trip: -0.1, ..p }).err(),
        Some(GpuError::InvalidInput(_))
    ));

    // Disabled DOC must preserve rf untouched and zero pre-dirty doc_mask.
    let n = 8192;
    let sig = doc_carrier_with_dropouts(n, RF_PER_LINE, NTSC_FS_RF, TEST_SEED);
    let p_off = DocParams {
        enabled: false,
        ..p
    };
    let k_off = DocKernel::new(&gpu, p_off).expect("disabled DOC");
    let rf_buf = gpu.upload_f32(&sig, "doc_off_rf");
    let mask_buf = vhsphys_gpu::agc_doc::upload_u32(&gpu, &vec![7u32; n], "doc_off_mask");
    let mut enc_off = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    k_off
        .encode(&gpu, &mut enc_off, &rf_buf, &mask_buf, n)
        .expect("disabled encode");
    gpu.queue().submit(Some(enc_off.finish()));

    let out_rf = gpu.download_f32(&rf_buf, n);
    let out_mask = download_u32(&gpu, &mask_buf, n);
    assert_eq!(common::max_abs_error(&out_rf, &sig), 0.0);
    assert!(out_mask.iter().all(|&m| m == 0));
}

#[test]
fn doc_hysteresis_hold_reset_cascades_and_edge_flapping() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    // 1. Short line_len (64) to exercise exact FSM state machine transitions deterministically:
    //    - trip during i < line_len (no recirculation until i == line_len)
    //    - 5 high samples (> rel) staying active
    //    - mid dip (<= rel) resetting hold=0
    //    - 6 consecutive high samples (> rel) releasing exactly on the 6th sample
    //    - 6-line cascading dropout at rec = 0.85 and rec = 1.0
    //    - edge flapping right around exact trip and rel thresholds
    for &rec in &[0.85, 1.0] {
        let line_len = 64usize;
        let p = DocParams {
            reference: 0.6,
            trip: 0.30,
            release: 0.45,
            recirculation: rec,
            fs_rf: NTSC_FS_RF,
            line_len,
            enabled: true,
        };
        let trip_abs = (p.trip as f32) * (p.reference as f32);
        let rel_abs = (p.release as f32) * (p.reference as f32);
        let decay = (-1.0 / (DOC_ENV_TAU_SEC * p.fs_rf)).exp() as f32;

        // Build clean reference line 0, then trigger FSM patterns on subsequent lines.
        let n = 12 * line_len + 37;
        let mut x = vec![0.75f32; n];
        for (i, v) in x.iter_mut().enumerate() {
            *v = 0.70 + 0.15 * ((i as f32) * 0.13).sin();
        }

        // Dip starting at i = 20 (< line_len), lasting past i = 90 (> line_len).
        for v in &mut x[20..95] {
            *v = 0.01;
        }
        // Let envelope recover > rel at i = 95..140.
        for v in &mut x[95..140] {
            *v = 0.80;
        }

        // Wait until envelope decays to zero, then carefully test 5-high + mid-dip + 6-high.
        // Set silence for 150..220 so env drops below trip.
        for v in &mut x[150..220] {
            *v = 0.0;
        }
        // Burst of 5 samples > rel at 220..225 (hold: 5,4,3,2,1 -> stays active!).
        for v in &mut x[220..225] {
            *v = rel_abs + 0.05;
        }
        // Mid dip <= rel for 1 sample at 225 -> resets hold to 0!
        x[225] = rel_abs * 0.9;
        // Another burst of 5 samples > rel at 226..231 -> still active!
        for v in &mut x[226..231] {
            *v = rel_abs + 0.05;
        }
        // Another mid dip at 231, then 6 samples > rel at 232..238 -> releases on 237!
        x[231] = rel_abs * 0.9;
        for v in &mut x[232..260] {
            *v = rel_abs + 0.05;
        }

        // Multi-line cascading dropout spanning 6 full lines (lines 5..11).
        for v in &mut x[5 * line_len..11 * line_len] {
            *v = 0.0;
        }

        // Edge flapping near trip and rel across block boundaries (around i = 720..760).
        let mut env_sim = 0.80f32;
        for (idx, v) in x.iter_mut().enumerate().take(760).skip(710) {
            let target = match idx % 4 {
                0 => trip_abs - 1.0e-5,
                1 => trip_abs + 1.0e-5,
                2 => rel_abs - 1.0e-5,
                _ => rel_abs + 1.0e-5,
            };
            let decayed = env_sim * decay;
            *v = if target > decayed { target } else { target * 0.5 };
            env_sim = v.abs().max(decayed);
        }

        let kernel = DocKernel::new(&gpu, p).expect("FSM DOC kernel");
        let (gpu_rf, gpu_mask) = kernel.run(&gpu, &x).expect("FSM DOC run");
        let (cpu_rf, cpu_mask) = doc_cpu_ref(&x, p);

        assert_eq!(
            gpu_mask, cpu_mask,
            "FSM doc_mask mismatch at rec={rec}"
        );
        // Verify pre-line_len mask is strictly zero despite active trip at i=20..64.
        assert!(gpu_mask[..line_len].iter().all(|&m| m == 0));
        // Verify cascading 6-line attenuation factor rec^6 at residue r = 35
        // (after the ~21-sample envelope decay from 0.70 below trip_abs=0.18).
        let r = 35usize;
        for line_k in 5..=10 {
            assert_eq!(gpu_mask[line_k * line_len + r], 1);
        }
        let expected_cascade = cpu_rf[4 * line_len + r] * (rec as f32).powi(6);
        assert!(
            (gpu_rf[10 * line_len + r] - expected_cascade).abs() <= 1.0e-5,
            "cascade rec^6 check: got {}, expected {expected_cascade}",
            gpu_rf[10 * line_len + r]
        );

        let err_rf = common::max_rel_error(&gpu_rf, &cpu_rf, common::max_abs(&cpu_rf));
        println!("DOC FSM+cascade (rec={rec:.2}, line_len={line_len}, n={n}): mask=exact, rel_rf={err_rf:.3e}");
        assert!(err_rf <= DOC_RF_TOL);
    }

    // 2. Zero-dropout carrier across realistic length.
    let p_ntsc = DocParams::default();
    let k_ntsc = DocKernel::new(&gpu, p_ntsc).expect("NTSC DOC");
    let clean_len = 16_385;
    let clean: Vec<f32> = (0..clean_len)
        .map(|i| (0.65 * (2.0 * PI * 3.9e6 * (i as f64) / NTSC_FS_RF).sin()) as f32)
        .collect();
    let (clean_rf, clean_mask) = k_ntsc.run(&gpu, &clean).expect("clean DOC");
    assert!(clean_mask.iter().all(|&m| m == 0));
    assert_eq!(common::max_abs_error(&clean_rf, &clean), 0.0);

    // 3. Out-of-place `encode_to`, non-multiple lengths, PAL, and MAX_LEN.
    for &n in &[1usize, 2, 7, 8, 9, 255, 2048, 2049, 2730, 2731, SEGMENT_LEN] {
        let rf = doc_carrier_with_dropouts(n, RF_PER_LINE, NTSC_FS_RF, TEST_SEED ^ (n as u64));
        let (gpu_rf, gpu_mask) = k_ntsc.run(&gpu, &rf).expect("NTSC DOC length");
        let (cpu_rf, cpu_mask) = doc_cpu_ref(&rf, p_ntsc);
        assert_eq!(gpu_mask, cpu_mask, "doc_mask mismatch at n={n}");
        let rel = common::max_rel_error(&gpu_rf, &cpu_rf, common::max_abs(&cpu_rf));
        assert!(rel <= DOC_RF_TOL, "DOC n={n}: rel={rel:.3e}");
    }

    // Verify PAL + rec=0.85 at MAX_LEN via encode_to_with_workspace (input preserved).
    let p_pal = DocParams {
        recirculation: 0.85,
        fs_rf: PAL_FS_RF,
        line_len: vhsphys_core::pal::consts::RF_PER_LINE,
        ..DocParams::default()
    };
    let k_pal = DocKernel::new(&gpu, p_pal).expect("PAL DOC");
    let ws_max = DocWorkspace::new(&gpu, MAX_LEN).expect("MAX_LEN DOC workspace");
    let rf_max = doc_carrier_with_dropouts(MAX_LEN, p_pal.line_len, PAL_FS_RF, TEST_SEED + 555);
    let (cpu_rf_max, cpu_mask_max) = doc_cpu_ref(&rf_max, p_pal);

    let src_buf = gpu.upload_f32(&rf_max, "doc_max_src");
    let dst_buf = gpu.storage_f32(MAX_LEN, "doc_max_dst");
    let mask_buf = storage_u32(&gpu, MAX_LEN, "doc_max_mask");
    let mut enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("doc_max"),
        });
    k_pal
        .encode_to_with_workspace(&gpu, &mut enc, &ws_max, &src_buf, &dst_buf, &mask_buf, MAX_LEN)
        .expect("MAX_LEN DOC encode_to");
    gpu.queue().submit(Some(enc.finish()));

    let src_after = gpu.download_f32(&src_buf, MAX_LEN);
    let gpu_rf_max = gpu.download_f32(&dst_buf, MAX_LEN);
    let gpu_mask_max = download_u32(&gpu, &mask_buf, MAX_LEN);
    assert_eq!(common::max_abs_error(&src_after, &rf_max), 0.0);
    assert_eq!(gpu_mask_max, cpu_mask_max);
    let rel_max = common::max_rel_error(&gpu_rf_max, &cpu_rf_max, common::max_abs(&cpu_rf_max));
    println!("DOC MAX_LEN (n={MAX_LEN}, PAL, rec=0.85): mask=exact, rel_rf={rel_max:.3e}");
    assert!(rel_max <= DOC_RF_TOL);
}

#[test]
fn agc_and_doc_chained_match_core_electronics() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    for (tag, agc_enabled, fm_gain, rec, is_pal) in [
        ("ntsc_agc_on_ccd", true, 1.35, 1.0, false),
        ("ntsc_agc_on_glass", true, 1.35, 0.85, false),
        ("ntsc_agc_off_glass", false, 1.40, 0.85, false),
        ("pal_agc_on_glass", true, 1.25, 0.85, true),
    ] {
        let fs_rf = if is_pal { PAL_FS_RF } else { NTSC_FS_RF };
        let line_len = if is_pal {
            vhsphys_core::pal::consts::RF_PER_LINE
        } else {
            RF_PER_LINE
        };
        let n = SEGMENT_LEN;
        let nb = n / OS;
        let rf = doc_carrier_with_dropouts(n, line_len, fs_rf, TEST_SEED ^ 0xA5A5);

        let deck = DeckParams {
            eq_peaks: vec![],
            fm_gain,
            agc_enabled,
            agc_ms: 6.0,
            agc_target: 0.6,
            agc_max_gain: 6.0,
            doc_enabled: true,
            doc_trip: 0.30,
            doc_release: 0.45,
            doc_recirculation: rec,
            ..DeckParams::default()
        };

        let agc_params = AgcParams::from_deck(&deck, fs_rf);
        let doc_params = DocParams::from_deck(&deck, fs_rf, line_len);
        let agc = AgcKernel::new(&gpu, agc_params).expect("AGC");
        let doc = DocKernel::new(&gpu, doc_params).expect("DOC");
        let agc_ws = AgcWorkspace::new(&gpu, n).expect("AGC ws");
        let doc_ws = DocWorkspace::new(&gpu, n).expect("DOC ws");

        // Chain AGC -> DOC -> baseband dropout mask in one encoder and one submit.
        let rf_in = gpu.upload_f32(&rf, "chain_rf_in");
        let rf_work = gpu.storage_f32(n, "chain_rf_work");
        let mask_rf = storage_u32(&gpu, n, "chain_mask_rf");
        let mask_bb = storage_u32(&gpu, nb, "chain_mask_bb");
        let mut enc = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("agc_doc_chain"),
            });
        agc.encode_with_workspace(&gpu, &mut enc, &agc_ws, &rf_in, &rf_work, n)
            .expect("AGC encode");
        doc.encode_with_workspace(&gpu, &mut enc, &doc_ws, &rf_work, &mask_rf, n)
            .expect("DOC encode");
        doc.extract_dropout_bb(&gpu, &mut enc, &mask_rf, &mask_bb, nb)
            .expect("extract_dropout_bb");
        gpu.queue().submit(Some(enc.finish()));

        let gpu_rf = gpu.download_f32(&rf_work, n);
        let gpu_mask_rf = download_u32(&gpu, &mask_rf, n);
        let gpu_mask_bb: Vec<u8> = download_u32(&gpu, &mask_bb, nb)
            .into_iter()
            .map(|v| v as u8)
            .collect();

        // Compare RF against both exact f64-AGC + DOC and CPU f32 electronics.rs.
        let f64_after_agc = agc_ref_f64(&rf, agc_params);
        let (ref64_rf, _) = doc_cpu_ref(&f64_after_agc, doc_params);
        let cpu_after_agc = agc_cpu_f32(&rf, agc_params);
        let (cpu_rf, cpu_mask_rf) = doc_cpu_ref(&cpu_after_agc, doc_params);
        let seg_dropout = if is_pal {
            let pal_deck = PalDeckParams {
                eq_peaks: vec![],
                fm_gain,
                agc_enabled,
                agc_ms: 6.0,
                agc_target: 0.6,
                agc_max_gain: 6.0,
                doc_enabled: true,
                doc_trip: 0.30,
                doc_release: 0.45,
                doc_recirculation: rec,
                ..PalDeckParams::default()
            };
            pal_process_segment(&rf, &pal_deck, 0).dropout
        } else {
            ntsc_process_segment(&rf, &deck, 0).dropout
        };

        assert_eq!(gpu_mask_rf, cpu_mask_rf, "{tag}: RF doc_mask mismatch");
        assert_eq!(
            gpu_mask_bb, seg_dropout,
            "{tag}: baseband dropout mismatch vs electronics::process_segment"
        );
        let rel_f64 = common::max_rel_error(&gpu_rf, &ref64_rf, common::max_abs(&ref64_rf));
        let rel_cpu = common::max_rel_error(&gpu_rf, &cpu_rf, common::max_abs(&cpu_rf));
        let active_samples: usize = gpu_mask_rf.iter().map(|&m| m as usize).sum();
        println!(
            "Chain {tag} (n={n}): doc_active={active_samples}, rf_mask=exact, bb_dropout=exact, rel_f64={rel_f64:.3e}, rel_cpu_f32={rel_cpu:.3e}"
        );
        assert!(
            rel_f64 <= 1.0e-5,
            "{tag}: chained rel_f64={rel_f64:.3e} > 1.0e-5"
        );
        assert!(
            rel_cpu <= AGC_CPU_TOL,
            "{tag}: chained rel_cpu_f32={rel_cpu:.3e} > {AGC_CPU_TOL:.1e}"
        );
    }
}

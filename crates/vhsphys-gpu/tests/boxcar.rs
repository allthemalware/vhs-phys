//! Acceptance and edge-case tests for the GPU boxcar and azimuth-smoothing kernels.

mod common;

use std::f64::consts::PI;

use vhsphys_core::dsp::boxcar as cpu_boxcar;
use vhsphys_core::ntsc::consts::{FS_RF as NTSC_FS_RF, UM_PER_SAMPLE as NTSC_UM_PER_SAMPLE};
use vhsphys_core::ntsc::head::azimuth_smooth as ntsc_azimuth_smooth;
use vhsphys_core::pal::consts::UM_PER_SAMPLE as PAL_UM_PER_SAMPLE;
use vhsphys_core::pal::head::azimuth_smooth as pal_azimuth_smooth;
use vhsphys_gpu::boxcar::{azimuth_window, Boxcar, BoxcarWorkspace};
use vhsphys_gpu::{GpuError, MAX_LEN};

/// Relative error tolerance against CPU `f64`-accumulated boxcar and azimuth smoothing.
const BOXCAR_TOL: f32 = 2.0e-6;

/// Deterministic seed for mixed signal generation.
const SIGNAL_SEED: u64 = 0x5648_535F_424F_5831;

/// Lengths required across edge boundaries, field lengths, track windows, and `MAX_LEN`.
const TEST_LENGTHS: &[usize] = &[1, 2, 15, 255, 4097, 716_625, 738_465, MAX_LEN];

/// Base boxcar window widths exercised at every length alongside a `w > len` case.
const BASE_WIDTHS: &[usize] = &[1, 2, 15, 16, 91, 300, 1000];

/// Track-window length for NTSC (`FIELD_RF + 2 * TRACK_MARGIN_RF`).
const NTSC_TRACK_LEN: usize = 738_465;

/// Track-window length for PAL (`FIELD_RF + 2 * TRACK_MARGIN_RF`).
const PAL_TRACK_LEN: usize = 874_965;

/// High-DC stress signal parameters to trigger catastrophic cancellation in naive f32 prefix sums.
const STRESS_DC: f64 = 100.0;
const STRESS_SINE_AMP: f64 = 0.5;
const STRESS_SINE_HZ: f64 = 4.0e6;

fn high_dc_signal(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let phase = 2.0 * PI * STRESS_SINE_HZ * (i as f64) / NTSC_FS_RF;
            (STRESS_DC + STRESS_SINE_AMP * phase.sin()) as f32
        })
        .collect()
}

fn naive_f32_prefix_boxcar(x: &[f32], w: usize) -> Vec<f32> {
    let mut prefix = Vec::with_capacity(x.len());
    let mut acc = 0.0f32;
    for &v in x {
        acc += v;
        prefix.push(acc);
    }
    let mut out = Vec::with_capacity(x.len());
    for m in 0..x.len() {
        let right = prefix[m];
        let left = if m >= w { prefix[m - w] } else { 0.0 };
        let denom = (m + 1).min(w) as f32;
        out.push((right - left) / denom);
    }
    out
}

#[test]
fn boxcar_validates_inputs_and_empty() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let boxcar = Boxcar::new(&gpu).expect("boxcar pipeline should compile");

    assert_eq!(
        boxcar.run_boxcar(&gpu, &[1.0, 2.0], 0),
        Err(GpuError::InvalidInput(
            "boxcar window width must be at least 1".to_string()
        ))
    );
    assert_eq!(
        boxcar.run_boxcar(&gpu, &[], 0),
        Err(GpuError::InvalidInput(
            "boxcar window width must be at least 1".to_string()
        ))
    );

    let empty = boxcar
        .run_boxcar(&gpu, &[], 16)
        .expect("empty boxcar should succeed");
    assert!(empty.is_empty());

    let empty_az = boxcar
        .run_azimuth(&gpu, &[], 58.0, 12.0, NTSC_UM_PER_SAMPLE)
        .expect("empty azimuth should succeed");
    assert!(empty_az.is_empty());

    let dummy = gpu.storage_f32(0, "boxcar_dummy");
    let mut enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("boxcar_empty_enc"),
        });
    boxcar
        .encode_boxcar(&gpu, &mut enc, &dummy, &dummy, 0, 16)
        .expect("len=0 encode_boxcar should succeed");
    boxcar
        .encode_azimuth(&gpu, &mut enc, &dummy, &dummy, 0, 58.0, 12.0, NTSC_UM_PER_SAMPLE)
        .expect("len=0 encode_azimuth should succeed");
    boxcar
        .encode_azimuth_add(&gpu, &mut enc, &dummy, &dummy, 0, 58.0, 12.0, NTSC_UM_PER_SAMPLE)
        .expect("len=0 encode_azimuth_add should succeed");
    gpu.queue().submit(Some(enc.finish()));

    let too_big = MAX_LEN + 1;
    let big_input = vec![0.0f32; too_big];
    assert_eq!(
        boxcar.run_boxcar(&gpu, &big_input, 4),
        Err(GpuError::TooLarge {
            what: "samples",
            len: too_big,
            max: MAX_LEN,
        })
    );
    assert_eq!(
        boxcar.run_azimuth(&gpu, &big_input, 58.0, 12.0, NTSC_UM_PER_SAMPLE),
        Err(GpuError::TooLarge {
            what: "samples",
            len: too_big,
            max: MAX_LEN,
        })
    );
    assert!(matches!(
        BoxcarWorkspace::new(&gpu, too_big),
        Err(GpuError::TooLarge {
            what: "samples",
            len,
            max: MAX_LEN,
        }) if len == too_big
    ));

    let small_buf = gpu.storage_f32(4, "boxcar_small");
    let mut enc_small = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("boxcar_small_enc"),
        });
    assert!(matches!(
        boxcar.encode_boxcar(&gpu, &mut enc_small, &small_buf, &small_buf, 8, 2),
        Err(GpuError::InvalidInput(_))
    ));

    let ws_small = BoxcarWorkspace::new(&gpu, 16).expect("small workspace");
    let ok_buf = gpu.storage_f32(32, "boxcar_ok");
    let ok_dst = gpu.storage_f32(32, "boxcar_ok_dst");
    assert!(matches!(
        boxcar.encode_boxcar_with_workspace(&gpu, &mut enc_small, &ws_small, &ok_buf, &ok_dst, 32, 4),
        Err(GpuError::TooLarge {
            what: "workspace",
            len: 32,
            max: 16,
        })
    ));

    for &(w_um, th, um) in &[
        (-1.0, 12.0, NTSC_UM_PER_SAMPLE),
        (58.0, 90.0, NTSC_UM_PER_SAMPLE),
        (58.0, f64::NAN, NTSC_UM_PER_SAMPLE),
        (58.0, 12.0, 0.0),
        (58.0, 12.0, -0.1),
    ] {
        assert!(matches!(
            boxcar.run_azimuth(&gpu, &[1.0, 2.0], w_um, th, um),
            Err(GpuError::InvalidInput(_))
        ));
    }
}

#[test]
fn boxcar_matches_cpu_across_widths_and_lengths() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let boxcar = Boxcar::new(&gpu).expect("boxcar pipeline should compile");

    for &n in TEST_LENGTHS {
        let x = common::default_test_signal(n, SIGNAL_SEED ^ (n as u64));
        let mut widths = BASE_WIDTHS.to_vec();
        // Ensure every length explicitly exercises w > len (avoid exceeding MAX_LEN + 100 in CPU loop unnecessarily).
        widths.push(n + 37);

        let mut worst_rel = 0.0f32;
        let mut worst_abs = 0.0f32;
        for w in widths {
            let cpu = cpu_boxcar(&x, w);
            let gpu_out = boxcar.run_boxcar(&gpu, &x, w).expect("boxcar run");
            let peak = common::max_abs(&cpu);
            let err = common::max_abs_error(&gpu_out, &cpu);
            let rel = common::max_rel_error(&gpu_out, &cpu, peak);
            worst_abs = worst_abs.max(err);
            worst_rel = worst_rel.max(rel);
            assert!(
                rel <= BOXCAR_TOL,
                "boxcar mismatch at n={n}, w={w}: abs={err:.3e}, rel={rel:.3e} > {BOXCAR_TOL:.1e}"
            );
        }

        if matches!(n, 716_625 | NTSC_TRACK_LEN | MAX_LEN) {
            println!(
                "Boxcar sweep n={n}: worst_abs_err={worst_abs:.3e}, worst_rel_err={worst_rel:.3e} (limit {BOXCAR_TOL:.1e})"
            );
        }
    }
}

#[test]
fn boxcar_high_dc_catastrophic_cancellation_stress() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let boxcar = Boxcar::new(&gpu).expect("boxcar pipeline should compile");

    for &n in &[NTSC_TRACK_LEN, MAX_LEN] {
        let x = high_dc_signal(n);
        for &w in &[2usize, 15, 91, 1000] {
            let cpu = cpu_boxcar(&x, w);
            let gpu_out = boxcar.run_boxcar(&gpu, &x, w).expect("high-DC boxcar run");
            let naive = naive_f32_prefix_boxcar(&x, w);

            let peak = common::max_abs(&cpu);
            let gpu_abs = common::max_abs_error(&gpu_out, &cpu);
            let gpu_rel = common::max_rel_error(&gpu_out, &cpu, peak);
            let naive_abs = common::max_abs_error(&naive, &cpu);
            let naive_rel = common::max_rel_error(&naive, &cpu, peak);

            println!(
                "Boxcar high-DC stress (n={n}, w={w}): gpu_abs={gpu_abs:.3e}, gpu_rel={gpu_rel:.3e} (limit {BOXCAR_TOL:.1e}) | naive_f32_abs={naive_abs:.3e}, naive_f32_rel={naive_rel:.3e}"
            );

            assert!(
                gpu_rel <= BOXCAR_TOL,
                "high-DC boxcar exceeded tolerance at n={n}, w={w}: rel={gpu_rel:.3e} > {BOXCAR_TOL:.1e}"
            );
            assert!(
                naive_rel > 50.0 * BOXCAR_TOL && naive_rel > 100.0 * gpu_rel,
                "expected naive f32 prefix sum to suffer catastrophic cancellation at n={n}, w={w}, got naive_rel={naive_rel:.3e} vs gpu_rel={gpu_rel:.3e}"
            );
        }
    }
}

#[test]
fn azimuth_smooth_matches_ntsc_and_pal_and_accumulates() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let boxcar = Boxcar::new(&gpu).expect("boxcar pipeline should compile");

    let w_ntsc = azimuth_window(58.0, 12.0, NTSC_UM_PER_SAMPLE);
    let w_pal = azimuth_window(49.0, 12.0, PAL_UM_PER_SAMPLE);
    assert_eq!(w_ntsc, 91);
    assert_eq!(w_pal, 91);

    // NTSC overwrite at track length (58.0 um, 12.0 deg), alignment boundaries, and passthroughs.
    let ntsc_cases: &[(&str, usize, f64, f64)] = &[
        ("ntsc_full", NTSC_TRACK_LEN, 58.0, 12.0),
        ("ntsc_frac", 4099, 58.0 * 0.42, 12.0),
        ("ntsc_d7_len2047", 2047, 16.0 * NTSC_UM_PER_SAMPLE, 45.0),
        ("ntsc_d8_len2048", 2048, 17.0 * NTSC_UM_PER_SAMPLE, 45.0),
        ("ntsc_d2048_len2049", 2049, 4097.0 * NTSC_UM_PER_SAMPLE, 45.0),
        ("ntsc_d2048_len5000", 5000, 4097.0 * NTSC_UM_PER_SAMPLE, 45.0),
        ("ntsc_w2", 4097, 0.27, 45.0),
        ("ntsc_passthrough_w1", 4097, 0.10, 45.0),
        ("ntsc_passthrough_w0", 4097, 58.0, 0.0),
        ("ntsc_tail_zero_all", 40, 58.0, 12.0),
    ];
    for &(label, n, width_um, theta_deg) in ntsc_cases {
        let x = common::default_test_signal(n, SIGNAL_SEED ^ (width_um.to_bits()));
        let mut cpu = x.clone();
        ntsc_azimuth_smooth(&mut cpu, width_um, theta_deg);
        let gpu_out = boxcar
            .run_azimuth(&gpu, &x, width_um, theta_deg, NTSC_UM_PER_SAMPLE)
            .expect("ntsc azimuth run");

        let peak = common::max_abs(&cpu).max(common::max_abs(&x));
        let err = common::max_abs_error(&gpu_out, &cpu);
        let rel = common::max_rel_error(&gpu_out, &cpu, peak);
        println!(
            "Azimuth NTSC {label} (n={n}, w={}): max_abs_err={err:.3e}, rel_err={rel:.3e}",
            azimuth_window(width_um, theta_deg, NTSC_UM_PER_SAMPLE)
        );
        assert!(
            rel <= BOXCAR_TOL,
            "NTSC azimuth {label} exceeded tolerance: rel={rel:.3e}"
        );
    }

    // PAL overwrite at PAL track length (49.0 um, 12.0 deg) and fractional width.
    for &(label, n, width_um, theta_deg) in &[
        ("pal_full", PAL_TRACK_LEN, 49.0, 12.0),
        ("pal_frac", 17_777, 49.0 * 0.37, 12.0),
    ] {
        let x = common::default_test_signal(n, SIGNAL_SEED ^ (n as u64));
        let mut cpu = x.clone();
        pal_azimuth_smooth(&mut cpu, width_um, theta_deg);
        let gpu_out = boxcar
            .run_azimuth(&gpu, &x, width_um, theta_deg, PAL_UM_PER_SAMPLE)
            .expect("pal azimuth run");

        let peak = common::max_abs(&cpu);
        let err = common::max_abs_error(&gpu_out, &cpu);
        let rel = common::max_rel_error(&gpu_out, &cpu, peak);
        println!(
            "Azimuth PAL {label} (n={n}, w={}): max_abs_err={err:.3e}, rel_err={rel:.3e}",
            azimuth_window(width_um, theta_deg, PAL_UM_PER_SAMPLE)
        );
        assert!(
            rel <= BOXCAR_TOL,
            "PAL azimuth {label} exceeded tolerance: rel={rel:.3e}"
        );
    }

    // Accumulate mode (`dst[i] += smoothed[i]`) into non-zero `dst` for w >= 2, w < 2, and d >= n.
    for &(label, n, width_um, theta_deg) in &[
        ("add_ntsc_track", NTSC_TRACK_LEN, 58.0, 12.0),
        ("add_d8_len4097", 4097, 17.0 * NTSC_UM_PER_SAMPLE, 45.0),
        ("add_d2048_len2049", 2049, 4097.0 * NTSC_UM_PER_SAMPLE, 45.0),
        ("add_passthrough_w1", 4111, 0.10, 45.0),
        ("add_passthrough_w0", 4111, 58.0, 0.0),
        ("add_d_ge_len", 40, 58.0, 12.0),
    ] {
        let src = common::default_test_signal(n, SIGNAL_SEED + 11);
        let dst_init = common::default_test_signal(n, SIGNAL_SEED + 29);

        let mut smoothed = src.clone();
        ntsc_azimuth_smooth(&mut smoothed, width_um, theta_deg);
        let cpu_added: Vec<f32> = dst_init.iter().zip(smoothed.iter()).map(|(a, b)| a + b).collect();

        let gpu_added = boxcar
            .run_azimuth_add(&gpu, &src, &dst_init, width_um, theta_deg, NTSC_UM_PER_SAMPLE)
            .expect("azimuth_add run");

        let peak = common::max_abs(&cpu_added);
        let err = common::max_abs_error(&gpu_added, &cpu_added);
        let rel = common::max_rel_error(&gpu_added, &cpu_added, peak);
        println!("AzimuthAdd {label} (n={n}): max_abs_err={err:.3e}, rel_err={rel:.3e}");
        assert!(
            rel <= BOXCAR_TOL,
            "AzimuthAdd {label} exceeded tolerance: rel={rel:.3e}"
        );

        let w = azimuth_window(width_um, theta_deg, NTSC_UM_PER_SAMPLE);
        if w >= 2 {
            let d = (w - 1) / 2;
            let tail_start = n.saturating_sub(d);
            assert_eq!(
                &gpu_added[tail_start..],
                &dst_init[tail_start..],
                "AzimuthAdd {label} modified dst tail beyond n - d"
            );
        }
    }
}

#[test]
fn boxcar_workspace_chain_and_in_place() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let boxcar = Boxcar::new(&gpu).expect("boxcar pipeline should compile");

    let n = 19_501;
    let ws = BoxcarWorkspace::new(&gpu, n).expect("workspace");
    assert_eq!(ws.max_len(), n);

    let main_sig = common::default_test_signal(n, SIGNAL_SEED + 100);
    let nb1_sig = common::default_test_signal(n, SIGNAL_SEED + 200);
    let nb2_sig = common::default_test_signal(n, SIGNAL_SEED + 300);

    // CPU reference: main track azimuth-smoothed in-place, plus opposite-azimuth nb1 and passthrough nb2.
    let mut cpu_acc = main_sig.clone();
    ntsc_azimuth_smooth(&mut cpu_acc, 58.0 * 0.75, 4.0);
    let mut cpu_nb1 = nb1_sig.clone();
    ntsc_azimuth_smooth(&mut cpu_nb1, 58.0 * 0.45, 12.0);
    let mut cpu_nb2 = nb2_sig.clone();
    ntsc_azimuth_smooth(&mut cpu_nb2, 58.0 * 0.10, 0.0);
    for ((acc, a), b) in cpu_acc.iter_mut().zip(cpu_nb1.iter()).zip(cpu_nb2.iter()) {
        *acc += *a + *b;
    }

    // Also test chained boxcar(w=15), in-place boxcar(w=37), in-place azimuth(w<2), and in-place azimuth_add.
    let cpu_box = cpu_boxcar(&main_sig, 15);
    let cpu_inplace_box = cpu_boxcar(&main_sig, 37);
    let cpu_self_add_w_lt_2: Vec<f32> = main_sig.iter().map(|v| v * 2.0).collect();
    let mut cpu_self_add_smooth = cpu_self_add_w_lt_2.clone();
    ntsc_azimuth_smooth(&mut cpu_self_add_smooth, 58.0, 12.0);
    let cpu_self_add_w_ge_2: Vec<f32> = cpu_self_add_w_lt_2
        .iter()
        .zip(cpu_self_add_smooth.iter())
        .map(|(a, b)| a + b)
        .collect();

    let acc_buf = gpu.upload_f32(&main_sig, "ws_acc");
    let nb1_buf = gpu.upload_f32(&nb1_sig, "ws_nb1");
    let nb2_buf = gpu.upload_f32(&nb2_sig, "ws_nb2");
    let box_out = gpu.storage_f32(n, "ws_box_out");
    let inplace_box_buf = gpu.upload_f32(&main_sig, "ws_inplace_box");
    let self_add_buf = gpu.upload_f32(&main_sig, "ws_self_add");

    let mut enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ws_chain"),
        });
    // Exercise in-place src == dst and workspace reuse across queued encodes in one encoder.
    boxcar
        .encode_boxcar_with_workspace(&gpu, &mut enc, &ws, &acc_buf, &box_out, n, 15)
        .expect("ws boxcar");
    boxcar
        .encode_boxcar_with_workspace(&gpu, &mut enc, &ws, &inplace_box_buf, &inplace_box_buf, n, 37)
        .expect("ws in-place boxcar");
    boxcar
        .encode_azimuth_with_workspace(
            &gpu,
            &mut enc,
            &ws,
            &self_add_buf,
            &self_add_buf,
            n,
            58.0,
            0.0,
            NTSC_UM_PER_SAMPLE,
        )
        .expect("ws in-place azimuth passthrough");
    boxcar
        .encode_azimuth_add_with_workspace(
            &gpu,
            &mut enc,
            &ws,
            &self_add_buf,
            &self_add_buf,
            n,
            58.0,
            0.0,
            NTSC_UM_PER_SAMPLE,
        )
        .expect("ws in-place azimuth_add passthrough");
    boxcar
        .encode_azimuth_add_with_workspace(
            &gpu,
            &mut enc,
            &ws,
            &self_add_buf,
            &self_add_buf,
            n,
            58.0,
            12.0,
            NTSC_UM_PER_SAMPLE,
        )
        .expect("ws in-place azimuth_add smooth");
    boxcar
        .encode_azimuth_with_workspace(
            &gpu,
            &mut enc,
            &ws,
            &acc_buf,
            &acc_buf,
            n,
            58.0 * 0.75,
            4.0,
            NTSC_UM_PER_SAMPLE,
        )
        .expect("ws in-place azimuth");
    boxcar
        .encode_azimuth_add_with_workspace(
            &gpu,
            &mut enc,
            &ws,
            &nb1_buf,
            &acc_buf,
            n,
            58.0 * 0.45,
            12.0,
            NTSC_UM_PER_SAMPLE,
        )
        .expect("ws azimuth_add nb1");
    boxcar
        .encode_azimuth_add_with_workspace(
            &gpu,
            &mut enc,
            &ws,
            &nb2_buf,
            &acc_buf,
            n,
            58.0 * 0.10,
            0.0,
            NTSC_UM_PER_SAMPLE,
        )
        .expect("ws azimuth_add nb2");
    gpu.queue().submit(Some(enc.finish()));

    let gpu_box = gpu.download_f32(&box_out, n);
    let gpu_inplace_box = gpu.download_f32(&inplace_box_buf, n);
    let gpu_self_add = gpu.download_f32(&self_add_buf, n);
    let gpu_acc = gpu.download_f32(&acc_buf, n);

    let box_rel = common::max_rel_error(&gpu_box, &cpu_box, common::max_abs(&cpu_box));
    let inplace_box_rel = common::max_rel_error(
        &gpu_inplace_box,
        &cpu_inplace_box,
        common::max_abs(&cpu_inplace_box),
    );
    let self_add_rel = common::max_rel_error(
        &gpu_self_add,
        &cpu_self_add_w_ge_2,
        common::max_abs(&cpu_self_add_w_ge_2),
    );
    let acc_rel = common::max_rel_error(&gpu_acc, &cpu_acc, common::max_abs(&cpu_acc));
    println!(
        "BoxcarWorkspace chain: box_rel={box_rel:.3e}, inplace_box_rel={inplace_box_rel:.3e}, self_add_rel={self_add_rel:.3e}, acc_rel={acc_rel:.3e}"
    );
    assert!(box_rel <= BOXCAR_TOL, "ws boxcar rel={box_rel:.3e}");
    assert!(
        inplace_box_rel <= BOXCAR_TOL,
        "ws in-place boxcar rel={inplace_box_rel:.3e}"
    );
    assert!(
        self_add_rel <= 2.0 * BOXCAR_TOL,
        "ws in-place self_add rel={self_add_rel:.3e}"
    );
    assert!(acc_rel <= 3.0 * BOXCAR_TOL, "ws acc rel={acc_rel:.3e}");
}

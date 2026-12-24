#![forbid(unsafe_code)]

mod common;

use vhsphys_core::frame::Frame;
use vhsphys_core::interference_params::{CrtMagnet, InterferenceParams, MagnetKind, MainsParams};
use vhsphys_core::{ntsc, pal};
use vhsphys_gpu::crt::{CrtConfig, CrtKernel, CrtWorkspace};
use vhsphys_gpu::{GpuError, VideoStandard};

const MAX_ABS_TOL_LSB: u8 = 1;
const MIN_WITHIN_ONE_LSB_PCT: f64 = 99.9;
const MAX_MEAN_ABS_LSB: f64 = 0.05;

struct ParityStats {
    total_channels: usize,
    exact_matches: usize,
    within_one_lsb: usize,
    max_abs_diff: u8,
    mean_abs_diff: f64,
}

fn compare_frames(gpu: &Frame, cpu: &Frame) -> ParityStats {
    assert_eq!(gpu.w, cpu.w, "frame width mismatch");
    assert_eq!(gpu.h, cpu.h, "frame height mismatch");
    assert_eq!(gpu.rgb.len(), cpu.rgb.len(), "frame byte length mismatch");

    let total_channels = gpu.rgb.len();
    let mut exact_matches = 0usize;
    let mut within_one_lsb = 0usize;
    let mut max_abs_diff = 0u8;
    let mut sum_abs_diff = 0u64;

    for (&g, &c) in gpu.rgb.iter().zip(cpu.rgb.iter()) {
        let diff = g.abs_diff(c);
        if diff == 0 {
            exact_matches += 1;
        }
        if diff <= MAX_ABS_TOL_LSB {
            within_one_lsb += 1;
        }
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
        sum_abs_diff += u64::from(diff);
    }

    ParityStats {
        total_channels,
        exact_matches,
        within_one_lsb,
        max_abs_diff,
        mean_abs_diff: sum_abs_diff as f64 / total_channels as f64,
    }
}

fn assert_crt_parity(label: &str, gpu: &Frame, cpu: &Frame) {
    let stats = compare_frames(gpu, cpu);
    let pct_within_one = 100.0 * stats.within_one_lsb as f64 / stats.total_channels as f64;
    let pct_exact = 100.0 * stats.exact_matches as f64 / stats.total_channels as f64;
    println!(
        "[{label}] exact={pct_exact:.3}%, <=1 LSB={pct_within_one:.4}%, max_diff={}, mean_abs={:.6} LSB",
        stats.max_abs_diff, stats.mean_abs_diff
    );
    assert!(
        pct_within_one >= MIN_WITHIN_ONE_LSB_PCT,
        "{label}: only {pct_within_one:.4}% within 1 LSB (< {MIN_WITHIN_ONE_LSB_PCT}%)"
    );
    assert!(
        stats.mean_abs_diff < MAX_MEAN_ABS_LSB,
        "{label}: mean abs error {:.6} >= {MAX_MEAN_ABS_LSB}",
        stats.mean_abs_diff
    );
}

fn smooth_gradient_frame(w: usize, h: usize) -> Frame {
    let mut frame = Frame::new(w, h);
    for row in 0..h {
        let fy = row as f32 / (h - 1) as f32;
        for col in 0..w {
            let fx = col as f32 / (w - 1) as f32;
            let r = (0.1 + 0.8 * fx * (1.0 - 0.3 * fy)).clamp(0.0, 1.0);
            let g = (0.15 + 0.75 * fy).clamp(0.0, 1.0);
            let b = (0.2 + 0.7 * (1.0 - fx) * (0.5 + 0.5 * fy)).clamp(0.0, 1.0);
            let idx = (row * w + col) * 3;
            frame.rgb[idx] = (r * 255.0 + 0.5) as u8;
            frame.rgb[idx + 1] = (g * 255.0 + 0.5) as u8;
            frame.rgb[idx + 2] = (b * 255.0 + 0.5) as u8;
        }
    }
    frame
}

#[test]
fn crt_ideal_bypass_is_bit_exact_ntsc_and_pal() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let p = InterferenceParams::default();
    assert!(!p.crt_on());

    // NTSC: test_pattern and smooth gradient
    let ntsc_kernel = CrtKernel::new(&gpu, CrtConfig::ntsc(p.clone())).expect("NTSC CrtKernel");
    for (name, frame) in [
        ("ntsc_test_pattern", ntsc::video::test_pattern()),
        (
            "ntsc_gradient",
            smooth_gradient_frame(ntsc::consts::ACTIVE_W, ntsc::consts::ACTIVE_H),
        ),
    ] {
        let bb = ntsc::video::encode_frame(&frame);
        let gpu_frame = ntsc_kernel.run_ntsc(&gpu, &bb, 0).expect("run_ntsc");
        let cpu_frame = ntsc::crt::scan_to_frame(&bb, 0, &p);
        let stats = compare_frames(&gpu_frame, &cpu_frame);
        println!(
            "[ideal:{name}] exact={}/{}, max_diff={}",
            stats.exact_matches, stats.total_channels, stats.max_abs_diff
        );
        assert_eq!(stats.max_abs_diff, 0, "expected bit-exact bypass for {name}");
    }

    // PAL: test_pattern and smooth gradient
    let pal_kernel = CrtKernel::new(&gpu, CrtConfig::pal(p.clone())).expect("PAL CrtKernel");
    for (name, frame) in [
        ("pal_test_pattern", pal::video::test_pattern()),
        (
            "pal_gradient",
            smooth_gradient_frame(pal::consts::ACTIVE_W, pal::consts::ACTIVE_H),
        ),
    ] {
        let bb = pal::video::encode_frame(&frame);
        let gpu_frame = pal_kernel.run_pal(&gpu, &bb, 0).expect("run_pal");
        let cpu_frame = pal::crt::scan_to_frame(&bb, 0, &p);
        let stats = compare_frames(&gpu_frame, &cpu_frame);
        println!(
            "[ideal:{name}] exact={}/{}, max_diff={}",
            stats.exact_matches, stats.total_channels, stats.max_abs_diff
        );
        assert_eq!(stats.max_abs_diff, 0, "expected bit-exact bypass for {name}");
    }
}

#[test]
fn crt_active_neodymium_magnet_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let ntsc_bb = ntsc::video::encode_frame(&ntsc::video::test_pattern());
    let pal_bb = pal::video::encode_frame(&pal::video::test_pattern());

    let cases = [
        (
            "near_neck_on_axis",
            CrtMagnet {
                kind: MagnetKind::Neodymium,
                z_m: 0.05,
                rho_m: 0.03,
                angle_deg: 0.0,
            },
        ),
        (
            "screen_face_radial",
            CrtMagnet {
                kind: MagnetKind::Neodymium,
                z_m: 0.35,
                rho_m: 0.14,
                angle_deg: 35.0,
            },
        ),
        (
            "near_screen_edge_strong",
            CrtMagnet {
                kind: MagnetKind::Neodymium,
                z_m: 0.34,
                rho_m: 0.10,
                angle_deg: -25.0,
            },
        ),
    ];

    for (name, magnet) in cases {
        let mut p = InterferenceParams::default();
        p.crt.magnet = magnet;

        let ntsc_kernel =
            CrtKernel::new(&gpu, CrtConfig::ntsc(p.clone())).expect("NTSC magnet kernel");
        let gpu_ntsc = ntsc_kernel.run_ntsc(&gpu, &ntsc_bb, 0).expect("run_ntsc");
        let cpu_ntsc = ntsc::crt::scan_to_frame(&ntsc_bb, 0, &p);
        assert_crt_parity(&format!("magnet_ntsc_{name}"), &gpu_ntsc, &cpu_ntsc);

        let pal_kernel =
            CrtKernel::new(&gpu, CrtConfig::pal(p.clone())).expect("PAL magnet kernel");
        let gpu_pal = pal_kernel.run_pal(&gpu, &pal_bb, 0).expect("run_pal");
        let cpu_pal = pal::crt::scan_to_frame(&pal_bb, 0, &p);
        assert_crt_parity(&format!("magnet_pal_{name}"), &gpu_pal, &cpu_pal);
    }
}

#[test]
fn crt_active_stray_field_per_row_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let ntsc_bb = ntsc::video::encode_frame(&ntsc::video::test_pattern());
    let pal_bb = pal::video::encode_frame(&pal::video::test_pattern());

    let p_ntsc = InterferenceParams {
        mains: MainsParams {
            freq_hz: 60.0,
            phase: 0.45,
            stray_field_ut: 80.0,
            stray_angle_deg: 30.0,
            ..MainsParams::default()
        },
        ..InterferenceParams::default()
    };

    let ntsc_kernel =
        CrtKernel::new(&gpu, CrtConfig::ntsc(p_ntsc.clone())).expect("NTSC stray kernel");
    for frame_idx in [0, 7] {
        let gpu_frame = ntsc_kernel
            .run_ntsc(&gpu, &ntsc_bb, frame_idx)
            .expect("run_ntsc");
        let cpu_frame = ntsc::crt::scan_to_frame(&ntsc_bb, frame_idx, &p_ntsc);
        assert_crt_parity(&format!("stray_ntsc_f{frame_idx}"), &gpu_frame, &cpu_frame);
    }

    let p_pal = InterferenceParams {
        mains: MainsParams {
            freq_hz: 50.0,
            phase: 1.1,
            stray_field_ut: 80.0,
            stray_angle_deg: 125.0,
            ..MainsParams::default()
        },
        ..InterferenceParams::default()
    };

    let pal_kernel =
        CrtKernel::new(&gpu, CrtConfig::pal(p_pal.clone())).expect("PAL stray kernel");
    for frame_idx in [0, 7] {
        let gpu_frame = pal_kernel
            .run_pal(&gpu, &pal_bb, frame_idx)
            .expect("run_pal");
        let cpu_frame = pal::crt::scan_to_frame(&pal_bb, frame_idx, &p_pal);
        assert_crt_parity(&format!("stray_pal_f{frame_idx}"), &gpu_frame, &cpu_frame);
    }
}

#[test]
fn crt_combined_approaching_magnet_and_stray_multiframe_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let ntsc_bb = ntsc::video::encode_frame(&ntsc::video::test_pattern());
    let pal_bb = pal::video::encode_frame(&pal::video::test_pattern());

    let mut p_ntsc = InterferenceParams {
        approach_s: 2.0,
        ..InterferenceParams::default()
    };
    p_ntsc.crt.magnet = CrtMagnet {
        kind: MagnetKind::Neodymium,
        z_m: 0.34,
        rho_m: 0.12,
        angle_deg: 42.0,
    };
    p_ntsc.mains = MainsParams {
        freq_hz: 60.0,
        phase: 0.25,
        stray_field_ut: 80.0,
        stray_angle_deg: 65.0,
        ..MainsParams::default()
    };

    let mut p_pal = p_ntsc.clone();
    p_pal.mains.freq_hz = 50.0;

    let ntsc_kernel =
        CrtKernel::new(&gpu, CrtConfig::ntsc(p_ntsc.clone())).expect("NTSC combined kernel");
    let pal_kernel =
        CrtKernel::new(&gpu, CrtConfig::pal(p_pal.clone())).expect("PAL combined kernel");

    for frame_idx in [0, 5, 100] {
        let gpu_ntsc = ntsc_kernel
            .run_ntsc(&gpu, &ntsc_bb, frame_idx)
            .expect("run_ntsc");
        let cpu_ntsc = ntsc::crt::scan_to_frame(&ntsc_bb, frame_idx, &p_ntsc);
        assert_crt_parity(&format!("combined_ntsc_f{frame_idx}"), &gpu_ntsc, &cpu_ntsc);

        let gpu_pal = pal_kernel
            .run_pal(&gpu, &pal_bb, frame_idx)
            .expect("run_pal");
        let cpu_pal = pal::crt::scan_to_frame(&pal_bb, frame_idx, &p_pal);
        assert_crt_parity(&format!("combined_pal_f{frame_idx}"), &gpu_pal, &cpu_pal);
    }
}

#[test]
fn crt_encode_with_workspace_single_encoder_and_validation() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let mut p = InterferenceParams {
        approach_s: 2.0,
        ..InterferenceParams::default()
    };
    p.crt.magnet = CrtMagnet {
        kind: MagnetKind::Fridge,
        z_m: 0.33,
        rho_m: 0.13,
        angle_deg: 15.0,
    };
    p.mains.stray_field_ut = 60.0;

    let kernel = CrtKernel::new(&gpu, CrtConfig::ntsc(p.clone())).expect("CrtKernel::new");
    let ws_a = CrtWorkspace::new(&gpu, VideoStandard::Ntsc).expect("ws_a");
    let ws_b = CrtWorkspace::new(&gpu, VideoStandard::Ntsc).expect("ws_b");

    let bb = ntsc::video::encode_frame(&ntsc::video::test_pattern());
    let bb_y = gpu.upload_f32(&bb.y, "test_bb_y");
    let bb_cu = gpu.upload_f32(&bb.cu, "test_bb_cu");
    let bb_cv = gpu.upload_f32(&bb.cv, "test_bb_cv");

    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("multi_frame_crt"),
        });
    kernel
        .encode_with_workspace(
            &gpu,
            &mut encoder,
            &ws_a,
            &bb_y,
            &bb_cu,
            &bb_cv,
            0,
            ws_a.output_buffer(),
        )
        .expect("encode frame 0");
    kernel
        .encode_with_workspace(
            &gpu,
            &mut encoder,
            &ws_a,
            &bb_y,
            &bb_cu,
            &bb_cv,
            100,
            ws_b.output_buffer(),
        )
        .expect("encode frame 100");
    gpu.queue().submit(std::iter::once(encoder.finish()));

    let gpu_f0 = ws_a.download_frame(&gpu).expect("download f0");
    let gpu_f100 = ws_b.download_frame(&gpu).expect("download f100");
    assert_crt_parity(
        "single_encoder_f0",
        &gpu_f0,
        &ntsc::crt::scan_to_frame(&bb, 0, &p),
    );
    assert_crt_parity(
        "single_encoder_f100",
        &gpu_f100,
        &ntsc::crt::scan_to_frame(&bb, 100, &p),
    );

    // Validation checks
    assert!(matches!(
        kernel.run_pal(&gpu, &pal::video::Baseband::blank(), 0),
        Err(GpuError::InvalidInput(_))
    ));
    let pal_ws = CrtWorkspace::new(&gpu, VideoStandard::Pal).expect("pal_ws");
    let mut bad_enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    assert!(matches!(
        kernel.encode_with_workspace(
            &gpu,
            &mut bad_enc,
            &pal_ws,
            &bb_y,
            &bb_cu,
            &bb_cv,
            0,
            ws_a.output_buffer()
        ),
        Err(GpuError::InvalidInput(_))
    ));

    let mut bad_cfg = CrtConfig::default();
    bad_cfg.interference.crt.anode_kv = -1.0;
    assert!(matches!(
        CrtKernel::new(&gpu, bad_cfg),
        Err(GpuError::InvalidInput(_))
    ));
}

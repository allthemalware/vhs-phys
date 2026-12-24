#![forbid(unsafe_code)]

//! Acceptance and parity tests for the GPU pickup-tube camera stage (`CameraTubeGpu`).

mod common;

use std::sync::mpsc;

use vhsphys_core::frame::Frame;
use vhsphys_core::tube::TubeKind;
use vhsphys_core::{ntsc, pal};
use vhsphys_gpu::{
    BasebandGpu, CameraConfig, CameraLayout, CameraProcessing, CameraTubeGpu, Gpu, GpuTransition,
    RecordConfig, RecordKernel, VideoStandard, unpack_transition,
};

const ALL_ACTIVE_TUBES: [TubeKind; 8] = [
    TubeKind::Plumbicon,
    TubeKind::PlumbiconBias,
    TubeKind::PlumbiconAct,
    TubeKind::PlumbiconDbc,
    TubeKind::Vidicon,
    TubeKind::Newvicon,
    TubeKind::Saticon,
    TubeKind::Chalnicon,
];

fn make_bars_and_spot_frame(w: usize, h: usize, highlight: bool) -> Frame {
    let mut f = Frame::new(w, h);
    let cx = w / 2;
    let cy = h / 2;
    for r in 0..h {
        for x in 0..w {
            let idx = (r * w + x) * 3;
            let bar = (x * 7) / w;
            let (mut red, mut grn, mut blu) = match bar {
                0 => (220u8, 220u8, 220u8),
                1 => (210u8, 195u8, 24u8),
                2 => (24u8, 200u8, 200u8),
                3 => (32u8, 196u8, 32u8),
                4 => (196u8, 32u8, 196u8),
                5 => (210u8, 32u8, 32u8),
                _ => (((x * 240) / w) as u8, 96u8, (240 - (x * 240) / w) as u8),
            };
            if highlight {
                let dx = x.abs_diff(cx);
                let dy = r.abs_diff(cy);
                if dx <= 10 && dy <= 6 {
                    red = 255;
                    grn = 255;
                    blu = 255;
                } else {
                    red = (red / 6).max(8);
                    grn = (grn / 6).max(8);
                    blu = (blu / 6).max(8);
                }
            }
            f.rgb[idx] = red;
            f.rgb[idx + 1] = grn;
            f.rgb[idx + 2] = blu;
        }
    }
    f
}

fn flat_frame(w: usize, h: usize, r: u8, g: u8, b: u8) -> Frame {
    let mut f = Frame::new(w, h);
    for px in f.rgb.as_chunks_mut::<3>().0 {
        px[0] = r;
        px[1] = g;
        px[2] = b;
    }
    f
}

fn target_sig_metrics(
    gpu_rows: &[[Vec<f32>; 3]],
    cpu_rows: &[[Vec<f32>; 3]],
    slots: &[usize],
    pct_tol: f64,
) -> (f64, f64, f64) {
    let mut max_abs = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut within = 0usize;
    let mut count = 0usize;
    for (gr, cr) in gpu_rows.iter().zip(cpu_rows.iter()) {
        for &ch in slots {
            assert_eq!(gr[ch].len(), cr[ch].len(), "channel {ch} width mismatch");
            for (&g, &c) in gr[ch].iter().zip(cr[ch].iter()) {
                assert!(g.is_finite(), "non-finite GPU sample");
                let err = (g as f64 - c as f64).abs();
                if err > max_abs {
                    max_abs = err;
                }
                if err <= pct_tol {
                    within += 1;
                }
                sum_abs += err;
                count += 1;
            }
        }
    }
    let n = count.max(1) as f64;
    (max_abs, sum_abs / n, 100.0 * within as f64 / n)
}

fn row_mean_diff(gpu_rows: &[[Vec<f32>; 3]], cpu_rows: &[[Vec<f32>; 3]]) -> (f64, f64, f64) {
    let mut max_row_mean_err = 0.0f64;
    let mut max_px_err = 0.0f64;
    let mut sum_px_err = 0.0f64;
    let mut count = 0usize;
    for (gr, cr) in gpu_rows.iter().zip(cpu_rows.iter()) {
        for ch in 0..3 {
            let n = gr[ch].len().max(1) as f64;
            let mut gs = 0.0f64;
            let mut cs = 0.0f64;
            for (&g, &c) in gr[ch].iter().zip(cr[ch].iter()) {
                assert!(g.is_finite(), "non-finite video/colour sample");
                gs += g as f64;
                cs += c as f64;
                let d = (g as f64 - c as f64).abs();
                if d > max_px_err {
                    max_px_err = d;
                }
                sum_px_err += d;
                count += 1;
            }
            let rerr = (gs / n - cs / n).abs();
            if rerr > max_row_mean_err {
                max_row_mean_err = rerr;
            }
        }
    }
    (max_row_mean_err, max_px_err, sum_px_err / count.max(1) as f64)
}

#[allow(clippy::too_many_arguments)]
fn assert_bb_row_parity(
    label: &str,
    bb_per_line: usize,
    active_start: usize,
    active_w: usize,
    active_h: usize,
    field_first_line: [usize; 2],
    gpu_bb: (&[f32], &[f32], &[f32]),
    cpu_bb: (&[f32], &[f32], &[f32]),
    max_row_mean_tol: f64,
    max_blank_tol: f64,
) {
    // 1. Check active lines by row mean (cancels zero-mean CPU head-amp noise).
    let mut max_y_rm = 0.0f64;
    let mut max_u_rm = 0.0f64;
    let mut max_v_rm = 0.0f64;
    for r in 0..active_h {
        let line = field_first_line[r & 1] + (r >> 1);
        let s0 = line * bb_per_line + active_start;
        let s1 = s0 + active_w;
        for (idx, (g_slice, c_slice)) in [
            (&gpu_bb.0[s0..s1], &cpu_bb.0[s0..s1]),
            (&gpu_bb.1[s0..s1], &cpu_bb.1[s0..s1]),
            (&gpu_bb.2[s0..s1], &cpu_bb.2[s0..s1]),
        ]
        .into_iter()
        .enumerate()
        {
            let gm: f64 = g_slice.iter().map(|&v| v as f64).sum::<f64>() / active_w as f64;
            let cm: f64 = c_slice.iter().map(|&v| v as f64).sum::<f64>() / active_w as f64;
            let diff = (gm - cm).abs();
            match idx {
                0 => max_y_rm = max_y_rm.max(diff),
                1 => max_u_rm = max_u_rm.max(diff),
                _ => max_v_rm = max_v_rm.max(diff),
            }
        }
    }
    println!(
        "[{label}] baseband row-mean max err: Y={max_y_rm:.5}, Cu={max_u_rm:.5}, Cv={max_v_rm:.5}"
    );
    assert!(max_y_rm <= max_row_mean_tol, "{label}: Y row-mean err {max_y_rm}");
    assert!(max_u_rm <= max_row_mean_tol, "{label}: Cu row-mean err {max_u_rm}");
    assert!(max_v_rm <= max_row_mean_tol, "{label}: Cv row-mean err {max_v_rm}");

    // 2. Check vertical blanking lines (lines 0..15) preserve sync/burst exactly.
    let vblank_end = 15 * bb_per_line;
    let mut max_blank_err = 0.0f64;
    for plane in [
        (&gpu_bb.0[..vblank_end], &cpu_bb.0[..vblank_end]),
        (&gpu_bb.1[..vblank_end], &cpu_bb.1[..vblank_end]),
        (&gpu_bb.2[..vblank_end], &cpu_bb.2[..vblank_end]),
    ] {
        for (&g, &c) in plane.0.iter().zip(plane.1.iter()) {
            max_blank_err = max_blank_err.max((g as f64 - c as f64).abs());
        }
    }
    assert!(
        max_blank_err <= max_blank_tol,
        "{label}: vblank max err {max_blank_err} > {max_blank_tol}"
    );
}

#[test]
fn camera_off_returns_none() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    for std in [VideoStandard::Ntsc, VideoStandard::Pal] {
        let cfg = CameraConfig {
            standard: std,
            tube: TubeKind::Off,
            ..CameraConfig::default()
        };
        assert!(
            CameraTubeGpu::new(&gpu, &cfg).expect("new").is_none(),
            "TubeKind::Off must return None for {std:?}"
        );
    }
}

#[test]
fn camera_all_eight_tubes_ntsc_read_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let w = ntsc::consts::ACTIVE_W;
    let h = ntsc::consts::ACTIVE_H;
    let bars = make_bars_and_spot_frame(w, h, false);
    let grey = flat_frame(w, h, 140, 140, 140);
    let black = flat_frame(w, h, 0, 0, 0);

    for tube in ALL_ACTIVE_TUBES {
        let params = ntsc::camera::CameraParams {
            tube,
            ..ntsc::camera::CameraParams::default()
        };
        let mut cpu = ntsc::camera::CameraTube::seeded(&params, 7).expect("cpu cam");
        let cfg = CameraConfig::from_ntsc(&params)
            .with_seed(7)
            .with_noise_enabled(false);
        let mut gpu_cam = CameraTubeGpu::new(&gpu, &cfg).expect("gpu new").expect("active");

        for ch in 0..3 {
            let b_err = (gpu_cam.black()[ch] - cpu.black()[ch]).abs();
            assert!(
                b_err < 1.0e-3,
                "{tube:?}: settled black[{ch}] err {b_err} (gpu={}, cpu={})",
                gpu_cam.black()[ch],
                cpu.black()[ch]
            );
        }

        for (step_name, frame) in [("bars", &bars), ("grey", &grey), ("black_lag", &black)] {
            let c_sig = cpu.read(frame, frame);
            let g_sig = gpu_cam
                .read(&gpu, &frame.rgb, &frame.rgb)
                .expect("gpu read");
            let (max_err, mean_err, _) =
                target_sig_metrics(&g_sig.rows, &c_sig.rows, &[0, 1, 2], 0.05);
            println!("[{tube:?}/{step_name}] read max_err={max_err:.5} nA, mean_err={mean_err:.6} nA");
            assert!(
                max_err < 0.05,
                "{tube:?}/{step_name}: read max_err {max_err} >= 0.05 nA"
            );
        }
    }
}

#[test]
fn camera_pal_three_tube_and_stripe_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let w = pal::consts::ACTIVE_W;
    let h = pal::consts::ACTIVE_H;
    let bars = make_bars_and_spot_frame(w, h, false);

    // 1. PAL ThreeTube PlumbiconAct
    let params_3 = pal::camera::CameraParams {
        tube: TubeKind::PlumbiconAct,
        layout: pal::camera::Layout::ThreeTube,
        ..pal::camera::CameraParams::default()
    };
    let mut cpu_3 = pal::camera::CameraTube::seeded(&params_3, 11).expect("pal cpu");
    let mut gpu_3 = CameraTubeGpu::new(
        &gpu,
        &CameraConfig::from_pal(&params_3)
            .with_seed(11)
            .with_noise_enabled(false),
    )
    .expect("gpu")
    .expect("active");

    for _ in 0..2 {
        let c_sig = cpu_3.read(&bars, &bars);
        let g_sig = gpu_3.read(&gpu, &bars.rgb, &bars.rgb).expect("gpu read");
        let (max_err, _, _) = target_sig_metrics(&g_sig.rows, &c_sig.rows, &[0, 1, 2], 0.05);
        assert!(max_err < 0.05, "PAL ThreeTube read max_err={max_err}");
    }
    let c_bb_3 = cpu_3.encode_baseband(&bars);
    let g_bb_3 = gpu_3.encode_baseband(&gpu, &bars.rgb).expect("gpu bb");
    assert_bb_row_parity(
        "PAL ThreeTube PlumbiconAct",
        pal::consts::BB_PER_LINE,
        pal::consts::ACTIVE_START,
        w,
        h,
        pal::consts::FIELD_FIRST_LINE,
        (&g_bb_3.y, &g_bb_3.cu, &g_bb_3.cv),
        (&c_bb_3.y, &c_bb_3.cu, &c_bb_3.cv),
        0.5,
        1.0e-5,
    );
    // Verify PAL line 623 half-line equalising region after sample 566_475 matches reference blank.
    let pal_blank = {
        let mut b = pal::video::Baseband::blank();
        pal::video::write_standard_burst(&mut b);
        b
    };
    for idx in 566_475..pal::consts::FRAME_BB {
        assert_eq!(g_bb_3.y[idx], pal_blank.y[idx], "PAL half-line modified at {idx}");
    }

    // 2. PAL Stripe Saticon
    let params_s = pal::camera::CameraParams {
        tube: TubeKind::Saticon,
        layout: pal::camera::Layout::Stripe,
        ..pal::camera::CameraParams::default()
    };
    let mut cpu_s = pal::camera::CameraTube::seeded(&params_s, 13).expect("pal stripe cpu");
    let mut gpu_s = CameraTubeGpu::new(
        &gpu,
        &CameraConfig::from_pal(&params_s)
            .with_seed(13)
            .with_noise_enabled(false),
    )
    .expect("gpu")
    .expect("active");

    let c_col = cpu_s.stripe_colour(&bars, &bars).expect("cpu colour");
    let g_col = gpu_s
        .stripe_colour(&gpu, &bars.rgb, &bars.rgb)
        .expect("gpu")
        .expect("stripe");
    let (rm, px, _) = row_mean_diff(&g_col, &c_col);
    println!("[PAL Stripe Saticon stripe_colour] row_mean_err={rm:.5}, max_px_err={px:.5}");
    assert!(rm < 0.01, "PAL stripe_colour row_mean_err={rm}");
}

#[test]
fn camera_blooming_act_dbc_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let w = ntsc::consts::ACTIVE_W;
    let h = ntsc::consts::ACTIVE_H;
    let spot = make_bars_and_spot_frame(w, h, true);

    let cases = [
        ("Plumbicon_bloom", TubeKind::Plumbicon, 1.0, 3.0),
        ("PlumbiconAct_over", TubeKind::PlumbiconAct, 0.0, 3.0),
        ("PlumbiconDbc_bloom", TubeKind::PlumbiconDbc, 0.5, 3.0),
    ];
    for (name, tube, blooming, iris_stops) in cases {
        let params = ntsc::camera::CameraParams {
            tube,
            blooming,
            iris_stops,
            ..ntsc::camera::CameraParams::default()
        };
        let mut cpu = ntsc::camera::CameraTube::seeded(&params, 1).expect("cpu");
        let mut gpu_cam = CameraTubeGpu::new(
            &gpu,
            &CameraConfig::from_ntsc(&params).with_noise_enabled(false),
        )
        .expect("gpu")
        .expect("active");

        for frame_i in 0..3 {
            let c_sig = cpu.read(&spot, &spot);
            let g_sig = gpu_cam
                .read(&gpu, &spot.rgb, &spot.rgb)
                .expect("gpu read");
            let (max_err, mean_err, within_pct) =
                target_sig_metrics(&g_sig.rows, &c_sig.rows, &[0, 1, 2], 0.25);
            println!(
                "[{name} f{frame_i}] read max_err={max_err:.4} nA, mean_err={mean_err:.6} nA, <=0.25nA={within_pct:.3}%"
            );
            assert!(
                mean_err < 0.08,
                "{name} f{frame_i} mean_err={mean_err}"
            );
            assert!(
                within_pct >= 99.5,
                "{name} f{frame_i} within_0.25nA={within_pct}%"
            );
        }
    }
}

#[test]
fn camera_retention_burn_idle_and_warmup_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let w = ntsc::consts::ACTIVE_W;
    let h = ntsc::consts::ACTIVE_H;
    let spot = make_bars_and_spot_frame(w, h, true);
    let dark = flat_frame(w, h, 0, 0, 0);

    // 1. Vidicon highlight burn + 30-min idle(1800.0) recovery
    let burn_params = ntsc::camera::CameraParams {
        tube: TubeKind::Vidicon,
        iris_stops: 2.5,
        ..ntsc::camera::CameraParams::default()
    };
    let mut cpu_v = ntsc::camera::CameraTube::seeded(&burn_params, 2).expect("cpu");
    let mut gpu_v = CameraTubeGpu::new(
        &gpu,
        &CameraConfig::from_ntsc(&burn_params).with_noise_enabled(false),
    )
    .expect("gpu")
    .expect("active");

    for _ in 0..6 {
        let _ = cpu_v.read(&spot, &spot);
        let _ = gpu_v.read(&gpu, &spot.rgb, &spot.rgb).expect("gpu read");
    }
    cpu_v.idle(1800.0);
    gpu_v.idle(&gpu, 1800.0);
    let c_after = cpu_v.read(&dark, &dark);
    let g_after = gpu_v.read(&gpu, &dark.rgb, &dark.rgb).expect("gpu read");
    let (max_err, mean_err, _) =
        target_sig_metrics(&g_after.rows, &c_after.rows, &[0, 1, 2], 0.05);
    println!("[Vidicon burn+idle1800] max_err={max_err:.5} nA, mean_err={mean_err:.6} nA");
    assert!(max_err < 0.05, "burn+idle max_err={max_err}");

    // 2. Cold start warm-up + beam off dark integration + iris_stops update
    let cold_params = ntsc::camera::CameraParams {
        tube: TubeKind::Plumbicon,
        temperature_c: 30.0,
        cold_start_c: Some(5.0),
        ..ntsc::camera::CameraParams::default()
    };
    let mut cpu_c = ntsc::camera::CameraTube::seeded(&cold_params, 3).expect("cpu");
    let mut gpu_c = CameraTubeGpu::new(
        &gpu,
        &CameraConfig::from_ntsc(&cold_params).with_noise_enabled(false),
    )
    .expect("gpu")
    .expect("active");

    cpu_c.set_beam_on(false);
    gpu_c.set_beam_on(false);
    for _ in 0..2 {
        let c0 = cpu_c.read(&spot, &spot);
        let g0 = gpu_c.read(&gpu, &spot.rgb, &spot.rgb).expect("gpu read");
        let (me, _, _) = target_sig_metrics(&g0.rows, &c0.rows, &[0, 1, 2], 0.01);
        assert_eq!(me, 0.0, "beam off must produce 0 signal");
    }
    cpu_c.idle(3.0);
    gpu_c.idle(&gpu, 3.0);
    cpu_c.set_beam_on(true);
    gpu_c.set_beam_on(true);
    cpu_c.set_iris_stops(-1.0);
    gpu_c.set_iris_stops(&gpu, -1.0);

    let c_flash = cpu_c.read(&spot, &spot);
    let g_flash = gpu_c.read(&gpu, &spot.rgb, &spot.rgb).expect("gpu read");
    let (max_err_c, mean_err_c, _) =
        target_sig_metrics(&g_flash.rows, &c_flash.rows, &[0, 1, 2], 0.1);
    println!("[ColdStart+BeamOff+Iris] max_err={max_err_c:.5} nA, mean_err={mean_err_c:.6} nA");
    assert!(max_err_c < 0.1, "cold/beam-off/iris max_err={max_err_c}");
}

fn global_channel_mean_diff(gpu_rows: &[[Vec<f32>; 3]], cpu_rows: &[[Vec<f32>; 3]]) -> f64 {
    let mut gs = [0.0f64; 3];
    let mut cs = [0.0f64; 3];
    let mut count = [0usize; 3];
    for (gr, cr) in gpu_rows.iter().zip(cpu_rows.iter()) {
        for ch in 0..3 {
            gs[ch] += gr[ch].iter().map(|&v| v as f64).sum::<f64>();
            cs[ch] += cr[ch].iter().map(|&v| v as f64).sum::<f64>();
            count[ch] += gr[ch].len();
        }
    }
    (0..3)
        .map(|ch| ((gs[ch] - cs[ch]) / count[ch].max(1) as f64).abs())
        .fold(0.0f64, f64::max)
}

#[test]
fn camera_stripe_layout_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let w = ntsc::consts::ACTIVE_W;
    let h = ntsc::consts::ACTIVE_H;
    let bars = make_bars_and_spot_frame(w, h, false);

    for tube in [TubeKind::Saticon, TubeKind::Vidicon] {
        let params = ntsc::camera::CameraParams {
            tube,
            layout: ntsc::camera::Layout::Stripe,
            processing: ntsc::camera_processing::Processing::Consumer,
            ..ntsc::camera::CameraParams::default()
        };
        let mut cpu = ntsc::camera::CameraTube::seeded(&params, 21).expect("cpu");
        let mut gpu_cam = CameraTubeGpu::new(
            &gpu,
            &CameraConfig::from_ntsc(&params).with_seed(21),
        )
        .expect("gpu")
        .expect("active");

        let ca = cpu.stripe_alignment().expect("cpu align");
        let ga = gpu_cam.stripe_alignment().expect("gpu align");
        assert!(
            (ga.carrier_gain - ca.carrier_gain).abs() < 0.01,
            "{tube:?} carrier_gain gpu={} cpu={}",
            ga.carrier_gain,
            ca.carrier_gain
        );

        let c_sig = cpu.read(&bars, &bars);
        let g_sig = gpu_cam.read(&gpu, &bars.rgb, &bars.rgb).expect("read");
        let (max_read_err, _, _) = target_sig_metrics(
            &g_sig.rows,
            &c_sig.rows,
            &[ntsc::camera::STRIPE_SLOT],
            0.05,
        );
        assert!(max_read_err < 0.05, "{tube:?} stripe read err {max_read_err}");

        let c_col = cpu.stripe_colour(&bars, &bars).expect("cpu colour");
        let g_col = gpu_cam
            .stripe_colour(&gpu, &bars.rgb, &bars.rgb)
            .expect("gpu")
            .expect("colour");
        let gm_col = global_channel_mean_diff(&g_col, &c_col);
        let (rm_col, _, _) = row_mean_diff(&g_col, &c_col);
        assert!(gm_col < 0.005, "{tube:?} stripe_colour global_mean={gm_col}");
        assert!(rm_col < 0.035, "{tube:?} stripe_colour rm={rm_col}");

        let c_vid = cpu.video(&bars, &bars);
        let g_vid = gpu_cam.video(&gpu, &bars.rgb, &bars.rgb).expect("video");
        let gm_vid = global_channel_mean_diff(&g_vid.rows, &c_vid.rows);
        let (rm_vid, _, _) = row_mean_diff(&g_vid.rows, &c_vid.rows);
        println!(
            "[Stripe {tube:?}] read_max={max_read_err:.5}, colour(gm={gm_col:.5}, rm={rm_col:.5}), video(gm={gm_vid:.5}, rm={rm_vid:.5})"
        );
        assert!(gm_vid < 0.005, "{tube:?} stripe video global_mean={gm_vid}");
        assert!(rm_vid < 0.035, "{tube:?} stripe video rm={rm_vid}");
    }
}

#[test]
fn camera_spectral_and_geometry_studio_and_consumer_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let w = ntsc::consts::ACTIVE_W;
    let h = ntsc::consts::ACTIVE_H;
    let f0 = make_bars_and_spot_frame(w, h, false);
    let f1 = make_bars_and_spot_frame(w, h, true);

    // 1. Studio ThreeTube PlumbiconDbc with spectral + geometry + blooming + interlaced motion
    let studio_p = ntsc::camera::CameraParams {
        tube: TubeKind::PlumbiconDbc,
        layout: ntsc::camera::Layout::ThreeTube,
        processing: ntsc::camera_processing::Processing::Studio,
        spectral: true,
        geometry: true,
        blooming: 0.4,
        iris_stops: 0.5,
        ..ntsc::camera::CameraParams::default()
    };
    let mut cpu_st = ntsc::camera::CameraTube::seeded(&studio_p, 31).expect("cpu");
    let mut gpu_st = CameraTubeGpu::new(
        &gpu,
        &CameraConfig::from_ntsc(&studio_p)
            .with_seed(31)
            .with_noise_enabled(false),
    )
    .expect("gpu")
    .expect("active");

    let c_sig = cpu_st.read(&f0, &f1);
    let g_sig = gpu_st.read(&gpu, &f0.rgb, &f1.rgb).expect("gpu read");
    let (max_e, mean_e, within_e) =
        target_sig_metrics(&g_sig.rows, &c_sig.rows, &[0, 1, 2], 1.0);
    println!(
        "[Studio Spectral+Geom+Bloom read] max_err={max_e:.4} nA, mean_err={mean_e:.5} nA, <=1.0nA={within_e:.3}%"
    );
    assert!(mean_e < 0.15, "Studio geom mean_err={mean_e}");
    assert!(within_e >= 99.5, "Studio geom <=1.0nA={within_e:.3}%");

    let c_bb = cpu_st.encode_fields(&f0, &f1);
    let g_bb = gpu_st.encode_fields(&gpu, &f0.rgb, &f1.rgb).expect("gpu bb");
    assert_bb_row_parity(
        "Studio Spectral+Geom Baseband",
        ntsc::consts::BB_PER_LINE,
        ntsc::consts::ACTIVE_START,
        w,
        h,
        ntsc::consts::FIELD_FIRST_LINE,
        (&g_bb.y, &g_bb.cu, &g_bb.cv),
        (&c_bb.y, &c_bb.cu, &c_bb.cv),
        1.2,
        1.0e-5,
    );

    // 2. Consumer Stripe Vidicon with geometry (veil + halation + shading + deflection)
    let cons_p = ntsc::camera::CameraParams {
        tube: TubeKind::Vidicon,
        layout: ntsc::camera::Layout::Stripe,
        processing: ntsc::camera_processing::Processing::Consumer,
        spectral: true,
        geometry: true,
        ..ntsc::camera::CameraParams::default()
    };
    let mut cpu_co = ntsc::camera::CameraTube::seeded(&cons_p, 33).expect("cpu");
    let mut gpu_co = CameraTubeGpu::new(
        &gpu,
        &CameraConfig::from_ntsc(&cons_p)
            .with_seed(33)
            .with_noise_enabled(false),
    )
    .expect("gpu")
    .expect("active");

    let c_cs = cpu_co.read(&f0, &f0);
    let g_cs = gpu_co.read(&gpu, &f0.rgb, &f0.rgb).expect("gpu read");
    let (max_ec, mean_ec, _) = target_sig_metrics(
        &g_cs.rows,
        &c_cs.rows,
        &[ntsc::camera::STRIPE_SLOT],
        0.5,
    );
    println!("[Consumer Stripe+Geom read] max_err={max_ec:.4} nA, mean_err={mean_ec:.5} nA");
    assert!(mean_ec < 0.15, "Consumer stripe geom mean_err={mean_ec}");

    let c_cv = cpu_co.video(&f0, &f0);
    let g_cv = gpu_co.video(&gpu, &f0.rgb, &f0.rgb).expect("video");
    let (rm_cv, _, _) = row_mean_diff(&g_cv.rows, &c_cv.rows);
    println!("[Consumer Stripe+Geom video] row_mean_err={rm_cv:.5}");
    assert!(rm_vid_ok(rm_cv), "Consumer stripe geom video rm={rm_cv}");
}

fn rm_vid_ok(rm: f64) -> bool {
    rm < 0.025
}

#[test]
fn camera_head_amp_philox_noise_reproducibility_and_stats() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let w = ntsc::consts::ACTIVE_W;
    let h = ntsc::consts::ACTIVE_H;
    let dark = flat_frame(w, h, 16, 16, 16);
    let bright = flat_frame(w, h, 240, 240, 240);

    let base_cfg = CameraConfig {
        standard: VideoStandard::Ntsc,
        tube: TubeKind::Plumbicon,
        layout: CameraLayout::ThreeTube,
        processing: CameraProcessing::Studio,
        ..CameraConfig::default()
    };

    let mut clean = CameraTubeGpu::new(&gpu, &base_cfg.clone().with_noise_enabled(false))
        .expect("new")
        .expect("active");
    let mut noisy_a1 = CameraTubeGpu::new(&gpu, &base_cfg.clone().with_seed(42))
        .expect("new")
        .expect("active");
    let mut noisy_a2 = CameraTubeGpu::new(&gpu, &base_cfg.clone().with_seed(42))
        .expect("new")
        .expect("active");
    let mut noisy_b = CameraTubeGpu::new(&gpu, &base_cfg.with_seed(99))
        .expect("new")
        .expect("active");

    let vc_dark = clean.video(&gpu, &dark.rgb, &dark.rgb).expect("clean dark");
    let va1_dark = noisy_a1.video(&gpu, &dark.rgb, &dark.rgb).expect("a1 dark");
    let va2_dark = noisy_a2.video(&gpu, &dark.rgb, &dark.rgb).expect("a2 dark");
    let vb_dark = noisy_b.video(&gpu, &dark.rgb, &dark.rgb).expect("b dark");

    // Identical seeds produce identical output.
    assert_eq!(va1_dark.rows, va2_dark.rows, "same Philox seed must be bit-exact");
    // Different seeds produce distinct noise realisations.
    assert_ne!(va1_dark.rows, vb_dark.rows, "different Philox seeds must differ");

    // Measure noise std in dark vs bright centre region (shot noise grows with photocurrent).
    let roi_var = |noisy: &[ [Vec<f32>; 3] ], ref_clean: &[ [Vec<f32>; 3] ]| -> (f64, f64) {
        let mut sum = 0.0f64;
        let mut sum2 = 0.0f64;
        let mut n = 0usize;
        for (nr, cr) in noisy[60..420].iter().zip(ref_clean[60..420].iter()) {
            for (&nv, &cv) in nr[1][80..680].iter().zip(cr[1][80..680].iter()) {
                let d = (nv - cv) as f64;
                sum += d;
                sum2 += d * d;
                n += 1;
            }
        }
        let mean = sum / n as f64;
        let var = sum2 / n as f64 - mean * mean;
        (mean, var)
    };

    let (mean_d, var_d) = roi_var(&va1_dark.rows, &vc_dark.rows);
    let vc_bright = clean.video(&gpu, &bright.rgb, &bright.rgb).expect("clean bright");
    let va1_bright = noisy_a1.video(&gpu, &bright.rgb, &bright.rgb).expect("a1 bright");
    let (mean_b, var_b) = roi_var(&va1_bright.rows, &vc_bright.rows);

    println!(
        "[Philox Noise Stats] dark mean={mean_d:.6} std={:.6}; bright mean={mean_b:.6} std={:.6}",
        var_d.sqrt(),
        var_b.sqrt()
    );
    assert!(mean_d.abs() < 1.0e-3, "dark noise mean {mean_d}");
    assert!(mean_b.abs() < 1.0e-3, "bright noise mean {mean_b}");
    assert!(var_d > 1.0e-8, "expected non-zero head-amp noise variance");
    assert!(var_b > 0.0 && var_d > var_b * 0.2, "unexpected variance scale");
}

#[test]
fn camera_baseband_vram_chaining_with_record_kernel() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let w = ntsc::consts::ACTIVE_W;
    let h = ntsc::consts::ACTIVE_H;
    let bars = make_bars_and_spot_frame(w, h, false);

    let cfg = CameraConfig {
        standard: VideoStandard::Ntsc,
        tube: TubeKind::PlumbiconAct,
        layout: CameraLayout::ThreeTube,
        processing: CameraProcessing::Studio,
        ..CameraConfig::default()
    }
    .with_noise_enabled(false);
    let mut cam = CameraTubeGpu::new(&gpu, &cfg).expect("cam").expect("active");

    let bb_gpu = BasebandGpu::new(&gpu, VideoStandard::Ntsc);
    cam.encode_baseband_to_vram(&gpu, &bars.rgb, &bb_gpu)
        .expect("encode_baseband_to_vram");

    let rec_cfg = RecordConfig::default();
    let rec = RecordKernel::new(&gpu, &rec_cfg).expect("record kernel");
    let n_rf = (ntsc::consts::FRAME_BB - 2 * rec_cfg.pad_bb()) * ntsc::consts::OS;
    let max_tr = 500_000usize;
    let tr_buf = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("cam_rec_tr"),
        size: (max_tr * std::mem::size_of::<GpuTransition>()) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let count_buf = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("cam_rec_count"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let (y_buf, cu_buf, cv_buf) = bb_gpu.buffers();
    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cam_to_record"),
        });
    rec.encode(
        &gpu,
        &mut encoder,
        y_buf,
        cu_buf,
        cv_buf,
        &tr_buf,
        &count_buf,
        0,
        0,
        n_rf,
    )
    .expect("vram encode");
    gpu.queue().submit(Some(encoder.finish()));

    let cnt = read_u32_count(&gpu, &count_buf) as usize;
    assert!(cnt > 100, "expected transitions from camera VRAM baseband, got {cnt}");
    let tr_vram = read_transitions(&gpu, &tr_buf, cnt);

    // Compare against downloading the same BasebandGpu buffers and calling RecordKernel::run.
    let bb_dl = bb_gpu.download(&gpu);
    let tr_run = rec
        .run(&gpu, &bb_dl.y, &bb_dl.cu, &bb_dl.cv, 0, 0, n_rf)
        .expect("record run");
    assert_eq!(tr_vram.len(), tr_run.len(), "VRAM vs run transition count mismatch");
    for (i, (&a, &b)) in tr_vram.iter().zip(tr_run.iter()).enumerate() {
        let (ta, sa) = unpack_transition(a);
        let (tb, sb) = unpack_transition(b);
        assert_eq!(sa, sb, "polarity mismatch at {i}");
        assert!((ta - tb).abs() <= 1.0e-7, "timing mismatch at {i}: {ta} vs {tb}");
    }
    println!("[VRAM Camera->Record] chained {cnt} transitions identically in VRAM");
}

fn get_portable_gpu() -> Option<Gpu> {
    common::get_gpu()?;
    let pgpu = Gpu::new_portable().expect("portable GPU context failed");
    assert!(!pgpu.has_shader_f64(), "portable GPU must disable SHADER_F64");
    Some(pgpu)
}

#[test]
fn camera_portable_f32_path_and_feature_flag_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let Some(pgpu) = get_portable_gpu() else {
        return;
    };
    let w = ntsc::consts::ACTIVE_W;
    let h = ntsc::consts::ACTIVE_H;
    let bars = make_bars_and_spot_frame(w, h, false);
    let spot = make_bars_and_spot_frame(w, h, true);
    let dark = flat_frame(w, h, 0, 0, 0);

    // 1. Verify uses_shader_f64() reflects active device features.
    let f64_cam = CameraTubeGpu::new(
        &gpu,
        &CameraConfig {
            standard: VideoStandard::Ntsc,
            tube: TubeKind::Plumbicon,
            ..CameraConfig::default()
        }
        .with_noise_enabled(false),
    )
    .expect("f64 cam")
    .expect("active");
    assert_eq!(f64_cam.uses_shader_f64(), gpu.has_shader_f64());

    let p_cam = CameraTubeGpu::new(
        &pgpu,
        &CameraConfig {
            standard: VideoStandard::Ntsc,
            tube: TubeKind::Plumbicon,
            ..CameraConfig::default()
        }
        .with_noise_enabled(false),
    )
    .expect("portable cam")
    .expect("active");
    assert!(!p_cam.uses_shader_f64(), "portable CameraTubeGpu must use f32/df32 path");

    // 2. Portable ThreeTube PlumbiconAct read + dark lag parity.
    let act_p = ntsc::camera::CameraParams {
        tube: TubeKind::PlumbiconAct,
        ..ntsc::camera::CameraParams::default()
    };
    let mut cpu_act = ntsc::camera::CameraTube::seeded(&act_p, 41).expect("cpu act");
    let mut gpu_act = CameraTubeGpu::new(
        &pgpu,
        &CameraConfig::from_ntsc(&act_p).with_seed(41).with_noise_enabled(false),
    )
    .expect("gpu act")
    .expect("active");
    for frame in [&bars, &dark] {
        let c_sig = cpu_act.read(frame, frame);
        let g_sig = gpu_act.read(&pgpu, &frame.rgb, &frame.rgb).expect("portable act read");
        let (max_err, _, _) = target_sig_metrics(&g_sig.rows, &c_sig.rows, &[0, 1, 2], 0.05);
        assert!(max_err < 0.05, "portable PlumbiconAct read max_err={max_err}");
    }

    // 3. Portable Studio Spectral + Geometry + Blooming (bend_* df32 path) parity.
    let studio_p = ntsc::camera::CameraParams {
        tube: TubeKind::PlumbiconDbc,
        layout: ntsc::camera::Layout::ThreeTube,
        processing: ntsc::camera_processing::Processing::Studio,
        spectral: true,
        geometry: true,
        blooming: 0.4,
        iris_stops: 0.5,
        ..ntsc::camera::CameraParams::default()
    };
    let mut cpu_st = ntsc::camera::CameraTube::seeded(&studio_p, 43).expect("cpu st");
    let mut gpu_st = CameraTubeGpu::new(
        &pgpu,
        &CameraConfig::from_ntsc(&studio_p).with_seed(43).with_noise_enabled(false),
    )
    .expect("gpu st")
    .expect("active");
    let c_sig = cpu_st.read(&bars, &spot);
    let g_sig = gpu_st.read(&pgpu, &bars.rgb, &spot.rgb).expect("portable geom read");
    let (_, mean_e, within_e) = target_sig_metrics(&g_sig.rows, &c_sig.rows, &[0, 1, 2], 1.0);
    assert!(mean_e < 0.15, "portable studio geom mean_err={mean_e}");
    assert!(within_e >= 99.5, "portable studio geom <=1.0nA={within_e:.3}%");
    let c_bb = cpu_st.encode_fields(&bars, &spot);
    let g_bb = gpu_st.encode_fields(&pgpu, &bars.rgb, &spot.rgb).expect("portable geom bb");
    assert_bb_row_parity(
        "Portable Studio Spectral+Geom Baseband",
        ntsc::consts::BB_PER_LINE,
        ntsc::consts::ACTIVE_START,
        w,
        h,
        ntsc::consts::FIELD_FIRST_LINE,
        (&g_bb.y, &g_bb.cu, &g_bb.cv),
        (&c_bb.y, &c_bb.cu, &c_bb.cv),
        1.2,
        1.0e-5,
    );

    // 4. Portable Stripe Saticon + geometry + colour/video parity.
    let stripe_p = ntsc::camera::CameraParams {
        tube: TubeKind::Saticon,
        layout: ntsc::camera::Layout::Stripe,
        processing: ntsc::camera_processing::Processing::Consumer,
        spectral: true,
        geometry: true,
        ..ntsc::camera::CameraParams::default()
    };
    let mut cpu_sp = ntsc::camera::CameraTube::seeded(&stripe_p, 45).expect("cpu sp");
    let mut gpu_sp = CameraTubeGpu::new(&pgpu, &CameraConfig::from_ntsc(&stripe_p).with_seed(45))
        .expect("gpu sp")
        .expect("active");
    let c_cs = cpu_sp.read(&bars, &bars);
    let g_cs = gpu_sp.read(&pgpu, &bars.rgb, &bars.rgb).expect("portable stripe read");
    let (_, mean_cs, _) =
        target_sig_metrics(&g_cs.rows, &c_cs.rows, &[ntsc::camera::STRIPE_SLOT], 0.5);
    assert!(mean_cs < 0.15, "portable stripe geom mean_err={mean_cs}");
    let c_col = cpu_sp.stripe_colour(&bars, &bars).expect("cpu col");
    let g_col = gpu_sp
        .stripe_colour(&pgpu, &bars.rgb, &bars.rgb)
        .expect("portable stripe col")
        .expect("stripe");
    let (rm_col, _, _) = row_mean_diff(&g_col, &c_col);
    assert!(rm_col < 0.035, "portable stripe_colour rm={rm_col}");
    let c_vid = cpu_sp.video(&bars, &bars);
    let g_vid = gpu_sp.video(&pgpu, &bars.rgb, &bars.rgb).expect("portable video");
    let (rm_vid, _, _) = row_mean_diff(&g_vid.rows, &c_vid.rows);
    assert!(rm_vid < 0.035, "portable stripe video rm={rm_vid}");

    // 5. Portable PAL Plumbicon ThreeTube baseband parity.
    let pal_w = pal::consts::ACTIVE_W;
    let pal_h = pal::consts::ACTIVE_H;
    let pal_bars = make_bars_and_spot_frame(pal_w, pal_h, false);
    let pal_p = pal::camera::CameraParams {
        tube: TubeKind::Plumbicon,
        ..pal::camera::CameraParams::default()
    };
    let mut cpu_pal = pal::camera::CameraTube::seeded(&pal_p, 47).expect("cpu pal");
    let mut gpu_pal = CameraTubeGpu::new(&pgpu, &CameraConfig::from_pal(&pal_p).with_seed(47))
        .expect("gpu pal")
        .expect("active");
    let c_pal_bb = cpu_pal.encode_baseband(&pal_bars);
    let g_pal_bb = gpu_pal.encode_baseband(&pgpu, &pal_bars.rgb).expect("portable pal bb");
    assert_bb_row_parity(
        "Portable PAL ThreeTube Plumbicon",
        pal::consts::BB_PER_LINE,
        pal::consts::ACTIVE_START,
        pal_w,
        pal_h,
        pal::consts::FIELD_FIRST_LINE,
        (&g_pal_bb.y, &g_pal_bb.cu, &g_pal_bb.cv),
        (&c_pal_bb.y, &c_pal_bb.cu, &c_pal_bb.cv),
        0.5,
        1.0e-5,
    );
}

#[test]
fn camera_retention_step_parity() {
    let Some(gpu_default) = common::get_gpu() else {
        return;
    };
    let Some(gpu_portable) = get_portable_gpu() else {
        return;
    };
    let w = ntsc::consts::ACTIVE_W;
    let h = ntsc::consts::ACTIVE_H;
    let white = flat_frame(w, h, 255, 255, 255);
    let dark = flat_frame(w, h, 0, 0, 0);

    let cases = [
        (TubeKind::Plumbicon, 1.0, 0.05),
        (TubeKind::PlumbiconBias, 1.0, 0.05),
        (TubeKind::Saticon, 4.3, 0.25),
    ];

    for (tag, gctx) in [("default", &gpu_default), ("portable", &gpu_portable)] {
        for (tube, iris_stops, tol_na) in cases {
            let params = ntsc::camera::CameraParams {
                tube,
                iris_stops,
                ..ntsc::camera::CameraParams::default()
            };
            let mut cpu = ntsc::camera::CameraTube::seeded(&params, 51).expect("cpu");
            let mut gpu_adap = CameraTubeGpu::new(
                gctx,
                &CameraConfig::from_ntsc(&params).with_seed(51).with_noise_enabled(false),
            )
            .expect("gpu adap")
            .expect("active");
            let mut gpu_fine = CameraTubeGpu::new(
                gctx,
                &CameraConfig::from_ntsc(&params)
                    .with_seed(51)
                    .with_noise_enabled(false)
                    .with_retention_step_s(0.25e-3),
            )
            .expect("gpu fine")
            .expect("active");

            for frame in [&white, &white, &dark, &dark] {
                let c_sig = cpu.read(frame, frame);
                let g_adap = gpu_adap.read(gctx, &frame.rgb, &frame.rgb).expect("adap read");
                let g_fine = gpu_fine.read(gctx, &frame.rgb, &frame.rgb).expect("fine read");

                let (max_cpu, _, _) =
                    target_sig_metrics(&g_adap.rows, &c_sig.rows, &[0, 1, 2], tol_na);
                let (max_fine, _, _) =
                    target_sig_metrics(&g_adap.rows, &g_fine.rows, &[0, 1, 2], tol_na);
                assert!(
                    max_cpu < tol_na,
                    "[{tag}] {tube:?} adaptive vs CPU max_err={max_cpu} >= {tol_na}"
                );
                assert!(
                    max_fine < tol_na,
                    "[{tag}] {tube:?} adaptive vs 0.25ms fine step max_err={max_fine} >= {tol_na}"
                );
            }
        }
    }
}

#[test]
fn camera_switch_on_idle_and_beam_off_parity() {
    let Some(gpu_default) = common::get_gpu() else {
        return;
    };
    let Some(gpu_portable) = get_portable_gpu() else {
        return;
    };
    let w = ntsc::consts::ACTIVE_W;
    let h = ntsc::consts::ACTIVE_H;
    let fr = ntsc::consts::FRAME_RATE;
    let mut scene = flat_frame(w, h, 0, 0, 0);
    for y in h / 3..2 * h / 3 {
        for x in w / 3..2 * w / 3 {
            let i = (y * w + x) * 3;
            scene.rgb[i..i + 3].fill(255);
        }
    }

    for (tag, gctx) in [("default", &gpu_default), ("portable", &gpu_portable)] {
        // 1. Lens-capped idle_s before first frame matches CPU idle() + encode_baseband().
        let cold_p = ntsc::camera::CameraParams {
            tube: TubeKind::Vidicon,
            cold_start_c: Some(-10.0),
            idle_s: 120.0,
            ..ntsc::camera::CameraParams::default()
        };
        let mut cpu_cold = ntsc::camera::CameraTube::seeded(&cold_p, 61).expect("cpu cold");
        let mut gpu_cold =
            CameraTubeGpu::new(gctx, &CameraConfig::from_ntsc(&cold_p).with_seed(61))
                .expect("gpu cold")
                .expect("active");
        for n in 0..2 {
            let c_bb = cpu_cold.encode_baseband(&scene);
            let g_bb = gpu_cold.encode_baseband(gctx, &scene.rgb).expect("bb cold");
            assert_bb_row_parity(
                &format!("[{tag}] cold idle_s frame {n}"),
                ntsc::consts::BB_PER_LINE,
                ntsc::consts::ACTIVE_START,
                w,
                h,
                ntsc::consts::FIELD_FIRST_LINE,
                (&g_bb.y, &g_bb.cu, &g_bb.cv),
                (&c_bb.y, &c_bb.cu, &c_bb.cv),
                0.5,
                1.0e-5,
            );
        }

        // 2. beam_off_s rounds 2.6/FRAME_RATE to 3 frames blank, auto-enabling at frame 3.
        let off_p = ntsc::camera::CameraParams {
            tube: TubeKind::Plumbicon,
            iris_stops: 1.0,
            beam_off_s: 2.6 / fr,
            ..ntsc::camera::CameraParams::default()
        };
        let mut cpu_off = ntsc::camera::CameraTube::seeded(&off_p, 62).expect("cpu off");
        let mut gpu_off = CameraTubeGpu::new(gctx, &CameraConfig::from_ntsc(&off_p).with_seed(62))
            .expect("gpu off")
            .expect("active");
        for n in 0..6 {
            let c_bb = cpu_off.encode_baseband(&scene);
            let g_bb = gpu_off.encode_baseband(gctx, &scene.rgb).expect("bb off");
            assert_bb_row_parity(
                &format!("[{tag}] beam_off_s frame {n}"),
                ntsc::consts::BB_PER_LINE,
                ntsc::consts::ACTIVE_START,
                w,
                h,
                ntsc::consts::FIELD_FIRST_LINE,
                (&g_bb.y, &g_bb.cu, &g_bb.cv),
                (&c_bb.y, &c_bb.cu, &c_bb.cv),
                0.5,
                1.0e-5,
            );
        }

        // 3. Combined idle_s + beam_off_s on Saticon, and set_beam_on() override.
        let combo_p = ntsc::camera::CameraParams {
            tube: TubeKind::Saticon,
            idle_s: 1.0,
            beam_off_s: 2.0 / fr,
            ..ntsc::camera::CameraParams::default()
        };
        let mut cpu_combo = ntsc::camera::CameraTube::seeded(&combo_p, 63).expect("cpu combo");
        let mut gpu_combo =
            CameraTubeGpu::new(gctx, &CameraConfig::from_ntsc(&combo_p).with_seed(63))
                .expect("gpu combo")
                .expect("active");
        for n in 0..4 {
            let c_bb = cpu_combo.encode_baseband(&scene);
            let g_bb = gpu_combo.encode_baseband(gctx, &scene.rgb).expect("bb combo");
            assert_bb_row_parity(
                &format!("[{tag}] idle+beam_off frame {n}"),
                ntsc::consts::BB_PER_LINE,
                ntsc::consts::ACTIVE_START,
                w,
                h,
                ntsc::consts::FIELD_FIRST_LINE,
                (&g_bb.y, &g_bb.cu, &g_bb.cv),
                (&c_bb.y, &c_bb.cu, &c_bb.cv),
                0.5,
                1.0e-5,
            );
        }

        let hand_p = ntsc::camera::CameraParams {
            tube: TubeKind::Newvicon,
            beam_off_s: 1.0,
            ..ntsc::camera::CameraParams::default()
        };
        let mut cpu_hand = ntsc::camera::CameraTube::seeded(&hand_p, 64).expect("cpu hand");
        let mut gpu_hand = CameraTubeGpu::new(gctx, &CameraConfig::from_ntsc(&hand_p).with_seed(64))
            .expect("gpu hand")
            .expect("active");
        cpu_hand.set_beam_on(true);
        gpu_hand.set_beam_on(true);
        let c_vid = cpu_hand.video(&scene, &scene);
        let g_vid = gpu_hand.video(gctx, &scene.rgb, &scene.rgb).expect("hand beam on vid");
        let (rm_hand, _, _) = row_mean_diff(&g_vid.rows, &c_vid.rows);
        assert!(rm_hand < 0.01, "[{tag}] manual set_beam_on(true) rm={rm_hand}");
    }
}

fn read_u32_count(gpu: &Gpu, buf: &wgpu::Buffer) -> u32 {
    let staging = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("count_staging"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("copy_count"),
        });
    encoder.copy_buffer_to_buffer(buf, 0, &staging, 0, 4);
    gpu.queue().submit(Some(encoder.finish()));
    let (tx, rx) = mpsc::channel();
    staging.slice(..).map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    gpu.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    rx.recv().expect("recv").expect("map");
    let v = {
        let view = staging.slice(..).get_mapped_range().expect("range");
        *bytemuck::from_bytes::<u32>(&view[..4])
    };
    staging.unmap();
    v
}

fn read_transitions(gpu: &Gpu, buf: &wgpu::Buffer, count: usize) -> Vec<GpuTransition> {
    let byte_len = (count * std::mem::size_of::<GpuTransition>()) as u64;
    let staging = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("tr_staging"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("copy_tr"),
        });
    encoder.copy_buffer_to_buffer(buf, 0, &staging, 0, byte_len);
    gpu.queue().submit(Some(encoder.finish()));
    let (tx, rx) = mpsc::channel();
    staging.slice(..).map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    gpu.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    rx.recv().expect("recv").expect("map");
    let data = {
        let view = staging.slice(..).get_mapped_range().expect("range");
        bytemuck::cast_slice::<u8, GpuTransition>(&view).to_vec()
    };
    staging.unmap();
    data
}

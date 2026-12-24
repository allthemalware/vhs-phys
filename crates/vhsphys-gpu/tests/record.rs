//! Acceptance and parity tests for continuous-signal GPU tape recording (`record_track`).

mod common;

use std::f64::consts::PI;

use vhsphys_core::{ntsc, pal};
use vhsphys_gpu::{
    GpuError, GpuTransition, MAX_LEN, RecordConfig, RecordKernel, RecordWorkspace, VideoStandard,
    unpack_transition,
};

/// Maximum permitted transition position error in RF samples against CPU `record_track`.
const TIME_TOL_RF: f64 = 1.0e-4;

/// Seeded synthetic test frame generator for multi-frequency luma/chroma exercises.
fn synthetic_ntsc_frame() -> ntsc::video::Frame {
    let w = ntsc::consts::ACTIVE_W;
    let h = ntsc::consts::ACTIVE_H;
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let bar = (x * 7) / w;
            let ramp = ((x * 255) / w) as u8;
            let stripe = if (x / 16 + y / 16) % 2 == 0 { 220u8 } else { 30u8 };
            let (r, g, b) = match bar {
                0 => (235, 235, 235),
                1 => (220, 200, 30),
                2 => (30, 210, 210),
                3 => (40, 210, 40),
                4 => (210, 40, 210),
                5 => (220, 40, 40),
                _ => (ramp, stripe, 255 - ramp),
            };
            rgb[idx] = r;
            rgb[idx + 1] = g;
            rgb[idx + 2] = b;
        }
    }
    ntsc::video::Frame { w, h, rgb }
}

fn synthetic_pal_frame() -> pal::video::Frame {
    let w = pal::consts::ACTIVE_W;
    let h = pal::consts::ACTIVE_H;
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let bar = (x * 6) / w;
            let ramp = ((x * 255) / w) as u8;
            let modv = (((y * 13 + x * 5) & 0xff) / 3) as u8;
            let (r, g, b) = match bar {
                0 => (230, 230, 230),
                1 => (220, 210, 20),
                2 => (20, 210, 210),
                3 => (210, 30, 210),
                4 => (220, 35, 35),
                _ => (ramp, modv, 255 - ramp),
            };
            rgb[idx] = r;
            rgb[idx + 1] = g;
            rgb[idx + 2] = b;
        }
    }
    pal::video::Frame { w, h, rgb }
}

struct FlatSource {
    y: f32,
    cu: f32,
    cv: f32,
}

impl ntsc::record::VideoSource for FlatSource {
    fn fill(&self, _bb_start: i64, y: &mut [f32], cu: &mut [f32], cv: &mut [f32]) {
        y.fill(self.y);
        cu.fill(self.cu);
        cv.fill(self.cv);
    }
}

impl pal::record::VideoSource for FlatSource {
    fn fill(&self, _bb_start: i64, y: &mut [f32], cu: &mut [f32], cv: &mut [f32]) {
        y.fill(self.y);
        cu.fill(self.cu);
        cv.fill(self.cv);
    }
}

fn fill_ntsc_planes(
    src: &dyn ntsc::record::VideoSource,
    g0: i64,
    n_rf: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let pad = 2 * ntsc::consts::BB_PER_LINE;
    let tot = n_rf / ntsc::consts::OS + 2 * pad;
    let bb0 = g0 / (ntsc::consts::OS as i64) - (pad as i64);
    let mut y = vec![0.0f32; tot];
    let mut cu = vec![0.0f32; tot];
    let mut cv = vec![0.0f32; tot];
    src.fill(bb0, &mut y, &mut cu, &mut cv);
    (y, cu, cv)
}

fn fill_pal_planes(
    src: &dyn pal::record::VideoSource,
    g0: i64,
    n_rf: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let pad = 2 * pal::consts::BB_PER_LINE;
    let tot = n_rf / pal::consts::OS + 2 * pad;
    let bb0 = g0 / (pal::consts::OS as i64) - (pad as i64);
    let mut y = vec![0.0f32; tot];
    let mut cu = vec![0.0f32; tot];
    let mut cv = vec![0.0f32; tot];
    src.fill(bb0, &mut y, &mut cu, &mut cv);
    (y, cu, cv)
}

fn assert_alternating(tr: &[GpuTransition], label: &str) {
    assert!(!tr.is_empty(), "{label}: expected non-empty transitions");
    for (idx, w) in tr.windows(2).enumerate() {
        let (t0, s0) = unpack_transition(w[0]);
        let (t1, s1) = unpack_transition(w[1]);
        assert_eq!(
            s0, -s1,
            "{label}: polarity did not alternate at {idx}: {s0} then {s1}"
        );
        assert!(
            s0 == 1 || s0 == -1,
            "{label}: invalid polarity {s0} at {idx}"
        );
        assert!(
            t1 > t0,
            "{label}: non-monotonic transition time at {idx}: {t0} >= {t1}"
        );
    }
}

fn assert_ntsc_parity(
    gpu: &vhsphys_gpu::Gpu,
    label: &str,
    src: &dyn ntsc::record::VideoSource,
    p: &ntsc::record::RecordParams,
    parity: usize,
    g0: i64,
    n_rf: usize,
) -> Vec<GpuTransition> {
    let cpu = ntsc::record::record_track(src, p, parity, g0, n_rf);
    let (y, cu, cv) = fill_ntsc_planes(src, g0, n_rf);
    let kernel =
        RecordKernel::new(gpu, &RecordConfig::from_ntsc(p)).expect("kernel should compile");
    let gpu_tr = kernel
        .run(gpu, &y, &cu, &cv, parity, g0, n_rf)
        .expect("gpu record should succeed");

    assert_alternating(&gpu_tr, label);
    assert_eq!(
        gpu_tr.len(),
        cpu.len(),
        "{label}: transition count mismatch (gpu={}, cpu={})",
        gpu_tr.len(),
        cpu.len()
    );

    let mut max_dt = 0.0f64;
    for (idx, (&g, &c)) in gpu_tr.iter().zip(&cpu).enumerate() {
        let (gt, gs) = unpack_transition(g);
        assert_eq!(
            gs, c.s,
            "{label}: polarity mismatch at {idx}: gpu={gs} vs cpu={}",
            c.s
        );
        let dt = (gt - c.t).abs();
        if dt > max_dt {
            max_dt = dt;
        }
        assert!(
            dt <= TIME_TOL_RF,
            "{label}: timing error at {idx} exceeds limit: |{gt} - {}| = {dt:.3e} > {TIME_TOL_RF:.1e}",
            c.t
        );
    }
    println!(
        "Record NTSC {label}: count={}, max_dt={max_dt:.3e} RF samples (limit {TIME_TOL_RF:.1e})",
        gpu_tr.len()
    );
    gpu_tr
}

fn assert_pal_parity(
    gpu: &vhsphys_gpu::Gpu,
    label: &str,
    src: &dyn pal::record::VideoSource,
    p: &pal::record::RecordParams,
    parity: usize,
    g0: i64,
    n_rf: usize,
) -> Vec<GpuTransition> {
    let cpu = pal::record::record_track(src, p, parity, g0, n_rf);
    let (y, cu, cv) = fill_pal_planes(src, g0, n_rf);
    let kernel =
        RecordKernel::new(gpu, &RecordConfig::from_pal(p)).expect("kernel should compile");
    let gpu_tr = kernel
        .run(gpu, &y, &cu, &cv, parity, g0, n_rf)
        .expect("gpu record should succeed");

    assert_alternating(&gpu_tr, label);
    assert_eq!(
        gpu_tr.len(),
        cpu.len(),
        "{label}: transition count mismatch (gpu={}, cpu={})",
        gpu_tr.len(),
        cpu.len()
    );

    let mut max_dt = 0.0f64;
    for (idx, (&g, &c)) in gpu_tr.iter().zip(&cpu).enumerate() {
        let (gt, gs) = unpack_transition(g);
        assert_eq!(
            gs, c.s,
            "{label}: polarity mismatch at {idx}: gpu={gs} vs cpu={}",
            c.s
        );
        let dt = (gt - c.t).abs();
        if dt > max_dt {
            max_dt = dt;
        }
        assert!(
            dt <= TIME_TOL_RF,
            "{label}: timing error at {idx} exceeds limit: |{gt} - {}| = {dt:.3e} > {TIME_TOL_RF:.1e}",
            c.t
        );
    }
    println!(
        "Record PAL  {label}: count={}, max_dt={max_dt:.3e} RF samples (limit {TIME_TOL_RF:.1e})",
        gpu_tr.len()
    );
    gpu_tr
}

fn mean_freq(tr: &[GpuTransition], fs_rf: f64) -> f64 {
    let n = tr.len();
    let (t_first, _) = unpack_transition(tr[0]);
    let (t_last, _) = unpack_transition(tr[n - 1]);
    let span = t_last - t_first;
    ((n - 1) as f64) / 2.0 / span * fs_rf
}

#[test]
fn unpack_transition_roundtrips_s07() {
    for t in [0.0, 12.25, 716_624.875, -0.25, 1_000_000.062_5] {
        for s in [-1i8, 1i8] {
            let gpu = GpuTransition::from_transition(ntsc::record::Transition { t, s })
                .expect("transition should pack");
            let (rt_t, rt_s) = unpack_transition(gpu);
            assert_eq!(rt_s, s);
            assert!((rt_t - t).abs() <= 1.0e-7, "t={t}, rt={rt_t}");
        }
    }
}

#[test]
fn record_validates_inputs_bounds_and_aliasing() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let bad_configs = [
        RecordConfig {
            luma_lpf_hz: 0.0,
            ..RecordConfig::default()
        },
        RecordConfig {
            chroma_lpf_hz: 8.0e6,
            ..RecordConfig::default()
        },
        RecordConfig {
            fm_hpf_hz: 25.0e6,
            ..RecordConfig::default()
        },
        RecordConfig {
            emph_tau: 0.0,
            ..RecordConfig::default()
        },
        RecordConfig {
            dark_clip_ire: 120.0,
            white_clip_ire: 100.0,
            ..RecordConfig::default()
        },
        RecordConfig {
            relay_threshold: -0.01,
            ..RecordConfig::default()
        },
        RecordConfig {
            drive_offset: f64::NAN,
            ..RecordConfig::default()
        },
        RecordConfig {
            standard: VideoStandard::Pal,
            sub_emphasis: Some(vhsphys_gpu::SubDeemphasisParams::lp_ntsc()),
            ..RecordConfig::default_for(VideoStandard::Pal)
        },
    ];
    for cfg in &bad_configs {
        assert!(
            matches!(RecordKernel::new(&gpu, cfg), Err(GpuError::InvalidInput(_))),
            "expected InvalidInput for config {cfg:?}"
        );
    }

    let kernel = RecordKernel::new(&gpu, &RecordConfig::default()).expect("default kernel builds");

    assert!(matches!(
        RecordWorkspace::new(&gpu, MAX_LEN),
        Err(GpuError::TooLarge { .. })
    ));
    assert!(matches!(
        RecordWorkspace::new(&gpu, MAX_LEN - 1),
        Err(GpuError::TooLarge { .. })
    ));
    assert!(matches!(
        RecordWorkspace::new(&gpu, 100),
        Err(GpuError::InvalidInput(_))
    ));

    let empty = kernel
        .run(&gpu, &[], &[], &[], 0, 0, 0)
        .expect("empty window should return Ok(vec![])");
    assert!(empty.is_empty());

    assert!(matches!(
        kernel.run(&gpu, &[0.0; 3641], &[0.0; 3641], &[0.0; 3641], 2, 0, 3),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        kernel.run(&gpu, &[0.0; 3641], &[0.0; 3641], &[0.0; 3641], 0, 1, 3),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        kernel.run(&gpu, &[0.0; 3641], &[0.0; 3641], &[0.0; 3641], 0, 0, 4),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        kernel.run(&gpu, &[0.0; 10], &[0.0; 3641], &[0.0; 3641], 0, 0, 3),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        kernel.run(&gpu, &[], &[], &[], 0, 0, MAX_LEN - 1),
        Err(GpuError::TooLarge { .. })
    ));

    // Aliasing (a == b) and capacity/workspace bounds checks in encode_with_workspace.
    let n_rf = 300;
    let tot_bb = kernel.config().total_bb_len(n_rf).unwrap();
    let ws = RecordWorkspace::new(&gpu, n_rf).expect("workspace fits");
    let zeros = vec![0.0f32; tot_bb];
    let y_buf = gpu.upload_f32(&zeros, "test_y");
    let cu_buf = gpu.upload_f32(&zeros, "test_cu");
    let cv_buf = gpu.upload_f32(&zeros, "test_cv");
    let out_buf = gpu.storage_f32(n_rf * 4, "test_out_tr");
    let count_buf = gpu.storage_f32(1, "test_count");

    let try_encode = |y: &wgpu::Buffer,
                      cu: &wgpu::Buffer,
                      cv: &wgpu::Buffer,
                      out: &wgpu::Buffer,
                      cnt: &wgpu::Buffer,
                      n: usize| {
        let mut enc = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        kernel.encode_with_workspace(&gpu, &mut enc, &ws, y, cu, cv, out, cnt, 0, 0, n)
    };

    assert!(matches!(
        try_encode(&y_buf, &cu_buf, &cv_buf, &out_buf, &out_buf, n_rf),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        try_encode(&out_buf, &cu_buf, &cv_buf, &out_buf, &count_buf, n_rf),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        try_encode(&y_buf, &count_buf, &cv_buf, &out_buf, &count_buf, n_rf),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        try_encode(&y_buf, &cu_buf, &out_buf, &out_buf, &count_buf, n_rf),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        try_encode(&y_buf, &cu_buf, &cv_buf, &out_buf, &count_buf, n_rf + 3),
        Err(GpuError::TooLarge { .. })
    ));

    // Empty window dispatch clears pre-seeded count_buf on GPU.
    let seeded_cnt = gpu.upload_f32(&[f32::from_bits(99)], "seeded_count");
    let mut enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    kernel
        .encode_with_workspace(
            &gpu,
            &mut enc,
            &ws,
            &y_buf,
            &cu_buf,
            &cv_buf,
            &out_buf,
            &seeded_cnt,
            0,
            0,
            0,
        )
        .expect("empty window encode should succeed");
    gpu.queue().submit(Some(enc.finish()));
    let got_cnt = gpu.download_f32(&seeded_cnt, 1)[0].to_bits();
    assert_eq!(got_cnt, 0, "empty window must zero count_buf");

    // Zero transitions emitted when threshold exceeds peak RF drive.
    let k_high_thr = RecordKernel::new(
        &gpu,
        &RecordConfig {
            relay_threshold: 5.0,
            ..RecordConfig::default()
        },
    )
    .expect("high-threshold kernel builds");
    let zero_tr = k_high_thr
        .run(&gpu, &zeros, &zeros, &zeros, 0, 0, n_rf)
        .expect("high-threshold run succeeds");
    assert!(zero_tr.is_empty(), "expected 0 transitions above threshold");

    // Output capacity clamp protects buffer bounds when caller passes fewer transition slots.
    let small_out = gpu.storage_f32(16, "small_out_tr"); // 4 GpuTransitions * 4 f32s
    let mut enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    kernel
        .encode_with_workspace(
            &gpu,
            &mut enc,
            &ws,
            &y_buf,
            &cu_buf,
            &cv_buf,
            &small_out,
            &seeded_cnt,
            0,
            0,
            n_rf,
        )
        .expect("clamped capacity encode succeeds");
    gpu.queue().submit(Some(enc.finish()));
    let clamped_cnt = gpu.download_f32(&seeded_cnt, 1)[0].to_bits();
    assert_eq!(clamped_cnt, 4, "count_buf should clamp safely to capacity 4");
}

#[test]
fn record_ntsc_flat_ire_sweeps_and_clipping() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let p = ntsc::record::RecordParams {
        luma_lpf_hz: 6.0e6,
        emph_ratio: 1.0,
        ..Default::default()
    };
    let n_rf = 30_000;
    for (ire, want_hz) in [
        (-40.0f32, 3.4e6),
        (0.0, 3.4e6 + 40.0 * ntsc::consts::HZ_PER_IRE),
        (100.0, 4.4e6),
    ] {
        let src = FlatSource {
            y: ire,
            cu: 0.0,
            cv: 0.0,
        };
        let gpu_tr = assert_ntsc_parity(
            &gpu,
            &format!("flat_ire_{ire}"),
            &src,
            &p,
            0,
            0,
            n_rf,
        );
        let freq = mean_freq(&gpu_tr, ntsc::consts::FS_RF);
        assert!(
            (freq - want_hz).abs() < 0.01e6,
            "ire {ire}: measured {freq} Hz vs expected {want_hz} Hz"
        );
    }

    // Extreme dark/white clipping bounds (-96 .. +184 IRE -> 3.0 .. 5.0 MHz).
    for (ire, want_hz) in [(-500.0f32, 3.0e6), (500.0f32, 5.0e6)] {
        let src = FlatSource {
            y: ire,
            cu: 0.0,
            cv: 0.0,
        };
        let gpu_tr = assert_ntsc_parity(
            &gpu,
            &format!("extreme_clip_{ire}"),
            &src,
            &p,
            1,
            0,
            n_rf,
        );
        let freq = mean_freq(&gpu_tr, ntsc::consts::FS_RF);
        assert!(
            (freq - want_hz).abs() < 0.02e6,
            "extreme clip {ire}: measured {freq} Hz vs expected {want_hz} Hz"
        );
    }
}

#[test]
fn record_ntsc_burst_boost_and_chroma_duty_cycle() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    // Duty-cycle modulation check matching vhsphys_core::record::tests.
    let p_dc = ntsc::record::RecordParams {
        luma_lpf_hz: 6.0e6,
        emph_ratio: 1.0,
        burst_boost: 1.0,
        chroma_level: 0.30,
        ..Default::default()
    };
    let n = 20 * ntsc::consts::RF_PER_LINE;
    let src_dc = FlatSource {
        y: 20.0,
        cu: 100.0,
        cv: 0.0,
    };
    let tr = assert_ntsc_parity(&gpu, "chroma_duty_cycle_ntsc", &src_dc, &p_dc, 0, 0, n);

    let mut m = vec![0.0f64; n];
    let (_, s_first) = unpack_transition(tr[0]);
    let mut state = -(s_first as f64);
    let mut last = 0usize;
    for &gt in &tr {
        let (t, s) = unpack_transition(gt);
        let i = t.floor() as usize;
        if i >= n {
            break;
        }
        for slot in &mut m[last..i] {
            *slot = state;
        }
        let frac = t - (i as f64);
        m[i] = state * frac + (s as f64) * (1.0 - frac);
        state = s as f64;
        last = i + 1;
    }

    let mut amps = Vec::new();
    for line in 4..16 {
        let seg = &m[line * ntsc::consts::RF_PER_LINE..(line + 1) * ntsc::consts::RF_PER_LINE];
        let (mut re, mut im) = (0.0, 0.0);
        for (r, &v) in seg.iter().enumerate() {
            let angle = 2.0 * PI * 40.0 * (r as f64) / (ntsc::consts::RF_PER_LINE as f64);
            re += v * angle.cos();
            im += v * angle.sin();
        }
        amps.push(2.0 * (re * re + im * im).sqrt() / (ntsc::consts::RF_PER_LINE as f64));
    }
    let amp = amps.iter().sum::<f64>() / (amps.len() as f64);
    let (a, h, c) = (1.0f64, 0.30f64, 0.30f64);
    let small = 2.0 / (PI * a * (1.0 - (h / a).powi(2)).sqrt()) * c;
    assert!(
        (amp - small).abs() < 0.03,
        "duty cycle 40-cycles/line amplitude {amp} differs from analytical {small}"
    );

    // Default NTSC video frame with burst_boost = 2.0, drive offset, negative g0 (track 0).
    let bb = ntsc::video::encode_frame(&synthetic_ntsc_frame());
    let store = ntsc::record::FrameStore::new(vec![bb]);
    let g0_track0 = ntsc::consts::switch_time(0) - (ntsc::consts::TRACK_MARGIN_RF as i64);
    let mut p_video = ntsc::record::RecordParams {
        burst_boost: 2.0,
        drive_offset: 0.08,
        ..Default::default()
    };
    assert_ntsc_parity(
        &gpu,
        "ntsc_video_p0_neg_g0",
        &store,
        &p_video,
        0,
        g0_track0,
        40 * ntsc::consts::RF_PER_LINE,
    );
    p_video.drive_offset = -0.06;
    assert_ntsc_parity(
        &gpu,
        "ntsc_video_p1_offset",
        &store,
        &p_video,
        1,
        g0_track0 + (ntsc::consts::FIELD_RF as i64),
        40 * ntsc::consts::RF_PER_LINE,
    );
}

#[test]
fn record_pal_v_switch_and_carrier_rotation() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let bb = pal::video::encode_frame(&synthetic_pal_frame());
    let store = pal::record::FrameStore::new(vec![bb]);
    let p = pal::record::RecordParams::default();

    let g0_0 = pal::consts::switch_time(0) - (pal::consts::TRACK_MARGIN_RF as i64);
    let g0_1 = pal::consts::switch_time(1) - (pal::consts::TRACK_MARGIN_RF as i64);
    let n_window = 48 * pal::consts::RF_PER_LINE;

    assert_pal_parity(&gpu, "pal_video_p0", &store, &p, 0, g0_0, n_window);
    assert_pal_parity(&gpu, "pal_video_p1", &store, &p, 1, g0_1, n_window);

    // PAL flat chroma verifying v_switched + 8th-turn carrier rotation without picture sync jumps.
    let src_cu_cv = FlatSource {
        y: 35.0,
        cu: 60.0,
        cv: -45.0,
    };
    let n_flat = 24 * pal::consts::RF_PER_LINE;
    assert_pal_parity(&gpu, "pal_chroma_rot_p0", &src_cu_cv, &p, 0, 0, n_flat);
    assert_pal_parity(&gpu, "pal_chroma_rot_p1", &src_cu_cv, &p, 1, 0, n_flat);
}

#[test]
fn record_ntsc_lp_ep_sub_preemphasis_and_interleave() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let bb = ntsc::video::encode_frame(&synthetic_ntsc_frame());
    let store = ntsc::record::FrameStore::new(vec![bb]);
    let g0 = 20 * (ntsc::consts::RF_PER_LINE as i64);
    let n_rf = 40 * ntsc::consts::RF_PER_LINE;

    let lp_params = ntsc::record::RecordParams {
        sub_emphasis: ntsc::emphasis::SubEmphasisParams::for_speed(ntsc::format::TapeSpeed::Lp),
        carrier_interleave_hz: ntsc::consts::FH / 2.0,
        ..Default::default()
    };
    assert!(lp_params.sub_emphasis.is_some());
    assert_ntsc_parity(&gpu, "ntsc_lp_p0", &store, &lp_params, 0, g0, n_rf);
    assert_ntsc_parity(&gpu, "ntsc_lp_p1_interleave", &store, &lp_params, 1, g0, n_rf);

    let ep_params = ntsc::record::RecordParams {
        sub_emphasis: ntsc::emphasis::SubEmphasisParams::for_speed(ntsc::format::TapeSpeed::Ep),
        carrier_interleave_hz: ntsc::consts::FH / 2.0,
        fm_freq_error: 0.015,
        fm_deviation_scale: 1.08,
        ..Default::default()
    };
    assert!(ep_params.sub_emphasis.is_some());
    assert_ntsc_parity(&gpu, "ntsc_ep_p0", &store, &ep_params, 0, g0, n_rf);
    assert_ntsc_parity(&gpu, "ntsc_ep_p1_interleave", &store, &ep_params, 1, g0, n_rf);
}

#[test]
fn record_huge_g0_and_full_tracks_ntsc_pal() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    // Huge g0 (~1e9, multiple of OS = 3) with non-zero line/carrier phase offset on NTSC and PAL.
    let huge_g0: i64 = 1_000_000_002;
    let ntsc_flat = FlatSource {
        y: 55.0,
        cu: -70.0,
        cv: 50.0,
    };
    let p_ntsc = ntsc::record::RecordParams::default();
    for parity in [0, 1] {
        assert_ntsc_parity(
            &gpu,
            &format!("huge_g0_ntsc_p{parity}"),
            &ntsc_flat,
            &p_ntsc,
            parity,
            huge_g0,
            24 * ntsc::consts::RF_PER_LINE,
        );
    }

    let pal_flat = FlatSource {
        y: 55.0,
        cu: -70.0,
        cv: 50.0,
    };
    let p_pal = pal::record::RecordParams::default();
    for parity in [0, 1] {
        assert_pal_parity(
            &gpu,
            &format!("huge_g0_pal_p{parity}"),
            &pal_flat,
            &p_pal,
            parity,
            huge_g0,
            24 * pal::consts::RF_PER_LINE,
        );
    }

    // Full N_trk record pass verifying workspace reuse across NTSC LP and PAL SP.
    let ntsc_n_trk = ntsc::consts::FIELD_RF + 2 * ntsc::consts::TRACK_MARGIN_RF;
    let ntsc_bb = ntsc::video::encode_frame(&synthetic_ntsc_frame());
    let ntsc_store = ntsc::record::FrameStore::new(vec![ntsc_bb]);
    let p_ntsc_lp = ntsc::record::RecordParams {
        sub_emphasis: ntsc::emphasis::SubEmphasisParams::for_speed(ntsc::format::TapeSpeed::Lp),
        carrier_interleave_hz: ntsc::consts::FH / 2.0,
        ..Default::default()
    };
    let g0_ntsc = ntsc::consts::switch_time(1) - (ntsc::consts::TRACK_MARGIN_RF as i64);
    assert_ntsc_parity(
        &gpu,
        "full_trk_ntsc_lp_p1",
        &ntsc_store,
        &p_ntsc_lp,
        1,
        g0_ntsc,
        ntsc_n_trk,
    );

    let pal_n_trk = pal::consts::FIELD_RF + 2 * pal::consts::TRACK_MARGIN_RF;
    let pal_bb = pal::video::encode_frame(&synthetic_pal_frame());
    let pal_store = pal::record::FrameStore::new(vec![pal_bb]);
    let g0_pal = pal::consts::switch_time(1) - (pal::consts::TRACK_MARGIN_RF as i64);
    assert_pal_parity(
        &gpu,
        "full_trk_pal_sp_p1",
        &pal_store,
        &p_pal,
        1,
        g0_pal,
        pal_n_trk,
    );

    // Explicit encode_with_workspace reuse across smaller and larger windows.
    let ws = RecordWorkspace::new(&gpu, pal_n_trk).expect("workspace sized for PAL N_trk");
    let k_pal = RecordKernel::new(&gpu, &RecordConfig::from_pal(&p_pal)).expect("kernel builds");
    let (y, cu, cv) = fill_pal_planes(&pal_flat, g0_pal, 12 * pal::consts::RF_PER_LINE);
    let y_buf = gpu.upload_f32(&y, "ws_y");
    let cu_buf = gpu.upload_f32(&cu, "ws_cu");
    let cv_buf = gpu.upload_f32(&cv, "ws_cv");
    let out_buf = gpu.storage_f32(12 * pal::consts::RF_PER_LINE * 4, "ws_out");
    let cnt_buf = gpu.storage_f32(1, "ws_cnt");
    let mut enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ws_reuse"),
        });
    k_pal
        .encode_with_workspace(
            &gpu,
            &mut enc,
            &ws,
            &y_buf,
            &cu_buf,
            &cv_buf,
            &out_buf,
            &cnt_buf,
            1,
            g0_pal,
            12 * pal::consts::RF_PER_LINE,
        )
        .expect("encode_with_workspace should succeed");
    gpu.queue().submit(Some(enc.finish()));
    let cnt = gpu.download_f32(&cnt_buf, 1)[0].to_bits() as usize;
    let cpu_sub = pal::record::record_track(
        &pal_flat,
        &p_pal,
        1,
        g0_pal,
        12 * pal::consts::RF_PER_LINE,
    );
    assert_eq!(cnt, cpu_sub.len(), "workspace encode count mismatch");
}

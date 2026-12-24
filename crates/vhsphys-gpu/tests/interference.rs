#![forbid(unsafe_code)]

mod common;

use vhsphys_core::interference_params::{InterferenceParams, MagnetKind, MainsParams, RadioMod, RadioParams};
use vhsphys_core::ntsc::consts::{FIELD_RF as NTSC_FIELD_RF, FS_RF as NTSC_FS_RF};
use vhsphys_core::ntsc::interference::{
    head_signal_gain as core_ntsc_head_signal_gain, radio_carrier_ratio,
    rf_pickup_add as core_ntsc_rf_pickup_add,
};
use vhsphys_core::pal::consts::FS_RF as PAL_FS_RF;
use vhsphys_core::pal::interference::{
    head_signal_gain as core_pal_head_signal_gain, rf_pickup_add as core_pal_rf_pickup_add,
};
use vhsphys_gpu::interference::{head_signal_gain, RfPickupKernel};
use vhsphys_gpu::{GpuError, MAX_LEN};

const NTSC_TRACK_LEN: usize = 738_465;
const PAL_TRACK_LEN: usize = 874_965;
const NEGATIVE_WARM_G0: i64 = -23_205;
const MID_TAPE_G0: i64 = NTSC_FIELD_RF as i64;
const EXTREME_TAPE_G0: i64 = 10_000_000_000;

const RADIO_TOL_REL: f32 = 1.0e-5;
const EXTREME_FREQ_TOL_ABS: f32 = 1.0e-4;
const DIMMER_TOL_REL: f32 = 1.0e-5;

fn seed_buffer(len: usize, seed_offset: f32) -> Vec<f32> {
    (0..len)
        .map(|i| 0.15 * ((i as f32 * 0.0173 + seed_offset).sin()))
        .collect()
}

fn radio_params(modulation: RadioMod, freq_hz: f64, field_vpm: f64, seed: u64) -> InterferenceParams {
    let mut p = InterferenceParams {
        seed,
        shielding_db: 10.0,
        ..InterferenceParams::default()
    };
    p.radio = RadioParams {
        modulation,
        freq_hz,
        field_vpm,
        depth: 0.8,
    };
    p
}

#[test]
fn head_signal_gain_matches_ntsc_and_pal_core() {
    let kinds = [
        MagnetKind::Absent,
        MagnetKind::Fridge,
        MagnetKind::Neodymium,
        MagnetKind::Speaker,
    ];
    let distances = [0.015, 0.03, 0.06, 0.30, 1.0];
    let approaches = [0.0, 10.0];
    let times = [0.0, 2.5, 5.0, 10.0, 60.0];

    for kind in kinds {
        for &distance_m in &distances {
            for &approach_s in &approaches {
                let mut p = InterferenceParams {
                    approach_s,
                    ..InterferenceParams::default()
                };
                p.head_magnet.kind = kind;
                p.head_magnet.distance_m = distance_m;

                for &t_s in &times {
                    let gpu_val = head_signal_gain(&p, t_s);
                    let ntsc_val = core_ntsc_head_signal_gain(&p, t_s);
                    let pal_val = core_pal_head_signal_gain(&p, t_s);
                    assert!(
                        (gpu_val - ntsc_val).abs() <= 1.0e-15,
                        "NTSC head_signal_gain mismatch kind={kind:?} d={distance_m} t={t_s}"
                    );
                    assert!(
                        (gpu_val - pal_val).abs() <= 1.0e-15,
                        "PAL head_signal_gain mismatch kind={kind:?} d={distance_m} t={t_s}"
                    );
                }
            }
        }
    }
}

#[test]
fn carrier_cutoff_validation_and_edge_cases() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let kernel = RfPickupKernel::new(&gpu).expect("RfPickupKernel::new");

    // Carriers at or above 0.45 * fs_rf must be exact no-ops.
    for &(fs_rf, is_pal) in &[(NTSC_FS_RF, false), (PAL_FS_RF, true)] {
        for &mult in &[0.45, 0.46, 2.5] {
            let p = radio_params(RadioMod::Cw, mult * fs_rf, 8.0, 11);
            let initial = seed_buffer(2048, 0.5);
            let mut gpu_buf = initial.clone();
            let mut cpu_buf = initial.clone();
            kernel
                .run_rf_pickup_add(&gpu, &mut gpu_buf, &p, fs_rf, 1234, 0.9)
                .expect("above-cutoff run");
            if is_pal {
                core_pal_rf_pickup_add(&p, 1234, &mut cpu_buf, 0.9);
            } else {
                core_ntsc_rf_pickup_add(&p, 1234, &mut cpu_buf, 0.9);
            }
            assert_eq!(gpu_buf, initial);
            assert_eq!(cpu_buf, initial);
        }
    }

    // Completely off parameters leave data untouched.
    let off = InterferenceParams::default();
    assert!(off.is_off());
    let initial = seed_buffer(1024, 1.2);
    let mut off_buf = initial.clone();
    kernel
        .run_rf_pickup_add(&gpu, &mut off_buf, &off, NTSC_FS_RF, 0, 1.0)
        .expect("off params");
    assert_eq!(off_buf, initial);

    // len == 0 must succeed cleanly as a no-op.
    let active_p = radio_params(RadioMod::Am, 3.9e6, 2.0, 7);
    let mut empty: Vec<f32> = Vec::new();
    kernel
        .run_rf_pickup_add(&gpu, &mut empty, &active_p, NTSC_FS_RF, 0, 1.0)
        .expect("len == 0 run");
    let small_buf = gpu.storage_f32(1, "small_dummy");
    let mut enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("len0_enc") });
    kernel
        .encode_rf_pickup_add(&gpu, &mut enc, &small_buf, &active_p, NTSC_FS_RF, 0, 0, 1.0)
        .expect("len == 0 encode");

    // len > MAX_LEN must return GpuError::TooLarge.
    let mut dummy_enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("too_large") });
    assert!(matches!(
        kernel.encode_rf_pickup_add(
            &gpu,
            &mut dummy_enc,
            &small_buf,
            &active_p,
            NTSC_FS_RF,
            0,
            MAX_LEN + 1,
            1.0
        ),
        Err(GpuError::TooLarge { len, max, .. }) if len == MAX_LEN + 1 && max == MAX_LEN
    ));

    // Invalid fs_rf, a_nom, negative frequency, and undersized buffers must return InvalidInput.
    for &bad_fs in &[0.0, -42.0e6, f64::NAN, f64::INFINITY] {
        let mut d = [0.0f32; 16];
        assert!(matches!(
            kernel.run_rf_pickup_add(&gpu, &mut d, &active_p, bad_fs, 0, 1.0),
            Err(GpuError::InvalidInput(_))
        ));
    }
    for &bad_anom in &[f64::NAN, f64::NEG_INFINITY] {
        let mut d = [0.0f32; 16];
        assert!(matches!(
            kernel.run_rf_pickup_add(&gpu, &mut d, &active_p, NTSC_FS_RF, 0, bad_anom),
            Err(GpuError::InvalidInput(_))
        ));
    }
    let bad_freq = radio_params(RadioMod::Cw, -100.0, 2.0, 1);
    let mut d = [0.0f32; 16];
    assert!(matches!(
        kernel.run_rf_pickup_add(&gpu, &mut d, &bad_freq, NTSC_FS_RF, 0, 1.0),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        kernel.encode_rf_pickup_add(&gpu, &mut dummy_enc, &small_buf, &active_p, NTSC_FS_RF, 0, 4, 1.0),
        Err(GpuError::InvalidInput(_))
    ));
}

#[test]
fn radio_cw_am_ssb_parity_ntsc_pal_and_huge_g0() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let kernel = RfPickupKernel::new(&gpu).expect("RfPickupKernel::new");

    let a_nom = 0.8;
    let modes = [RadioMod::Cw, RadioMod::Am, RadioMod::Ssb];
    let g0_cases = [NEGATIVE_WARM_G0, 0, MID_TAPE_G0, EXTREME_TAPE_G0];

    // Nominal & low carrier frequencies across NTSC/PAL track lengths and g0 values.
    for &mode in &modes {
        for &g0 in &g0_cases {
            let p_ntsc = radio_params(mode, 3.9e6, 4.0, 17);
            let ntsc_len = if g0 == EXTREME_TAPE_G0 { 65_536 } else { NTSC_TRACK_LEN };
            let init = seed_buffer(ntsc_len, 0.25);
            let mut gpu_out = init.clone();
            let mut cpu_out = init;
            kernel
                .run_rf_pickup_add(&gpu, &mut gpu_out, &p_ntsc, NTSC_FS_RF, g0, a_nom)
                .expect("NTSC radio pickup");
            core_ntsc_rf_pickup_add(&p_ntsc, g0, &mut cpu_out, a_nom);

            let err = common::max_abs_error(&gpu_out, &cpu_out);
            let tol = RADIO_TOL_REL * a_nom as f32;
            println!(
                "radio NTSC {mode:?} f=3.9MHz g0={g0:>11} len={ntsc_len}: max_abs={err:.3e} (tol={tol:.3e})"
            );
            assert!(err <= tol, "NTSC {mode:?} g0={g0} err={err} > {tol}");

            let p_pal = radio_params(mode, 1.65e6, 5.0, 42);
            let pal_len = if g0 == EXTREME_TAPE_G0 { 65_536 } else { PAL_TRACK_LEN };
            let init_pal = seed_buffer(pal_len, -0.4);
            let mut gpu_pal = init_pal.clone();
            let mut cpu_pal = init_pal;
            kernel
                .run_rf_pickup_add(&gpu, &mut gpu_pal, &p_pal, PAL_FS_RF, g0, a_nom)
                .expect("PAL radio pickup");
            core_pal_rf_pickup_add(&p_pal, g0, &mut cpu_pal, a_nom);

            let err_pal = common::max_abs_error(&gpu_pal, &cpu_pal);
            println!(
                "radio PAL  {mode:?} f=1.65MHz g0={g0:>11} len={pal_len}: max_abs={err_pal:.3e} (tol={tol:.3e})"
            );
            assert!(err_pal <= tol, "PAL {mode:?} g0={g0} err={err_pal} > {tol}");
        }
    }

    // Extreme carrier frequencies just below 0.45 * fs_rf and MAX_LEN.
    for &mode in &modes {
        for &g0 in &[0i64, EXTREME_TAPE_G0] {
            let p_hi = radio_params(mode, 0.44 * NTSC_FS_RF, 3.0, 99);
            let len = if g0 == 0 { MAX_LEN } else { 131_072 };
            let mut gpu_hi = vec![0.0f32; len];
            let mut cpu_hi = vec![0.0f32; len];
            kernel
                .run_rf_pickup_add(&gpu, &mut gpu_hi, &p_hi, NTSC_FS_RF, g0, a_nom)
                .expect("extreme freq radio pickup");
            core_ntsc_rf_pickup_add(&p_hi, g0, &mut cpu_hi, a_nom);
            let err = common::max_abs_error(&gpu_hi, &cpu_hi);
            let amp = a_nom * radio_carrier_ratio(&p_hi.radio, p_hi.shielding_db, &p_hi.coupling);
            println!(
                "radio extreme f=0.44*FS_RF {mode:?} g0={g0:>11} len={len}: amp={amp:.4}, max_abs={err:.3e}"
            );
            assert!(
                err <= EXTREME_FREQ_TOL_ABS,
                "extreme freq {mode:?} g0={g0} err={err} > {EXTREME_FREQ_TOL_ABS}"
            );
        }
    }

    // Length 1 boundary check.
    let p1 = radio_params(RadioMod::Am, 7.2e6, 4.0, 5);
    let mut g1 = [0.25f32];
    let mut c1 = [0.25f32];
    kernel
        .run_rf_pickup_add(&gpu, &mut g1, &p1, NTSC_FS_RF, EXTREME_TAPE_G0, a_nom)
        .expect("len=1 radio");
    core_ntsc_rf_pickup_add(&p1, EXTREME_TAPE_G0, &mut c1, a_nom);
    assert!((g1[0] - c1[0]).abs() <= 1.0e-6);
}

#[test]
fn radio_phase_continuity_across_split_buffers() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let kernel = RfPickupKernel::new(&gpu).expect("RfPickupKernel::new");
    let a_nom = 1.0;
    let total_len = 65_536usize;
    let split_points = [1usize, 137, 16_384, 16_385, 32_775];

    for &mode in &[RadioMod::Cw, RadioMod::Am, RadioMod::Ssb] {
        let p = radio_params(mode, 11.3e6, 5.0, 314);
        for &g0 in &[NEGATIVE_WARM_G0, EXTREME_TAPE_G0] {
            let mut whole = vec![0.0f32; total_len];
            kernel
                .run_rf_pickup_add(&gpu, &mut whole, &p, PAL_FS_RF, g0, a_nom)
                .expect("whole buffer");

            for &split in &split_points {
                let mut left = vec![0.0f32; split];
                let mut right = vec![0.0f32; total_len - split];
                kernel
                    .run_rf_pickup_add(&gpu, &mut left, &p, PAL_FS_RF, g0, a_nom)
                    .expect("left half");
                kernel
                    .run_rf_pickup_add(&gpu, &mut right, &p, PAL_FS_RF, g0 + split as i64, a_nom)
                    .expect("right half");

                let mut joined = left;
                joined.extend_from_slice(&right);
                let split_err = common::max_abs_error(&whole, &joined);
                assert!(
                    split_err <= 1.0e-6 * a_nom as f32,
                    "split continuity {mode:?} g0={g0} split={split}: err={split_err}"
                );
            }
        }
    }
}

#[test]
fn dimmer_bursts_zero_events_angles_overlapping_and_huge_g0() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let kernel = RfPickupKernel::new(&gpu).expect("RfPickupKernel::new");
    let a_nom = 0.75;

    // 1. Zero dimmer events intersecting the window -> exact untouched buffer.
    let p_zero = InterferenceParams {
        mains: MainsParams {
            freq_hz: 60.0,
            phase: 0.0,
            dimmer_angle_deg: 90.0,
            ..MainsParams::default()
        },
        ..InterferenceParams::default()
    };
    // First firing at 0.5 / 120 = 4.1667 ms (~178,977 samples), window = 20 us (~860 samples).
    // Place [g0..g0+20_000) cleanly inside the quiet interval starting at g0 = 200_000.
    let initial = seed_buffer(20_000, 0.3);
    let mut gpu_zero = initial.clone();
    let mut cpu_zero = initial.clone();
    kernel
        .run_rf_pickup_add(&gpu, &mut gpu_zero, &p_zero, NTSC_FS_RF, 200_000, a_nom)
        .expect("dimmer 0 events");
    core_ntsc_rf_pickup_add(&p_zero, 200_000, &mut cpu_zero, a_nom);
    assert_eq!(gpu_zero, initial);
    assert_eq!(cpu_zero, initial);

    // 2. Multiple firing angles, NTSC & PAL, negative / mid / extreme g0.
    for &(angle, phase) in &[(30.0, 0.0), (90.0, 0.9), (145.0, -1.7)] {
        for &g0 in &[NEGATIVE_WARM_G0, 0, MID_TAPE_G0, EXTREME_TAPE_G0] {
            let p = InterferenceParams {
                mains: MainsParams {
                    freq_hz: 60.0,
                    phase,
                    dimmer_angle_deg: angle,
                    ..MainsParams::default()
                },
                ..InterferenceParams::default()
            };
            let len = if g0 == EXTREME_TAPE_G0 { 450_000 } else { NTSC_TRACK_LEN };
            let init = seed_buffer(len, 0.1);
            let mut gpu_out = init.clone();
            let mut cpu_out = init;
            kernel
                .run_rf_pickup_add(&gpu, &mut gpu_out, &p, NTSC_FS_RF, g0, a_nom)
                .expect("NTSC dimmer");
            core_ntsc_rf_pickup_add(&p, g0, &mut cpu_out, a_nom);
            let err = common::max_abs_error(&gpu_out, &cpu_out);
            let tol = DIMMER_TOL_REL * a_nom as f32;
            println!(
                "dimmer NTSC angle={angle:>5.1} g0={g0:>11} len={len}: max_abs={err:.3e} (tol={tol:.3e})"
            );
            assert!(err <= tol, "NTSC dimmer angle={angle} g0={g0} err={err}");
        }

        // PAL 50 Hz dimmer.
        let p_pal = InterferenceParams {
            mains: MainsParams {
                freq_hz: 50.0,
                phase,
                dimmer_angle_deg: angle,
                ..MainsParams::default()
            },
            ..InterferenceParams::default()
        };
        let init_pal = seed_buffer(PAL_TRACK_LEN, -0.2);
        let mut gpu_pal = init_pal.clone();
        let mut cpu_pal = init_pal;
        kernel
            .run_rf_pickup_add(&gpu, &mut gpu_pal, &p_pal, PAL_FS_RF, NEGATIVE_WARM_G0, a_nom)
            .expect("PAL dimmer");
        core_pal_rf_pickup_add(&p_pal, NEGATIVE_WARM_G0, &mut cpu_pal, a_nom);
        let err_pal = common::max_abs_error(&gpu_pal, &cpu_pal);
        assert!(err_pal <= DIMMER_TOL_REL * a_nom as f32, "PAL dimmer angle={angle} err={err_pal}");
    }

    // 3. Overlapping spans: long decay tau_s so several half-cycles overlap simultaneously.
    let mut p_overlap = InterferenceParams {
        mains: MainsParams {
            freq_hz: 60.0,
            phase: 0.4,
            dimmer_angle_deg: 75.0,
            ..MainsParams::default()
        },
        ..InterferenceParams::default()
    };
    p_overlap.coupling.dimmer_rf_tau_s = 2.0e-3;
    p_overlap.coupling.dimmer_rf_hz = 1.5e6;
    p_overlap.coupling.dimmer_rf_ratio = 0.25;
    let init_ov = seed_buffer(NTSC_TRACK_LEN, 0.05);
    let mut gpu_ov = init_ov.clone();
    let mut cpu_ov = init_ov;
    kernel
        .run_rf_pickup_add(&gpu, &mut gpu_ov, &p_overlap, NTSC_FS_RF, EXTREME_TAPE_G0, a_nom)
        .expect("overlapping dimmer spans");
    core_ntsc_rf_pickup_add(&p_overlap, EXTREME_TAPE_G0, &mut cpu_ov, a_nom);
    let err_ov = common::max_abs_error(&gpu_ov, &cpu_ov);
    println!("dimmer overlapping spans (tau=2ms, g0=1e10): max_abs={err_ov:.3e}");
    assert!(err_ov <= DIMMER_TOL_REL * a_nom as f32, "overlapping dimmer err={err_ov}");

    // 4. len == 1 right inside an active burst.
    let t_fire = 0.5 / 120.0;
    let g_active = (t_fire * NTSC_FS_RF) as i64 + 25;
    let mut p_one = InterferenceParams::default();
    p_one.mains.dimmer_angle_deg = 90.0;
    let mut g_one = [0.0f32];
    let mut c_one = [0.0f32];
    kernel
        .run_rf_pickup_add(&gpu, &mut g_one, &p_one, NTSC_FS_RF, g_active, a_nom)
        .expect("len=1 active dimmer");
    core_ntsc_rf_pickup_add(&p_one, g_active, &mut c_one, a_nom);
    assert!(c_one[0].abs() > 1.0e-3);
    assert!((g_one[0] - c_one[0]).abs() <= 1.0e-6);
}

#[test]
fn combined_radio_and_dimmer_parity_and_encoder_isolation() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let kernel = RfPickupKernel::new(&gpu).expect("RfPickupKernel::new");
    let a_nom = 0.85;

    for &(mode, fs_rf, is_pal, len) in &[
        (RadioMod::Am, NTSC_FS_RF, false, NTSC_TRACK_LEN),
        (RadioMod::Ssb, PAL_FS_RF, true, PAL_TRACK_LEN),
        (RadioMod::Am, NTSC_FS_RF, false, MAX_LEN),
    ] {
        let mut p = radio_params(mode, 4.1e6, 3.5, 2025);
        p.mains = MainsParams {
            freq_hz: if is_pal { 50.0 } else { 60.0 },
            phase: 0.7,
            dimmer_angle_deg: 80.0,
            ..MainsParams::default()
        };
        let init = seed_buffer(len, 0.35);
        let mut gpu_out = init.clone();
        let mut cpu_out = init;
        kernel
            .run_rf_pickup_add(&gpu, &mut gpu_out, &p, fs_rf, NEGATIVE_WARM_G0, a_nom)
            .expect("combined radio + dimmer");
        if is_pal {
            core_pal_rf_pickup_add(&p, NEGATIVE_WARM_G0, &mut cpu_out, a_nom);
        } else {
            core_ntsc_rf_pickup_add(&p, NEGATIVE_WARM_G0, &mut cpu_out, a_nom);
        }
        let err = common::max_abs_error(&gpu_out, &cpu_out);
        let tol = RADIO_TOL_REL * a_nom as f32;
        println!(
            "combined {mode:?}+dimmer pal={is_pal} len={len}: max_abs={err:.3e} (tol={tol:.3e})"
        );
        assert!(err <= tol, "combined {mode:?}+dimmer len={len} err={err}");
    }

    // Multiple encode_rf_pickup_add dispatches in a single CommandEncoder stay isolated.
    let len_a = 16_384;
    let len_b = 32_768;
    let mut p_a = radio_params(RadioMod::Cw, 2.5e6, 3.0, 1);
    p_a.mains.dimmer_angle_deg = 60.0;
    let mut p_b = radio_params(RadioMod::Ssb, 5.1e6, 4.0, 2);
    p_b.mains.dimmer_angle_deg = 120.0;

    let init_a = seed_buffer(len_a, 0.1);
    let init_b = seed_buffer(len_b, -0.3);
    let buf_a = gpu.upload_f32(&init_a, "multi_a");
    let buf_b = gpu.upload_f32(&init_b, "multi_b");

    let mut enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("multi_enc") });
    kernel
        .encode_rf_pickup_add(&gpu, &mut enc, &buf_a, &p_a, NTSC_FS_RF, 0, len_a, a_nom)
        .expect("encode a");
    kernel
        .encode_rf_pickup_add(&gpu, &mut enc, &buf_b, &p_b, PAL_FS_RF, EXTREME_TAPE_G0, len_b, a_nom)
        .expect("encode b");
    gpu.queue().submit(std::iter::once(enc.finish()));

    let got_a = gpu.download_f32(&buf_a, len_a);
    let got_b = gpu.download_f32(&buf_b, len_b);
    let mut exp_a = init_a;
    let mut exp_b = init_b;
    core_ntsc_rf_pickup_add(&p_a, 0, &mut exp_a, a_nom);
    core_pal_rf_pickup_add(&p_b, EXTREME_TAPE_G0, &mut exp_b, a_nom);

    assert!(common::max_abs_error(&got_a, &exp_a) <= RADIO_TOL_REL * a_nom as f32);
    assert!(common::max_abs_error(&got_b, &exp_b) <= RADIO_TOL_REL * a_nom as f32);
}

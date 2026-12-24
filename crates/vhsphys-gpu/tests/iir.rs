//! Acceptance and edge-case tests for the IIR state-space prefix scan.

mod common;

use vhsphys_core::dsp::{self, Biquad, Cascade};
use vhsphys_gpu::iir::{
    butter_hp, butter_lp, BiquadCoeffs, IirCascade, IirWorkspace, Initial, SectionState,
};
use vhsphys_gpu::{GpuError, MAX_LEN};

/// Acceptance signal length specified in S4.
const ACCEPTANCE_LEN: usize = 716_625;

/// Relative error tolerance against CPU `Cascade::process` specified in S4.
const IIR_TOL: f32 = 2.0e-5;

/// Deterministic RNG seed for IIR acceptance tests.
const SIGNAL_SEED: u64 = 0x5648_535F_4949_5231;

/// Default RF sample rate (Hz) specified in S4.
const FS_RF: f64 = 42.95e6;

/// Baseband sample rate (Hz) specified in S4.
const FS_BB: f64 = 14.318e6;

/// De-emphasis time constant (s) specified in S4.
const DEEMPH_TAU: f64 = 1.3e-6;

/// De-emphasis pole/zero ratio specified in S4.
const DEEMPH_RATIO: f64 = 5.0;

struct FilterCase {
    name: &'static str,
    fs: f64,
    gpu_sections: Vec<BiquadCoeffs>,
    cpu_cascade: Cascade,
}

fn s4_cases() -> Vec<FilterCase> {
    let wz = 1.0 / DEEMPH_TAU;
    let wp = DEEMPH_RATIO / DEEMPH_TAU;
    vec![
        FilterCase {
            name: "first_order_pz_pre",
            fs: FS_RF,
            gpu_sections: vec![BiquadCoeffs::first_order_pz(wz, wp, FS_RF)],
            cpu_cascade: Cascade::new(vec![Biquad::first_order_pz(wz, wp, FS_RF)]),
        },
        FilterCase {
            name: "first_order_pz_de",
            fs: FS_RF,
            gpu_sections: vec![BiquadCoeffs::first_order_pz(wp, wz, FS_RF)],
            cpu_cascade: Cascade::new(vec![Biquad::first_order_pz(wp, wz, FS_RF)]),
        },
        FilterCase {
            name: "butter_lp_4_3mhz",
            fs: FS_RF,
            gpu_sections: butter_lp(4, 3.0e6, FS_RF),
            cpu_cascade: dsp::butter_lp(4, 3.0e6, FS_RF),
        },
        FilterCase {
            name: "butter_lp_2_1p2mhz",
            fs: FS_RF,
            gpu_sections: butter_lp(2, 1.2e6, FS_RF),
            cpu_cascade: dsp::butter_lp(2, 1.2e6, FS_RF),
        },
        FilterCase {
            name: "peaking_3mhz",
            fs: FS_RF,
            gpu_sections: vec![BiquadCoeffs::peaking(3.0e6, 0.8, 6.0, FS_RF)],
            cpu_cascade: Cascade::new(vec![Biquad::peaking(3.0e6, 0.8, 6.0, FS_RF)]),
        },
        FilterCase {
            name: "butter_hp_2_50khz",
            fs: FS_RF,
            gpu_sections: butter_hp(2, 50.0e3, FS_RF),
            cpu_cascade: dsp::butter_hp(2, 50.0e3, FS_RF),
        },
        FilterCase {
            name: "butter_lp_4_1mhz_14m",
            fs: FS_BB,
            gpu_sections: butter_lp(4, 1.0e6, FS_BB),
            cpu_cascade: dsp::butter_lp(4, 1.0e6, FS_BB),
        },
        FilterCase {
            name: "one_pole_lp_122khz",
            fs: FS_RF,
            gpu_sections: vec![BiquadCoeffs::one_pole_lp(122.0e3, FS_RF)],
            cpu_cascade: Cascade::new(vec![Biquad::one_pole_lp(122.0e3, FS_RF)]),
        },
        FilterCase {
            name: "one_pole_hp_15hz",
            fs: FS_RF,
            gpu_sections: vec![BiquadCoeffs::one_pole_hp(15.0, FS_RF)],
            cpu_cascade: Cascade::new(vec![Biquad::one_pole_hp(15.0, FS_RF)]),
        },
    ]
}

#[test]
fn iir_empty_and_too_large() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let cascade =
        IirCascade::new(&gpu, &butter_lp(4, 3.0e6, FS_RF)).expect("valid cascade should build");
    let empty = cascade
        .run(&gpu, &[], Initial::Zero)
        .expect("empty input should succeed");
    assert!(empty.is_empty());

    let dummy = gpu.storage_f32(0, "dummy");
    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("iir_empty"),
        });
    cascade
        .encode(&gpu, &mut encoder, &dummy, &dummy, 0, Initial::Zero)
        .expect("len=0 encode should succeed");
    gpu.queue().submit(Some(encoder.finish()));

    let too_big = MAX_LEN + 1;
    let big_input = vec![0.0f32; too_big];
    assert_eq!(
        cascade.run(&gpu, &big_input, Initial::Zero),
        Err(GpuError::TooLarge {
            what: "samples",
            len: too_big,
            max: MAX_LEN,
        })
    );
    assert_eq!(
        cascade.encode(
            &gpu,
            &mut gpu.device().create_command_encoder(&Default::default()),
            &dummy,
            &dummy,
            too_big,
            Initial::Zero,
        ),
        Err(GpuError::TooLarge {
            what: "samples",
            len: too_big,
            max: MAX_LEN,
        })
    );
}

#[test]
fn iir_matches_cpu_short_and_max_len() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let coeffs = butter_lp(4, 3.0e6, FS_RF);
    let gpu_cascade = IirCascade::new(&gpu, &coeffs).expect("cascade should build");

    for &n in &[1usize, 2, 15, 16, 17, 255, 1000, 4096, 4097, MAX_LEN] {
        let x = common::mixed_signal(n, FS_RF, 500.0e3, 4.0e6, 0.15, SIGNAL_SEED ^ n as u64);
        for &mode in &[Initial::Zero, Initial::Settled(x[0] as f64)] {
            let mut cpu = dsp::butter_lp(4, 3.0e6, FS_RF);
            match mode {
                Initial::Zero => cpu.reset(),
                Initial::Settled(x0) => cpu.settle(x0),
            }
            let mut cpu_out = x.clone();
            cpu.process(&mut cpu_out);

            let gpu_out = gpu_cascade.run(&gpu, &x, mode).expect("run should succeed");
            let peak = common::max_abs(&cpu_out);
            let err = common::max_abs_error(&gpu_out, &cpu_out);
            let rel = common::max_rel_error(&gpu_out, &cpu_out, peak);
            assert!(
                err <= IIR_TOL * peak,
                "butter_lp(4, 3MHz) at n={n}, {mode:?}: rel={rel:.3e} > {IIR_TOL:.1e}"
            );
        }
    }

    // Verify all remaining BiquadCoeffs constructors and multi-section low-corner HPF.
    let extra_cases: [(&str, Vec<BiquadCoeffs>, Cascade); 5] = [
        (
            "identity",
            vec![BiquadCoeffs::identity()],
            Cascade::new(vec![Biquad::identity()]),
        ),
        (
            "lowpass",
            vec![BiquadCoeffs::lowpass(2.5e6, 0.707, FS_RF)],
            Cascade::new(vec![Biquad::lowpass(2.5e6, 0.707, FS_RF)]),
        ),
        (
            "highpass",
            vec![BiquadCoeffs::highpass(800.0e3, 0.9, FS_RF)],
            Cascade::new(vec![Biquad::highpass(800.0e3, 0.9, FS_RF)]),
        ),
        (
            "notch",
            vec![BiquadCoeffs::notch(3.579545e6, 4.0, FS_RF)],
            Cascade::new(vec![Biquad::notch(3.579545e6, 4.0, FS_RF)]),
        ),
        (
            "butter_hp_4_50khz",
            butter_hp(4, 50.0e3, FS_RF),
            dsp::butter_hp(4, 50.0e3, FS_RF),
        ),
    ];
    let x_extra = common::default_test_signal(65_536, SIGNAL_SEED + 99);
    for (name, g_sec, c_cas) in extra_cases {
        let g = IirCascade::new(&gpu, &g_sec).expect("extra cascade");
        for &mode in &[Initial::Zero, Initial::Settled(x_extra[0] as f64)] {
            let mut cpu = c_cas.clone();
            match mode {
                Initial::Zero => cpu.reset(),
                Initial::Settled(x0) => cpu.settle(x0),
            }
            let mut cpu_out = x_extra.clone();
            cpu.process(&mut cpu_out);
            let gpu_out = g.run(&gpu, &x_extra, mode).expect("extra run");
            let peak = common::max_abs(&cpu_out);
            let rel = common::max_rel_error(&gpu_out, &cpu_out, peak);
            assert!(
                rel <= IIR_TOL,
                "{name} ({mode:?}): rel_err={rel:.3e} > {IIR_TOL:.1e}"
            );
        }
    }
}

#[test]
fn iir_matches_cpu_acceptance() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let mut failures = Vec::new();
    for case in s4_cases() {
        let gpu_cascade = IirCascade::new(&gpu, &case.gpu_sections).expect("cascade should build");
        let x = common::mixed_signal(
            ACCEPTANCE_LEN,
            case.fs,
            500.0e3,
            4.0e6,
            0.15,
            SIGNAL_SEED,
        );

        for &mode in &[Initial::Zero, Initial::Settled(x[0] as f64)] {
            let mut cpu = case.cpu_cascade.clone();
            match mode {
                Initial::Zero => cpu.reset(),
                Initial::Settled(x0) => cpu.settle(x0),
            }
            let mut cpu_out = x.clone();
            cpu.process(&mut cpu_out);

            let gpu_out = gpu_cascade.run(&gpu, &x, mode).expect("run should succeed");
            let peak = common::max_abs(&cpu_out);
            let err = common::max_abs_error(&gpu_out, &cpu_out);
            let rel = common::max_rel_error(&gpu_out, &cpu_out, peak);
            let mode_name = match mode {
                Initial::Zero => "Zero",
                Initial::Settled(_) => "Settled",
            };
            println!(
                "IIR {} [{mode_name}] (n={ACCEPTANCE_LEN}): max_abs_err={err:.3e}, max_cpu={peak:.3e}, rel_err={rel:.3e} (limit {IIR_TOL:.1e})",
                case.name
            );
            if err > IIR_TOL * peak {
                failures.push(format!(
                    "{} [{mode_name}]: rel_err={rel:.3e} (max_abs_err={err:.3e}, max_cpu={peak:.3e})",
                    case.name
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "IIR acceptance failures exceeding {IIR_TOL:.1e}:\n{}",
        failures.join("\n")
    );
}

#[test]
fn iir_chained_encode_single_submit() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let lpf = IirCascade::new(&gpu, &butter_lp(4, 3.0e6, FS_RF)).expect("lpf");
    let eq = IirCascade::new(&gpu, &[BiquadCoeffs::peaking(3.0e6, 0.8, 6.0, FS_RF)]).expect("eq");

    let n = 4111;
    let x = common::default_test_signal(n, SIGNAL_SEED + 7);
    let init = Initial::Settled(x[0] as f64);

    let mut cpu_lpf = dsp::butter_lp(4, 3.0e6, FS_RF);
    cpu_lpf.settle(x[0] as f64);
    let mut cpu_mid = x.clone();
    cpu_lpf.process(&mut cpu_mid);

    let mut cpu_eq = Cascade::new(vec![Biquad::peaking(3.0e6, 0.8, 6.0, FS_RF)]);
    cpu_eq.settle(cpu_mid[0] as f64);
    let mut cpu_out = cpu_mid.clone();
    cpu_eq.process(&mut cpu_out);

    let in_buf = gpu.upload_f32(&x, "iir_chain_in");
    let mid_buf = gpu.storage_f32(n, "iir_chain_mid");
    let out_buf = gpu.storage_f32(n, "iir_chain_out");

    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("iir_chain"),
        });
    lpf.encode(&gpu, &mut encoder, &in_buf, &mid_buf, n, init)
        .expect("encode lpf");
    eq.encode(&gpu, &mut encoder, &mid_buf, &out_buf, n, Initial::Settled(cpu_mid[0] as f64))
        .expect("encode eq");
    gpu.queue().submit(Some(encoder.finish()));

    let gpu_out = gpu.download_f32(&out_buf, n);
    let peak = common::max_abs(&cpu_out);
    let rel = common::max_rel_error(&gpu_out, &cpu_out, peak);
    assert!(
        rel <= 2.0 * IIR_TOL,
        "chained IIR rel_err={rel:.3e} > {:.1e}",
        2.0 * IIR_TOL
    );
}

fn assert_copy_type<T: Copy>() {}

/// Tracks exact f64 TDF-II section states over `prefix` so split-chunk GPU tests can resume cleanly.
fn cpu_track_states(sections: &[BiquadCoeffs], prefix: &[f32], initial: Initial) -> Vec<SectionState> {
    let mut states: Vec<SectionState> = Vec::with_capacity(sections.len());
    let mut dc = match initial {
        Initial::Zero => 0.0,
        Initial::Settled(x0) => x0,
    };
    for c in sections {
        match initial {
            Initial::Zero => states.push(SectionState { z1: 0.0, z2: 0.0 }),
            Initial::Settled(_) => {
                let den = 1.0 + c.a1 + c.a2;
                let ratio = (c.b0 + c.b1 + c.b2) / den;
                let y = ratio * dc;
                let z2 = c.b2 * dc - c.a2 * y;
                let z1 = c.b1 * dc - c.a1 * y + z2;
                states.push(SectionState { z1, z2 });
                dc = y;
            }
        }
    }

    for &sample in prefix {
        let mut x = sample as f64;
        for (c, st) in sections.iter().zip(states.iter_mut()) {
            let y = c.b0 * x + st.z1;
            st.z1 = c.b1 * x - c.a1 * y + st.z2;
            st.z2 = c.b2 * x - c.a2 * y;
            x = y;
        }
    }
    states
}

#[test]
fn iir_phase2_cascades_acceptance() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    assert_copy_type::<Initial>();
    assert_copy_type::<SectionState>();

    let eq_secs = vec![
        BiquadCoeffs::peaking(5.4e6, 0.9, 6.0, FS_RF),
        BiquadCoeffs::peaking(7.2e6, 1.2, 3.0, FS_RF),
    ];
    let eq_cpu = Cascade::new(vec![
        Biquad::peaking(5.4e6, 0.9, 6.0, FS_RF),
        Biquad::peaking(7.2e6, 1.2, 3.0, FS_RF),
    ]);

    let cases = [
        (
            "butter_hp_4_50khz",
            butter_hp(4, 50.0e3, FS_RF),
            dsp::butter_hp(4, 50.0e3, FS_RF),
        ),
        (
            "butter_lp_6_4p5mhz",
            butter_lp(6, 4.5e6, FS_RF),
            dsp::butter_lp(6, 4.5e6, FS_RF),
        ),
        (
            "butter_hp_4_1p8mhz",
            butter_hp(4, 1.8e6, FS_RF),
            dsp::butter_hp(4, 1.8e6, FS_RF),
        ),
        ("eq_peaks_2sec", eq_secs, eq_cpu),
        (
            "butter_lp_8_4p5mhz",
            butter_lp(8, 4.5e6, FS_RF),
            dsp::butter_lp(8, 4.5e6, FS_RF),
        ),
    ];

    let x = common::mixed_signal(
        ACCEPTANCE_LEN,
        FS_RF,
        500.0e3,
        4.0e6,
        0.15,
        SIGNAL_SEED ^ 0xA5A5,
    );

    for (name, g_sec, c_cas) in &cases {
        let gpu_cascade = IirCascade::new(&gpu, g_sec).expect("cascade should build");
        assert_eq!(gpu_cascade.sections_len(), g_sec.len());
        for &mode in &[Initial::Zero, Initial::Settled(x[0] as f64)] {
            let mut cpu = c_cas.clone();
            match mode {
                Initial::Zero => cpu.reset(),
                Initial::Settled(x0) => cpu.settle(x0),
            }
            let mut cpu_out = x.clone();
            cpu.process(&mut cpu_out);

            let gpu_out = gpu_cascade.run(&gpu, &x, mode).expect("run should succeed");
            let peak = common::max_abs(&cpu_out);
            let err = common::max_abs_error(&gpu_out, &cpu_out);
            let rel = common::max_rel_error(&gpu_out, &cpu_out, peak);
            let mode_name = match mode {
                Initial::Zero => "Zero",
                Initial::Settled(_) => "Settled",
            };
            println!(
                "IIR {name} [{mode_name}] (n={ACCEPTANCE_LEN}): max_abs_err={err:.3e}, max_cpu={peak:.3e}, rel_err={rel:.3e} (limit {IIR_TOL:.1e})"
            );
            assert!(
                err <= IIR_TOL * peak,
                "{name} [{mode_name}]: rel_err={rel:.3e} > {IIR_TOL:.1e}"
            );
        }
    }

    // Odd-group cascade across short, non-aligned, multi-chunk-spine, and MAX_LEN sizes.
    let lp6_gpu = IirCascade::new(&gpu, &butter_lp(6, 4.5e6, FS_RF)).expect("lp6");
    let lp6_cpu = dsp::butter_lp(6, 4.5e6, FS_RF);
    for &n in &[1usize, 15, 17, 129, 2049, 262_145, MAX_LEN] {
        let sig = common::mixed_signal(n, FS_RF, 500.0e3, 4.0e6, 0.15, SIGNAL_SEED ^ n as u64);
        let mut cpu = lp6_cpu.clone();
        cpu.settle(sig[0] as f64);
        let mut cpu_out = sig.clone();
        cpu.process(&mut cpu_out);

        let gpu_out = lp6_gpu
            .run(&gpu, &sig, Initial::Settled(sig[0] as f64))
            .expect("lp6 run");
        let peak = common::max_abs(&cpu_out);
        let rel = common::max_rel_error(&gpu_out, &cpu_out, peak);
        assert!(rel <= IIR_TOL, "lp6 at n={n}: rel={rel:.3e} > {IIR_TOL:.1e}");
    }

    // Empty 0-section cascade acts as an identity copy.
    let empty_cas = IirCascade::new(&gpu, &[]).expect("empty cascade");
    let short_sig = common::default_test_signal(137, SIGNAL_SEED + 33);
    let empty_out = empty_cas
        .run(&gpu, &short_sig, Initial::Zero)
        .expect("empty cascade run");
    assert_eq!(empty_out, short_sig);
}

#[test]
fn iir_with_state_split_chunking() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let n = 100_003usize;
    let x = common::mixed_signal(n, FS_RF, 500.0e3, 4.0e6, 0.15, SIGNAL_SEED ^ 0x5151);

    let wz = 1.0 / DEEMPH_TAU;
    let wp = DEEMPH_RATIO / DEEMPH_TAU;
    let configs = [
        (
            "deemph_1sec",
            vec![BiquadCoeffs::first_order_pz(wp, wz, FS_RF)],
            Cascade::new(vec![Biquad::first_order_pz(wp, wz, FS_RF)]),
        ),
        (
            "butter_hp_4_50khz",
            butter_hp(4, 50.0e3, FS_RF),
            dsp::butter_hp(4, 50.0e3, FS_RF),
        ),
        (
            "butter_lp_6_4p5mhz",
            butter_lp(6, 4.5e6, FS_RF),
            dsp::butter_lp(6, 4.5e6, FS_RF),
        ),
        (
            "butter_lp_8_3mhz",
            butter_lp(8, 3.0e6, FS_RF),
            dsp::butter_lp(8, 3.0e6, FS_RF),
        ),
    ];

    let splits = [137usize, 2049, 65_539];
    for (name, g_sec, c_cas) in &configs {
        let gpu_cascade = IirCascade::new(&gpu, g_sec).expect("cascade");

        // Validate mismatched state count returns InvalidInput (even when len == 0).
        let bad_states = vec![SectionState { z1: 0.0, z2: 0.0 }; g_sec.len() + 1];
        assert!(matches!(
            gpu_cascade.run_with_state(&gpu, &[], &bad_states),
            Err(GpuError::InvalidInput(_))
        ));
        assert!(matches!(
            gpu_cascade.run_with_state(&gpu, &x[..16], &bad_states),
            Err(GpuError::InvalidInput(_))
        ));

        for &init in &[Initial::Zero, Initial::Settled(x[0] as f64)] {
            let mut cpu = c_cas.clone();
            match init {
                Initial::Zero => cpu.reset(),
                Initial::Settled(x0) => cpu.settle(x0),
            }
            let mut cpu_full = x.clone();
            cpu.process(&mut cpu_full);
            let peak = common::max_abs(&cpu_full);

            for &split in &splits {
                let first_gpu = gpu_cascade
                    .run(&gpu, &x[..split], init)
                    .expect("chunk 1");
                let states = cpu_track_states(g_sec, &x[..split], init);
                let second_gpu = gpu_cascade
                    .run_with_state(&gpu, &x[split..], &states)
                    .expect("chunk 2");

                let mut combined = Vec::with_capacity(n);
                combined.extend_from_slice(&first_gpu);
                combined.extend_from_slice(&second_gpu);
                let rel = common::max_rel_error(&combined, &cpu_full, peak);
                if split == splits[1] && matches!(init, Initial::Settled(_)) {
                    println!(
                        "IIR with_state {name} (n={n}, split={split}): rel_err={rel:.3e} (limit {IIR_TOL:.1e})"
                    );
                }
                assert!(
                    rel <= IIR_TOL,
                    "{name} split={split} ({init:?}): rel_err={rel:.3e} > {IIR_TOL:.1e}"
                );
            }
        }
    }
}

#[test]
fn iir_settled_from_gpu_scalar() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let wz = 1.0 / DEEMPH_TAU;
    let wp = DEEMPH_RATIO / DEEMPH_TAU;
    let configs = [
        (
            "one_pole_hp_15hz",
            vec![BiquadCoeffs::one_pole_hp(15.0, FS_RF)],
            Cascade::new(vec![Biquad::one_pole_hp(15.0, FS_RF)]),
        ),
        (
            "deemph_1sec",
            vec![BiquadCoeffs::first_order_pz(wp, wz, FS_RF)],
            Cascade::new(vec![Biquad::first_order_pz(wp, wz, FS_RF)]),
        ),
        (
            "butter_hp_4_50khz",
            butter_hp(4, 50.0e3, FS_RF),
            dsp::butter_hp(4, 50.0e3, FS_RF),
        ),
        (
            "butter_lp_6_4p5mhz",
            butter_lp(6, 4.5e6, FS_RF),
            dsp::butter_lp(6, 4.5e6, FS_RF),
        ),
    ];

    let scalars = [123.0_f32, -0.75_f32, 0.42_f32, 4.25_f32, 0.0_f32];
    let scalar_buf = gpu.upload_f32(&scalars, "iir_scalar_buf");
    let scalar_index = 3u32;
    let x_ref = scalars[scalar_index as usize] as f64;

    // Exercise both single-workgroup (num_wg == 1) and multi-workgroup (num_wg > 1) paths.
    for &n in &[517usize, ACCEPTANCE_LEN] {
        let mut x = common::mixed_signal(n, FS_RF, 500.0e3, 4.0e6, 0.15, SIGNAL_SEED ^ n as u64);
        x[0] = scalars[1];
        let in_buf = gpu.upload_f32(&x, "iir_settled_from_in");
        let out_buf = gpu.storage_f32(n, "iir_settled_from_out");

        for (name, g_sec, c_cas) in &configs {
            let gpu_cascade = IirCascade::new(&gpu, g_sec).expect("cascade");

            // Invalid scalar_index past end of scalar_buf must return InvalidInput.
            let mut bad_enc = gpu
                .device()
                .create_command_encoder(&Default::default());
            assert!(matches!(
                gpu_cascade.encode_settled_from(
                    &gpu,
                    &mut bad_enc,
                    &in_buf,
                    &out_buf,
                    n,
                    &scalar_buf,
                    scalars.len() as u32
                ),
                Err(GpuError::InvalidInput(_))
            ));

            // 1) Non-zero scalar_index in a dedicated scalar buffer.
            let mut cpu = c_cas.clone();
            cpu.settle(x_ref);
            let mut cpu_out = x.clone();
            cpu.process(&mut cpu_out);

            let mut enc = gpu.device().create_command_encoder(&Default::default());
            gpu_cascade
                .encode_settled_from(&gpu, &mut enc, &in_buf, &out_buf, n, &scalar_buf, scalar_index)
                .expect("encode_settled_from");
            gpu.queue().submit(Some(enc.finish()));
            let gpu_out = gpu.download_f32(&out_buf, n);
            let peak = common::max_abs(&cpu_out);
            let rel = common::max_rel_error(&gpu_out, &cpu_out, peak);
            assert!(
                rel <= IIR_TOL,
                "{name} n={n} scalar_index={scalar_index}: rel_err={rel:.3e} > {IIR_TOL:.1e}"
            );

            // 2) Settling directly from input[0] (in_buf at index 0), matching Phase-2 y[0] settle.
            let mut cpu_y0 = c_cas.clone();
            cpu_y0.settle(x[0] as f64);
            let mut cpu_y0_out = x.clone();
            cpu_y0.process(&mut cpu_y0_out);

            let mut enc_y0 = gpu.device().create_command_encoder(&Default::default());
            gpu_cascade
                .encode_settled_from(&gpu, &mut enc_y0, &in_buf, &out_buf, n, &in_buf, 0)
                .expect("encode_settled_from in_buf[0]");
            gpu.queue().submit(Some(enc_y0.finish()));
            let gpu_y0_out = gpu.download_f32(&out_buf, n);
            let peak_y0 = common::max_abs(&cpu_y0_out);
            let rel_y0 = common::max_rel_error(&gpu_y0_out, &cpu_y0_out, peak_y0);
            if n == ACCEPTANCE_LEN {
                println!(
                    "IIR settled_from {name} (n={n}): rel_scalar_idx3={rel:.3e}, rel_in0={rel_y0:.3e} (limit {IIR_TOL:.1e})"
                );
            }
            assert!(
                rel_y0 <= IIR_TOL,
                "{name} n={n} in_buf[0]: rel_err={rel_y0:.3e} > {IIR_TOL:.1e}"
            );
        }
    }
}

#[test]
fn iir_workspace_reuse_and_bounds() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    assert!(matches!(
        IirWorkspace::new(&gpu, MAX_LEN + 1, true),
        Err(GpuError::TooLarge {
            what: "samples",
            max: MAX_LEN,
            ..
        })
    ));

    let ws_zero = IirWorkspace::new(&gpu, 0, true).expect("zero workspace");
    assert_eq!(ws_zero.max_len(), 0);
    assert!(ws_zero.has_scratch());

    let ws_small = IirWorkspace::new(&gpu, 4096, false).expect("small workspace");
    assert_eq!(ws_small.max_len(), 4096);
    assert!(!ws_small.has_scratch());

    let ws_full = IirWorkspace::new(&gpu, MAX_LEN, true).expect("full workspace");
    assert_eq!(ws_full.max_len(), MAX_LEN);
    assert!(ws_full.has_scratch());

    let hp4 = IirCascade::new(&gpu, &butter_hp(4, 1.8e6, FS_RF)).expect("hp4");
    let lp6 = IirCascade::new(&gpu, &butter_lp(6, 4.5e6, FS_RF)).expect("lp6");
    let de = IirCascade::new(
        &gpu,
        &[BiquadCoeffs::first_order_pz(
            DEEMPH_RATIO / DEEMPH_TAU,
            1.0 / DEEMPH_TAU,
            FS_RF,
        )],
    )
    .expect("de");

    let dummy = gpu.storage_f32(4097, "ws_dummy");
    let mut err_enc = gpu.device().create_command_encoder(&Default::default());
    assert!(matches!(
        hp4.encode_with_workspace(&gpu, &mut err_enc, &dummy, &dummy, 4097, Initial::Zero, &ws_small),
        Err(GpuError::TooLarge {
            len: 4097,
            max: 4096,
            ..
        })
    ));
    let out_small = gpu.storage_f32(128, "ws_out_small");
    assert!(matches!(
        lp6.encode_with_workspace(&gpu, &mut err_enc, &dummy, &out_small, 128, Initial::Zero, &ws_small),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        hp4.encode_with_workspace(&gpu, &mut err_enc, &dummy, &dummy, 128, Initial::Zero, &ws_small),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        de.encode_settled_from(&gpu, &mut err_enc, &dummy, &out_small, 128, &out_small, 0),
        Err(GpuError::InvalidInput(_))
    ));

    // Reuse ws_full across len=0, chained cascades in a single command encoder, and MAX_LEN.
    let n_mid = 17_777usize;
    let x_mid = common::mixed_signal(n_mid, FS_RF, 500.0e3, 4.0e6, 0.15, SIGNAL_SEED ^ 0x7777);
    let scalar_vals = [0.0_f32, x_mid[0]];
    let scalar_buf = gpu.upload_f32(&scalar_vals, "ws_scalar");
    let in_mid = gpu.upload_f32(&x_mid, "ws_in_mid");
    let buf_a = gpu.storage_f32(n_mid, "ws_buf_a");
    let buf_b = gpu.storage_f32(n_mid, "ws_buf_b");
    let buf_c = gpu.storage_f32(n_mid, "ws_buf_c");

    let mut enc = gpu.device().create_command_encoder(&Default::default());
    lp6.encode_with_workspace(&gpu, &mut enc, &dummy, &dummy, 0, Initial::Zero, &ws_full)
        .expect("len=0 with workspace");
    hp4.encode_with_workspace(&gpu, &mut enc, &in_mid, &buf_a, n_mid, Initial::Zero, &ws_full)
        .expect("hp4 with workspace");
    lp6.encode_with_workspace(
        &gpu,
        &mut enc,
        &buf_a,
        &buf_b,
        n_mid,
        Initial::Settled(x_mid[0] as f64),
        &ws_full,
    )
    .expect("lp6 with workspace");
    de.encode_settled_from_with_workspace(
        &gpu,
        &mut enc,
        &buf_b,
        &buf_c,
        n_mid,
        &scalar_buf,
        1,
        &ws_full,
    )
    .expect("de settled_from with workspace");
    gpu.queue().submit(Some(enc.finish()));

    let mut cpu_a = x_mid.clone();
    dsp::butter_hp(4, 1.8e6, FS_RF).process(&mut cpu_a);
    let mut cpu_b = cpu_a.clone();
    let mut cpu_lp6 = dsp::butter_lp(6, 4.5e6, FS_RF);
    cpu_lp6.settle(x_mid[0] as f64);
    cpu_lp6.process(&mut cpu_b);
    let mut cpu_c = cpu_b.clone();
    let mut cpu_de = Cascade::new(vec![Biquad::first_order_pz(
        DEEMPH_RATIO / DEEMPH_TAU,
        1.0 / DEEMPH_TAU,
        FS_RF,
    )]);
    cpu_de.settle(x_mid[0] as f64);
    cpu_de.process(&mut cpu_c);

    let gpu_c = gpu.download_f32(&buf_c, n_mid);
    let peak_c = common::max_abs(&cpu_c);
    let rel_c = common::max_rel_error(&gpu_c, &cpu_c, peak_c);
    assert!(
        rel_c <= 3.0 * IIR_TOL,
        "chained workspace pipeline rel_err={rel_c:.3e} > {:.1e}",
        3.0 * IIR_TOL
    );

    // Explicit-state workspace path and MAX_LEN reuse on the same ws_full.
    let split = 5111usize;
    let states = cpu_track_states(
        &butter_lp(6, 4.5e6, FS_RF),
        &x_mid[..split],
        Initial::Settled(x_mid[0] as f64),
    );
    let in_tail = gpu.upload_f32(&x_mid[split..], "ws_in_tail");
    let out_tail = gpu.storage_f32(n_mid - split, "ws_out_tail");
    let mut enc_state = gpu.device().create_command_encoder(&Default::default());
    lp6.encode_with_state_workspace(
        &gpu,
        &mut enc_state,
        &in_tail,
        &out_tail,
        n_mid - split,
        &states,
        &ws_full,
    )
    .expect("lp6 state workspace");
    gpu.queue().submit(Some(enc_state.finish()));
    let gpu_tail = gpu.download_f32(&out_tail, n_mid - split);
    let mut cpu_lp6_full = x_mid.clone();
    let mut cpu_lp6_ref = dsp::butter_lp(6, 4.5e6, FS_RF);
    cpu_lp6_ref.settle(x_mid[0] as f64);
    cpu_lp6_ref.process(&mut cpu_lp6_full);
    let rel_tail = common::max_rel_error(
        &gpu_tail,
        &cpu_lp6_full[split..],
        common::max_abs(&cpu_lp6_full),
    );
    assert!(rel_tail <= IIR_TOL, "state workspace rel_err={rel_tail:.3e}");

    let x_max = common::mixed_signal(MAX_LEN, FS_RF, 500.0e3, 4.0e6, 0.15, SIGNAL_SEED ^ 0xFFFF);
    let in_max = gpu.upload_f32(&x_max, "ws_in_max");
    let out_max = gpu.storage_f32(MAX_LEN, "ws_out_max");
    let mut enc_max = gpu.device().create_command_encoder(&Default::default());
    lp6.encode_with_workspace(
        &gpu,
        &mut enc_max,
        &in_max,
        &out_max,
        MAX_LEN,
        Initial::Settled(x_max[0] as f64),
        &ws_full,
    )
    .expect("MAX_LEN with workspace");
    gpu.queue().submit(Some(enc_max.finish()));
    let gpu_max = gpu.download_f32(&out_max, MAX_LEN);
    let mut cpu_max = x_max;
    let mut cpu_max_ref = dsp::butter_lp(6, 4.5e6, FS_RF);
    cpu_max_ref.settle(cpu_max[0] as f64);
    cpu_max_ref.process(&mut cpu_max);
    let peak_max = common::max_abs(&cpu_max);
    let rel_max = common::max_rel_error(&gpu_max, &cpu_max, peak_max);
    println!(
        "IIR workspace chain (n={n_mid}) rel_err={rel_c:.3e}, state_ws rel_err={rel_tail:.3e}, lp6 MAX_LEN (n={MAX_LEN}) rel_err={rel_max:.3e} (limit {IIR_TOL:.1e})"
    );
    assert!(
        rel_max <= IIR_TOL,
        "MAX_LEN workspace lp6 rel_err={rel_max:.3e} > {IIR_TOL:.1e}"
    );
}

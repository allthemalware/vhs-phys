//! Contraction analysis, cancellation guards, and GPU parity tests for SubDeemphasisGpu.

mod common;

use std::f64::consts::PI;
use std::time::Instant;

use vhsphys_core::ntsc::consts::FS_RF as NTSC_FS_RF;
use vhsphys_core::ntsc::emphasis::{
    SubDeemphasis as NtDeemph, SubEmphasisParams as NtParams, SubPreemphasis as NtPreemph,
};
use vhsphys_core::pal::emphasis::{SubDeemphasis as PalDeemph, SubEmphasisParams as PalParams};
use vhsphys_gpu::iir::Initial;
use vhsphys_gpu::sub_deemphasis::{SubDeemphasisGpu, SubDeemphasisParams};
use vhsphys_gpu::{GpuError, MAX_LEN};

/// Absolute parity tolerance in IRE against CPU `SubDeemphasis`.
const ABS_TOL_IRE: f32 = 1.0e-4;

/// Relative parity tolerance against CPU `SubDeemphasis`.
const REL_TOL: f32 = 1.0e-5;

/// Segment RF sample count for NTSC acceptance checks (`FIELD_RF + 2 * SEGMENT_WARM_RF`).
const N_SEG_NTSC: usize = 727_545;

/// Deterministic seed for video/RF sweep test waveforms.
const TEST_SEED: u64 = 0x5355_4244_4545_4D50;

/// Non-zero index used to test `encode_settled_from` scalar buffer indexing.
const NONZERO_SCALAR_INDEX: u32 = 5;

/// Scalar buffer length holding multiple slots.
const SCALAR_BUF_SLOTS: usize = 16;

fn to_ntsc_core(p: &SubDeemphasisParams) -> NtParams {
    NtParams {
        hp_hz: p.hp_hz,
        lp_hz: p.lp_hz,
        gain: p.gain,
        clip_ire: p.clip_ire,
        post_hp_hz: p.post_hp_hz,
    }
}

fn to_pal_core(p: &SubDeemphasisParams) -> PalParams {
    PalParams {
        hp_hz: p.hp_hz,
        lp_hz: p.lp_hz,
        gain: p.gain,
        clip_ire: p.clip_ire,
        post_hp_hz: p.post_hp_hz,
    }
}

fn cpu_ntsc_ref(p: &SubDeemphasisParams, input: &[f32], initial: Initial) -> Vec<f32> {
    let core_p = to_ntsc_core(p);
    let mut sub = NtDeemph::new(&core_p, p.fs_rf);
    if let Initial::Settled(x0) = initial {
        sub.settle(x0);
    }
    let mut out = input.to_vec();
    sub.process(&mut out);
    out
}

fn cpu_pal_ref(p: &SubDeemphasisParams, input: &[f32], initial: Initial) -> Vec<f32> {
    let core_p = to_pal_core(p);
    let mut sub = PalDeemph::new(&core_p, p.fs_rf);
    if let Initial::Settled(x0) = initial {
        sub.settle(x0);
    }
    let mut out = input.to_vec();
    sub.process(&mut out);
    out
}

/// Exact f64 reference matching `SubDeemphasis` equations while avoiding both the
/// tiny-signal `sqrt(b^2 + 2*clip*a) - b` cancellation and deep-saturation `(w - u)/D`
/// cancellation present in `vhsphys_core::emphasis::SubDeemphasis::run`.
fn rationalized_f64_ref(p: &SubDeemphasisParams, input: &[f32], initial: Initial) -> Vec<f32> {
    let mut out = input.to_vec();
    if p.is_off() {
        return out;
    }

    let k_hp = (PI * p.hp_hz / p.fs_rf).tan();
    let hb0 = 1.0 / (1.0 + k_hp);
    let ha1 = (k_hp - 1.0) / (k_hp + 1.0);
    let hs_row = ([-ha1, 0.0], -hb0 * (1.0 + ha1));
    let (a, bx, cz, dx) = if p.lp_hz > 0.0 {
        let k_lp = (PI * p.lp_hz / p.fs_rf).tan();
        let lb0 = k_lp / (1.0 + k_lp);
        let la1 = (k_lp - 1.0) / (k_lp + 1.0);
        let g = lb0 * (1.0 - la1);
        ([hs_row.0, [g, -la1]], [hs_row.1, g * hb0], [lb0, 1.0], lb0 * hb0)
    } else {
        ([hs_row.0, [0.0, 0.0]], [hs_row.1, 0.0], [1.0, 0.0], hb0)
    };
    let (e0, alpha, beta) = if p.post_hp_hz > 0.0 {
        let k_post = (PI * p.post_hp_hz / p.fs_rf).tan();
        let e0 = 1.0 / (1.0 + k_post);
        let ea1 = (k_post - 1.0) / (k_post + 1.0);
        (e0, -e0 * (1.0 + ea1), -ea1)
    } else {
        (1.0, 0.0, 0.0)
    };

    let d = p.gain * dx;
    let inv_d = 1.0 / d;
    let gc = [p.gain * cz[0], p.gain * cz[1]];
    let mut at = a;
    for (i, row) in at.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v -= bx[i] * gc[j] * inv_d;
        }
    }
    let bt = [bx[0] * inv_d, bx[1] * inv_d];
    let clip = p.clip_ire;
    let half_c1 = 0.5 * clip * (1.0 + d * e0);

    let mut z = match initial {
        Initial::Zero => [0.0, 0.0],
        Initial::Settled(x0) => [-hb0 * x0, 0.0],
    };
    let mut q = 0.0;

    for v in out.iter_mut() {
        let y = *v as f64;
        let past = gc[0] * z[0] + gc[1] * z[1];
        let half_w = 0.5 * (d * (y - q) + past);
        let abs_half_w = half_w.abs();
        let b = half_c1 - abs_half_w;
        let s = (b * b + 2.0 * clip * abs_half_w).sqrt();
        let u_abs = if b >= 0.0 {
            let denom = s + b;
            if denom == 0.0 {
                0.0
            } else {
                (2.0 * clip * abs_half_w) / denom
            }
        } else {
            s - b
        };
        let u = u_abs.copysign(half_w);
        let l = if clip + u_abs == 0.0 {
            0.0
        } else {
            clip * u / (clip + u_abs)
        };
        *v = (y - q - e0 * l) as f32;
        q = alpha * l + beta * q;
        z = [
            at[0][0] * z[0] + at[0][1] * z[1] + bt[0] * u,
            at[1][0] * z[0] + at[1][1] * z[1] + bt[1] * u,
        ];
    }
    out
}

fn video_sweep_signal(len: usize, fs: f64, seed: u64) -> Vec<f32> {
    let noise = common::gaussian_noise(len, seed, 1.2);
    let mut out = Vec::with_capacity(len);
    for (i, &n) in noise.iter().enumerate() {
        let frac = if len > 1 {
            i as f64 / (len - 1) as f64
        } else {
            0.0
        };
        let t = i as f64 / fs;
        // Alternate sync, black, mid-grey, and peak-white pedestals with sharp steps.
        let pedestal = match (i / 273) % 4 {
            0 => -40.0,
            1 => 7.5,
            2 => 55.0,
            _ => 100.0,
        };
        // Chirp + multi-tone content spanning 50 kHz .. 4.0 MHz.
        let phase_chirp = 2.0 * PI * (50.0e3 * t + 0.5 * 3.95e6 * frac * t);
        let tone_lo = 18.0 * (2.0 * PI * 250.0e3 * t).sin();
        let tone_hi = 14.0 * (2.0 * PI * 2.1e6 * t).sin();
        let chirp = 22.0 * phase_chirp.sin();
        let impulse = if i % 1024 == 511 {
            60.0
        } else if i % 1024 == 768 {
            -50.0
        } else {
            0.0
        };
        out.push((pedestal + tone_lo + tone_hi + chirp + impulse) as f32 + n);
    }
    out
}

fn step_and_impulse_signal(len: usize) -> Vec<f32> {
    let mut out = vec![-40.0f32; len];
    for (i, v) in out.iter_mut().enumerate() {
        let seg = (i * 5) / len.max(1);
        *v = match seg {
            0 => -40.0,
            1 => 100.0,
            2 => 7.5,
            3 => 160.0,
            _ => -70.0,
        };
        if i == len / 7 || i == (len * 3) / 7 {
            *v += 110.0;
        } else if i == (len * 5) / 7 {
            *v -= 95.0;
        }
    }
    out
}

fn assert_parity(label: &str, gpu_out: &[f32], cpu_out: &[f32]) -> (f32, f32) {
    let peak = common::max_abs(cpu_out);
    let abs_err = common::max_abs_error(gpu_out, cpu_out);
    let rel_err = common::max_rel_error(gpu_out, cpu_out, peak);
    assert!(
        abs_err <= ABS_TOL_IRE,
        "{label}: abs_err={abs_err:.3e} > {ABS_TOL_IRE:.1e} (rel={rel_err:.3e}, peak={peak:.3e})"
    );
    assert!(
        rel_err <= REL_TOL,
        "{label}: rel_err={rel_err:.3e} > {REL_TOL:.1e} (abs={abs_err:.3e}, peak={peak:.3e})"
    );
    (abs_err, rel_err)
}

#[test]
fn host_contraction_analysis_and_fallbacks() {
    let lp = SubDeemphasisParams::lp_ntsc();
    assert!(!lp.is_off());
    let lp_a = lp.analyze().expect("LP analysis succeeds");
    assert!(
        (lp_a.rho_worst - 0.992524).abs() < 2.0e-5,
        "LP rho_worst={}",
        lp_a.rho_worst
    );
    assert!(
        (lp_a.tau_worst - 133.26).abs() < 0.2,
        "LP tau_worst={}",
        lp_a.tau_worst
    );
    assert_eq!(lp_a.overlap_w, 2176);
    assert!(
        lp_a.rho_worst.powf(lp_a.overlap_w as f64) <= 2.1e-7,
        "LP decay bound violated: {}",
        lp_a.rho_worst.powf(lp_a.overlap_w as f64)
    );
    assert!(!lp_a.uses_sequential_fallback);

    let ep = SubDeemphasisParams::ep_ntsc();
    let ep_a = ep.analyze().expect("EP analysis succeeds");
    assert!(
        (ep_a.rho_worst - 0.967027).abs() < 2.0e-5,
        "EP rho_worst={}",
        ep_a.rho_worst
    );
    assert!(
        (ep_a.tau_worst - 29.82).abs() < 0.1,
        "EP tau_worst={}",
        ep_a.tau_worst
    );
    assert_eq!(ep_a.overlap_w, 512);
    assert!(ep_a.rho_worst.powf(ep_a.overlap_w as f64) <= 1.0e-6);
    assert!(!ep_a.uses_sequential_fallback);

    let hq_ntsc = SubDeemphasisParams::hq_ntsc();
    let hq_a = hq_ntsc.analyze().expect("HQ NTSC analysis succeeds");
    assert!(
        (hq_a.rho_worst - 0.954211).abs() < 2.0e-5,
        "HQ NTSC rho_worst={}",
        hq_a.rho_worst
    );
    assert!(
        (hq_a.tau_worst - 21.34).abs() < 0.1,
        "HQ NTSC tau_worst={}",
        hq_a.tau_worst
    );
    assert!((256..=512).contains(&hq_a.overlap_w));
    assert!(hq_a.rho_worst.powf(hq_a.overlap_w as f64) <= 1.0e-6);
    assert!(!hq_a.uses_sequential_fallback);

    let hq_pal = SubDeemphasisParams::hq_pal();
    let hq_pal_a = hq_pal.analyze().expect("HQ PAL analysis succeeds");
    assert!(hq_pal_a.rho_worst < 0.96);
    assert!((256..=512).contains(&hq_pal_a.overlap_w));
    assert!(!hq_pal_a.uses_sequential_fallback);

    // Off conditions.
    for off_p in [
        SubDeemphasisParams { gain: 0.0, ..lp },
        SubDeemphasisParams { clip_ire: 0.0, ..lp },
        SubDeemphasisParams { gain: -1.0, ..lp },
        SubDeemphasisParams { clip_ire: -2.0, ..lp },
    ] {
        assert!(off_p.is_off());
        let a = off_p.analyze().expect("off mode analysis succeeds");
        assert_eq!(a.rho_worst, 0.0);
        assert_eq!(a.overlap_w, 0);
        assert!(!a.uses_sequential_fallback);
    }
    assert!(SubDeemphasisParams { gain: f64::NAN, ..lp }.is_off());

    // Fallback triggered by near-unity spectral radius (hp_hz = 1 Hz).
    let tiny_hp = SubDeemphasisParams { hp_hz: 1.0, ..lp };
    let tiny_a = tiny_hp.analyze().expect("1 Hz analysis succeeds");
    assert!(tiny_a.rho_worst >= 1.0 - 1.0e-6);
    assert!(tiny_a.uses_sequential_fallback);

    // Fallback triggered by W > W_MAX = 8192 while rho_worst < 1 - 1e-6.
    let large_w = SubDeemphasisParams { hp_hz: 5_000.0, ..hq_ntsc };
    let large_w_a = large_w.analyze().expect("5 kHz analysis succeeds");
    assert!(large_w_a.rho_worst < 1.0 - 1.0e-6);
    assert!(large_w_a.overlap_w > 8192);
    assert!(large_w_a.uses_sequential_fallback);

    // Invalid parameters must be rejected.
    let invalid_cases = [
        SubDeemphasisParams { hp_hz: f64::NAN, ..lp },
        SubDeemphasisParams { gain: f64::INFINITY, ..lp },
        SubDeemphasisParams { fs_rf: 0.0, ..lp },
        SubDeemphasisParams { fs_rf: -100.0, ..lp },
        SubDeemphasisParams { hp_hz: -1.0, ..lp },
        SubDeemphasisParams { hp_hz: 0.5 * NTSC_FS_RF, ..lp },
        SubDeemphasisParams { lp_hz: 0.5 * NTSC_FS_RF, ..ep },
        SubDeemphasisParams { post_hp_hz: 0.5 * NTSC_FS_RF, ..lp },
    ];
    for bad in invalid_cases {
        assert!(
            matches!(bad.analyze(), Err(GpuError::InvalidInput(_))),
            "expected InvalidInput for {bad:?}"
        );
    }
}

#[test]
fn sub_deemphasis_validation_and_aliasing() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let lp = SubDeemphasisParams::lp_ntsc();
    let solver = SubDeemphasisGpu::new(&gpu, lp).expect("LP solver builds");
    assert_eq!(solver.params(), lp);
    assert!(solver.block_size() >= 64);

    let off_solver = SubDeemphasisGpu::new(&gpu, SubDeemphasisParams { gain: 0.0, ..lp })
        .expect("off solver builds");

    // Empty inputs succeed, including len = 0 encode with aliased dummy buffer.
    assert!(solver.run(&gpu, &[], Initial::Zero).unwrap().is_empty());
    let dummy = gpu.storage_f32(0, "sub_deemph_dummy");
    let scalar_ok = gpu.upload_f32(&[0.0; SCALAR_BUF_SLOTS], "sub_deemph_scalars");
    let mut enc = gpu.device().create_command_encoder(&Default::default());
    solver
        .encode(&gpu, &mut enc, &dummy, &dummy, 0, Initial::Zero)
        .expect("len=0 encode succeeds");
    solver
        .encode_settled_from(&gpu, &mut enc, &dummy, &dummy, 0, &scalar_ok, NONZERO_SCALAR_INDEX)
        .expect("len=0 encode_settled_from succeeds");
    gpu.queue().submit(Some(enc.finish()));

    // Over-MAX_LEN is rejected.
    let too_big = MAX_LEN + 1;
    let big_vec = vec![0.0f32; too_big];
    assert_eq!(
        solver.run(&gpu, &big_vec, Initial::Zero),
        Err(GpuError::TooLarge {
            what: "samples",
            len: too_big,
            max: MAX_LEN,
        })
    );
    assert!(matches!(
        solver.encode(
            &gpu,
            &mut gpu.device().create_command_encoder(&Default::default()),
            &dummy,
            &dummy,
            too_big,
            Initial::Zero,
        ),
        Err(GpuError::TooLarge { .. })
    ));

    // Non-finite Initial::Settled rejected.
    assert!(matches!(
        solver.run(&gpu, &[1.0, 2.0], Initial::Settled(f64::NAN)),
        Err(GpuError::InvalidInput(_))
    ));

    // Buffer aliasing & undersized buffer errors.
    let buf_a = gpu.storage_f32(64, "buf_a");
    let buf_b = gpu.storage_f32(64, "buf_b");
    let buf_small = gpu.storage_f32(4, "buf_small");

    assert!(matches!(
        solver.encode(
            &gpu,
            &mut gpu.device().create_command_encoder(&Default::default()),
            &buf_a,
            &buf_a,
            32,
            Initial::Zero,
        ),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        off_solver.encode(
            &gpu,
            &mut gpu.device().create_command_encoder(&Default::default()),
            &buf_a,
            &buf_a,
            32,
            Initial::Zero,
        ),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        solver.encode_settled_from(
            &gpu,
            &mut gpu.device().create_command_encoder(&Default::default()),
            &buf_a,
            &buf_b,
            32,
            &buf_a,
            0,
        ),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        solver.encode_settled_from(
            &gpu,
            &mut gpu.device().create_command_encoder(&Default::default()),
            &buf_a,
            &buf_b,
            32,
            &buf_b,
            0,
        ),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        solver.encode(
            &gpu,
            &mut gpu.device().create_command_encoder(&Default::default()),
            &buf_small,
            &buf_b,
            32,
            Initial::Zero,
        ),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        solver.encode(
            &gpu,
            &mut gpu.device().create_command_encoder(&Default::default()),
            &buf_a,
            &buf_small,
            32,
            Initial::Zero,
        ),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        solver.encode_settled_from(
            &gpu,
            &mut gpu.device().create_command_encoder(&Default::default()),
            &buf_a,
            &buf_b,
            32,
            &buf_small,
            NONZERO_SCALAR_INDEX,
        ),
        Err(GpuError::InvalidInput(_))
    ));
}

#[test]
fn sub_deemphasis_off_mode_copies_input() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    for off_p in [
        SubDeemphasisParams {
            gain: 0.0,
            ..SubDeemphasisParams::lp_ntsc()
        },
        SubDeemphasisParams {
            clip_ire: 0.0,
            ..SubDeemphasisParams::ep_ntsc()
        },
    ] {
        let solver = SubDeemphasisGpu::new(&gpu, off_p).expect("off solver builds");
        for &len in &[1usize, 17, N_SEG_NTSC] {
            let input = video_sweep_signal(len, off_p.fs_rf, TEST_SEED ^ len as u64);
            let out_run = solver.run(&gpu, &input, Initial::Zero).unwrap();
            assert_eq!(out_run, input, "off run mismatch at len={len}");

            let src = gpu.upload_f32(&input, "off_src");
            let dst = gpu.storage_f32(len, "off_dst");
            let mut scalars = vec![0.0f32; SCALAR_BUF_SLOTS];
            scalars[NONZERO_SCALAR_INDEX as usize] = input[0];
            let scalar_buf = gpu.upload_f32(&scalars, "off_scalars");
            let mut enc = gpu.device().create_command_encoder(&Default::default());
            solver
                .encode_settled_from(&gpu, &mut enc, &src, &dst, len, &scalar_buf, NONZERO_SCALAR_INDEX)
                .unwrap();
            gpu.queue().submit(Some(enc.finish()));
            let out_enc = gpu.download_f32(&dst, len);
            assert_eq!(out_enc, input, "off encode_settled_from mismatch at len={len}");
        }
    }
}

#[test]
fn sub_deemphasis_modes_lengths_and_initial_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let custom_3state = SubDeemphasisParams {
        hp_hz: 150.0e3,
        lp_hz: 2.0e6,
        gain: 2.4,
        clip_ire: 15.0,
        post_hp_hz: 650.0e3,
        fs_rf: NTSC_FS_RF,
    };

    let cases = [
        ("lp_ntsc", SubDeemphasisParams::lp_ntsc(), false),
        ("ep_ntsc", SubDeemphasisParams::ep_ntsc(), false),
        ("hq_ntsc", SubDeemphasisParams::hq_ntsc(), false),
        ("hq_pal", SubDeemphasisParams::hq_pal(), true),
        ("custom_3state", custom_3state, false),
    ];

    for (name, params, is_pal) in cases {
        let solver = SubDeemphasisGpu::new(&gpu, params).expect("solver builds");
        let a = solver.analysis();
        assert!(!a.uses_sequential_fallback);

        let lengths: &[usize] = if name == "lp_ntsc" || name == "ep_ntsc" {
            &[1, 17, 2048, 2049, N_SEG_NTSC, MAX_LEN]
        } else {
            &[1, 17, 2048, 2049, N_SEG_NTSC]
        };

        for &len in lengths {
            let input = if len == 2049 {
                step_and_impulse_signal(len)
            } else {
                video_sweep_signal(len, params.fs_rf, TEST_SEED ^ len as u64)
            };

            for &initial in &[Initial::Zero, Initial::Settled(input[0] as f64)] {
                let cpu_out = if is_pal {
                    cpu_pal_ref(&params, &input, initial)
                } else {
                    cpu_ntsc_ref(&params, &input, initial)
                };

                let t0 = Instant::now();
                let gpu_out = solver.run(&gpu, &input, initial).unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3;

                let (abs_err, rel_err) =
                    assert_parity(&format!("{name} len={len} {initial:?}"), &gpu_out, &cpu_out);

                if len == N_SEG_NTSC || len == MAX_LEN {
                    println!(
                        "{name} (len={len}, {initial:?}): rho={:.6} tau={:.2} W={} B={} abs={abs_err:.3e} rel={rel_err:.3e} ({ms:.2} ms)",
                        a.rho_worst, a.tau_worst, a.overlap_w, solver.block_size()
                    );
                }
            }

            // Test zero-sync encode_settled_from with nonzero scalar_index.
            let settled_val = if len == N_SEG_NTSC {
                input[0]
            } else {
                -35.0_f32
            };
            let cpu_from = if is_pal {
                cpu_pal_ref(&params, &input, Initial::Settled(settled_val as f64))
            } else {
                cpu_ntsc_ref(&params, &input, Initial::Settled(settled_val as f64))
            };
            let mut scalars = vec![999.0f32; SCALAR_BUF_SLOTS];
            scalars[NONZERO_SCALAR_INDEX as usize] = settled_val;
            let src = gpu.upload_f32(&input, "sub_deemph_src");
            let dst = gpu.storage_f32(len, "sub_deemph_dst");
            let scalar_buf = gpu.upload_f32(&scalars, "sub_deemph_scalars");
            let mut enc = gpu.device().create_command_encoder(&Default::default());
            solver
                .encode_settled_from(
                    &gpu,
                    &mut enc,
                    &src,
                    &dst,
                    len,
                    &scalar_buf,
                    NONZERO_SCALAR_INDEX,
                )
                .unwrap();
            gpu.queue().submit(Some(enc.finish()));
            let gpu_from = gpu.download_f32(&dst, len);
            assert_parity(
                &format!("{name} len={len} settled_from"),
                &gpu_from,
                &cpu_from,
            );
        }
    }
}

#[test]
fn sub_deemphasis_cancellation_guards_tiny_and_huge_u() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let len = 16_384;
    for (name, params) in [
        ("lp", SubDeemphasisParams::lp_ntsc()),
        ("ep", SubDeemphasisParams::ep_ntsc()),
        ("hq", SubDeemphasisParams::hq_ntsc()),
    ] {
        let solver = SubDeemphasisGpu::new(&gpu, params).unwrap();

        // Tiny signal regime (|u| << clip): exercises rationalized quadratic root branch.
        // Note: `vhsphys_core::SubDeemphasis` omits the tiny-signal rationalization, losing
        // relative bits below ~1e-10 while remaining well inside 1e-4 IRE abs; we verify both
        // abs<=1e-4 vs CPU and full abs+rel parity against the rationalized f64 reference.
        for &amp in &[1.0e-5_f32, 1.0e-8_f32, 1.0e-12_f32, 1.0e-18_f32] {
            let mut tiny = vec![0.0f32; len];
            for (i, v) in tiny.iter_mut().enumerate() {
                let s = ((2.0 * PI * 1.2e6 * i as f64 / params.fs_rf).sin()
                    + 0.4 * (2.0 * PI * 120.0e3 * i as f64 / params.fs_rf).cos())
                    as f32;
                let step = if i < len / 3 { -0.5 } else { 1.0 };
                *v = amp * (step + s);
            }
            let cpu_out = cpu_ntsc_ref(&params, &tiny, Initial::Zero);
            let f64_ref = rationalized_f64_ref(&params, &tiny, Initial::Zero);
            let gpu_out = solver.run(&gpu, &tiny, Initial::Zero).unwrap();
            let (abs_ref, rel_ref) =
                assert_parity(&format!("{name}_tiny_f64_{amp:.0e}"), &gpu_out, &f64_ref);
            let abs_cpu = common::max_abs_error(&gpu_out, &cpu_out);
            let rel_cpu = common::max_rel_error(&gpu_out, &cpu_out, common::max_abs(&cpu_out));
            if amp >= 1.0e-8 {
                assert_parity(&format!("{name}_tiny_cpu_{amp:.0e}"), &gpu_out, &cpu_out);
            } else {
                assert!(
                    abs_cpu <= ABS_TOL_IRE,
                    "{name}_tiny_cpu_{amp:.0e}: abs_err={abs_cpu:.3e} > {ABS_TOL_IRE:.1e}"
                );
            }
            println!(
                "{name} tiny={amp:.0e}: vs_f64(abs={abs_ref:.3e}, rel={rel_ref:.3e}) vs_cpu(abs={abs_cpu:.3e}, rel={rel_cpu:.3e})"
            );
        }

        // Physical deep saturation regime (|u| >> clip_ire, still <= 1e-4 IRE ULP):
        // verifies L(u) avoids w - u cancellation while meeting both abs and rel tolerances.
        let mut sat_phys = vec![0.0f32; len];
        for (i, v) in sat_phys.iter_mut().enumerate() {
            let carrier = (2.0 * PI * 1.5e6 * i as f64 / params.fs_rf).sin() as f32;
            *v = if (i / 1024) % 2 == 0 {
                450.0 + 50.0 * carrier
            } else {
                -450.0 + 50.0 * carrier
            };
        }
        let cpu_sat = cpu_ntsc_ref(&params, &sat_phys, Initial::Settled(sat_phys[0] as f64));
        let f64_sat = rationalized_f64_ref(&params, &sat_phys, Initial::Settled(sat_phys[0] as f64));
        let gpu_sat = solver
            .run(&gpu, &sat_phys, Initial::Settled(sat_phys[0] as f64))
            .unwrap();
        let (abs_err, rel_err) = assert_parity(&format!("{name}_sat_500"), &gpu_sat, &cpu_sat);
        let (abs_ref, rel_ref) = assert_parity(&format!("{name}_sat_500_f64"), &gpu_sat, &f64_sat);
        println!(
            "{name} sat_500: vs_cpu(abs={abs_err:.3e}, rel={rel_err:.3e}) vs_f64(abs={abs_ref:.3e}, rel={rel_ref:.3e})"
        );

        // Extreme saturation stress (1e6 IRE, ~60,000x clip_ire): checks relative parity
        // where naive (w - u) / D in f32 loses all precision.
        let mut sat_huge = vec![0.0f32; len];
        for (i, v) in sat_huge.iter_mut().enumerate() {
            let mod_wave = (2.0 * PI * 900.0e3 * i as f64 / params.fs_rf).sin() as f32;
            *v = if i < len / 2 {
                1.0e6 * (0.5 + 0.5 * mod_wave)
            } else {
                -1.0e6 * (0.5 + 0.5 * mod_wave)
            };
        }
        let cpu_huge = cpu_ntsc_ref(&params, &sat_huge, Initial::Zero);
        let f64_huge = rationalized_f64_ref(&params, &sat_huge, Initial::Zero);
        let gpu_huge = solver.run(&gpu, &sat_huge, Initial::Zero).unwrap();
        let peak_huge = common::max_abs(&cpu_huge);
        let rel_huge = common::max_rel_error(&gpu_huge, &cpu_huge, peak_huge);
        let rel_huge_f64 = common::max_rel_error(&gpu_huge, &f64_huge, common::max_abs(&f64_huge));
        assert!(
            rel_huge <= REL_TOL,
            "{name}_sat_1e6_cpu: rel_err={rel_huge:.3e} > {REL_TOL:.1e}"
        );
        assert!(
            rel_huge_f64 <= REL_TOL,
            "{name}_sat_1e6_f64: rel_err={rel_huge_f64:.3e} > {REL_TOL:.1e}"
        );
        println!(
            "{name} sat_1e6: rel_cpu={rel_huge:.3e} rel_f64={rel_huge_f64:.3e} (peak={peak_huge:.3e})"
        );
    }
}

#[test]
fn sub_deemphasis_sequential_fallback_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let len = 16_384;
    let cases = [
        (
            "tiny_hp_1hz_lp_branch",
            SubDeemphasisParams {
                hp_hz: 1.0,
                ..SubDeemphasisParams::lp_ntsc()
            },
        ),
        (
            "large_w_5khz_ep_branch",
            SubDeemphasisParams {
                hp_hz: 5_000.0,
                ..SubDeemphasisParams::ep_ntsc()
            },
        ),
    ];

    for (name, params) in cases {
        let solver = SubDeemphasisGpu::new(&gpu, params).unwrap();
        assert!(
            solver.analysis().uses_sequential_fallback,
            "{name} should trigger sequential fallback"
        );

        let input = video_sweep_signal(len, params.fs_rf, TEST_SEED ^ 0xFA11);
        for &initial in &[Initial::Zero, Initial::Settled(input[0] as f64)] {
            let cpu_out = cpu_ntsc_ref(&params, &input, initial);
            let gpu_out = solver.run(&gpu, &input, initial).unwrap();
            let (abs_err, rel_err) =
                assert_parity(&format!("{name} {initial:?}"), &gpu_out, &cpu_out);
            println!("{name} ({initial:?}): abs={abs_err:.3e}, rel={rel_err:.3e}");
        }

        let mut scalars = vec![0.0f32; SCALAR_BUF_SLOTS];
        scalars[NONZERO_SCALAR_INDEX as usize] = input[0];
        let src = gpu.upload_f32(&input, "fb_src");
        let dst = gpu.storage_f32(len, "fb_dst");
        let scalar_buf = gpu.upload_f32(&scalars, "fb_scalars");
        let mut enc = gpu.device().create_command_encoder(&Default::default());
        solver
            .encode_settled_from(
                &gpu,
                &mut enc,
                &src,
                &dst,
                len,
                &scalar_buf,
                NONZERO_SCALAR_INDEX,
            )
            .unwrap();
        gpu.queue().submit(Some(enc.finish()));
        let gpu_from = gpu.download_f32(&dst, len);
        let cpu_from = cpu_ntsc_ref(&params, &input, Initial::Settled(input[0] as f64));
        assert_parity(&format!("{name} settled_from"), &gpu_from, &cpu_from);
    }
}

#[test]
fn sub_deemphasis_preemphasis_roundtrip() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let len = 32_768;
    for (name, params) in [
        ("lp", SubDeemphasisParams::lp_ntsc()),
        ("ep", SubDeemphasisParams::ep_ntsc()),
        ("hq", SubDeemphasisParams::hq_ntsc()),
    ] {
        let orig = video_sweep_signal(len, params.fs_rf, TEST_SEED ^ 0xBEEF);
        let core_p = to_ntsc_core(&params);
        let mut pre = NtPreemph::new(&core_p, params.fs_rf);
        pre.settle(orig[0] as f64);
        let mut pre_out = orig.clone();
        pre.process(&mut pre_out);

        let solver = SubDeemphasisGpu::new(&gpu, params).unwrap();
        let rec = solver
            .run(&gpu, &pre_out, Initial::Settled(orig[0] as f64))
            .unwrap();
        let abs_err = common::max_abs_error(&rec, &orig);
        assert!(
            abs_err <= ABS_TOL_IRE,
            "{name} roundtrip abs_err={abs_err:.3e} > {ABS_TOL_IRE:.1e}"
        );
        println!("{name} pre->deemph roundtrip: max_abs={abs_err:.3e}");
    }
}

//! Acceptance and edge-case tests for Lorentzian pulse superposition.

mod common;

use std::f64::consts::PI;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use vhsphys_core::dsp::kaiser_lowpass;
use vhsphys_core::ntsc::consts::UM_PER_SAMPLE as NTSC_UM_PER_SAMPLE;
use vhsphys_core::ntsc::head::{render_pulses as ntsc_render_pulses, Controls, HeadParams as NtcsHeadParams, STRIDE};
use vhsphys_core::ntsc::record::Transition;
use vhsphys_core::pal::consts::UM_PER_SAMPLE as PAL_UM_PER_SAMPLE;
use vhsphys_core::pal::head::{
    render_pulses as pal_render_pulses, Controls as PalControls, HeadParams as PalHeadParams,
};
use vhsphys_core::pal::record::Transition as PalTransition;
use vhsphys_gpu::pulse::{PulseControls, PulseParams, PulseRenderer};
use vhsphys_gpu::{Fir, GpuError, MAX_LEN};

/// Full VHS field length in RF samples.
const FIELD_LEN: usize = 716_625;

/// Sample threshold below which CPU `tc as f32` is exact to better than 1/16,384 sample.
const CPU_TIGHT_PREFIX: usize = 512;

/// Sample threshold below which CPU `tc as f32` rounds by up to 1/512 sample.
const CPU_MID_PREFIX: usize = 65_536;

/// Relative error bound specified in S5 for the f64 reference and `< 512` CPU check.
const PULSE_TOL: f32 = 1.0e-5;

/// Relative error bound specified in S5 for the `< 65,536` CPU check.
const PULSE_MID_CPU_TOL: f32 = 3.0e-4;

/// Deterministic RNG seed for pulse acceptance tests.
const PULSE_SEED: u64 = 0x5648_535F_5055_4C53;

/// Maximum timebase warp magnitude in RF samples exercised by acceptance tests.
const MAX_TEST_WARP: f64 = 40.0;

/// Negative non-integer shift mimicking a neighbouring track offset.
const NEIGHBOUR_SHIFT: f64 = -2047.375;

/// Exact f64-position reference: same per-pulse `h`, `c`, `r`, window, with `x` in `f64`.
fn render_pulses_f64_ref(
    tr: &[Transition],
    shift: f64,
    ctl: &Controls,
    lateral: Option<&[f32]>,
    h0: f64,
    um_per_sample: f64,
    out: &mut [f32],
) {
    let n = out.len() as i64;
    let mut acc: Vec<f64> = out.iter().map(|&v| v as f64).collect();
    for t in tr {
        let tt = t.t + shift;
        if tt < -60.0 || tt > (n + 60) as f64 {
            continue;
        }
        let mag = Controls::at(&ctl.mag, tt);
        let w = lateral.map_or(1.0, |l| Controls::at(l, tt));
        let amp = 2.0 * t.s as f32 * mag * w;
        if amp == 0.0 {
            continue;
        }
        let tc = tt + Controls::at(&ctl.warp, tt) as f64;
        let h = (h0 + Controls::at(&ctl.dd, tt) as f64 / um_per_sample) as f32;
        let r = ((8.0 * h) as i64).clamp(16, 56);
        let i0 = tc.floor() as i64 - r;
        let c = (amp * h / std::f32::consts::PI) as f64;
        let h2 = (h * h) as f64;
        let lo = i0.max(0);
        let hi = (i0 + 2 * r).min(n - 1);
        let r_f = r as f64;
        for i in lo..=hi {
            let x = i as f64 - tc;
            // the core's window: weight 1 inside 3/4 r, smoothstep to 0 at r
            let u = ((r_f - x.abs()) / (0.25 * r_f)).clamp(0.0, 1.0);
            acc[i as usize] += c / (h2 + x * x) * (u * u * (3.0 - 2.0 * u));
        }
    }
    for (dst, src) in out.iter_mut().zip(acc.iter()) {
        *dst = *src as f32;
    }
}

/// Generates ~131,000 * (n / FIELD_LEN) irregularly spaced transitions spanning `[-75, n + 75]`.
fn build_transitions(n: usize, shift: f64, seed: u64) -> Vec<Transition> {
    let mut rng = StdRng::seed_from_u64(seed);
    let start = -75.0 - shift;
    let end = n as f64 + 75.0 - shift;
    let target_count = (131_000.0 * (end - start) / (FIELD_LEN as f64 + 150.0)).max(16.0);
    let mean_step = (end - start) / target_count;
    let mut tr = Vec::with_capacity(target_count as usize + 16);
    let mut t = start;
    let mut s = 1i8;
    while t <= end {
        tr.push(Transition { t, s });
        s = -s;
        let mod_phase = 2.0 * PI * (t / 4096.0);
        let jitter = rng.random_range(-0.35..0.35);
        let step = (mean_step * (1.0 + 0.18 * mod_phase.sin() + jitter)).max(0.25);
        t += step;
    }
    tr
}

/// Builds realistic controls with warp up to +/-40 (including steep non-monotonic slope),
/// non-zero dd, and mag voids both below and above 65,536.
fn build_controls(n: usize) -> Controls {
    let mut ctl = Controls::new(n);
    let m = ctl.warp.len();
    for i in 0..m {
        let sample = (i * STRIDE) as f64;
        let phase = sample / n as f64;
        // Include a high-frequency component whose derivative exceeds -1 so tc is non-monotonic.
        let warp = MAX_TEST_WARP
            * (0.70 * (2.0 * PI * 3.0 * phase).sin() + 0.30 * (2.0 * PI * 45.0 * phase).cos());
        ctl.warp[i] = warp.clamp(-MAX_TEST_WARP, MAX_TEST_WARP) as f32;

        // Vary extra spacing from 0.05 to 0.85 um, plus a brief clog reaching 1.5 um (clamps r at 56).
        let base_dd = 0.25 + 0.20 * (2.0 * PI * 5.0 * phase).sin();
        let clog = if (400_000..405_000).contains(&(i * STRIDE)) {
            1.15
        } else {
            0.0
        };
        ctl.dd[i] = (base_dd + clog) as f32;

        // Oxide voids (mag = 0) both in the CPU-exact prefix and later in the field.
        let in_void = (20_000..21_500).contains(&(i * STRIDE))
            || (250_000..262_000).contains(&(i * STRIDE));
        ctl.mag[i] = if in_void {
            0.0
        } else {
            (0.92 + 0.08 * (2.0 * PI * 2.0 * phase).cos()) as f32
        };
    }
    ctl
}

fn build_lateral(n: usize) -> Vec<f32> {
    let m = n / STRIDE + 3;
    (0..m)
        .map(|i| {
            let s = (i * STRIDE) as f64 / n as f64;
            if (520_000..525_000).contains(&(i * STRIDE)) {
                0.0
            } else {
                (0.55 + 0.45 * (2.0 * PI * 1.5 * s).sin()) as f32
            }
        })
        .collect()
}

fn build_initial_out(n: usize, seed: u64) -> Vec<f32> {
    let noise = common::gaussian_noise(n, seed, 0.03);
    (0..n)
        .map(|i| 0.12 * (2.0 * PI * i as f64 / 73.0).sin() as f32 + noise[i])
        .collect()
}

struct AcceptanceCase {
    label: &'static str,
    um_per_sample: f64,
    h0: f64,
    shift: f64,
    use_lateral: bool,
    is_pal: bool,
}

fn run_acceptance_case(
    gpu: &vhsphys_gpu::Gpu,
    pulse: &PulseRenderer,
    case: &AcceptanceCase,
    failures: &mut Vec<String>,
) {
    let label = case.label;
    let um_per_sample = case.um_per_sample;
    let h0 = case.h0;
    let shift = case.shift;
    let use_lateral = case.use_lateral;
    let is_pal = case.is_pal;
    let tr = build_transitions(FIELD_LEN, shift, PULSE_SEED ^ (shift.to_bits()));
    assert!(
        tr.len() >= 120_000 && tr.len() <= 145_000,
        "{label}: expected ~131,000 transitions, got {}",
        tr.len()
    );
    let ctl = build_controls(FIELD_LEN);
    let lat_vec = build_lateral(FIELD_LEN);
    let lateral = use_lateral.then_some(lat_vec.as_slice());
    let init_out = build_initial_out(FIELD_LEN, PULSE_SEED + 7);

    let params = PulseParams {
        shift,
        h0,
        um_per_sample,
    };
    let gpu_out = pulse
        .run(gpu, &tr, params, &ctl, lateral, &init_out)
        .expect("pulse GPU run should succeed");

    let mut f64_out = init_out.clone();
    render_pulses_f64_ref(&tr, shift, &ctl, lateral, h0, um_per_sample, &mut f64_out);

    let mut cpu_out = init_out;
    if is_pal {
        let pal_tr: Vec<PalTransition> = tr
            .iter()
            .map(|t| PalTransition { t: t.t, s: t.s })
            .collect();
        let pal_ctl = PalControls {
            warp: ctl.warp.clone(),
            dd: ctl.dd.clone(),
            mag: ctl.mag.clone(),
        };
        pal_render_pulses(&pal_tr, shift, &pal_ctl, lateral, h0, &mut cpu_out);
    } else {
        ntsc_render_pulses(&tr, shift, &ctl, lateral, h0, &mut cpu_out);
    }

    let peak_f64 = common::max_abs(&f64_out);
    assert!(peak_f64 > 0.0, "{label}: reference output must be non-zero");

    let f64_err_full = common::max_abs_error(&gpu_out, &f64_out);
    let f64_rel_full = common::max_rel_error(&gpu_out, &f64_out, peak_f64);
    let cpu_err_full = common::max_abs_error(&gpu_out, &cpu_out);
    let cpu_rel_full = common::max_rel_error(&gpu_out, &cpu_out, peak_f64);

    let cpu_err_tight =
        common::max_abs_error(&gpu_out[..CPU_TIGHT_PREFIX], &cpu_out[..CPU_TIGHT_PREFIX]);
    let cpu_rel_tight = common::max_rel_error(
        &gpu_out[..CPU_TIGHT_PREFIX],
        &cpu_out[..CPU_TIGHT_PREFIX],
        peak_f64,
    );
    let cpu_err_mid =
        common::max_abs_error(&gpu_out[..CPU_MID_PREFIX], &cpu_out[..CPU_MID_PREFIX]);
    let cpu_rel_mid = common::max_rel_error(
        &gpu_out[..CPU_MID_PREFIX],
        &cpu_out[..CPU_MID_PREFIX],
        peak_f64,
    );

    println!(
        "Pulse {label} (tr={}, n={FIELD_LEN}): full_f64_abs={f64_err_full:.3e} (rel={f64_rel_full:.3e}, limit {PULSE_TOL:.1e}) | full_cpu_abs={cpu_err_full:.3e} (rel={cpu_rel_full:.3e}) | cpu<512_abs={cpu_err_tight:.3e} (rel={cpu_rel_tight:.3e}, limit {PULSE_TOL:.1e}) | cpu<65536_abs={cpu_err_mid:.3e} (rel={cpu_rel_mid:.3e}, limit {PULSE_MID_CPU_TOL:.1e})",
        tr.len()
    );

    let tight_limit = PULSE_TOL * peak_f64;
    let mid_limit = PULSE_MID_CPU_TOL * peak_f64;
    if f64_err_full > tight_limit {
        failures.push(format!(
            "{label}: whole-field f64 error {f64_err_full:.3e} > {tight_limit:.3e} (rel={f64_rel_full:.3e})"
        ));
    }
    if cpu_err_tight > tight_limit {
        failures.push(format!(
            "{label}: prefix (<{CPU_TIGHT_PREFIX}) CPU error {cpu_err_tight:.3e} > {tight_limit:.3e} (rel={cpu_rel_tight:.3e})"
        ));
    }
    if cpu_err_mid > mid_limit {
        failures.push(format!(
            "{label}: prefix (<{CPU_MID_PREFIX}) CPU error {cpu_err_mid:.3e} > {mid_limit:.3e} (rel={cpu_rel_mid:.3e})"
        ));
    }
}

#[test]
fn pulse_acceptance_ntsc_and_pal() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let pulse = PulseRenderer::new(&gpu);

    let ntsc_h0 = NtcsHeadParams::default().h0_samples();
    let pal_h0 = PalHeadParams::default().h0_samples();
    let mut failures = Vec::new();

    let cases = [
        AcceptanceCase {
            label: "ntsc_shift0_no_lat",
            um_per_sample: NTSC_UM_PER_SAMPLE,
            h0: ntsc_h0,
            shift: 0.0,
            use_lateral: false,
            is_pal: false,
        },
        AcceptanceCase {
            label: "ntsc_neg_shift_lat",
            um_per_sample: NTSC_UM_PER_SAMPLE,
            h0: ntsc_h0,
            shift: NEIGHBOUR_SHIFT,
            use_lateral: true,
            is_pal: false,
        },
        AcceptanceCase {
            label: "pal_shift0_lat",
            um_per_sample: PAL_UM_PER_SAMPLE,
            h0: pal_h0,
            shift: 0.0,
            use_lateral: true,
            is_pal: true,
        },
        AcceptanceCase {
            label: "pal_neg_shift_no_lat",
            um_per_sample: PAL_UM_PER_SAMPLE,
            h0: pal_h0,
            shift: NEIGHBOUR_SHIFT,
            use_lateral: false,
            is_pal: true,
        },
    ];
    for case in &cases {
        run_acceptance_case(&gpu, &pulse, case, &mut failures);
    }

    assert!(
        failures.is_empty(),
        "pulse acceptance failures:\n{}",
        failures.join("\n")
    );
}

#[test]
fn pulse_edge_cases_and_truncation_windows() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let pulse = PulseRenderer::new(&gpu);
    let h0 = NtcsHeadParams::default().h0_samples();
    let base_params = PulseParams {
        shift: 0.0,
        h0,
        um_per_sample: NTSC_UM_PER_SAMPLE,
    };

    // Empty output returns empty without error.
    let ctl_min = Controls::new(16);
    assert!(pulse
        .run(&gpu, &[], base_params, &ctl_min, None, &[])
        .expect("empty out")
        .is_empty());

    // Empty transitions preserve non-zero initial out.
    let init = vec![0.25f32, -0.5, 1.25, 0.0, 0.75];
    let kept = pulse
        .run(&gpu, &[], base_params, &ctl_min, None, &init)
        .expect("empty transitions");
    assert_eq!(kept, init);

    // TooLarge at MAX_LEN + 1.
    let dummy = gpu.storage_f32(16, "dummy_pulse");
    let gpu_ctl_min = PulseControls::upload(&gpu, &ctl_min).expect("upload ctl");
    let mut enc = gpu
        .device()
        .create_command_encoder(&Default::default());
    assert_eq!(
        pulse.encode(
            &gpu,
            &mut enc,
            &dummy,
            0,
            &gpu_ctl_min,
            None,
            &dummy,
            MAX_LEN + 1,
            base_params
        ),
        Err(GpuError::TooLarge {
            what: "samples",
            len: MAX_LEN + 1,
            max: MAX_LEN,
        })
    );

    // Invalid parameters and control lengths.
    assert!(matches!(
        pulse.run(
            &gpu,
            &[],
            PulseParams {
                um_per_sample: 0.0,
                ..base_params
            },
            &ctl_min,
            None,
            &init
        ),
        Err(GpuError::InvalidInput(_))
    ));
    let short_ctl = Controls {
        warp: vec![0.0],
        dd: vec![0.0; 2],
        mag: vec![1.0; 2],
    };
    assert!(matches!(
        pulse.run(&gpu, &[], base_params, &short_ctl, None, &init),
        Err(GpuError::InvalidInput(_))
    ));

    // Non-multiple lengths, dense cluster > WG_SIZE (400 transitions inside 128 samples),
    // skip bounds (-60.01 vs -60.0, n+60.0 vs n+60.01), and r clamps (16 and 56).
    for &n in &[1usize, 2, 127, 129, 255, 1000] {
        let mut tr = vec![
            Transition { t: -60.01, s: 1 },
            Transition { t: -60.0, s: -1 },
        ];
        for k in 0..400 {
            tr.push(Transition {
                t: (k as f64) * 0.25 + 0.03125,
                s: if k % 2 == 0 { 1 } else { -1 },
            });
        }
        tr.push(Transition {
            t: n as f64 + 60.0,
            s: 1,
        });
        tr.push(Transition {
            t: n as f64 + 60.01,
            s: -1,
        });
        let mut ctl = Controls::new(n);
        for (idx, w) in ctl.warp.iter_mut().enumerate() {
            *w = if idx % 2 == 0 { 12.25 } else { -15.5 };
        }
        for (idx, d) in ctl.dd.iter_mut().enumerate() {
            *d = if idx % 3 == 0 { 1.5 } else { 0.1 };
        }
        let init_n = build_initial_out(n, PULSE_SEED ^ n as u64);

        for &test_h0 in &[0.5, h0, 10.0] {
            let p = PulseParams {
                shift: -1.375,
                h0: test_h0,
                um_per_sample: NTSC_UM_PER_SAMPLE,
            };
            let gpu_res = pulse
                .run(&gpu, &tr, p, &ctl, None, &init_n)
                .expect("edge pulse run");
            let mut cpu_res = init_n.clone();
            ntsc_render_pulses(&tr, p.shift, &ctl, None, test_h0, &mut cpu_res);
            let peak = common::max_abs(&cpu_res).max(1.0);
            let err = common::max_abs_error(&gpu_res, &cpu_res);
            assert!(
                err <= PULSE_TOL * peak,
                "edge case n={n}, h0={test_h0}: err={err:.3e} > limit={:.3e}",
                PULSE_TOL * peak
            );
        }
    }

    // Small non-zero dd (1e-4..1e-2 um, exponent gap >= 9 vs h0) right around 8*h integer
    // truncation boundaries (e.g. h ~ 3.75 -> 8*h = 30.0) to verify compensated h rounding.
    let n_boundary = 256usize;
    let tr_boundary: Vec<Transition> = (0..40)
        .map(|k| Transition {
            t: 48.3 + (k as f64) * 4.125,
            s: if k % 2 == 0 { 1 } else { -1 },
        })
        .collect();
    for &(test_h0, center_h) in &[(3.749_f64, 3.75_f64), (3.622_f64, 3.625_f64), (2.621_f64, 2.625_f64)] {
        let mut ctl_b = Controls::new(n_boundary);
        let center_dd = ((center_h - test_h0) * PAL_UM_PER_SAMPLE) as f32;
        for (idx, d) in ctl_b.dd.iter_mut().enumerate() {
            // Sweep within +/- 2e-6 around center_dd while staying in ~1e-4..1e-2 um.
            let delta = ((idx as f32) - 8.0) * 2.5e-7;
            *d = center_dd + delta;
        }
        let init_b = build_initial_out(n_boundary, PULSE_SEED + 99);
        let p_b = PulseParams {
            shift: 0.0,
            h0: test_h0,
            um_per_sample: PAL_UM_PER_SAMPLE,
        };
        let gpu_b = pulse
            .run(&gpu, &tr_boundary, p_b, &ctl_b, None, &init_b)
            .expect("small-dd boundary run");
        let mut f64_b = init_b;
        render_pulses_f64_ref(
            &tr_boundary,
            0.0,
            &ctl_b,
            None,
            test_h0,
            PAL_UM_PER_SAMPLE,
            &mut f64_b,
        );
        let peak_b = common::max_abs(&f64_b).max(1.0);
        let err_b = common::max_abs_error(&gpu_b, &f64_b);
        assert!(
            err_b <= PULSE_TOL * peak_b,
            "small-dd boundary h0={test_h0} center={center_h}: err={err_b:.3e} > limit={:.3e}",
            PULSE_TOL * peak_b
        );
    }
}

#[test]
fn pulse_max_len_and_chained_encode() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let pulse = PulseRenderer::new(&gpu);
    let h0 = NtcsHeadParams::default().h0_samples();

    // Chained encode: two PulseRenderer passes accumulating into one out buffer, then Fir in one submit.
    let n = 4099;
    let tr_main = build_transitions(n, 0.0, PULSE_SEED + 11);
    let tr_nb = build_transitions(n, NEIGHBOUR_SHIFT, PULSE_SEED + 13);
    let ctl = build_controls(n);
    let lat = build_lateral(n);
    let init = build_initial_out(n, PULSE_SEED + 17);

    let taps = kaiser_lowpass(3.0e6, 2.0e6, 55.0, 42.95e6);
    let fir = Fir::new(&gpu, &taps).expect("fir");

    let tr_main_buf = PulseRenderer::upload_transitions(&gpu, &tr_main).expect("tr_main");
    let tr_nb_buf = PulseRenderer::upload_transitions(&gpu, &tr_nb).expect("tr_nb");
    let gpu_ctl = PulseControls::upload(&gpu, &ctl).expect("gpu_ctl");
    let lat_buf = gpu.upload_f32(&lat, "chain_lat");
    let out_buf = gpu.upload_f32(&init, "chain_pulse_out");
    let fir_buf = gpu.storage_f32(n, "chain_fir_out");

    let p_main = PulseParams {
        shift: 0.0,
        h0,
        um_per_sample: NTSC_UM_PER_SAMPLE,
    };
    let p_nb = PulseParams {
        shift: NEIGHBOUR_SHIFT,
        h0,
        um_per_sample: NTSC_UM_PER_SAMPLE,
    };

    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pulse_chain"),
        });
    pulse
        .encode(
            &gpu,
            &mut encoder,
            &tr_main_buf,
            tr_main.len(),
            &gpu_ctl,
            None,
            &out_buf,
            n,
            p_main,
        )
        .expect("encode main");
    pulse
        .encode(
            &gpu,
            &mut encoder,
            &tr_nb_buf,
            tr_nb.len(),
            &gpu_ctl,
            Some((&lat_buf, lat.len())),
            &out_buf,
            n,
            p_nb,
        )
        .expect("encode neighbour");
    fir.encode(&gpu, &mut encoder, &out_buf, &fir_buf, n)
        .expect("encode fir");
    gpu.queue().submit(Some(encoder.finish()));

    let gpu_fir = gpu.download_f32(&fir_buf, n);
    let mut f64_acc = init;
    render_pulses_f64_ref(&tr_main, p_main.shift, &ctl, None, h0, NTSC_UM_PER_SAMPLE, &mut f64_acc);
    render_pulses_f64_ref(&tr_nb, p_nb.shift, &ctl, Some(&lat), h0, NTSC_UM_PER_SAMPLE, &mut f64_acc);
    let f64_fir = vhsphys_core::dsp::fir_centred(&f64_acc, &taps);
    let peak = common::max_abs(&f64_fir);
    let chain_err = common::max_abs_error(&gpu_fir, &f64_fir);
    assert!(
        chain_err <= 2.0 * PULSE_TOL * peak,
        "chained pulse+fir error {chain_err:.3e} > {:.3e}",
        2.0 * PULSE_TOL * peak
    );

    // Verify MAX_LEN (1 << 22) runs cleanly without hitting dispatch or buffer limits.
    let max_tr: Vec<Transition> = (0..16_384)
        .map(|k| Transition {
            t: 32.0 + (k as f64) * 255.7,
            s: if k % 2 == 0 { 1 } else { -1 },
        })
        .collect();
    let max_ctl = Controls::new(MAX_LEN);
    let max_init = vec![0.1f32; MAX_LEN];
    let gpu_max = pulse
        .run(&gpu, &max_tr, p_main, &max_ctl, None, &max_init)
        .expect("MAX_LEN pulse run");
    let mut f64_max = max_init;
    render_pulses_f64_ref(
        &max_tr,
        0.0,
        &max_ctl,
        None,
        h0,
        NTSC_UM_PER_SAMPLE,
        &mut f64_max,
    );
    let max_peak = common::max_abs(&f64_max);
    let max_err = common::max_abs_error(&gpu_max, &f64_max);
    assert!(
        max_err <= PULSE_TOL * max_peak,
        "MAX_LEN pulse error {max_err:.3e} > {:.3e}",
        PULSE_TOL * max_peak
    );
}

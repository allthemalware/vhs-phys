//! Lanes on the mains and radio frequencies: the phase is the integral of the frequency, so a moving
//! frequency never jumps the hum or the carrier.

mod common;

use std::f64::consts::TAU;
use std::sync::Arc;

use common::flat_frame;
use vhsphys_core::automation::{AutomationSchedule, AutomationTrack, Interpolation, Keyframe};
use vhsphys_core::condition::*;
use vhsphys_core::config;
use vhsphys_core::consts::*;
use vhsphys_core::crt::stray_field_t;
use vhsphys_core::interference::*;
use vhsphys_core::interference_params::*;
use vhsphys_core::pipeline::Session;
use vhsphys_core::video::Frame;

const WIDTH: usize = 720;
const LINE_PX: f64 = 910.0;
const ROWS: usize = 200;
const RF_LEN: usize = 120_000;
const AUDIO_LEN: usize = 4_800;
const AUDIO_RATE: f64 = 48_000.0;

fn everything_on() -> InterferenceParams {
    let c = Condition {
        radio_mod: RadioMod::Am,
        radio_freq_mhz: 0.9,
        radio_field_vpm: 6.0,
        ground_loop_mv: 150.0,
        stray_field_ut: 40.0,
        dimmer_angle_deg: 90.0,
        ..Condition::default()
    };
    c.to_params(3).interference
}

fn with_lanes(mut p: InterferenceParams, mains: Option<AutomationTrack>, radio: Option<AutomationTrack>) -> InterferenceParams {
    p.lanes = Some(Arc::new(InterferenceLanes { frame_rate: FRAME_RATE, mains_hz: mains, radio_freq_mhz: radio, ..InterferenceLanes::default() }));
    p
}

/// Equal to within `rel` of the larger peak of the two.
fn assert_close(a: &[f64], b: &[f64], rel: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    let peak = a.iter().chain(b).fold(0.0f64, |m, v| m.max(v.abs()));
    let (i, worst) = a.iter().zip(b).map(|(x, y)| (x - y).abs()).enumerate().fold((0, 0.0), |m, (i, d)| if d > m.1 { (i, d) } else { m });
    assert!(worst <= rel * peak, "{what}: differs by {worst} at {i} (peak {peak})");
}

fn video(p: &InterferenceParams, first_line: f64) -> Vec<f64> {
    let mut out = Vec::new();
    for k in 0..ROWS {
        let (mut g, mut a) = (vec![0.0f32; WIDTH], vec![0.0f32; WIDTH]);
        video_line_terms(p, (first_line + k as f64) * LINE_PX + 120.0, &mut g, &mut a);
        out.extend(g.iter().chain(&a).map(|&v| v as f64));
    }
    out
}

fn pickup(p: &InterferenceParams, g0: i64) -> Vec<f64> {
    let mut buf = vec![0.0f32; RF_LEN];
    rf_pickup_add(p, g0, &mut buf, 0.5);
    buf.iter().map(|&v| v as f64).collect()
}

fn audio(p: &InterferenceParams, start: i64) -> Vec<f64> {
    let (mut pre, mut post) = (vec![0.0; AUDIO_LEN], vec![0.0; AUDIO_LEN]);
    audio_add(p, start, AUDIO_RATE, &mut pre, &mut post);
    pre.extend(post);
    pre
}

fn stray(p: &InterferenceParams, t0: f64, dt: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| stray_field_t(p, t0 + i as f64 * dt)[0]).collect()
}

// --------------------------------------------------------------------------- the lane's integral

/// The integral by the midpoint rule, fine enough to check the closed form.
fn numeric(track: &AutomationTrack, from: f64, to: f64) -> f64 {
    let n = 200_000;
    let h = (to - from) / n as f64;
    (0..n).map(|i| track.value_at(from + (i as f64 + 0.5) * h).unwrap()).sum::<f64>() * h
}

#[test]
fn the_integral_of_a_lane_is_exact_for_every_curve() {
    for interp in [Interpolation::Hold, Interpolation::Linear, Interpolation::Smooth, Interpolation::Cosine] {
        let track = AutomationTrack::new(vec![
            Keyframe::new(2.0, 1.5, interp),
            Keyframe::new(7.0, -2.0, interp),
            Keyframe::new(7.5, 4.0, interp),
            Keyframe::new(12.0, 0.5, interp),
        ]);
        for (from, to) in [(0.0, 15.0), (3.3, 7.2), (7.1, 7.4), (9.0, 30.0), (-4.0, 1.0)] {
            let exact = track.integral(from, to);
            // the midpoint sum is only as good as its step across the jumps of a hold
            let tol = if interp == Interpolation::Hold { 1e-3 } else { 1e-6 };
            assert!((exact - numeric(&track, from, to)).abs() < tol, "{interp:?} over {from}..{to}");
            assert!((track.integral(to, from) + exact).abs() < 1e-12, "{interp:?}: reversed bounds");
        }
    }
    assert_eq!(AutomationTrack::constant(2.5).integral(1.0, 5.0), 10.0);
    assert_eq!(AutomationTrack::new(vec![]).integral(0.0, 5.0), 0.0);
}

// ------------------------------------------------------------------------------------ accessors

#[test]
fn without_a_lane_the_phase_is_the_knobs_to_the_bit() {
    let p = everything_on();
    for t in [0.0, 0.123, 7.5] {
        assert_eq!(p.mains_angle_at(t).to_bits(), (TAU * p.mains.freq_hz * t + p.mains.phase).to_bits());
        assert_eq!(p.mains_hz_at(t), p.mains.freq_hz);
        assert_eq!(p.mains_extra_cycles_at(t), 0.0);
        assert_eq!(p.radio_freq_hz_at(t), p.radio.freq_hz);
        assert_eq!(p.radio_extra_cycles_at(t), 0.0);
    }
}

#[test]
fn a_constant_lane_adds_its_cycles_in_proportion_to_time() {
    let p = with_lanes(everything_on(), Some(AutomationTrack::constant(1.5)), Some(AutomationTrack::constant(0.25)));
    for t in [0.1, 2.0, 9.0] {
        assert!((p.mains_extra_cycles_at(t) - 1.5 * t).abs() < 1e-9 * t.max(1.0));
        assert!((p.radio_extra_cycles_at(t) - 0.25e6 * t).abs() < 1e-6 * t.max(1.0));
        assert_eq!(p.mains_hz_at(t), p.mains.freq_hz + 1.5);
        assert_eq!(p.radio_freq_hz_at(t), p.radio.freq_hz + 0.25e6);
    }
}

// ------------------------------------------------- a constant lane is the knob moved, in each stage

#[test]
fn a_constant_frequency_lane_gives_what_the_knob_moved_gives() {
    let cases: [(&str, Option<AutomationTrack>, Option<AutomationTrack>, fn(&mut InterferenceParams)); 2] = [
        ("mains", Some(AutomationTrack::constant(1.5)), None, |p| p.mains.freq_hz += 1.5),
        ("radio", None, Some(AutomationTrack::constant(0.25)), |p| p.radio.freq_hz += 0.25e6),
    ];
    for (what, mains, radio, shift) in cases {
        let lane = with_lanes(everything_on(), mains, radio);
        let mut knob = everything_on();
        shift(&mut knob);
        assert_close(&video(&lane, 3_000.0), &video(&knob, 3_000.0), 1e-5, &format!("{what}: video stage"));
        assert_close(&pickup(&lane, 9_000_000), &pickup(&knob, 9_000_000), 1e-5, &format!("{what}: head pickup"));
        assert_close(&audio(&lane, 30_000), &audio(&knob, 30_000), 1e-5, &format!("{what}: sound"));
        assert_close(&stray(&lane, 0.3, 1e-4, 2_000), &stray(&knob, 0.3, 1e-4, 2_000), 1e-5, &format!("{what}: picture tube"));
    }
}

// ------------------------------------------------------------------- a moving frequency is smooth

/// The largest step between neighbouring samples inside `window` against the largest outside it.
fn jump_ratio(v: &[f64], window: std::ops::Range<usize>) -> f64 {
    let step = |i: usize| (v[i + 1] - v[i]).abs();
    let inside = window.clone().map(step).fold(0.0, f64::max);
    let outside = (0..v.len() - 1).filter(|i| !window.contains(i)).map(step).fold(0.0, f64::max);
    inside / outside
}

#[test]
fn a_step_in_the_mains_frequency_keeps_the_hum_continuous() {
    // +4 Hz from frame 8 on: a phase computed as f(t) t would jump by 2 pi 4 t there
    let at = 8.0;
    let p = with_lanes(everything_on(), Some(AutomationTrack::new(vec![Keyframe::hold(0.0, 0.0), Keyframe::hold(at, 4.0)])), None);
    let dt = 2.0e-5;
    let t0 = at / FRAME_RATE - 0.01;
    let v = stray(&p, t0, dt, 1_000);
    let k = (0.01 / dt) as usize;
    assert!(jump_ratio(&v, k - 3..k + 3) < 1.5, "the stray field jumps at the step");
    let plain = stray(&everything_on(), t0, dt, 1_000);
    assert!(v[k + 300..].iter().zip(&plain[k + 300..]).any(|(a, b)| (a - b).abs() > 1e-3 * b.abs().max(1e-12)), "the step moves the hum");
}

#[test]
fn a_step_in_the_radio_frequency_keeps_the_carrier_continuous() {
    let at = 8.0;
    let mut quiet = everything_on();
    quiet.mains.ground_loop_mv = 0.0;
    quiet.mains.dimmer_angle_deg = 0.0;
    quiet.radio.modulation = RadioMod::Cw;
    let p = with_lanes(quiet, None, Some(AutomationTrack::new(vec![Keyframe::hold(0.0, 0.0), Keyframe::hold(at, 0.3)])));
    let g_step = (at / FRAME_RATE * FS_RF).round() as i64;
    let g0 = g_step - (RF_LEN / 2) as i64;
    let v = pickup(&p, g0);
    let k = RF_LEN / 2;
    assert!(jump_ratio(&v, k - 3..k + 3) < 1.5, "the carrier jumps at the step");
    let mut plain_p = p.clone();
    plain_p.lanes = None;
    let plain = pickup(&plain_p, g0);
    assert!(v[k + 1_000..].iter().zip(&plain[k + 1_000..]).any(|(a, b)| (a - b).abs() > 1e-6), "the step moves the carrier");
}

// ------------------------------------------------------------------------- through the whole chain

#[test]
fn a_constant_mains_lane_from_the_schedule_gives_the_picture_of_the_knob_moved() {
    let mut base = config::build(Some("pristine"), "", 4).unwrap();
    base.interference.mains.ground_loop_mv = 250.0;
    // The lane moves the condition's mains frequency knob, which sets both the outside world's mains and the deck's
    // supply, so the knob is moved where the condition takes it.
    let hz = base.interference.mains.freq_hz + 1.5;
    let mut knob = config::build(Some("pristine"), &format!("[condition]\nmains_hz = {hz:?}\n"), 4).unwrap();
    knob.interference.mains.ground_loop_mv = 250.0;
    assert_eq!(knob.deck.supply.mains_hz, hz);
    let mut s = AutomationSchedule::new();
    s.set_track("mains_hz", AutomationTrack::constant(1.5));
    let input: Vec<Frame> = (0..3).map(|_| flat_frame(150)).collect();
    let lane: Vec<u8> = Session::run_with_automation(base, &input, s).into_iter().flat_map(|f| f.rgb).collect();
    let moved: Vec<u8> = Session::run(knob, &input).into_iter().flat_map(|f| f.rgb).collect();
    assert_eq!(lane.len(), moved.len());
    let differing = lane.iter().zip(&moved).filter(|(a, b)| a != b).count();
    let worst = lane.iter().zip(&moved).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
    assert!(worst <= 1 && differing * 1000 < lane.len(), "{differing} bytes differ, by up to {worst}");
}

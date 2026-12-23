//! Frequency lanes on the modes the other lane tests leave out: an SSB transmitter, and a dimmer firing on a
//! mains whose frequency moves.
#![allow(dead_code)]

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

fn stray(p: &InterferenceParams, t0: f64, dt: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| stray_field_t(p, t0 + i as f64 * dt)[0]).collect()
}

/// The sound's terms before and after the filters, kept apart so a step test never sees the join between them.
fn audio_parts(p: &InterferenceParams, start: i64) -> (Vec<f64>, Vec<f64>) {
    let (mut pre, mut post) = (vec![0.0; AUDIO_LEN], vec![0.0; AUDIO_LEN]);
    audio_add(p, start, AUDIO_RATE, &mut pre, &mut post);
    (pre, post)
}

fn ssb() -> InterferenceParams {
    let mut p = everything_on();
    p.radio.modulation = RadioMod::Ssb;
    p
}

/// Only the dimmer: no ground loop, no radio, no stray field.
fn dimmer_only() -> InterferenceParams {
    let mut p = everything_on();
    p.mains.ground_loop_mv = 0.0;
    p.radio.field_vpm = 0.0;
    // the stray field reaches the audio head as an EMF in proportion to the mains frequency, so a step in
    // the frequency steps it too; it is left out to test the dimmer alone
    p.mains.stray_field_ut = 0.0;
    p
}

/// The largest step between neighbouring samples inside `window` against the largest outside it.
fn jump_ratio(v: &[f64], window: std::ops::Range<usize>) -> f64 {
    let step = |i: usize| (v[i + 1] - v[i]).abs();
    let inside = window.clone().map(step).fold(0.0, f64::max);
    let outside = (0..v.len() - 1).filter(|i| !window.contains(i)).map(step).fold(0.0, f64::max);
    inside / outside
}

// ------------------------------------------------------------------------------ the new modes

#[test]
fn a_constant_radio_lane_on_ssb_gives_what_the_knob_moved_gives() {
    let lane = with_lanes(ssb(), None, Some(AutomationTrack::constant(0.25)));
    let mut knob = ssb();
    knob.radio.freq_hz += 0.25e6;
    assert_close(&video(&lane, 3_000.0), &video(&knob, 3_000.0), 1e-5, "radio, SSB: video stage");
    assert_close(&pickup(&lane, 9_000_000), &pickup(&knob, 9_000_000), 1e-5, "radio, SSB: head pickup");
    let (lane_pre, lane_post) = audio_parts(&lane, 30_000);
    let (knob_pre, knob_post) = audio_parts(&knob, 30_000);
    assert_close(&lane_pre, &knob_pre, 1e-5, "radio, SSB: sound before the filters");
    assert_close(&lane_post, &knob_post, 1e-5, "radio, SSB: sound after the filters");
    assert_close(&stray(&lane, 0.3, 1e-4, 2_000), &stray(&knob, 0.3, 1e-4, 2_000), 1e-5, "radio, SSB: picture tube");
}

#[test]
fn a_step_in_the_radio_frequency_keeps_the_ssb_carrier_continuous() {
    let at = 8.0;
    let mut quiet = everything_on();
    quiet.mains.ground_loop_mv = 0.0;
    quiet.mains.dimmer_angle_deg = 0.0;
    quiet.radio.modulation = RadioMod::Ssb;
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

#[test]
fn a_constant_mains_lane_moves_the_dimmer_as_the_knob_moved() {
    let lane = with_lanes(dimmer_only(), Some(AutomationTrack::constant(1.5)), None);
    let mut knob = dimmer_only();
    knob.mains.freq_hz += 1.5;
    assert_close(&video(&lane, 3_000.0), &video(&knob, 3_000.0), 1e-5, "dimmer: video stage");
    let (lane_pre, lane_post) = audio_parts(&lane, 30_000);
    let (knob_pre, knob_post) = audio_parts(&knob, 30_000);
    assert_close(&lane_pre, &knob_pre, 1e-5, "dimmer: sound before the filters");
    assert_close(&lane_post, &knob_post, 1e-5, "dimmer: sound after the filters");
}

#[test]
fn a_step_in_the_mains_frequency_keeps_the_dimmer_continuous_in_the_sound() {
    let mut plain = dimmer_only();
    plain.lanes = None;
    let p = with_lanes(dimmer_only(), Some(AutomationTrack::new(vec![Keyframe::hold(0.0, 0.0), Keyframe::hold(8.0, 4.0)])), None);
    let k_step = (8.0 / FRAME_RATE * AUDIO_RATE).round() as i64;
    let start = k_step - (AUDIO_LEN / 2) as i64;
    let k = AUDIO_LEN / 2;
    let (lane_pre, lane_post) = audio_parts(&p, start);
    let (plain_pre, plain_post) = audio_parts(&plain, start);
    let mut non_zero = 0;
    for (v, reference) in [(&lane_pre, &plain_pre), (&lane_post, &plain_post)] {
        if v.iter().all(|&s| s == 0.0) {
            continue;
        }
        non_zero += 1;
        assert!(jump_ratio(v, k - 3..k + 3) < 1.5, "the sound jumps at the step");
        assert!(v[k + 1_000..].iter().zip(&reference[k + 1_000..]).any(|(a, b)| (a - b).abs() > 1e-6), "the step moves the hum");
    }
    assert!(non_zero >= 1, "no buffer carries the dimmer's sound");
}

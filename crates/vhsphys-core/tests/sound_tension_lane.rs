//! The tension lane reaches the sound: the tape-path resonance that kicks each video track also
//! flutters the linear track, at the level the tension moved by the lane gives at each instant.
//! The capstan's wow is not a tension term and stays as it was.

use std::sync::Arc;

use vhsphys_core::audio::AudioProcessor;
use vhsphys_core::automation::{AutomationSchedule, AutomationTrack};
use vhsphys_core::condition::*;
use vhsphys_core::consts::FRAME_RATE;
use vhsphys_core::mech::{Mech, MechParams, TensionLane};
use vhsphys_core::pipeline::Params;

const RATE: f64 = 48_000.0;
const SEED: u64 = 5;

fn condition(tension_error: f64) -> Condition {
    Condition { tension_error, tape_stretch: 0.3, deck_age_years: 15.0, ..Condition::default() }
}

fn terms_of(p: &Params) -> TensionTerms {
    TensionTerms {
        edge_top_um: p.tape.edge_top_um,
        edge_bottom_um: p.tape.edge_bottom_um,
        tension_ns: p.mech.tension_ns,
        flag_us: p.mech.flag_us,
        switch_us: p.mech.switch_us,
    }
}

fn lane_of(p: &Params, track: AutomationTrack) -> TensionLane {
    let knobs = p.transport_knobs.clone().expect("a condition keeps its transport knobs");
    TensionLane { frame_rate: FRAME_RATE, knobs, configured: terms_of(p), track }
}

fn with_lane(p: &Params, track: AutomationTrack) -> Params {
    let mut q = p.clone();
    q.mech.tension_lane = Some(Arc::new(lane_of(p, track)));
    q
}

/// The mech of `p` with only its tension resonance at `tension_ns`.
fn mech_at(p: &Params, tension_ns: f64) -> Mech {
    Mech::new(MechParams { tension_ns, tension_lane: None, ..p.mech.clone() }, SEED)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1e-15)
}

fn tone(f: f64, secs: f64) -> Vec<f32> {
    (0..(secs * RATE) as usize).map(|n| (0.2 * (2.0 * std::f64::consts::PI * f * n as f64 / RATE).sin()) as f32).collect()
}

#[test]
fn the_lane_is_taken_from_the_schedules_tension_error_track() {
    let p = condition(-0.2).to_params(SEED);
    let (knobs, configured) = (p.transport_knobs.clone().unwrap(), terms_of(&p));
    let mut schedule = AutomationSchedule::new();
    schedule.set_track("tracking_offset_um", AutomationTrack::constant(3.0));
    assert!(TensionLane::from_schedule(knobs.clone(), configured, &schedule, FRAME_RATE).is_none(), "no tension track, no lane");
    schedule.set_track("tension_error", AutomationTrack::linear_ramp(0.0, 0.0, 60.0, 0.4));
    let lane = TensionLane::from_schedule(knobs.clone(), configured, &schedule, FRAME_RATE).expect("a tension track gives a lane");
    assert_eq!((lane.frame_rate, &lane.knobs, lane.configured), (FRAME_RATE, &knobs, configured));
    assert_eq!(lane.track.value_at(30.0), Some(0.2));
}

#[test]
fn a_constant_lane_flutters_as_the_knob_moved_does() {
    let p = condition(-0.2).to_params(SEED);
    let moved = condition(0.1).to_params(SEED);
    assert_ne!(p.mech.tension_ns, moved.mech.tension_ns, "the move changes the resonance");
    let with = Mech::new(with_lane(&p, AutomationTrack::constant(0.3)).mech, SEED);
    let target = mech_at(&p, moved.mech.tension_ns);
    for t in [0.0, 0.013, 0.5, 2.25, 7.1] {
        assert!(close(with.flutter(t), target.flutter(t)), "flutter at {t} s: {} against {}", with.flutter(t), target.flutter(t));
    }
}

#[test]
fn a_moving_lane_flutters_at_the_tension_of_each_instant() {
    let p = condition(0.05).to_params(SEED);
    let track = AutomationTrack::linear_ramp(10.0, -0.3, 200.0, 0.5);
    let lane = lane_of(&p, track.clone());
    let with = Mech::new(with_lane(&p, track.clone()).mech, SEED);
    for t in [0.1, 0.4, 1.7, 3.3, 6.0, 9.0] {
        let v = track.value_at(t * FRAME_RATE).unwrap();
        let ns = lane.knobs.tension_moved(&lane.configured, v).tension_ns;
        let target = mech_at(&p, ns);
        assert!(close(with.flutter(t), target.flutter(t)), "flutter at {t} s (lane {v:.3}): {} against {}", with.flutter(t), target.flutter(t));
    }
}

#[test]
fn the_lane_leaves_the_capstan_and_the_picture_terms_alone() {
    let p = condition(-0.2).to_params(SEED);
    let (plain, with) = (Mech::new(p.mech.clone(), SEED), Mech::new(with_lane(&p, AutomationTrack::constant(0.5)).mech, SEED));
    for t in [0.0, 0.7, 4.4] {
        assert_eq!(plain.wow(t).to_bits(), with.wow(t).to_bits(), "wow at {t} s");
    }
    assert_eq!(plain.terms(), with.terms(), "the picture takes its tension per track from the schedule, not from this lane");
}

#[test]
fn the_sound_flutters_with_the_lane() {
    let p = condition(-0.2).to_params(SEED);
    let moved = condition(0.7).to_params(SEED);
    let mut target = p.clone();
    target.mech.tension_ns = moved.mech.tension_ns;
    target.tape.edge_top_um = moved.tape.edge_top_um;
    let x = tone(3000.0, 3.0);
    let plain = AudioProcessor::new(&p, RATE, 1).process(&x, 0);
    let lane = AudioProcessor::new(&with_lane(&p, AutomationTrack::constant(0.9)), RATE, 1).process(&x, 0);
    let goal = AudioProcessor::new(&target, RATE, 1).process(&x, 0);
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0.0, f64::max);
    assert!(diff(&lane, &plain) > 1e-5, "the lane moves the sound: {:.2e}", diff(&lane, &plain));
    assert!(diff(&lane, &goal) < 1e-6, "the lane gives the sound of the moved tension: {:.2e}", diff(&lane, &goal));
}

#[test]
fn a_moving_lane_gives_the_same_sound_however_the_programme_is_split() {
    let p = condition(-0.1).to_params(SEED);
    let q = with_lane(&p, AutomationTrack::linear_ramp(0.0, -0.4, 150.0, 0.6));
    let x = tone(1000.0, 5.0);
    let whole = AudioProcessor::new(&q, RATE, 1).process(&x, 0);
    let mut ap = AudioProcessor::new(&q, RATE, 1);
    let mut split = Vec::with_capacity(x.len());
    let mut at = 0;
    for len in [7_919, 12_007, 1, 48_000, 31_337].into_iter().cycle() {
        if at >= x.len() {
            break;
        }
        let end = (at + len).min(x.len());
        split.extend(ap.process(&x[at..end], at as i64));
        at = end;
    }
    assert!(whole == split, "the split changed the sound");
}

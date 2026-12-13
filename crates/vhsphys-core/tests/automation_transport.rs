//! Lanes on the transport: the tension error and the head clog move from track to track.
//!
//! A term moves as the knob plus the lane gives it, and what was configured on top of the
//! condition stays on top: a constant lane gives what the knob moved by it gives, to the bit.

mod common;

use common::flat_frame;
use vhsphys_core::automation::{AutomationSchedule, AutomationTrack, Keyframe};
use vhsphys_core::condition::*;
use vhsphys_core::pipeline::{Params, Session};
use vhsphys_core::video::Frame;

const SEED: u64 = 5;

fn condition(tension_error: f64, head_clog: f64) -> Condition {
    Condition { tension_error, head_clog, tape_stretch: 0.3, deck_age_years: 15.0, ..Condition::default() }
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

// ------------------------------------------------------------------------------------ the terms

#[test]
fn the_condition_keeps_its_knobs_and_its_terms_for_the_lanes() {
    let c = condition(-0.35, 0.4);
    let p = c.to_params(SEED);
    let k = p.transport_knobs.clone().expect("a condition keeps its transport knobs");
    assert_eq!((k.tension_error, k.head_clog, k.tape_stretch), (-0.35, 0.4, 0.3));
    assert_eq!(terms_of(&p), tension_terms(k.tension_error, k.tape_stretch, k.deck_af));
    let h = &p.heads[k.clog_head];
    assert_eq!((h.extra_spacing_um, h.gain), clog_terms(k.head_clog, k.clog_spacing_um, k.clog_gain));
}

#[test]
fn a_lane_of_zero_leaves_every_term_as_configured() {
    let p = condition(0.2, 0.3).to_params(SEED);
    let k = p.transport_knobs.clone().unwrap();
    assert_eq!(k.tension_moved(&terms_of(&p), 0.0), terms_of(&p));
    let h = &p.heads[k.clog_head];
    assert_eq!(k.clog_moved(h.extra_spacing_um, h.gain, 0.0), (h.extra_spacing_um, h.gain));
}

#[test]
fn a_lane_gives_the_terms_of_the_knob_moved_by_it() {
    // across zero, where the slack and tight terms change over
    for (knob, lane) in [(0.2, -0.5), (-0.4, 0.7), (0.0, 0.35)] {
        let p = condition(knob, 0.1).to_params(SEED);
        let moved = condition(knob + lane, 0.1).to_params(SEED);
        let k = p.transport_knobs.clone().unwrap();
        assert_eq!(k.tension_moved(&terms_of(&p), lane), terms_of(&moved), "tension {knob} + {lane}");
    }
    for (knob, lane) in [(0.1, 0.5), (0.8, -0.6)] {
        let p = condition(0.0, knob).to_params(SEED);
        let moved = condition(0.0, knob + lane).to_params(SEED);
        let k = p.transport_knobs.clone().unwrap();
        let (h, hm) = (&p.heads[k.clog_head], &moved.heads[k.clog_head]);
        assert_eq!(k.clog_moved(h.extra_spacing_um, h.gain, lane), (hm.extra_spacing_um, hm.gain), "clog {knob} + {lane}");
    }
}

#[test]
fn a_lane_keeps_the_knobs_in_their_range_and_what_was_configured_on_top() {
    let mut p = condition(0.5, 0.5).to_params(SEED);
    p.mech.tension_ns += 7.0; // an advanced setting on top of the condition
    let k = p.transport_knobs.clone().unwrap();
    let far = k.tension_moved(&terms_of(&p), 3.0);
    let edge = tension_terms(TENSION_ERROR_RANGE.1, k.tape_stretch, k.deck_af);
    assert_eq!(far.edge_bottom_um, edge.edge_bottom_um);
    assert!((far.tension_ns - (edge.tension_ns + 7.0)).abs() < 1e-9, "the advanced setting stays on top");
    let h = &p.heads[k.clog_head];
    let (s, g) = k.clog_moved(h.extra_spacing_um, h.gain, -2.0);
    assert_eq!((s, g), clog_terms(HEAD_CLOG_RANGE.0, k.clog_spacing_um, k.clog_gain));
}

// ------------------------------------------------------------------------------ through a session

fn run(p: Params, schedule: Option<AutomationSchedule>, frames: usize) -> Vec<u8> {
    let input: Vec<Frame> = (0..frames).map(|_| flat_frame(150)).collect();
    let out = match schedule {
        Some(s) => Session::run_with_automation(p, &input, s),
        None => Session::run(p, &input),
    };
    out.into_iter().flat_map(|f| f.rgb).collect()
}

fn schedule(name: &str, track: AutomationTrack) -> AutomationSchedule {
    let mut s = AutomationSchedule::new();
    s.set_track(name, track);
    s
}

fn assert_same(a: &[u8], b: &[u8], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: sizes");
    if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
        panic!("{what}: byte {i} differs: {} against {}", a[i], b[i]);
    }
}

#[test]
fn a_constant_tension_lane_gives_the_picture_of_the_knob_moved() {
    let lane = run(condition(0.2, 0.0).to_params(SEED), Some(schedule("tension_error", AutomationTrack::constant(-0.6))), 3);
    let knob = run(condition(0.2 - 0.6, 0.0).to_params(SEED), None, 3);
    assert_same(&lane, &knob, "tension");
}

#[test]
fn a_constant_clog_lane_gives_the_picture_of_the_knob_moved() {
    let lane = run(condition(0.0, 0.1).to_params(SEED), Some(schedule("head_clog", AutomationTrack::constant(0.6))), 3);
    let knob = run(condition(0.0, 0.1 + 0.6).to_params(SEED), None, 3);
    assert_same(&lane, &knob, "clog");
}

#[test]
fn a_transport_lane_steps_at_its_frame() {
    for name in ["tension_error", "head_clog"] {
        let step = AutomationTrack::new(vec![Keyframe::hold(0.0, 0.0), Keyframe::hold(3.0, 0.8)]);
        let lane = run(condition(0.0, 0.0).to_params(SEED), Some(schedule(name, step)), 5);
        let plain = run(condition(0.0, 0.0).to_params(SEED), None, 5);
        let frame = lane.len() / 5;
        assert_same(&lane[..2 * frame], &plain[..2 * frame], &format!("{name}: frames before the step"));
        assert!(lane[4 * frame..] != plain[4 * frame..], "{name}: a frame after the step");
    }
}

#[test]
fn parameters_without_a_condition_take_the_knobs_as_zero() {
    let mut p = condition(0.0, 0.0).to_params(SEED);
    p.transport_knobs = None;
    let with_none = run(p, Some(schedule("tension_error", AutomationTrack::constant(0.4))), 2);
    let moved = run(condition(0.4, 0.0).to_params(SEED), None, 2);
    assert!(with_none.len() == moved.len() && with_none != run(condition(0.0, 0.0).to_params(SEED), None, 2), "the lane acts");
}

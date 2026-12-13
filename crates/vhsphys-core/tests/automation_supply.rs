//! Lanes on the playback deck's supply: the mains sag and the mains frequency move the ripple on
//! the supply rail while the clip plays.

mod common;

use std::f64::consts::PI;
use std::sync::Arc;

use common::flat_frame;
use vhsphys_core::automation::{AutomationSchedule, AutomationTrack, Keyframe};
use vhsphys_core::condition::*;
use vhsphys_core::consts::FRAME_RATE;
use vhsphys_core::electronics::{supply_disturbance, SupplyLanes, SupplyParams, MAINS_SAG_RANGE};
use vhsphys_core::pipeline::{Params, Session};
use vhsphys_core::video::Frame;

const SEED: u64 = 9;

/// A tired linear supply: old capacitors, so the ripple shows.
fn tired(mains_sag: f64, mains_hz: f64) -> Condition {
    Condition { mains_sag, mains_hz, psu_smps: false, ..Condition::preset("dry-caps").unwrap() }
}

fn with_lanes(p: &Params, sag: Option<AutomationTrack>, hz: Option<AutomationTrack>) -> SupplyParams {
    let mut s = p.deck.supply.clone();
    let knobs = p.supply_knobs.clone().expect("a condition keeps its supply knobs");
    s.lanes = Some(Arc::new(SupplyLanes { frame_rate: FRAME_RATE, knobs, mains_sag: sag, mains_hz: hz }));
    s
}

// ------------------------------------------------------------------------------------- the knobs

#[test]
fn the_condition_keeps_the_supply_knobs_it_was_given() {
    let p = tired(0.05, 60.0).to_params(SEED);
    let k = p.supply_knobs.clone().unwrap();
    assert_eq!((k.mains_hz, k.mains_sag, k.smps), (60.0, 0.05, false));
    let s = supply(k.c_ratio, k.esr_mult, k.mains_hz, k.mains_sag, k.smps);
    assert_eq!((p.deck.supply.hum_ire, p.deck.supply.smps_ire), (s.hum_ire, s.smps_ire));
}

#[test]
fn without_a_lane_the_supply_is_the_knobs_to_the_bit() {
    let p = tired(0.05, 60.0).to_params(SEED);
    let s = &p.deck.supply;
    for t in [0.0, 0.2, 5.0] {
        assert_eq!(s.ripple_ire_at(t), (s.hum_ire, s.smps_ire));
        assert_eq!(s.hum_angle_at(t).to_bits(), (2.0 * PI * 2.0 * s.mains_hz * t + s.phase).to_bits());
    }
}

#[test]
fn a_sag_lane_gives_the_ripple_of_the_knob_moved() {
    let p = tired(0.05, 60.0).to_params(SEED);
    let moved = tired(0.12, 60.0).to_params(SEED);
    let s = with_lanes(&p, Some(AutomationTrack::constant(0.07)), None);
    for t in [0.0, 1.3] {
        let (hum, smps) = s.ripple_ire_at(t);
        assert!((hum - moved.deck.supply.hum_ire).abs() <= 1e-12 * moved.deck.supply.hum_ire.abs().max(1.0), "hum at {t}");
        assert!((smps - moved.deck.supply.smps_ire).abs() <= 1e-12, "switch-mode ripple at {t}");
    }
    // the sag stays in the knob's range
    let deep = with_lanes(&p, Some(AutomationTrack::constant(-5.0)), None);
    let k = p.supply_knobs.clone().unwrap();
    let floor = supply(k.c_ratio, k.esr_mult, k.mains_hz, MAINS_SAG_RANGE.0, k.smps);
    assert!((deep.ripple_ire_at(0.5).0 - floor.hum_ire).abs() < 1e-12);
}

#[test]
fn a_frequency_lane_keeps_the_ripple_continuous_and_changes_its_level() {
    let p = tired(0.05, 60.0).to_params(SEED);
    let at = 8.0;
    let s = with_lanes(&p, None, Some(AutomationTrack::new(vec![Keyframe::hold(0.0, 0.0), Keyframe::hold(at, 3.0)])));
    let t_step = at / FRAME_RATE;
    let dt = 1.0e-5;
    let angles: Vec<f64> = (0..400).map(|i| s.hum_angle_at(t_step - 200.0 * dt + i as f64 * dt)).collect();
    let steps: Vec<f64> = angles.windows(2).map(|w| w[1] - w[0]).collect();
    let largest = steps.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(largest < 2.0 * PI * 2.0 * 64.0 * dt * 1.01, "the ripple's angle jumps: {largest}");
    // a higher frequency charges the capacitor more often: less ripple
    let (before, _) = s.ripple_ire_at(t_step - 0.01);
    let (after, _) = s.ripple_ire_at(t_step + 0.01);
    assert!(after < before, "the ripple falls with a higher mains frequency: {before} then {after}");
}

#[test]
fn the_rail_follows_the_lanes() {
    let p = tired(0.05, 60.0).to_params(SEED);
    let plain = p.deck.supply.clone();
    let lane = with_lanes(&p, Some(AutomationTrack::new(vec![Keyframe::hold(0.0, 0.0), Keyframe::hold(4.0, 0.1)])), None);
    let g = |frame: f64| (frame / FRAME_RATE * vhsphys_core::consts::FS_RF) as i64;
    assert_eq!(supply_disturbance(&lane, g(2.0)), supply_disturbance(&plain, g(2.0)), "before the step");
    assert_ne!(supply_disturbance(&lane, g(6.0)), supply_disturbance(&plain, g(6.0)), "after it");
}

// --------------------------------------------------------------------------- through a session

fn run(p: Params, schedule: Option<AutomationSchedule>, frames: usize) -> Vec<u8> {
    let input: Vec<Frame> = (0..frames).map(|_| flat_frame(170)).collect();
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

#[test]
fn a_constant_sag_lane_gives_the_picture_of_the_knob_moved() {
    let lane = run(tired(0.05, 60.0).to_params(SEED), Some(schedule("mains_sag", AutomationTrack::constant(0.07))), 3);
    let knob = run(tired(0.05 + 0.07, 60.0).to_params(SEED), None, 3);
    assert_eq!(lane.len(), knob.len());
    let differing = lane.iter().zip(&knob).filter(|(a, b)| a != b).count();
    let worst = lane.iter().zip(&knob).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
    // the ripple is the moved supply's to within rounding, so a pixel moves by one code at most
    assert!(worst <= 1 && differing * 1000 < lane.len(), "{differing} bytes differ, by up to {worst}");
    assert!(lane != run(tired(0.05, 60.0).to_params(SEED), None, 3), "the lane reaches the picture");
}

#[test]
fn a_constant_mains_lane_moves_the_supply_and_the_outside_world_together() {
    let lane = run(tired(0.0, 60.0).to_params(SEED), Some(schedule("mains_hz", AutomationTrack::constant(-1.5))), 3);
    let knob = run(tired(0.0, 58.5).to_params(SEED), None, 3);
    assert_eq!(lane.len(), knob.len());
    let differing = lane.iter().zip(&knob).filter(|(a, b)| a != b).count();
    let worst = lane.iter().zip(&knob).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
    assert!(worst <= 1 && differing * 1000 < lane.len(), "{differing} bytes differ, by up to {worst}");
}

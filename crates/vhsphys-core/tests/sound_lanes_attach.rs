//! The parameters a deck's sound is built from take, from a schedule, the lanes on that deck's
//! supply (the mains sag and frequency) and transport (the tension error), as the picture's
//! session does. The lanes move a condition's knobs, so parameters without one take none.

use vhsphys_core::automation::{AutomationSchedule, AutomationTrack};
use vhsphys_core::condition::{Condition, TensionTerms};
use vhsphys_core::consts::FRAME_RATE;
use vhsphys_core::pipeline::Params;

const SEED: u64 = 2;

fn schedule(names: &[&str]) -> AutomationSchedule {
    let mut s = AutomationSchedule::new();
    for name in names {
        s.set_track(*name, AutomationTrack::linear_ramp(0.0, 0.0, 60.0, 0.1));
    }
    s
}

fn worn() -> Params {
    Condition::preset("worn").unwrap().to_params(SEED)
}

#[test]
fn a_condition_gives_the_sound_its_supply_and_tension_lanes() {
    let mut p = worn();
    p.attach_sound_deck_lanes(&schedule(&["mains_sag", "mains_hz", "tension_error"]));
    let supply = p.deck.supply.lanes.as_deref().expect("the supply lanes");
    assert_eq!((supply.frame_rate, Some(&supply.knobs)), (FRAME_RATE, p.supply_knobs.as_ref()));
    assert!(supply.mains_sag.is_some() && supply.mains_hz.is_some());
    let tension = p.mech.tension_lane.as_deref().expect("the tension lane");
    assert_eq!((tension.frame_rate, Some(&tension.knobs)), (FRAME_RATE, p.transport_knobs.as_ref()));
    let configured = TensionTerms {
        edge_top_um: p.tape.edge_top_um,
        edge_bottom_um: p.tape.edge_bottom_um,
        tension_ns: p.mech.tension_ns,
        flag_us: p.mech.flag_us,
        switch_us: p.mech.switch_us,
    };
    assert_eq!(tension.configured, configured);
    assert_eq!(tension.track.value_at(30.0), Some(0.05));
}

#[test]
fn each_lane_comes_only_from_its_own_track() {
    let mut p = worn();
    p.attach_sound_deck_lanes(&schedule(&["tension_error", "radio_field_vpm"]));
    assert!(p.deck.supply.lanes.is_none(), "no supply track, no supply lane");
    assert!(p.mech.tension_lane.is_some());
    let mut q = worn();
    q.attach_sound_deck_lanes(&schedule(&["mains_hz"]));
    assert!(q.deck.supply.lanes.as_deref().is_some_and(|l| l.mains_sag.is_none() && l.mains_hz.is_some()));
    assert!(q.mech.tension_lane.is_none(), "no tension track, no tension lane");
}

#[test]
fn the_outside_world_keeps_its_own_lanes() {
    let mut p = worn();
    p.attach_sound_deck_lanes(&schedule(&["radio_field_vpm", "mains_sag"]));
    assert!(p.interference.lanes.is_none(), "the outside world's lanes are attached on their own");
}

#[test]
fn a_new_schedule_replaces_the_lanes_and_one_without_them_clears_them() {
    let mut p = worn();
    p.attach_sound_deck_lanes(&schedule(&["mains_sag", "tension_error"]));
    p.attach_sound_deck_lanes(&schedule(&["tracking_offset_um"]));
    assert!(p.deck.supply.lanes.is_none() && p.mech.tension_lane.is_none());
}

#[test]
fn parameters_without_a_condition_take_no_deck_lanes() {
    let mut p = Params::default();
    assert!(p.supply_knobs.is_none() && p.transport_knobs.is_none());
    p.attach_sound_deck_lanes(&schedule(&["mains_sag", "mains_hz", "tension_error"]));
    assert!(p.deck.supply.lanes.is_none() && p.mech.tension_lane.is_none(), "without a condition there is no knob to move");
}

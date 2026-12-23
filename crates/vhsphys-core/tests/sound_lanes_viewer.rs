//! The deck that plays to the viewer takes, for its sound, every lane of the schedule that acts on
//! it: the outside world's, and those on its supply and transport, as its picture does.

use vhsphys_core::automation::{AutomationSchedule, AutomationTrack};
use vhsphys_core::condition::Condition;
use vhsphys_core::pipeline::Params;

const SEED: u64 = 4;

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
fn the_sound_takes_the_outside_world_and_the_deck_lanes_together() {
    let mut p = worn();
    p.attach_sound_lanes(&schedule(&["radio_field_vpm", "mains_sag", "tension_error"]));
    assert!(p.interference.lanes.as_deref().is_some_and(|l| l.radio_field_vpm.is_some()), "the radio lane");
    assert!(p.deck.supply.lanes.as_deref().is_some_and(|l| l.mains_sag.is_some()), "the sag lane");
    assert!(p.mech.tension_lane.is_some(), "the tension lane");
}

#[test]
fn each_part_takes_only_its_own_tracks_and_a_new_schedule_replaces_them() {
    let mut p = worn();
    p.attach_sound_lanes(&schedule(&["radio_field_vpm", "tension_error"]));
    p.attach_sound_lanes(&schedule(&["mains_sag"]));
    assert!(p.interference.lanes.is_none(), "no outside-world track left");
    assert!(p.mech.tension_lane.is_none(), "no tension track left");
    assert!(p.deck.supply.lanes.is_some());
}

#[test]
fn parameters_without_a_condition_still_hear_the_outside_world() {
    let mut p = Params::default();
    p.attach_sound_lanes(&schedule(&["phone_distance_cm", "mains_sag", "tension_error"]));
    assert!(p.interference.lanes.as_deref().is_some_and(|l| l.phone_distance_cm.is_some()), "the room does not need a condition");
    assert!(p.deck.supply.lanes.is_none() && p.mech.tension_lane.is_none(), "the deck lanes move a condition's knobs");
}

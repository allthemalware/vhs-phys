//! Parameters built from a preset and a configuration text keep the condition's knobs, which the supply and
//! transport lanes move: without them a lane on the mains sag would do nothing and the clog and tension lanes would
//! move default knobs instead of the preset's.

use vhsphys_core::automation::{AutomationSchedule, AutomationTrack};
use vhsphys_core::pipeline::Session;
use vhsphys_core::{config, condition::Condition, pal};

const PRESETS: &[&str] = &["worn", "dry-caps", "dirty-heads", "stretched", "pristine"];
const SEED: u64 = 7;
/// Overrides of the kind `--set` and a config file give, none of them on the knobs themselves.
const OVERRIDES: &str = "speed = \"lp\"\n[deck.supply]\nhum_ire = 3.0\n[head]\ncnr_db = 40.0\n";

#[test]
fn built_parameters_keep_the_condition_knobs() {
    for &preset in PRESETS {
        let direct = Condition::preset(preset).expect("preset").to_params(SEED);
        assert!(direct.supply_knobs.is_some() && direct.transport_knobs.is_some(), "{preset}: no knobs to keep");
        for text in ["", OVERRIDES] {
            let built = config::build(Some(preset), text, SEED).expect("config");
            assert_eq!(built.supply_knobs, direct.supply_knobs, "{preset}, {text:?}: supply knobs");
            assert_eq!(built.transport_knobs, direct.transport_knobs, "{preset}, {text:?}: transport knobs");
        }
        let direct = pal::condition::Condition::preset(preset).expect("preset").to_params(SEED);
        let built = pal::config::build(Some(preset), OVERRIDES, SEED).expect("pal config");
        assert_eq!(built.supply_knobs, direct.supply_knobs, "{preset}: PAL supply knobs");
        assert_eq!(built.transport_knobs, direct.transport_knobs, "{preset}: PAL transport knobs");
    }
}

#[test]
fn a_mains_sag_lane_reaches_the_supply_of_built_parameters() {
    let mut schedule = AutomationSchedule::new();
    schedule.set_track("mains_sag", AutomationTrack::linear_ramp(0.0, 0.0, 10.0, 0.1));
    let session = Session::new(config::build(Some("worn"), "", SEED).expect("config")).with_automation(schedule);
    assert!(session.params.deck.supply.lanes.is_some(), "the mains sag lane was not attached");
}

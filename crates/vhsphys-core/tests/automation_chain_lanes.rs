//! Where a schedule's supply and camera lanes land in a dub chain and in a rack: the supply's on the last
//! generation, which the viewer is watching, and the camera's on the first, which is fed by the camera.

mod common;

use common::flat_frame;
use vhsphys_core::automation::{AutomationSchedule, AutomationTrack};
use vhsphys_core::camera::{CameraParams, Layout};
use vhsphys_core::condition::Condition;
use vhsphys_core::config;
use vhsphys_core::consts::{ACTIVE_H, ACTIVE_W};
use vhsphys_core::pipeline::{Chain, Params};
use vhsphys_core::rack::{Rack, RackPlan, StageParams};
use vhsphys_core::signal::Rational;
use vhsphys_core::tube::TubeKind;
use vhsphys_core::video::Frame;

/// One seed for each generation.
const SEEDS: [u64; 3] = [9, 10, 11];
const SUPPLY_FRAMES: usize = 3;
const CAMERA_FRAMES: usize = 2;
const MAINS_SAG: f64 = 0.05;
const MAINS_HZ: f64 = 60.0;
const SAG_LANE: f64 = 0.07;
const HZ_LANE: f64 = -1.5;
const TEMPERATURE_LANE_C: f64 = 16.0;

/// Run a clip through several generations, with or without a schedule.
type Dub = fn(Vec<Params>, &[Frame], Option<AutomationSchedule>) -> Vec<Frame>;

fn chain(stages: Vec<Params>, input: &[Frame], schedule: Option<AutomationSchedule>) -> Vec<Frame> {
    match schedule {
        Some(s) => Chain::run_with_automation(stages, input, s),
        None => Chain::run(stages, input),
    }
}

fn rack(stages: Vec<Params>, input: &[Frame], schedule: Option<AutomationSchedule>) -> Vec<Frame> {
    let plan = RackPlan::direct(stages.into_iter().map(|p| StageParams::L525(Box::new(p))).collect());
    let mut rack = Rack::new(plan, Rational::ZERO).expect("a rack");
    rack.set_automation(schedule);
    let mut out = Vec::new();
    for f in input {
        rack.push(f);
        while rack.ready() > 0 {
            out.extend(rack.process(4));
        }
    }
    rack.finish();
    while rack.ready() > 0 {
        out.extend(rack.process(4));
    }
    out
}

fn bytes(frames: Vec<Frame>) -> Vec<u8> {
    frames.into_iter().flat_map(|f| f.rgb).collect()
}

fn schedule(name: &str, track: AutomationTrack) -> AutomationSchedule {
    let mut s = AutomationSchedule::new();
    s.set_track(name, track);
    s
}

// ------------------------------------------------------------------------------------ the supply

/// A tired linear supply: old capacitors, so the ripple shows.
fn tired(mains_sag: f64, mains_hz: f64, seed: u64) -> Params {
    Condition { mains_sag, mains_hz, psu_smps: false, ..Condition::preset("dry-caps").unwrap() }.to_params(seed)
}

/// Three generations, each with the mains sag and frequency given for it.
fn generations(knobs: [(f64, f64); 3]) -> Vec<Params> {
    knobs.iter().zip(SEEDS).map(|(&(sag, hz), seed)| tired(sag, hz, seed)).collect()
}

fn supply_run(dub: Dub, stages: Vec<Params>, lanes: Option<AutomationSchedule>) -> Vec<u8> {
    let input: Vec<Frame> = (0..SUPPLY_FRAMES).map(|_| flat_frame(170)).collect();
    bytes(dub(stages, &input, lanes))
}

/// The ripple is the moved supply's to within rounding, so a pixel moves by one code at most.
fn close(a: &[u8], b: &[u8]) -> bool {
    assert_eq!(a.len(), b.len());
    let differing = a.iter().zip(b).filter(|(x, y)| x != y).count();
    let worst = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
    worst <= 1 && differing * 1000 < a.len()
}

/// A constant lane on `name` gives the picture of the knobs moved in the last generation only.
fn assert_lane_moves_the_last_generation(dub: Dub, name: &str, value: f64, moved: (f64, f64)) {
    let base = (MAINS_SAG, MAINS_HZ);
    let lanes = schedule(name, AutomationTrack::constant(value));
    let lane = supply_run(dub, generations([base; 3]), Some(lanes));
    let last = supply_run(dub, generations([base, base, moved]), None);
    assert!(close(&lane, &last), "{name}: the lane is not the last generation's knob moved");
    let plain = supply_run(dub, generations([base; 3]), None);
    assert!(!close(&lane, &plain), "{name}: the lane reaches the picture");
    let all = supply_run(dub, generations([moved; 3]), None);
    assert!(!close(&lane, &all), "{name}: every generation moved would look different");
}

/// With supply knobs on the first two generations only, supply lanes have nothing to move in the last, so the
/// picture is the one without a schedule, byte for byte.
fn assert_earlier_generations_hear_no_supply_lane(dub: Dub) {
    let stages = || {
        let mut s = generations([(MAINS_SAG, MAINS_HZ); 3]);
        s[2].supply_knobs = None;
        s
    };
    let mut lanes = schedule("mains_sag", AutomationTrack::constant(SAG_LANE));
    lanes.set_track("mains_hz", AutomationTrack::constant(HZ_LANE));
    let plain = supply_run(dub, stages(), None);
    let lane = supply_run(dub, stages(), Some(lanes));
    assert!(lane == plain, "a generation before the last heard a supply lane");
    // either earlier generation would show in the picture if its supply had moved
    for i in [0, 1] {
        let mut moved = stages();
        moved[i] = tired(MAINS_SAG + SAG_LANE, MAINS_HZ + HZ_LANE, SEEDS[i]);
        assert!(supply_run(dub, moved, None) != plain, "generation {i} moved leaves no trace");
    }
}

#[test]
fn a_supply_lane_in_a_chain_moves_only_the_last_generation() {
    assert_lane_moves_the_last_generation(chain, "mains_sag", SAG_LANE, (MAINS_SAG + SAG_LANE, MAINS_HZ));
}

#[test]
fn a_mains_frequency_lane_in_a_chain_moves_only_the_last_generation() {
    assert_lane_moves_the_last_generation(chain, "mains_hz", HZ_LANE, (MAINS_SAG, MAINS_HZ + HZ_LANE));
}

#[test]
fn a_supply_lane_in_a_rack_moves_only_the_last_generation() {
    assert_lane_moves_the_last_generation(rack, "mains_sag", SAG_LANE, (MAINS_SAG + SAG_LANE, MAINS_HZ));
}

#[test]
fn a_mains_frequency_lane_in_a_rack_moves_only_the_last_generation() {
    assert_lane_moves_the_last_generation(rack, "mains_hz", HZ_LANE, (MAINS_SAG, MAINS_HZ + HZ_LANE));
}

#[test]
fn a_middle_generation_of_a_chain_hears_no_lane() {
    assert_earlier_generations_hear_no_supply_lane(chain);
}

#[test]
fn a_middle_generation_of_a_rack_hears_no_lane() {
    assert_earlier_generations_hear_no_supply_lane(rack);
}

// ------------------------------------------------------------------------------------ the camera

/// A bright square on black that moves a little each frame, so lag and retention show.
fn scene(k: usize) -> Frame {
    let mut f = Frame::new(ACTIVE_W, ACTIVE_H);
    let x0 = ACTIVE_W / 3 + 6 * k;
    for y in ACTIVE_H / 3..2 * ACTIVE_H / 3 {
        for x in x0..x0 + ACTIVE_W / 4 {
            let i = (y * ACTIVE_W + x) * 3;
            f.rgb[i..i + 3].fill(240);
        }
    }
    f
}

fn base_camera() -> CameraParams {
    CameraParams {
        tube: TubeKind::Saticon,
        layout: Layout::ThreeTube,
        temperature_c: 25.0,
        beam_ratio: 2.0,
        blooming: 0.5,
        ..Default::default()
    }
}

/// A first generation fed by `camera`, and a plain second one.
fn filmed(camera: CameraParams) -> Vec<Params> {
    let mut first = config::build(Some("pristine"), "", SEEDS[0]).unwrap();
    first.camera = camera;
    let second = config::build(Some("pristine"), "", SEEDS[1]).unwrap();
    vec![first, second]
}

fn camera_run(dub: Dub, stages: Vec<Params>, lanes: Option<AutomationSchedule>) -> Vec<u8> {
    let input: Vec<Frame> = (0..CAMERA_FRAMES).map(scene).collect();
    bytes(dub(stages, &input, lanes))
}

fn assert_lane_moves_only_the_camera(dub: Dub) {
    let mut moved = base_camera();
    moved.temperature_c += TEMPERATURE_LANE_C;
    let lanes = schedule("camera_temperature_c", AutomationTrack::constant(TEMPERATURE_LANE_C));
    let lane = camera_run(dub, filmed(base_camera()), Some(lanes));
    let knob = camera_run(dub, filmed(moved), None);
    assert_eq!(lane.len(), knob.len());
    if let Some(i) = lane.iter().zip(&knob).position(|(a, b)| a != b) {
        panic!("byte {i} differs: {} against {}", lane[i], knob[i]);
    }
    assert!(lane != camera_run(dub, filmed(base_camera()), None), "the lane reaches the picture");
}

#[test]
fn a_camera_lane_in_a_chain_moves_only_the_camera() {
    assert_lane_moves_only_the_camera(chain);
}

#[test]
fn a_camera_lane_in_a_rack_moves_only_the_camera() {
    assert_lane_moves_only_the_camera(rack);
}

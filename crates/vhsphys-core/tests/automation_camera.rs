//! Lanes on the camera tube: the faceplate temperature, the beam ratio and the blooming knob move
//! from frame to frame while the tube keeps its charge, lag and warm-up.

mod common;

use common::flat_frame;
use vhsphys_core::automation::{AutomationSchedule, AutomationTrack, Keyframe};
use vhsphys_core::camera::{CameraParams, CameraTube, Layout};
use vhsphys_core::config;
use vhsphys_core::consts::{ACTIVE_H, ACTIVE_W};
use vhsphys_core::pipeline::{Params, Session};
use vhsphys_core::tube::TubeKind;
use vhsphys_core::video::{Baseband, Frame};

const SEED: u64 = 17;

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

fn base(layout: Layout) -> CameraParams {
    CameraParams { tube: TubeKind::Saticon, layout, temperature_c: 25.0, beam_ratio: 2.0, blooming: 0.5, ..Default::default() }
}

fn encode(tube: &mut CameraTube, frames: std::ops::Range<usize>) -> Vec<Baseband> {
    frames.map(|k| tube.encode_baseband(&scene(k))).collect()
}

/// Equal sample for sample; a failure names the frame and the first sample that differs.
fn assert_same(a: &[Baseband], b: &[Baseband], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: frames");
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        for (name, p, q) in [("y", &x.y, &y.y), ("cu", &x.cu, &y.cu), ("cv", &x.cv, &y.cv)] {
            if let Some(i) = p.iter().zip(q.iter()).position(|(u, v)| u != v) {
                panic!("{what}: frame {k}, {name}[{i}]: {} against {}", p[i], q[i]);
            }
        }
    }
}

fn differs(a: &Baseband, b: &Baseband) -> bool {
    a.y != b.y || a.cu != b.cu || a.cv != b.cv
}

/// Each knob with a value away from the base.
fn moves() -> [(&'static str, fn(&mut CameraParams)); 3] {
    [
        ("temperature", |c| c.temperature_c = 41.0),
        ("beam ratio", |c| c.beam_ratio = 1.25),
        ("blooming", |c| c.blooming = 1.75),
    ]
}

// ----------------------------------------------------------------------------- the tube itself

#[test]
fn a_tube_set_before_its_first_frame_is_the_tube_built_with_those_values() {
    for layout in [Layout::ThreeTube, Layout::Stripe] {
        for (what, change) in moves() {
            let mut moved = base(layout);
            change(&mut moved);
            let mut set = CameraTube::seeded(&base(layout), SEED).expect("a tube");
            set.set_operating_point(moved.beam_ratio, moved.temperature_c, moved.blooming);
            let mut built = CameraTube::seeded(&moved, SEED).expect("a tube");
            assert_same(&encode(&mut set, 0..3), &encode(&mut built, 0..3), &format!("{layout:?} {what}"));
        }
    }
}

#[test]
fn setting_the_values_a_tube_has_changes_nothing() {
    for layout in [Layout::ThreeTube, Layout::Stripe] {
        let c = base(layout);
        let mut set = CameraTube::seeded(&c, SEED).expect("a tube");
        let mut plain = CameraTube::seeded(&c, SEED).expect("a tube");
        let mut a = encode(&mut set, 0..2);
        set.set_operating_point(c.beam_ratio, c.temperature_c, c.blooming);
        a.extend(encode(&mut set, 2..4));
        assert_same(&a, &encode(&mut plain, 0..4), &format!("{layout:?}"));
    }
}

#[test]
fn a_change_between_frames_acts_from_the_next_frame_and_keeps_the_charge() {
    for (what, change) in moves() {
        // two stops over, so the target charges past the bending onset and the blooming knob shows
        let c = CameraParams { iris_stops: 2.0, ..base(Layout::ThreeTube) };
        let mut moved = c.clone();
        change(&mut moved);
        let mut changed = CameraTube::seeded(&c, SEED).expect("a tube");
        let mut plain = CameraTube::seeded(&c, SEED).expect("a tube");
        let mut fresh = CameraTube::seeded(&moved, SEED).expect("a tube");
        let before = encode(&mut changed, 0..2);
        assert_same(&before, &encode(&mut plain, 0..2), what);
        changed.set_operating_point(moved.beam_ratio, moved.temperature_c, moved.blooming);
        let after = encode(&mut changed, 2..3);
        let unchanged = encode(&mut plain, 2..3);
        assert!(differs(&after[0], &unchanged[0]), "{what}: the change reaches the picture");
        // the charge and lag of the first two frames carry over, so this is not a tube switched on at frame 2
        let switched_on = encode(&mut fresh, 2..3);
        assert!(differs(&after[0], &switched_on[0]), "{what}: the tube keeps its state");
    }
}

// --------------------------------------------------------------------------- through a session

fn camera_params(camera: CameraParams) -> Params {
    let mut p = config::build(Some("pristine"), "", SEED).unwrap();
    p.camera = camera;
    p
}

fn run(p: Params, schedule: Option<AutomationSchedule>, frames: usize) -> Vec<u8> {
    let input: Vec<Frame> = (0..frames).map(scene).collect();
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
fn a_constant_camera_lane_gives_the_picture_of_the_knob_moved() {
    let lanes: [(&str, f64, fn(&mut CameraParams, f64)); 3] = [
        ("camera_temperature_c", 16.0, |c, d| c.temperature_c += d),
        ("camera_beam_ratio", -0.75, |c, d| c.beam_ratio += d),
        ("camera_blooming", 1.25, |c, d| c.blooming += d),
    ];
    for (name, d, shift) in lanes {
        let mut moved = base(Layout::ThreeTube);
        shift(&mut moved, d);
        let lane = run(camera_params(base(Layout::ThreeTube)), Some(schedule(name, AutomationTrack::constant(d))), 2);
        let knob = run(camera_params(moved), None, 2);
        assert_eq!(lane.len(), knob.len());
        if let Some(i) = lane.iter().zip(&knob).position(|(a, b)| a != b) {
            panic!("{name}: byte {i} differs: {} against {}", lane[i], knob[i]);
        }
    }
}

#[test]
fn a_camera_lane_steps_at_its_frame() {
    let step = AutomationTrack::new(vec![Keyframe::hold(0.0, 0.0), Keyframe::hold(3.0, 18.0)]);
    let lane = run(camera_params(base(Layout::ThreeTube)), Some(schedule("camera_temperature_c", step)), 5);
    let plain = run(camera_params(base(Layout::ThreeTube)), None, 5);
    let frame = lane.len() / 5;
    assert!(lane[..2 * frame] == plain[..2 * frame], "frames before the step");
    assert!(lane[4 * frame..] != plain[4 * frame..], "a frame after it");
}

#[test]
fn the_schedule_reads_the_camera_lanes_under_the_look_names() {
    let json = r#"{"tracks": {
        "camera_temperature_c": {"keyframes": [{"frame": 0, "value": 5, "interp": "linear"}]},
        "camera_beam_ratio": {"keyframes": [{"frame": 0, "value": 0.5, "interp": "hold"}]},
        "camera_blooming": {"keyframes": [{"frame": 0, "value": 1, "interp": "smooth"}]}
    }}"#;
    let s = AutomationSchedule::from_json_str(json).expect("the camera lanes are known names");
    assert_eq!(s.value_at("camera_temperature_c", 3.0), Some(5.0));
    assert_eq!(s.value_at("camera_beam_ratio", 3.0), Some(0.5));
    assert_eq!(s.value_at("camera_blooming", 3.0), Some(1.0));
}

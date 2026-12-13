//! Lanes on the outside world: offsets that move with time, added to the knobs of the phone, the
//! radio, the shielding, the ground loop, the stray field and the dimmer.
//!
//! The strong check for every knob: a constant lane of `d` gives exactly what the knob moved by `d`
//! gives, in every stage the knob reaches. A lane that steps at a frame changes nothing before it.

mod common;

use std::sync::Arc;

use common::flat_frame;
use vhsphys_core::audio::AudioProcessor;
use vhsphys_core::automation::{AutomationSchedule, AutomationTrack, Keyframe};
use vhsphys_core::condition::*;
use vhsphys_core::config;
use vhsphys_core::consts::*;
use vhsphys_core::crt::stray_field_t;
use vhsphys_core::interference::*;
use vhsphys_core::interference_params::*;
use vhsphys_core::pipeline::{Params, Session};
use vhsphys_core::video::Frame;

const WIDTH: usize = 720;
/// Pixels from one line to the next of the bases below, as the decoder places them.
const LINE_PX: f64 = 910.0;
const ROWS: usize = 300;
/// RF samples of the pickup buffers and audio samples of the audio buffers.
const RF_LEN: usize = 200_000;
const AUDIO_LEN: usize = 9_600;
const AUDIO_RATE: f64 = 48_000.0;

/// Every outside source on, nothing at its limit, so a lane of either sign moves each one.
fn everything_on() -> InterferenceParams {
    let c = Condition {
        phone_mode: PhoneMode::Gsm,
        phone_distance_cm: 40.0,
        radio_mod: RadioMod::Am,
        radio_freq_mhz: 0.9,
        radio_field_vpm: 6.0,
        ground_loop_mv: 150.0,
        stray_field_ut: 40.0,
        dimmer_angle_deg: 90.0,
        shielding_db: 12.0,
        ..Condition::default()
    };
    c.to_params(3).interference
}

/// The knobs a lane can move, each with the offset the checks use and how the knob moves by it
/// (the same arithmetic as the accessor's).
#[allow(clippy::type_complexity)]
fn knobs() -> Vec<(&'static str, f64, fn(&mut InterferenceParams, f64), fn(&mut InterferenceLanes, AutomationTrack))> {
    vec![
        ("phone_distance_cm", -15.0, |p, d| p.phone.distance_m = p.phone.distance_m + d / 100.0, |l, t| l.phone_distance_cm = Some(t)),
        ("radio_field_vpm", 3.5, |p, d| p.radio.field_vpm += d, |l, t| l.radio_field_vpm = Some(t)),
        ("shielding_db", -6.0, |p, d| p.shielding_db += d, |l, t| l.shielding_db = Some(t)),
        ("ground_loop_mv", 120.0, |p, d| p.mains.ground_loop_mv += d, |l, t| l.ground_loop_mv = Some(t)),
        ("stray_field_ut", 25.0, |p, d| p.mains.stray_field_ut += d, |l, t| l.stray_field_ut = Some(t)),
        ("dimmer_angle_deg", 30.0, |p, d| p.mains.dimmer_angle_deg += d, |l, t| l.dimmer_angle_deg = Some(t)),
    ]
}

fn with_lane(mut p: InterferenceParams, set: fn(&mut InterferenceLanes, AutomationTrack), track: AutomationTrack) -> InterferenceParams {
    let mut lanes = InterferenceLanes { frame_rate: FRAME_RATE, ..InterferenceLanes::default() };
    set(&mut lanes, track);
    p.lanes = Some(Arc::new(lanes));
    p
}

/// Each line's gain and offset from the video stage, for `ROWS` lines from `first_line`.
fn video_terms(p: &InterferenceParams, first_line: f64) -> Vec<f32> {
    let mut out = Vec::with_capacity(2 * ROWS * WIDTH);
    for k in 0..ROWS {
        let (mut g, mut a) = (vec![0.0f32; WIDTH], vec![0.0f32; WIDTH]);
        video_line_terms(p, (first_line + k as f64) * LINE_PX + 120.0, &mut g, &mut a);
        out.extend(g);
        out.extend(a);
    }
    out
}

/// Equal element for element; a failure names the first difference only.
fn assert_same<T: PartialEq + std::fmt::Debug>(a: &[T], b: &[T], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
        panic!("{what}: first difference at {i} of {}: {:?} against {:?}", a.len(), a[i], b[i]);
    }
}

/// Differs somewhere.
fn assert_differs<T: PartialEq>(a: &[T], b: &[T], what: &str) {
    assert!(a.len() != b.len() || a.iter().zip(b).any(|(x, y)| x != y), "{what}");
}

fn pickup(p: &InterferenceParams, g0: i64) -> Vec<f32> {
    let mut buf = vec![0.0f32; RF_LEN];
    rf_pickup_add(p, g0, &mut buf, 0.5);
    buf
}

/// The sound's additions before and after the equaliser, then its gain, end to end.
fn audio(p: &InterferenceParams, start: i64) -> Vec<f64> {
    let (mut pre, mut post) = (vec![0.0; AUDIO_LEN], vec![0.0; AUDIO_LEN]);
    audio_add(p, start, AUDIO_RATE, &mut pre, &mut post);
    pre.extend(post);
    pre.extend((0..AUDIO_LEN).map(|i| audio_gain(p, (start + i as i64) as f64 / AUDIO_RATE)));
    pre
}

fn stray(p: &InterferenceParams) -> Vec<f64> {
    (0..2_000).flat_map(|i| stray_field_t(p, i as f64 * 1.0e-4)).collect()
}

// ------------------------------------------------------------------------------ the accessors

#[test]
fn without_a_lane_each_accessor_returns_its_knob() {
    let p = everything_on();
    for t in [0.0, 0.37, 12.5] {
        assert_eq!(p.phone_distance_m_at(t).to_bits(), p.phone.distance_m.to_bits());
        assert_eq!(p.radio_field_vpm_at(t).to_bits(), p.radio.field_vpm.to_bits());
        assert_eq!(p.shielding_db_at(t).to_bits(), p.shielding_db.to_bits());
        assert_eq!(p.ground_loop_mv_at(t).to_bits(), p.mains.ground_loop_mv.to_bits());
        assert_eq!(p.stray_field_ut_at(t).to_bits(), p.mains.stray_field_ut.to_bits());
        assert_eq!(p.dimmer_angle_deg_at(t).to_bits(), p.mains.dimmer_angle_deg.to_bits());
    }
}

#[test]
fn a_lane_reads_its_track_at_the_frame_of_the_time_asked() {
    let track = AutomationTrack::linear_ramp(10.0, 0.0, 20.0, 100.0);
    let p = with_lane(everything_on(), |l, t| l.ground_loop_mv = Some(t), track);
    let base = everything_on().mains.ground_loop_mv;
    assert_eq!(p.ground_loop_mv_at(5.0 / FRAME_RATE), base);
    assert!((p.ground_loop_mv_at(15.0 / FRAME_RATE) - (base + 50.0)).abs() < 1e-9);
    assert_eq!(p.ground_loop_mv_at(30.0 / FRAME_RATE), base + 100.0);
}

#[test]
fn lanes_keep_each_knob_inside_its_physical_range() {
    let deep = AutomationTrack::constant(-1.0e4);
    for (name, _, _, set) in knobs() {
        let p = with_lane(everything_on(), set, deep.clone());
        let t = 0.1;
        match name {
            "phone_distance_cm" => assert_eq!(p.phone_distance_m_at(t), LANE_MIN_PHONE_DISTANCE_M),
            "radio_field_vpm" => assert_eq!(p.radio_field_vpm_at(t), 0.0),
            "shielding_db" => assert_eq!(p.shielding_db_at(t), 0.0),
            "ground_loop_mv" => assert_eq!(p.ground_loop_mv_at(t), 0.0),
            "stray_field_ut" => assert_eq!(p.stray_field_ut_at(t), 0.0),
            "dimmer_angle_deg" => assert_eq!(p.dimmer_angle_deg_at(t), 0.0),
            _ => unreachable!(),
        }
    }
    let p = with_lane(everything_on(), |l, t| l.dimmer_angle_deg = Some(t), AutomationTrack::constant(1.0e4));
    assert_eq!(p.dimmer_angle_deg_at(0.1), LANE_MAX_DIMMER_ANGLE_DEG);
}

#[test]
fn a_schedule_gives_lanes_only_for_the_outside_world_keys() {
    let mut s = AutomationSchedule::new();
    s.set_track("tracking_offset_um", AutomationTrack::constant(3.0));
    assert!(InterferenceLanes::from_schedule(&s, FRAME_RATE).is_none());
    s.set_track("ground_loop_mv", AutomationTrack::constant(50.0));
    s.set_track("dimmer_angle_deg", AutomationTrack::constant(20.0));
    let l = InterferenceLanes::from_schedule(&s, FRAME_RATE).expect("two lanes");
    assert_eq!(l.frame_rate, FRAME_RATE);
    assert!(l.ground_loop_mv.is_some() && l.dimmer_angle_deg.is_some());
    assert!(l.phone_distance_cm.is_none() && l.radio_field_vpm.is_none() && l.shielding_db.is_none() && l.stray_field_ut.is_none());
}

// --------------------------------------------- a constant lane is the knob moved, in every stage

#[test]
fn a_constant_lane_moves_the_video_stage_as_its_knob_does() {
    for (name, d, shift, set) in knobs() {
        let lane = with_lane(everything_on(), set, AutomationTrack::constant(d));
        let mut knob = everything_on();
        shift(&mut knob, d);
        assert_same(&video_terms(&lane, 40.0), &video_terms(&knob, 40.0), &format!("{name}: video stage"));
    }
}

#[test]
fn a_constant_lane_moves_the_head_pickup_as_its_knob_does() {
    for (name, d, shift, set) in knobs() {
        let lane = with_lane(everything_on(), set, AutomationTrack::constant(d));
        let mut knob = everything_on();
        shift(&mut knob, d);
        for g0 in [0, 3_000_017] {
            assert_same(&pickup(&lane, g0), &pickup(&knob, g0), &format!("{name}: head pickup at {g0}"));
        }
    }
}

#[test]
fn a_constant_lane_moves_the_sound_as_its_knob_does() {
    for (name, d, shift, set) in knobs() {
        let lane = with_lane(everything_on(), set, AutomationTrack::constant(d));
        let mut knob = everything_on();
        shift(&mut knob, d);
        for start in [0, 61_003] {
            assert_same(&audio(&lane, start), &audio(&knob, start), &format!("{name}: sound at {start}"));
        }
    }
}

#[test]
fn a_constant_lane_moves_the_picture_tube_as_its_knob_does() {
    for (name, d, shift, set) in knobs() {
        let lane = with_lane(everything_on(), set, AutomationTrack::constant(d));
        let mut knob = everything_on();
        shift(&mut knob, d);
        assert_same(&stray(&lane), &stray(&knob), &format!("{name}: picture tube"));
    }
}

#[test]
fn a_lane_switches_on_a_source_whose_knob_is_at_zero() {
    let mut off = everything_on();
    off.mains.ground_loop_mv = 0.0;
    off.mains.stray_field_ut = 0.0;
    off.mains.dimmer_angle_deg = 0.0;
    off.radio.field_vpm = 0.0;
    let cases: [(fn(&mut InterferenceParams), fn(&mut InterferenceLanes, AutomationTrack), f64); 4] = [
        (|p| p.mains.ground_loop_mv = 120.0, |l, t| l.ground_loop_mv = Some(t), 120.0),
        (|p| p.mains.stray_field_ut = 25.0, |l, t| l.stray_field_ut = Some(t), 25.0),
        (|p| p.mains.dimmer_angle_deg = 30.0, |l, t| l.dimmer_angle_deg = Some(t), 30.0),
        (|p| p.radio.field_vpm = 3.5, |l, t| l.radio_field_vpm = Some(t), 3.5),
    ];
    for (k, (set_knob, set_lane, d)) in cases.into_iter().enumerate() {
        let lane = with_lane(off.clone(), set_lane, AutomationTrack::constant(d));
        let mut knob = off.clone();
        set_knob(&mut knob);
        assert_same(&video_terms(&lane, 40.0), &video_terms(&knob, 40.0), &format!("case {k}: video stage"));
        assert_same(&pickup(&lane, 0), &pickup(&knob, 0), &format!("case {k}: head pickup"));
        assert_same(&audio(&lane, 0), &audio(&knob, 0), &format!("case {k}: sound"));
        assert_same(&stray(&lane), &stray(&knob), &format!("case {k}: picture tube"));
    }
}

// ------------------------------------------------------------------------------ lanes move in time

/// A lane that holds 0 and steps to `d` at frame `at`.
fn step(at: f64, d: f64) -> AutomationTrack {
    AutomationTrack::new(vec![Keyframe::hold(0.0, 0.0), Keyframe::hold(at, d)])
}

/// The decoder line whose first pixel sits at frame position `f`.
fn line_at_frame(f: f64) -> f64 {
    f / FRAME_RATE * FS_RF / OS as f64 / LINE_PX
}

#[test]
fn a_stepped_lane_acts_from_its_frame_on_and_not_before() {
    let at = 8.0;
    for (name, d, shift, set) in knobs() {
        let lane = with_lane(everything_on(), set, step(at, d));
        let mut moved = everything_on();
        shift(&mut moved, d);
        let before = line_at_frame(at - 1.0);
        let after = line_at_frame(at + 0.5);
        assert_same(&video_terms(&lane, before), &video_terms(&everything_on(), before), &format!("{name}: before the step"));
        assert_same(&video_terms(&lane, after), &video_terms(&moved, after), &format!("{name}: after the step"));
        // the sound buffer spans about six frames, so it starts well before the step to end before it
        let before_s = ((at - 7.0) / FRAME_RATE * AUDIO_RATE) as i64;
        // a half cycle whose zero crossing comes just before the step fires at its old angle up to a
        // half cycle later and rings on, so the sound is compared from half a frame after the step
        let after_s = ((at + 0.5) / FRAME_RATE * AUDIO_RATE) as i64;
        assert_same(&audio(&lane, before_s), &audio(&everything_on(), before_s), &format!("{name}: sound before the step"));
        assert_same(&audio(&lane, after_s), &audio(&moved, after_s), &format!("{name}: sound after the step"));
    }
}

#[test]
fn a_moving_lane_moves_the_hum_within_a_frame() {
    // a ramp over two frames with only the ground loop on: the hum in the lines of the second half
    // of a frame is larger than in its first (120 mV rising to 213, against 280 rising to 370)
    let mut hum_only = everything_on();
    hum_only.phone.mode = PhoneMode::Off;
    hum_only.radio.modulation = RadioMod::Off;
    hum_only.mains.dimmer_angle_deg = 0.0;
    let lane = with_lane(hum_only, |l, t| l.ground_loop_mv = Some(t), AutomationTrack::linear_ramp(4.0, -150.0, 6.0, 250.0));
    // the offsets are the second half of each line's terms
    let peak = |line: f64| video_terms(&lane, line).chunks(WIDTH).skip(1).step_by(2).flatten().fold(0.0f32, |m, v| m.max(v.abs()));
    let early = peak(line_at_frame(4.6));
    let late = peak(line_at_frame(5.4));
    assert!(late > 1.4 * early, "the hum follows the ramp: {early} then {late}");
}

// ----------------------------------------------------------------------- through the whole chain

fn pristine(seed: u64) -> Params {
    config::build(Some("pristine"), "", seed).unwrap()
}

/// The pixels of each frame a session gives.
fn pixels(frames: Vec<Frame>) -> Vec<u8> {
    frames.into_iter().flat_map(|f| f.rgb).collect()
}

fn run(p: Params, schedule: Option<AutomationSchedule>, frames: usize) -> Vec<u8> {
    let input: Vec<Frame> = (0..frames).map(|_| flat_frame(160)).collect();
    pixels(match schedule {
        Some(s) => Session::run_with_automation(p, &input, s),
        None => Session::run(p, &input),
    })
}

fn schedule(name: &str, track: AutomationTrack) -> AutomationSchedule {
    let mut s = AutomationSchedule::new();
    s.set_track(name, track);
    s
}

#[test]
fn a_constant_lane_from_the_schedule_gives_the_picture_of_the_knob_moved() {
    let mut knob = pristine(4);
    knob.interference.mains.ground_loop_mv = 200.0;
    let lane = run(pristine(4), Some(schedule("ground_loop_mv", AutomationTrack::constant(200.0))), 3);
    assert_same(&lane, &run(knob, None, 3), "the lane against the knob");
    assert_differs(&lane, &run(pristine(4), None, 3), "the lane reaches the picture");
}

#[test]
fn a_lane_from_the_schedule_steps_the_picture_at_its_frame() {
    let lane = run(pristine(6), Some(schedule("ground_loop_mv", step(4.0, 250.0))), 6);
    let plain = run(pristine(6), None, 6);
    let frame = lane.len() / 6;
    assert_same(&lane[..2 * frame], &plain[..2 * frame], "frames before the step");
    assert_differs(&lane[5 * frame..], &plain[5 * frame..], "a frame after the step");
}

/// Push every frame through a session and collect what it gives.
fn drive(mut s: Session, input: &[Frame]) -> Vec<Frame> {
    let mut out = Vec::new();
    for f in input {
        s.push(f);
        while s.ready() > 0 {
            out.extend(s.process(2));
        }
    }
    s.finish();
    while s.ready() > 0 {
        out.extend(s.process(2));
    }
    out
}

#[test]
fn a_session_started_later_reads_lanes_at_its_absolute_frames() {
    let s = schedule("ground_loop_mv", step(14.0, 250.0));
    let input: Vec<Frame> = (0..6).map(|_| flat_frame(160)).collect();
    let a = pixels(drive(Session::with_start(pristine(7), 10).with_automation(s), &input));
    let b = pixels(drive(Session::with_start(pristine(7), 10), &input));
    let frame = a.len() / 6;
    assert_same(&a[..2 * frame], &b[..2 * frame], "frames 10 and 11 come before the step at 14");
    assert_differs(&a[5 * frame..], &b[5 * frame..], "frame 15 comes after it");
}

#[test]
fn the_sound_processor_takes_the_lanes_of_the_params_it_is_built_from() {
    let mut knob = pristine(8);
    knob.interference.mains.ground_loop_mv = 200.0;
    let mut lane = pristine(8);
    lane.interference.lanes = InterferenceLanes::from_schedule(&schedule("ground_loop_mv", AutomationTrack::constant(200.0)), FRAME_RATE).map(Arc::new);
    let tone: Vec<f32> = (0..9_600).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
    let a = AudioProcessor::new(&lane, AUDIO_RATE, 1).process(&tone, 0);
    let b = AudioProcessor::new(&knob, AUDIO_RATE, 1).process(&tone, 0);
    assert_same(&a, &b, "sound with the lane against the knob");
}

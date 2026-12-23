//! The linear sound reads the lift of the tape's top edge: a spacing that falls off across the
//! audio band, so it dulls the highs, most on the outer stereo track, and follows the tension lane.

use std::f64::consts::PI;

use vhsphys_core::audio::AudioProcessor;
use vhsphys_core::automation::{AutomationSchedule, AutomationTrack};
use vhsphys_core::condition::*;
use vhsphys_core::consts::FRAME_RATE;
use vhsphys_core::pipeline::Params;

const RATE: f64 = 48_000.0;
const SEED: u64 = 5;

fn condition(tension_error: f64, tape_stretch: f64) -> Params {
    Condition { tension_error, tape_stretch, deck_age_years: 15.0, ..Condition::default() }.to_params(SEED)
}

fn with_edge(p: &Params, edge_um: f64) -> Params {
    let mut q = p.clone();
    q.tape.edge_top_um = edge_um;
    q
}

fn with_lane(p: &Params, track: AutomationTrack) -> Params {
    let mut schedule = AutomationSchedule::new();
    schedule.set_track("tension_error", track);
    let mut q = p.clone();
    q.attach_sound_lanes(&schedule);
    assert!(q.mech.tension_lane.is_some(), "a condition's parameters take the tension lane");
    q
}

fn tone(f: f64, secs: f64, channels: usize) -> Vec<f32> {
    (0..(secs * RATE) as usize).flat_map(|n| std::iter::repeat_n((0.2 * (2.0 * PI * f * n as f64 / RATE).sin()) as f32, channels)).collect()
}

fn run(p: &Params, x: &[f32], channels: usize) -> Vec<f32> {
    AudioProcessor::new(p, RATE, channels).process(x, 0)
}

/// Level (dB, against an arbitrary reference) of the energy within 50 Hz of `f` in channel `c`
/// of `y`, over the half second (or more) from `from` to `to` seconds.
fn level_db(y: &[f32], channels: usize, c: usize, f: f64, from: f64, to: f64) -> f64 {
    let x: Vec<f64> = y.chunks(channels).skip((from * RATE) as usize).take(((to - from) * RATE) as usize).map(|v| v[c] as f64).collect();
    let n = x.len() as f64;
    // a Hann window keeps the energy of the tone inside the band
    let windowed: Vec<f64> = x.iter().enumerate().map(|(i, v)| v * (0.5 - 0.5 * (2.0 * PI * i as f64 / n).cos())).collect();
    let bin = RATE / n;
    let (lo, hi) = (((f - 50.0) / bin).ceil() as usize, ((f + 50.0) / bin).floor() as usize);
    let energy: f64 = (lo..=hi)
        .map(|k| {
            let w = 2.0 * PI * k as f64 / n;
            let (re, im) = windowed.iter().enumerate().fold((0.0, 0.0), |(re, im), (i, v)| (re + v * (w * i as f64).cos(), im + v * (w * i as f64).sin()));
            re * re + im * im
        })
        .sum();
    // per sample squared, so stretches of different length compare
    10.0 * (energy / (n * n)).max(1e-30).log10()
}

/// Level lost at `f` on channel `c` when the edge lifts `edge_um`.
fn loss_db(p: &Params, edge_um: f64, f: f64, channels: usize, c: usize) -> f64 {
    let x = tone(f, 1.5, channels);
    let level = |e: f64| level_db(&run(&with_edge(p, e), &x, channels), channels, c, f, 0.5, 1.5);
    level(0.0) - level(edge_um)
}

fn assert_same(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    let first = a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits());
    assert!(first.is_none(), "{what}: differ first at sample {first:?}");
}

#[test]
fn without_edge_lift_nothing_changes() {
    let x = tone(3000.0, 1.0, 2);
    let default = Params::default();
    assert_eq!(default.tape.edge_top_um, 0.0);
    assert_same(&run(&with_edge(&default, 0.0), &x, 2), &run(&default, &x, 2), "default parameters");

    let flat = condition(0.0, 0.0);
    assert_eq!(flat.tape.edge_top_um, 0.0);
    assert_same(&run(&with_edge(&flat, 0.0), &x, 2), &run(&flat, &x, 2), "no stretch and no tension error");
    let lane = with_lane(&flat, AutomationTrack::constant(0.0));
    assert_same(&run(&lane, &x, 2), &run(&flat, &x, 2), "a lane of zero on a flat edge");
}

#[test]
fn edge_lift_dulls_the_highs_and_spares_the_lows() {
    let p = condition(0.0, 0.0);
    let high = loss_db(&p, 1.0, 8000.0, 1, 0);
    assert!((1.0..=4.0).contains(&high), "8 kHz lost {high:.2} dB");
    let low = loss_db(&p, 1.0, 300.0, 1, 0);
    assert!(low.abs() < 0.3, "300 Hz lost {low:.2} dB");
}

#[test]
fn the_outer_stereo_track_loses_more_than_the_inner() {
    let p = condition(0.0, 0.0);
    let (outer, inner) = (loss_db(&p, 1.0, 8000.0, 2, 0), loss_db(&p, 1.0, 8000.0, 2, 1));
    assert!(outer - inner >= 3.0, "8 kHz lost {outer:.2} dB outside and {inner:.2} dB inside");
}

#[test]
fn a_slack_tension_lane_dulls_the_sound_as_it_goes() {
    let mut p = condition(0.0, 0.0);
    // only the edge may change the level from one end of the run to the other
    p.audio.wow_gain = 0.0;
    p.audio.flutter_gain = 0.0;
    p.tape.defects_per_mm2 = 0.0;
    let q = with_lane(&p, AutomationTrack::linear_ramp(0.0, 0.0, 3.0 * FRAME_RATE, -0.8));
    let y = run(&q, &tone(8000.0, 3.0, 1), 1);
    let (first, last) = (level_db(&y, 1, 0, 8000.0, 0.1, 1.0), level_db(&y, 1, 0, 8000.0, 2.0, 3.0));
    assert!(first - last >= 1.0, "8 kHz went from {first:.2} to {last:.2} dB");
}

#[test]
fn a_constant_tension_lane_is_the_knob_moved() {
    let p = condition(-0.1, 0.3);
    let target = condition(-0.1 - 0.5, 0.3);
    assert!(target.tape.edge_top_um > p.tape.edge_top_um, "the move lifts the edge");
    let x = tone(8000.0, 2.0, 2);
    let lane = run(&with_lane(&p, AutomationTrack::constant(-0.5)), &x, 2);
    assert_same(&lane, &run(&target, &x, 2), "a constant lane");
    assert!(lane != run(&p, &x, 2), "the lane moves the sound");
}

#[test]
fn any_split_gives_the_same_sound() {
    let p = condition(0.0, 0.3);
    let q = with_lane(&p, AutomationTrack::linear_ramp(0.0, 0.0, 3.0 * FRAME_RATE, -0.8));
    let x = tone(5000.0, 3.0, 2);
    let whole = run(&q, &x, 2);
    for block in [1_000, 4_096, 48_000] {
        let mut ap = AudioProcessor::new(&q, RATE, 2);
        let split: Vec<f32> = x.chunks(2 * block).enumerate().flat_map(|(i, part)| ap.process(part, (i * block) as i64)).collect();
        assert_same(&split, &whole, &format!("blocks of {block}"));
    }
    // A second processor joins part way. The playback filters remember what they have read
    // (rounding included), so the two agree to the bit only if that is nothing: no hiss or hum,
    // and a programme that is silent until after the join.
    let mut quiet = q.clone();
    quiet.audio.hiss_head = 0.0;
    quiet.audio.hiss_tape = 0.0;
    quiet.deck.supply.hum_ire = 0.0;
    let start = (1.3 * RATE) as usize;
    let mut late = x.clone();
    late[..2 * (start + 1000)].fill(0.0);
    let whole = run(&quiet, &late, 2);
    let joined = AudioProcessor::new(&quiet, RATE, 2).process(&late[2 * start..], start as i64);
    assert!(joined.iter().any(|v| v.abs() > 0.05), "the programme plays after the join");
    assert_same(&joined, &whole[2 * start..], "started 1.3 s in");
}

#[test]
fn the_hifi_sound_ignores_the_edge() {
    let mut p = condition(0.0, 0.0);
    p.audio.hifi = true;
    // the lane also moves the flutter, which the drum servo does not wholly remove
    p.audio.flutter_gain = 0.0;
    // A lane lifts the edge under the audio head alone: the knob's lift is also that of the
    // picture's tracks, and so of the Hi-Fi carriers recorded along them.
    let lifted = with_lane(&p, AutomationTrack::constant(-2.0 / 3.0));
    let lane = lifted.mech.tension_lane.as_ref().unwrap();
    assert!((lane.edge_top_um_at(0.0) - 1.0).abs() < 1e-12, "the lane lifts the edge 1 um");

    let ap = AudioProcessor::new(&p, RATE, 2);
    assert!((-2..120).all(|n| ap.plays_hifi(n)), "Hi-Fi holds lock throughout");
    let x = tone(8000.0, 1.5, 2);
    assert_same(&run(&lifted, &x, 2), &run(&p, &x, 2), "Hi-Fi");

    // the same lift does reach the linear track
    let mut linear = lifted.clone();
    linear.audio.hifi = false;
    let mut flat = p.clone();
    flat.audio.hifi = false;
    assert!(run(&linear, &x, 2) != run(&flat, &x, 2), "the linear track hears the edge");
}
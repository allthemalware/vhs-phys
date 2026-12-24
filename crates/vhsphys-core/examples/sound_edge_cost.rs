//! What the lifted tape edge costs the linear sound: a fixed lift needs one loss filter bank,
//! while a tension lane that keeps moving the lift rebuilds banks every few milliseconds. Run with
//! `cargo run --release -p vhsphys-core --example sound_edge_cost`.

use std::f64::consts::PI;
use std::hint::black_box;
use std::time::Instant;
use vhsphys_core::audio::AudioProcessor;
use vhsphys_core::automation::{AutomationSchedule, AutomationTrack, Interpolation, Keyframe};
use vhsphys_core::condition::Condition;
use vhsphys_core::consts::FRAME_RATE;
use vhsphys_core::pipeline::Params;

const RATE: f64 = 48_000.0;
const CHANNELS: usize = 2;
const SECONDS: f64 = 20.0;
const SEED: u64 = 5;
/// Tones of the mix (Hz) and the amplitude of each.
const TONES_HZ: [f64; 3] = [300.0, 3000.0, 9000.0];
const TONE_AMP: f64 = 0.1;
/// Stretch of the tape, which keeps the edge lifted whatever the tension.
const STRETCH: f64 = 0.3;
/// Defect density of the cases with defects, per mm^2 (a badly stored tape).
const DEFECTS_PER_MM2: f64 = 0.05;
/// The lane's sine (Hz). It runs between no error and the slackest tape, the side on which the
/// tension lifts the top edge, so the lift never rests.
const LANE_HZ: f64 = 0.5;
const LANE_SLACKEST: f64 = -1.0;
/// Tension error of the constant lift: the middle of the lane's swing.
const CONSTANT_ERROR: f64 = LANE_SLACKEST / 2.0;
/// Runs of each case; the fastest is reported, as the one least disturbed by the machine.
const RUNS: usize = 3;

fn params(tension_error: f64, defects_per_mm2: f64) -> Params {
    let mut p = Condition { tension_error, tape_stretch: STRETCH, deck_age_years: 15.0, ..Condition::default() }.to_params(SEED);
    p.tape.defects_per_mm2 = defects_per_mm2;
    p
}

/// A lane swinging as a sine: cosine-eased keyframes at its turning points.
fn swinging_lane() -> AutomationTrack {
    let half_period = 0.5 / LANE_HZ;
    let turns = (SECONDS / half_period).ceil() as usize + 1;
    AutomationTrack::new(
        (0..=turns)
            .map(|i| Keyframe::new(i as f64 * half_period * FRAME_RATE, if i % 2 == 0 { 0.0 } else { LANE_SLACKEST }, Interpolation::Cosine))
            .collect(),
    )
}

fn seconds(p: &Params, x: &[f32]) -> f64 {
    (0..RUNS)
        .map(|_| {
            let mut ap = AudioProcessor::new(p, RATE, CHANNELS);
            let t = Instant::now();
            black_box(ap.process(x, 0));
            t.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

fn main() {
    let x: Vec<f32> = (0..(SECONDS * RATE) as usize)
        .flat_map(|n| {
            let v: f64 = TONES_HZ.iter().map(|f| TONE_AMP * (2.0 * PI * f * n as f64 / RATE).sin()).sum();
            [v as f32; CHANNELS]
        })
        .collect();
    println!("linear sound, {CHANNELS} channels, {RATE} Hz, {SECONDS} s of tones; best of {RUNS} runs");
    for defects in [0.0, DEFECTS_PER_MM2] {
        let mut flat = params(0.0, defects);
        flat.tape.edge_top_um = 0.0;
        let constant = params(CONSTANT_ERROR, defects);
        let mut moving = params(0.0, defects);
        let mut schedule = AutomationSchedule::new();
        schedule.set_track("tension_error", swinging_lane());
        moving.attach_sound_lanes(&schedule);
        assert!(moving.mech.tension_lane.is_some(), "the lane is attached");

        println!("\ndefects: {defects} per mm^2");
        let cases = [("no lift", &flat), ("constant lift", &constant), ("moving lane", &moving)];
        let took: Vec<f64> = cases
            .iter()
            .map(|(name, p)| {
                let s = seconds(p, &x);
                println!("  {name:<14} {s:7.3} s  {:7.1} x real time", SECONDS / s);
                s
            })
            .collect();
        println!("  moving lane over constant lift: {:+.1} %", 100.0 * (took[2] / took[1] - 1.0));
    }
}

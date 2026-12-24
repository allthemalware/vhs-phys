//! The linear sound, frozen bit for bit over lifted tape edges: none, a fixed lift, and tension
//! lanes that move the lift smoothly, in steps, in ramps and back to a flat edge. A change that is
//! meant to leave the sound alone (a cache, a faster filter build, another order of work) must
//! leave every figure in `FROZEN` as it is.
//!
//! To freeze a deliberate change of the model, run
//! `cargo test --release -p vhsphys-core --test sound_bit_identity -- --ignored --nocapture`
//! and paste the table it prints over `FROZEN`.

use std::f64::consts::PI;
use vhsphys_core::audio::AudioProcessor;
use vhsphys_core::automation::{AutomationSchedule, AutomationTrack, Interpolation, Keyframe};
use vhsphys_core::condition::Condition;
use vhsphys_core::consts::FRAME_RATE;
use vhsphys_core::pipeline::Params;

/// Length of every clip (s): several turns of the faster lanes and hundreds of lift instants.
const SECONDS: f64 = 2.0;
/// Tones of the mix (Hz) and the amplitude of each.
const TONES_HZ: [f64; 3] = [300.0, 3000.0, 9000.0];
const TONE_AMP: f64 = 0.1;
/// Stretch of the tape, which keeps the edge lifted whatever the tension.
const STRETCH: f64 = 0.3;
/// Defect density of a badly stored tape, and one dense enough that the head meets dirt in
/// most lift intervals of a short clip (per mm^2).
const DEFECTS_FEW: f64 = 0.05;
const DEFECTS_MANY: f64 = 3.0;
/// The slackest tension error the lanes reach, the side on which the top edge lifts, and the
/// tight side, on which a tape without stretch lies flat.
const SLACKEST: f64 = -1.0;
const TIGHT: f64 = 0.6;
/// Frames of input per call when a clip is streamed: odd, so the calls split lift intervals.
const STREAM_CHUNK: usize = 1237;

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

fn fnv_f32(v: &[f32]) -> u64 {
    let mut h = FNV_OFFSET;
    for b in v.iter().flat_map(|x| x.to_bits().to_le_bytes()) {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn tones(rate: f64, channels: usize) -> Vec<f32> {
    (0..(SECONDS * rate) as usize)
        .flat_map(|n| {
            let v: f64 = TONES_HZ.iter().enumerate().map(|(i, f)| TONE_AMP * (2.0 * PI * f * n as f64 / rate + i as f64).sin()).sum();
            (0..channels).map(move |c| (v * (1.0 - 0.2 * c as f64)) as f32)
        })
        .collect()
}

fn params(tension_error: f64, stretch: f64, defects: f64, seed: u64) -> Params {
    let mut p = Condition { tension_error, tape_stretch: stretch, deck_age_years: 15.0, ..Condition::default() }.to_params(seed);
    p.tape.defects_per_mm2 = defects;
    p
}

/// Keyframes at the given times (s) and values.
fn lane(points: &[(f64, f64, Interpolation)]) -> AutomationTrack {
    AutomationTrack::new(points.iter().map(|&(t, v, i)| Keyframe::new(t * FRAME_RATE, v, i)).collect())
}

/// A sine between no error and the slackest tape, `hz` turns a second.
fn swinging(hz: f64) -> AutomationTrack {
    let half = 0.5 / hz;
    let turns = (SECONDS / half).ceil() as usize + 1;
    lane(&(0..=turns).map(|i| (i as f64 * half, if i % 2 == 0 { 0.0 } else { SLACKEST }, Interpolation::Cosine)).collect::<Vec<_>>())
}

/// Holds, ramps and a smooth swing that crosses to the tight side, where the edge lies flat.
fn stepped() -> AutomationTrack {
    lane(&[
        (0.0, -0.3, Interpolation::Hold),
        (0.35, SLACKEST, Interpolation::Linear),
        (0.8, -0.2, Interpolation::Hold),
        (1.1, TIGHT, Interpolation::Smooth),
        (1.5, SLACKEST, Interpolation::Linear),
        (1.9, 0.0, Interpolation::Hold),
    ])
}

fn with_lane(mut p: Params, track: AutomationTrack) -> Params {
    let mut schedule = AutomationSchedule::new();
    schedule.set_track("tension_error", track);
    p.attach_sound_lanes(&schedule);
    assert!(p.mech.tension_lane.is_some(), "the lane is attached");
    p
}

/// The whole clip in one call.
fn whole(p: &Params, rate: f64, channels: usize) -> u64 {
    let x = tones(rate, channels);
    fnv_f32(&AudioProcessor::new(p, rate, channels).process(&x, 0))
}

/// The same clip fed in odd chunks, each starting where the last ended.
fn streamed(p: &Params, rate: f64, channels: usize) -> u64 {
    let x = tones(rate, channels);
    let mut ap = AudioProcessor::new(p, rate, channels);
    let mut out = Vec::with_capacity(x.len());
    for (k, chunk) in x.chunks(STREAM_CHUNK * channels).enumerate() {
        out.extend(ap.process(chunk, (k * STREAM_CHUNK) as i64));
    }
    fnv_f32(&out)
}

type Case = (&'static str, Box<dyn Fn() -> u64>);

fn cases() -> Vec<Case> {
    let mut v: Vec<Case> = Vec::new();
    macro_rules! case {
        ($name:literal, $f:expr) => {
            v.push(($name, Box::new(|| $f)));
        };
    }
    case!("flat-edge", {
        let mut p = params(0.0, STRETCH, 0.0, 5);
        p.tape.edge_top_um = 0.0;
        whole(&p, 48_000.0, 2)
    });
    case!("fixed-lift", whole(&params(SLACKEST / 2.0, STRETCH, 0.0, 5), 48_000.0, 2));
    case!("fixed-lift-dirty", whole(&params(SLACKEST / 2.0, STRETCH, DEFECTS_MANY, 6), 48_000.0, 2));
    case!("swing-clean", whole(&with_lane(params(0.0, STRETCH, 0.0, 5), swinging(0.5)), 48_000.0, 2));
    case!("swing-few-defects", whole(&with_lane(params(0.0, STRETCH, DEFECTS_FEW, 5), swinging(0.5)), 48_000.0, 2));
    case!("swing-many-defects", whole(&with_lane(params(0.0, STRETCH, DEFECTS_MANY, 7), swinging(1.3)), 48_000.0, 2));
    case!("swing-mono-44k1", whole(&with_lane(params(0.0, STRETCH, DEFECTS_MANY, 8), swinging(0.9)), 44_100.0, 1));
    case!("swing-streamed", streamed(&with_lane(params(0.0, STRETCH, DEFECTS_MANY, 7), swinging(1.3)), 48_000.0, 2));
    case!("stepped-clean", whole(&with_lane(params(0.0, 0.0, 0.0, 9), stepped()), 48_000.0, 2));
    case!("stepped-dirty-96k", whole(&with_lane(params(0.0, 0.0, DEFECTS_MANY, 10), stepped()), 96_000.0, 2));
    case!("stepped-streamed", streamed(&with_lane(params(0.0, 0.0, DEFECTS_MANY, 10), stepped()), 48_000.0, 2));
    v
}

fn run_all() -> Vec<(&'static str, u64)> {
    cases().into_iter().map(|(name, f)| (name, f())).collect()
}

const FROZEN: &[(&str, u64)] = &[
    ("flat-edge", 0xd572fa6546c3db73),
    ("fixed-lift", 0x384cd756e20d4671),
    ("fixed-lift-dirty", 0x2bb3f0b6ab40d864),
    ("swing-clean", 0xf54d964aa39df8a1),
    ("swing-few-defects", 0xe1ffa2ff7884696d),
    ("swing-many-defects", 0x0d187d7f00c50c70),
    ("swing-mono-44k1", 0x3f5c39b9e1a06844),
    ("swing-streamed", 0x0d187d7f00c50c70),
    ("stepped-clean", 0x9270f591d0e9f483),
    ("stepped-dirty-96k", 0xf0d3216308cf18ae),
    ("stepped-streamed", 0x07ccef8c26661d1f),
];

#[test]
fn every_frozen_sound_is_bit_identical() {
    let got = run_all();
    assert_eq!(got.len(), FROZEN.len(), "the table and the cases have different lengths; refreeze (see the file header)");
    let wrong: Vec<String> = got
        .iter()
        .zip(FROZEN.iter())
        .filter(|(g, f)| g != f)
        .map(|(g, f)| format!("{}: {:#018x}, frozen {:#018x} ({})", g.0, g.1, f.1, f.0))
        .collect();
    assert!(wrong.is_empty(), "the sound changed in {} of {} cases:\n{}", wrong.len(), got.len(), wrong.join("\n"));
}

/// The dirty cases differ from their clean twins, so the filters for dirt are really built and
/// used; and a streamed clip matches the same clip in one call.
#[test]
fn the_cases_reach_the_paths_they_name() {
    let got: std::collections::HashMap<_, _> = run_all().into_iter().collect();
    let clean = whole(&with_lane(params(0.0, STRETCH, 0.0, 7), swinging(1.3)), 48_000.0, 2);
    assert_ne!(got["swing-many-defects"], clean, "dirt changes the sound under a moving lane");
    assert_eq!(got["swing-streamed"], got["swing-many-defects"], "streaming leaves the sound as it is");
    assert_eq!(got["stepped-streamed"], whole(&with_lane(params(0.0, 0.0, DEFECTS_MANY, 10), stepped()), 48_000.0, 2), "streaming a stepped lane");
}

#[test]
#[ignore = "prints the table to paste over FROZEN"]
fn print_the_table() {
    println!("const FROZEN: &[(&str, u64)] = &[");
    for (name, h) in run_all() {
        println!("    ({name:?}, {h:#018x}),");
    }
    println!("];");
}

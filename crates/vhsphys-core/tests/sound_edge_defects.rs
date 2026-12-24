//! Tape defects and the lifted top edge act on the linear sound together: the defects stay where
//! they are on the tape, the lift adds to their loss, and the tension lane carries both.

use std::f64::consts::PI;

use vhsphys_core::audio::AudioProcessor;
use vhsphys_core::automation::{AutomationSchedule, AutomationTrack};
use vhsphys_core::condition::*;
use vhsphys_core::consts::FRAME_RATE;
use vhsphys_core::pipeline::Params;

const RATE: f64 = 48_000.0;
const SEED: u64 = 5;
/// A tone the lifted edge clearly attenuates.
const HIGH_HZ: f64 = 8000.0;
/// Edge lift of the direct comparisons, um.
const LIFT_UM: f64 = 2.0;
/// Defects dense enough that many pass the audio head in a few seconds, per mm^2.
const DENSE: f64 = 5.0;
/// Defects sparse enough that their dips mostly stand apart, per mm^2.
const SPARSE: f64 = 0.3;
/// Window of the tone's envelope: four periods of the high tone, in samples.
const ENVELOPE_LEN: usize = 24;
/// A dip is where the envelope falls below this share of its median: well under the ripple of a
/// clean stretch without hiss, which is about a thousandth.
const DIP_SHARE: f64 = 0.99;
/// Samples searched beyond each end of a dip for its minimum with the edge lifted.
const DIP_MARGIN: usize = 24;
/// Start-up of the level control and filters left out of the measurements, s.
const SETTLE_S: f64 = 0.5;

fn condition(tension_error: f64, tape_stretch: f64) -> Params {
    Condition { tension_error, tape_stretch, deck_age_years: 15.0, ..Condition::default() }.to_params(SEED)
}

/// A flat, steady deck without hiss or hum, so only the tape moves the level of a tone.
fn quiet() -> Params {
    let mut p = condition(0.0, 0.0);
    p.audio.hiss_head = 0.0;
    p.audio.hiss_tape = 0.0;
    p.audio.wow_gain = 0.0;
    p.audio.flutter_gain = 0.0;
    p.deck.supply.hum_ire = 0.0;
    p
}

fn with_defects(p: &Params, per_mm2: f64) -> Params {
    let mut q = p.clone();
    q.tape.defects_per_mm2 = per_mm2;
    q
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

fn assert_same(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    let first = a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits());
    assert!(first.is_none(), "{what}: differ first at sample {first:?}");
}

/// Level (dB) of a mono signal once it has settled.
fn level_db(y: &[f32]) -> f64 {
    let y = &y[(SETTLE_S * RATE) as usize..];
    10.0 * (y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / y.len() as f64).log10()
}

/// Amplitude of the tone at `f` around each sample of `y`, from a window centred on it.
fn envelope(y: &[f32], f: f64) -> Vec<f64> {
    let window: Vec<f64> = (0..=ENVELOPE_LEN).map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f64 + 0.5) / (ENVELOPE_LEN + 1) as f64).cos()).collect();
    let gain = 2.0 / window.iter().sum::<f64>();
    let half = ENVELOPE_LEN / 2;
    (0..y.len())
        .map(|n| {
            if n < half || n + half >= y.len() {
                return 0.0;
            }
            let (re, im) = window.iter().enumerate().fold((0.0, 0.0), |(re, im), (i, w)| {
                let k = n - half + i;
                let phase = 2.0 * PI * f * k as f64 / RATE;
                (re + w * y[k] as f64 * phase.cos(), im + w * y[k] as f64 * phase.sin())
            });
            gain * f64::hypot(re, im)
        })
        .collect()
}

/// Stretches of the settled part of `env` below `DIP_SHARE` of its median, as `(first, end)`.
fn dips(env: &[f64]) -> Vec<(usize, usize)> {
    let (from, to) = ((SETTLE_S * RATE) as usize, env.len() - ENVELOPE_LEN - DIP_MARGIN);
    let mut sorted = env[from..to].to_vec();
    sorted.sort_by(f64::total_cmp);
    let floor = DIP_SHARE * sorted[sorted.len() / 2];
    let mut out = vec![];
    let mut start = None;
    for (n, &e) in env.iter().enumerate().take(to).skip(from) {
        match (start, e < floor) {
            (None, true) => start = Some(n),
            (Some(a), false) => {
                out.push((a, n));
                start = None;
            }
            _ => {}
        }
    }
    out
}

fn minimum_at(env: &[f64], a: usize, b: usize) -> usize {
    (a..b).min_by(|&i, &j| env[i].total_cmp(&env[j])).expect("a stretch of samples")
}

#[test]
fn defects_and_edge_lift_both_dull_a_high_tone() {
    let p = quiet();
    let x = tone(HIGH_HZ, 4.0, 1);
    let defects = run(&with_defects(&p, DENSE), &x, 1);
    let lift = run(&with_edge(&with_defects(&p, 0.0), LIFT_UM), &x, 1);
    let both = run(&with_edge(&with_defects(&p, DENSE), LIFT_UM), &x, 1);
    assert!(both != defects, "the lift changes a tape with defects");
    assert!(both != lift, "the defects change a lifted tape");
    let (d, l, b) = (level_db(&defects), level_db(&lift), level_db(&both));
    assert!(b < d - 0.5 && b < l - 0.01, "both {b:.3} dB, defects alone {d:.3} dB, lift alone {l:.3} dB");
}

#[test]
fn the_edge_lift_does_not_move_the_defect_dips_in_time() {
    let p = with_defects(&quiet(), SPARSE);
    let x = tone(HIGH_HZ, 6.0, 1);
    let flat = envelope(&run(&p, &x, 1), HIGH_HZ);
    let lifted = envelope(&run(&with_edge(&p, LIFT_UM), &x, 1), HIGH_HZ);
    let found = dips(&flat);
    assert!(found.len() >= 5, "only {} dips to compare", found.len());
    let moved: Vec<(usize, usize)> = found
        .iter()
        .map(|&(a, b)| (minimum_at(&flat, a, b), minimum_at(&lifted, a - DIP_MARGIN, b + DIP_MARGIN)))
        .filter(|(f, l)| f.abs_diff(*l) > 1)
        .collect();
    assert!(moved.is_empty(), "{} of {} dips moved (flat, lifted): {moved:?}", moved.len(), found.len());
}

#[test]
fn a_constant_tension_lane_is_the_knob_moved_on_a_tape_with_defects() {
    let p = with_defects(&condition(-0.1, 0.3), DENSE);
    let target = with_defects(&condition(-0.1 - 0.5, 0.3), DENSE);
    assert!(target.tape.edge_top_um > p.tape.edge_top_um, "the move lifts the edge");
    let x = tone(HIGH_HZ, 2.0, 2);
    let lane = run(&with_lane(&p, AutomationTrack::constant(-0.5)), &x, 2);
    assert_same(&lane, &run(&target, &x, 2), "a constant lane");
    assert!(lane != run(&p, &x, 2), "the lane moves the sound");
    assert!(lane != run(&with_lane(&with_defects(&p, 0.0), AutomationTrack::constant(-0.5)), &x, 2), "the defects are heard");
}

#[test]
fn a_moving_tension_lane_with_defects_gives_the_same_sound_however_it_is_split() {
    // sparse enough that some blocks meet no defect and others do
    let p = with_defects(&condition(0.0, 0.3), SPARSE);
    let track = AutomationTrack::linear_ramp(0.0, 0.0, 3.0 * FRAME_RATE, -0.8);
    let q = with_lane(&p, track.clone());
    let x = tone(5000.0, 3.0, 2);
    let whole = run(&q, &x, 2);
    assert!(whole != run(&with_lane(&with_defects(&p, 0.0), track), &x, 2), "the defects are heard");
    assert!(whole != run(&p, &x, 2), "the lane is heard");
    assert_same(&run(&q, &x, 2), &whole, "a second run with the same seed");

    let mut ap = AudioProcessor::new(&q, RATE, 2);
    let frames = x.len() / 2;
    let mut split = Vec::with_capacity(x.len());
    let mut at = 0;
    for len in [997, 4_096, frames] {
        let end = (at + len).min(frames);
        split.extend(ap.process(&x[2 * at..2 * end], at as i64));
        at = end;
    }
    assert_same(&split, &whole, "uneven blocks");
}

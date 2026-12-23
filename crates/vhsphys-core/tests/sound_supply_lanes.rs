//! Lanes on the deck's supply reach the sound: the hum on the linear track is the ripple the
//! supply gives at each instant with the sag and the mains frequency moved by their lanes, as the
//! hum bars in the picture are.

use std::f64::consts::PI;
use std::sync::Arc;

use vhsphys_core::audio::AudioProcessor;
use vhsphys_core::automation::AutomationTrack;
use vhsphys_core::condition::Condition;
use vhsphys_core::consts::FRAME_RATE;
use vhsphys_core::electronics::SupplyLanes;
use vhsphys_core::pipeline::Params;

const RATE: f64 = 48_000.0;
const SEED: u64 = 3;
/// The first half second holds the start-up of the filters; levels are read after it.
const SETTLE: usize = 24_000;

/// A tired linear supply: old capacitors, so the ripple is heard.
fn tired(mains_sag: f64, mains_hz: f64) -> Params {
    Condition { mains_sag, mains_hz, psu_smps: false, ..Condition::preset("dry-caps").unwrap() }.to_params(SEED)
}

fn with_lanes(p: &Params, sag: Option<AutomationTrack>, hz: Option<AutomationTrack>) -> Params {
    let mut q = p.clone();
    let knobs = p.supply_knobs.clone().expect("a condition keeps its supply knobs");
    q.deck.supply.lanes = Some(Arc::new(SupplyLanes { frame_rate: FRAME_RATE, knobs, mains_sag: sag, mains_hz: hz }));
    q
}

fn silence(secs: f64) -> Vec<f32> {
    vec![0.0; (secs * RATE) as usize]
}

fn run(p: &Params, secs: f64) -> Vec<f32> {
    AudioProcessor::new(p, RATE, 1).process(&silence(secs), 0)
}

/// Amplitude of the component at `f` (single-bin DFT over the slice).
fn amp_at(x: &[f32], f: f64) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for (n, v) in x.iter().enumerate() {
        let w = 2.0 * PI * f * n as f64 / RATE;
        re += *v as f64 * w.cos();
        im += *v as f64 * w.sin();
    }
    2.0 * (re * re + im * im).sqrt() / x.len() as f64
}

fn db(r: f64) -> f64 {
    20.0 * r.max(1e-12).log10()
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0.0, f64::max)
}

#[test]
fn lanes_that_stay_at_zero_leave_the_sound_as_the_knobs_give_it() {
    let p = tired(0.05, 60.0);
    let still = with_lanes(&p, Some(AutomationTrack::constant(0.0)), Some(AutomationTrack::constant(0.0)));
    let (a, b) = (run(&p, 3.0), run(&still, 3.0));
    assert!(max_diff(&a, &b) < 1e-6, "zero lanes changed the sound by {:.2e}", max_diff(&a, &b));
}

#[test]
fn a_sag_lane_gives_the_hum_of_the_knob_moved() {
    let p = tired(0.05, 60.0);
    let moved = tired(0.12, 60.0);
    let lane = with_lanes(&p, Some(AutomationTrack::constant(0.07)), None);
    let hum = |p: &Params| db(amp_at(&run(p, 8.0)[SETTLE..], 120.0));
    let (at_knob, at_moved, with_lane) = (hum(&p), hum(&moved), hum(&lane));
    assert!(at_moved > at_knob + 1.0, "a deeper sag hums more: {at_moved:.2} against {at_knob:.2} dBFS");
    assert!((with_lane - at_moved).abs() < 0.1, "the lane's hum {with_lane:.2} dBFS, the moved knob's {at_moved:.2} dBFS");
}

#[test]
fn a_frequency_lane_moves_the_hum_to_the_new_mains() {
    let p = tired(0.05, 60.0);
    let moved = tired(0.05, 61.5);
    let lane = with_lanes(&p, None, Some(AutomationTrack::constant(1.5)));
    let y = run(&lane, 8.0);
    let ym = run(&moved, 8.0);
    let (at_new, at_old) = (db(amp_at(&y[SETTLE..], 123.0)), db(amp_at(&y[SETTLE..], 120.0)));
    let at_moved = db(amp_at(&ym[SETTLE..], 123.0));
    assert!((at_new - at_moved).abs() < 0.2, "hum at 123 Hz: {at_new:.2} dBFS with the lane, {at_moved:.2} dBFS at 61.5 Hz mains");
    assert!(at_old < at_new - 20.0, "nothing is left at 120 Hz: {at_old:.2} dBFS against {at_new:.2} dBFS");
    let fundamental = (db(amp_at(&y[SETTLE..], 61.5)), db(amp_at(&ym[SETTLE..], 61.5)));
    assert!((fundamental.0 - fundamental.1).abs() < 0.2, "the mains fundamental moves too: {fundamental:?} dBFS");
}

#[test]
fn the_hum_follows_a_sag_ramp_while_the_tape_plays() {
    let p = tired(0.02, 60.0);
    let ramp = with_lanes(&p, Some(AutomationTrack::linear_ramp(0.0, 0.0, 8.0 * FRAME_RATE, 0.12)), None);
    let y = run(&ramp, 8.0);
    let second = |s: f64| db(amp_at(&y[(s * RATE) as usize..((s + 1.0) * RATE) as usize], 120.0));
    let (early, late) = (second(0.5), second(6.5));
    assert!(late > early + 2.0, "the hum grows with the sag: {early:.2} dBFS early, {late:.2} dBFS late");
}

#[test]
fn a_moving_lane_gives_the_same_sound_however_the_programme_is_split() {
    let p = tired(0.05, 60.0);
    let lanes = with_lanes(
        &p,
        Some(AutomationTrack::linear_ramp(0.0, 0.0, 120.0, 0.1)),
        Some(AutomationTrack::linear_ramp(30.0, -1.0, 150.0, 2.0)),
    );
    let x = silence(6.0);
    let whole = AudioProcessor::new(&lanes, RATE, 1).process(&x, 0);
    let mut ap = AudioProcessor::new(&lanes, RATE, 1);
    let mut split = Vec::with_capacity(x.len());
    let mut at = 0;
    for len in [7_919, 12_007, 1, 48_000, 31_337].into_iter().cycle() {
        if at >= x.len() {
            break;
        }
        let end = (at + len).min(x.len());
        split.extend(ap.process(&x[at..end], at as i64));
        at = end;
    }
    assert!(whole == split, "the split changed the sound by {:.2e}", max_diff(&whole, &split));
}

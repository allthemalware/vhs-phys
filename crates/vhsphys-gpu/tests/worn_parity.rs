//! Stages where a worn tape's weak carrier makes the card and the core part ways, bit for bit.

#![forbid(unsafe_code)]

mod common;

use vhsphys_core::consts::{rf_samples, FS_RF, RF_PER_LINE};
use vhsphys_core::electronics::{process_segment, DeckParams, SegmentOut};
use vhsphys_gpu::agc_doc::{level_like_core, AgcKernel, AgcParams};

/// Lines of carrier per test: long enough for the follower's rounding to add up.
const LINES: usize = 60;
/// Carrier frequency in Hz, inside the luma FM band.
const CARRIER_HZ: f64 = 3.9e6;
/// Carrier amplitude and noise deviation of a worn pass, close enough to trip the limiter.
const CARRIER_LEVEL: f64 = 0.30;
const NOISE_LEVEL: f32 = 0.12;
/// Depth and period (in lines) of the level swing the follower has to track.
const SWING_DEPTH: f64 = 0.6;
const SWING_LINES: f64 = 23.0;
/// Gain ahead of the follower; not a power of two, so its rounding matters.
const FM_GAIN: f64 = 1.37;
/// Samples at 12 x fsc the core averages for the follower's first level.
const FIRST_LEVEL_RF: usize = 4000;
/// Deterministic seed of the carrier noise.
const NOISE_SEED: u64 = 0x3057_0a6c;

/// A weak, noisy carrier whose level swings slowly.
fn worn_carrier() -> Vec<f32> {
    let n = LINES * RF_PER_LINE;
    let tau = std::f64::consts::TAU;
    let noise = common::gaussian_noise(n, NOISE_SEED, NOISE_LEVEL);
    noise
        .iter()
        .enumerate()
        .map(|(i, &w)| {
            let swing = (tau * i as f64 / (SWING_LINES * RF_PER_LINE as f64)).sin();
            let level = CARRIER_LEVEL * (1.0 + SWING_DEPTH * swing);
            (level * (tau * CARRIER_HZ * i as f64 / FS_RF).sin()) as f32 + w
        })
        .collect()
}

/// Deck with the AGC and the dropout detector on. The equaliser is out of the way so the
/// carrier reaches the AGC as it is.
fn deck() -> DeckParams {
    DeckParams {
        eq_peaks: Vec::new(),
        fm_gain: FM_GAIN,
        agc_enabled: true,
        doc_enabled: true,
        ..DeckParams::default()
    }
}

/// The core's deck from the dropout detector on, for a carrier that is already levelled.
fn deck_after_level(levelled: &[f32], p: &DeckParams) -> SegmentOut {
    let target = p.agc_target as f32;
    let rest = DeckParams {
        fm_gain: 1.0,
        agc_enabled: false,
        // Without its AGC the core takes the detector's levels as absolute ones.
        doc_trip: (p.doc_trip as f32 * target) as f64,
        doc_release: (p.doc_release as f32 * target) as f64,
        ..p.clone()
    };
    process_segment(levelled, &rest, 0)
}

/// The same follower in double precision, which does not share the core's rounding.
fn level_in_double(rf: &[f32], p: &AgcParams) -> Vec<f32> {
    let alpha = 1.0 - (-1.0 / (p.agc_ms * 1.0e-3 * p.fs_rf)).exp();
    let k = rf.len().min(rf_samples(FIRST_LEVEL_RF));
    let gained = |v: f32| v as f64 * p.fm_gain;
    let mut avg = rf[..k].iter().map(|&v| gained(v).abs()).sum::<f64>() / k as f64;
    rf.iter()
        .map(|&v| {
            let x = gained(v);
            let g = (p.reference / (avg * std::f64::consts::FRAC_PI_2))
                .clamp(p.min_gain, p.max_gain);
            avg += alpha * (x.abs() - avg);
            (x * g) as f32
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn agc_level_leaves_the_deck_output_of_the_core_unchanged() {
    let rf = worn_carrier();
    let deck = deck();
    let agc = AgcParams::from_deck(&deck, FS_RF);
    let core = process_segment(&rf, &deck, 0);

    let mut levelled = rf.clone();
    level_like_core(&mut levelled, &agc);
    let ours = deck_after_level(&levelled, &deck);
    assert!(bits(&ours.luma) == bits(&core.luma), "luma differs");
    assert!(bits(&ours.cunder) == bits(&core.cunder), "chroma differs");
    assert_eq!(ours.dropout, core.dropout);

    // The carrier has to be one on which a more precise follower ends up elsewhere, or the
    // comparison above would pass with any follower.
    let double = deck_after_level(&level_in_double(&rf, &agc), &deck);
    assert!(bits(&double.luma) != bits(&core.luma));
}

#[test]
fn agc_on_the_card_levels_bit_for_bit_as_the_core() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let rf = worn_carrier();
    let n = rf.len();
    let agc = AgcParams::from_deck(&deck(), FS_RF);
    let mut expected = rf.clone();
    level_like_core(&mut expected, &agc);

    let kernel = AgcKernel::new(&gpu, agc).expect("AGC kernel");
    let source = gpu.upload_f32(&rf, "worn_source");
    let input = gpu.storage_f32(n, "worn_input");
    let output = gpu.storage_f32(n, "worn_output");
    let after = gpu.storage_f32(n, "worn_after");
    let bytes = source.size();
    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("worn_agc"),
        });
    // Copies on both sides: the level has to see the work recorded before it, and the work
    // recorded after it has to see the level.
    encoder.copy_buffer_to_buffer(&source, 0, &input, 0, bytes);
    kernel
        .level_on_host(&gpu, &mut encoder, &input, &output, n)
        .expect("AGC level");
    encoder.copy_buffer_to_buffer(&output, 0, &after, 0, bytes);
    gpu.queue().submit(Some(encoder.finish()));

    let got = gpu.download_f32(&after, n);
    assert!(bits(&got) == bits(&expected), "levelled carrier differs");
}

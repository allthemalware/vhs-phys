#![forbid(unsafe_code)]

mod common;

use std::collections::HashMap;
use std::f64::consts::SQRT_2;
use std::sync::Arc;

use common::{get_gpu, max_abs, max_abs_error};
use vhsphys_core::interference_params::{InterferenceParams, MagnetKind, RadioMod};
use vhsphys_core::ntsc::pipeline::{PlaybackAccel, TrackControlInput};
use vhsphys_core::{ntsc, pal};
use vhsphys_gpu::discriminator::DiscriminatorWorkspace;
use vhsphys_gpu::playback::GpuPlaybackAccel;
use vhsphys_gpu::{
    FieldOutput, GpuError, GpuTransition, HeadConfig, PlaybackConfig, TrackData, TrackSource,
    VideoStandard, VramPlaybackEngine, convert_ntsc_transitions, convert_pal_transitions,
};

const STREAM_HEAD: u64 = 1;
const MIN_LATERAL_WEIGHT: f32 = 0.003;
const NOISE_FREE_CNR_DB: f64 = 400.0;

const LUMA_PARITY_TOL_IRE: f32 = 0.015;
const CUNDER_PARITY_TOL_IRE: f32 = 0.001;
const DOC_FRAC_TOL: f32 = 1e-4;
const CARRIER_LVL_TOL: f32 = 1e-4;
const MAX_DROPOUT_SAMPLE_DIFFS: usize = 2;

/// f64-exact transition-position pulse superposition matching GPU `PulseRenderer` without
/// CPU `tc as f32` Mantissa rounding past 65k RF samples.
fn cpu_render_pulses_f64_ntsc(
    tr: &[ntsc::record::Transition],
    shift: f64,
    ctl: &ntsc::head::Controls,
    lateral: Option<&[f32]>,
    h0: f64,
    out: &mut [f32],
) {
    let n = out.len() as i64;
    let mut acc: Vec<f64> = out.iter().map(|&v| f64::from(v)).collect();
    for t in tr {
        let tt = t.t + shift;
        if tt < -60.0 || tt > (n + 60) as f64 {
            continue;
        }
        let mag = ntsc::head::Controls::at(&ctl.mag, tt);
        let w = lateral.map_or(1.0, |l| ntsc::head::Controls::at(l, tt));
        let amp = 2.0 * f32::from(t.s) * mag * w;
        if amp == 0.0 {
            continue;
        }
        let tc = tt + f64::from(ntsc::head::Controls::at(&ctl.warp, tt));
        let h = (h0 + f64::from(ntsc::head::Controls::at(&ctl.dd, tt)) / ntsc::consts::UM_PER_SAMPLE)
            as f32;
        let r = ((8.0 * h) as i64).clamp(16, 56);
        let i0 = tc.floor() as i64 - r;
        let c = f64::from(amp * h / std::f32::consts::PI);
        let h2 = f64::from(h * h);
        let lo = i0.max(0);
        let hi = (i0 + 2 * r).min(n - 1);
        let r_f = r as f64;
        for i in lo..=hi {
            let x = i as f64 - tc;
            // the core's window: weight 1 inside 3/4 r, smoothstep to 0 at r
            let u = ((r_f - x.abs()) / (0.25 * r_f)).clamp(0.0, 1.0);
            acc[i as usize] += c / (h2 + x * x) * (u * u * (3.0 - 2.0 * u));
        }
    }
    for (dst, &src) in out.iter_mut().zip(acc.iter()) {
        *dst = src as f32;
    }
}

fn cpu_render_pulses_f64_pal(
    tr: &[pal::record::Transition],
    shift: f64,
    ctl: &pal::head::Controls,
    lateral: Option<&[f32]>,
    h0: f64,
    out: &mut [f32],
) {
    let n = out.len() as i64;
    let mut acc: Vec<f64> = out.iter().map(|&v| f64::from(v)).collect();
    for t in tr {
        let tt = t.t + shift;
        if tt < -60.0 || tt > (n + 60) as f64 {
            continue;
        }
        let mag = pal::head::Controls::at(&ctl.mag, tt);
        let w = lateral.map_or(1.0, |l| pal::head::Controls::at(l, tt));
        let amp = 2.0 * f32::from(t.s) * mag * w;
        if amp == 0.0 {
            continue;
        }
        let tc = tt + f64::from(pal::head::Controls::at(&ctl.warp, tt));
        let h = (h0 + f64::from(pal::head::Controls::at(&ctl.dd, tt)) / pal::consts::UM_PER_SAMPLE)
            as f32;
        let r = ((8.0 * h) as i64).clamp(16, 56);
        let i0 = tc.floor() as i64 - r;
        let c = f64::from(amp * h / std::f32::consts::PI);
        let h2 = f64::from(h * h);
        let lo = i0.max(0);
        let hi = (i0 + 2 * r).min(n - 1);
        let r_f = r as f64;
        for i in lo..=hi {
            let x = i as f64 - tc;
            // the core's window: weight 1 inside 3/4 r, smoothstep to 0 at r
            let u = ((r_f - x.abs()) / (0.25 * r_f)).clamp(0.0, 1.0);
            acc[i as usize] += c / (h2 + x * x) * (u * u * (3.0 - 2.0 * u));
        }
    }
    for (dst, &src) in out.iter_mut().zip(acc.iter()) {
        *dst = src as f32;
    }
}

fn build_colorbar_frame(w: usize, h: usize, frame_idx: usize) -> ntsc::video::Frame {
    let mut f = ntsc::video::Frame::new(w, h);
    let bars: [[u8; 3]; 8] = [
        [235, 235, 235],
        [235, 235, 16],
        [16, 235, 235],
        [16, 235, 16],
        [235, 16, 235],
        [235, 16, 16],
        [16, 16, 235],
        [16, 16, 16],
    ];
    let shift = (frame_idx * 48) % w;
    for y in 0..h {
        let ramp_band = y > (h * 2) / 3;
        for x in 0..w {
            let xs = (x + shift) % w;
            let bar_idx = (xs * bars.len()) / w;
            let mut rgb = bars[bar_idx];
            if ramp_band {
                let g = ((xs * 220) / w + 16) as u8;
                rgb = [g, g, g];
            }
            let off = (y * w + x) * 3;
            f.rgb[off] = rgb[0];
            f.rgb[off + 1] = rgb[1];
            f.rgb[off + 2] = rgb[2];
        }
    }
    f
}

struct CountingTrackSource {
    tracks: HashMap<i64, TrackData>,
    neighbors: HashMap<i64, Vec<GpuTransition>>,
    track_fetches: HashMap<i64, usize>,
}

impl CountingTrackSource {
    fn new(tracks: HashMap<i64, TrackData>) -> Self {
        Self {
            tracks,
            neighbors: HashMap::new(),
            track_fetches: HashMap::new(),
        }
    }

    fn from_ntsc(
        tracks: HashMap<i64, TrackData>,
        trans: &HashMap<i64, Vec<ntsc::record::Transition>>,
    ) -> Self {
        let neighbors = trans
            .iter()
            .map(|(&k, v)| (k, convert_ntsc_transitions(v).unwrap()))
            .collect();
        Self {
            tracks,
            neighbors,
            track_fetches: HashMap::new(),
        }
    }

    fn from_pal(
        tracks: HashMap<i64, TrackData>,
        trans: &HashMap<i64, Vec<pal::record::Transition>>,
    ) -> Self {
        let neighbors = trans
            .iter()
            .map(|(&k, v)| (k, convert_pal_transitions(v).unwrap()))
            .collect();
        Self {
            tracks,
            neighbors,
            track_fetches: HashMap::new(),
        }
    }

    fn fetch_count(&self, track_n: i64) -> usize {
        self.track_fetches.get(&track_n).copied().unwrap_or(0)
    }
}

impl TrackSource for CountingTrackSource {
    fn track_data(&mut self, track_n: i64) -> Result<Option<&TrackData>, GpuError> {
        if self.tracks.contains_key(&track_n) {
            *self.track_fetches.entry(track_n).or_insert(0) += 1;
        }
        Ok(self.tracks.get(&track_n))
    }

    fn neighbor_transitions(
        &mut self,
        track_n: i64,
    ) -> Result<Option<&[GpuTransition]>, GpuError> {
        if let Some(nb) = self.neighbors.get(&track_n) {
            return Ok(Some(nb.as_slice()));
        }
        Ok(self.tracks.get(&track_n).map(|td| td.transitions.as_slice()))
    }
}

struct CpuFieldRef {
    bb_start: i64,
    luma: Vec<f32>,
    cunder: Vec<f32>,
    dropout: Vec<u8>,
    doc_fraction: f32,
    carrier_level: f32,
}

fn prepare_ntsc_tracks(
    p: &ntsc::pipeline::Params,
    track_range: std::ops::RangeInclusive<i64>,
    num_frames: usize,
) -> (HashMap<i64, Vec<ntsc::record::Transition>>, HashMap<i64, TrackData>) {
    let frames: Vec<ntsc::video::Baseband> = (0..num_frames)
        .map(|i| {
            let fr = build_colorbar_frame(ntsc::consts::ACTIVE_W, ntsc::consts::ACTIVE_H, i);
            ntsc::video::encode_frame(&fr)
        })
        .collect();
    let src = ntsc::record::FrameStore::new(frames);
    let mech = ntsc::mech::Mech::new(p.mech.clone(), p.seed);
    let mut tape_p = p.tape.clone();
    tape_p.speed = p.speed;
    let tape = ntsc::tape::Tape::new(tape_p, p.seed);

    let lo = *track_range.start() - 2;
    let hi = *track_range.end() + 2;
    let mut trans = HashMap::new();
    for m in lo..=hi {
        let (g0, len) = ntsc::pipeline::Params::track_window_for_test(m);
        let tr = ntsc::record::record_track(&src, &p.record, m.rem_euclid(2) as usize, g0, len);
        trans.insert(m, tr);
    }

    let mut td_map = HashMap::new();
    for m in track_range {
        let td = TrackData::sample_ntsc(p, &mech, &tape, m, &trans[&m]).unwrap();
        td_map.insert(m, td);
    }
    (trans, td_map)
}

trait TrackWindowExt {
    fn track_window_for_test(m: i64) -> (i64, usize);
}

impl TrackWindowExt for ntsc::pipeline::Params {
    fn track_window_for_test(m: i64) -> (i64, usize) {
        (
            ntsc::consts::switch_time(m) - ntsc::consts::TRACK_MARGIN_RF as i64,
            ntsc::consts::FIELD_RF + 2 * ntsc::consts::TRACK_MARGIN_RF,
        )
    }
}

fn pal_track_window(m: i64) -> (i64, usize) {
    (
        pal::consts::switch_time(m) - pal::consts::TRACK_MARGIN_RF as i64,
        pal::consts::FIELD_RF + 2 * pal::consts::TRACK_MARGIN_RF,
    )
}

fn cpu_ntsc_render_track(
    p: &ntsc::pipeline::Params,
    mech: &ntsc::mech::Mech,
    tape: &ntsc::tape::Tape,
    trans: &HashMap<i64, Vec<ntsc::record::Transition>>,
    n: i64,
) -> Vec<f32> {
    let (g0, len) = ntsc::pipeline::Params::track_window_for_test(n);
    let hp = &p.heads[n.rem_euclid(2) as usize];
    let mut ctl = ntsc::head::Controls::new(len);
    mech.fill_warp(n, g0, &mut ctl);
    tape.paint(n, g0, hp.width_um, &mut ctl);
    if hp.extra_spacing_um != 0.0 {
        for v in ctl.dd.iter_mut() {
            *v += hp.extra_spacing_um as f32;
        }
    }
    let w = ntsc::tracking::lateral_weights(&p.tracking, p.speed, hp.width_um, p.seed, n, len, g0);
    let h0 = hp.h0_samples();
    let mut buf = vec![0.0f32; len];
    cpu_render_pulses_f64_ntsc(&trans[&n], 0.0, &ctl, Some(&w[2]), h0, &mut buf);
    if hp.azimuth_error_deg > 0.0 {
        let mean_w = w[2].iter().sum::<f32>() as f64 / w[2].len() as f64;
        ntsc::head::azimuth_smooth(&mut buf, hp.width_um * mean_w, hp.azimuth_error_deg);
    }
    let mut nb_ctl: Option<ntsc::head::Controls> = None;
    for (k, &j) in ntsc::tracking::NEIGHBOURS.iter().enumerate() {
        if j == 0 {
            continue;
        }
        let wmax = w[k].iter().copied().fold(0.0f32, f32::max);
        let Some(tr) = trans.get(&(n + j)) else {
            continue;
        };
        if wmax < MIN_LATERAL_WEIGHT {
            continue;
        }
        let nctl = nb_ctl.get_or_insert_with(|| {
            let mut c = ctl.clone();
            c.mag.fill(1.0);
            c
        });
        let mut nb = vec![0.0f32; len];
        cpu_render_pulses_f64_ntsc(
            tr,
            -(j as f64) * p.speed.adjacent_track_offset_rf(),
            nctl,
            Some(&w[k]),
            h0,
            &mut nb,
        );
        if j.abs() % 2 == 1 {
            ntsc::head::azimuth_smooth(
                &mut nb,
                hp.width_um * f64::from(wmax),
                2.0 * ntsc::consts::AZIMUTH_DEG,
            );
        }
        for (a, b) in buf.iter_mut().zip(nb.iter()) {
            *a += *b;
        }
    }
    if p.interference.head_magnet_on() {
        let t_mid = (g0 + (len / 2) as i64) as f64 / ntsc::consts::FS_RF;
        let gain = ntsc::interference::head_signal_gain(&p.interference, t_mid) as f32;
        for v in buf.iter_mut() {
            *v *= gain;
        }
    }
    let mut rng = vhsphys_core::rng::Rng::new(p.seed, STREAM_HEAD, n);
    ntsc::head::head_front_end(&mut buf, hp, &mut rng);
    if p.interference.rf_on() {
        ntsc::interference::rf_pickup_add(
            &p.interference,
            g0,
            &mut buf,
            ntsc::head::nominal_fm_amplitude(ntsc::head::NOMINAL_CARRIER_HZ, hp.h0_samples()),
        );
    }
    buf
}

fn cpu_ntsc_segment_field(
    p: &ntsc::pipeline::Params,
    rf_cache: &HashMap<i64, Vec<f32>>,
    field_n: i64,
) -> CpuFieldRef {
    let w = ntsc::consts::SEGMENT_WARM_RF as i64;
    let g_a = ntsc::consts::switch_time(field_n);
    let g_b = ntsc::consts::switch_time(field_n + 1);
    let (s0, s1) = (g_a - w, g_b + w);
    let mut buf = Vec::with_capacity((s1 - s0) as usize);
    for g in s0..s1 {
        let m = if g < g_a {
            field_n - 1
        } else if g < g_b {
            field_n
        } else {
            field_n + 1
        };
        let (gr, _) = ntsc::pipeline::Params::track_window_for_test(m);
        buf.push(rf_cache[&m][(g - gr) as usize]);
    }
    let out = ntsc::electronics::process_segment(&buf, &p.deck, s0);
    let a = (w as usize) / ntsc::consts::OS;
    let b = (w as usize + ntsc::consts::FIELD_RF) / ntsc::consts::OS;
    let doc = out.dropout[a..b].iter().map(|&v| f32::from(v)).sum::<f32>() / (b - a) as f32;
    let mid = &buf[w as usize..w as usize + ntsc::consts::FIELD_RF];
    let rms = (mid.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / mid.len() as f64).sqrt();
    CpuFieldRef {
        bb_start: g_a / ntsc::consts::OS as i64,
        luma: out.luma[a..b].to_vec(),
        cunder: out.cunder[a..b].to_vec(),
        dropout: out.dropout[a..b].to_vec(),
        doc_fraction: doc,
        carrier_level: (rms * SQRT_2 * p.deck.fm_gain) as f32,
    }
}

fn cpu_pal_render_track(
    p: &pal::pipeline::Params,
    mech: &pal::mech::Mech,
    tape: &pal::tape::Tape,
    trans: &HashMap<i64, Vec<pal::record::Transition>>,
    n: i64,
) -> Vec<f32> {
    let (g0, len) = pal_track_window(n);
    let hp = &p.heads[n.rem_euclid(2) as usize];
    let mut ctl = pal::head::Controls::new(len);
    mech.fill_warp(n, g0, &mut ctl);
    tape.paint(n, g0, hp.width_um, &mut ctl);
    if hp.extra_spacing_um != 0.0 {
        for v in ctl.dd.iter_mut() {
            *v += hp.extra_spacing_um as f32;
        }
    }
    let w = pal::tracking::lateral_weights(&p.tracking, p.speed, hp.width_um, p.seed, n, len, g0);
    let h0 = hp.h0_samples();
    let mut buf = vec![0.0f32; len];
    cpu_render_pulses_f64_pal(&trans[&n], 0.0, &ctl, Some(&w[2]), h0, &mut buf);
    if hp.azimuth_error_deg > 0.0 {
        let mean_w = w[2].iter().sum::<f32>() as f64 / w[2].len() as f64;
        pal::head::azimuth_smooth(&mut buf, hp.width_um * mean_w, hp.azimuth_error_deg);
    }
    let mut nb_ctl: Option<pal::head::Controls> = None;
    for (k, &j) in pal::tracking::NEIGHBOURS.iter().enumerate() {
        if j == 0 {
            continue;
        }
        let wmax = w[k].iter().copied().fold(0.0f32, f32::max);
        let Some(tr) = trans.get(&(n + j)) else {
            continue;
        };
        if wmax < MIN_LATERAL_WEIGHT {
            continue;
        }
        let nctl = nb_ctl.get_or_insert_with(|| {
            let mut c = ctl.clone();
            c.mag.fill(1.0);
            c
        });
        let mut nb = vec![0.0f32; len];
        cpu_render_pulses_f64_pal(
            tr,
            -(j as f64) * p.speed.adjacent_track_offset_rf(),
            nctl,
            Some(&w[k]),
            h0,
            &mut nb,
        );
        if j.abs() % 2 == 1 {
            pal::head::azimuth_smooth(
                &mut nb,
                hp.width_um * f64::from(wmax),
                2.0 * pal::consts::AZIMUTH_DEG,
            );
        }
        for (a, b) in buf.iter_mut().zip(nb.iter()) {
            *a += *b;
        }
    }
    if p.interference.head_magnet_on() {
        let t_mid = (g0 + (len / 2) as i64) as f64 / pal::consts::FS_RF;
        let gain = pal::interference::head_signal_gain(&p.interference, t_mid) as f32;
        for v in buf.iter_mut() {
            *v *= gain;
        }
    }
    let mut rng = vhsphys_core::rng::Rng::new(p.seed, STREAM_HEAD, n);
    pal::head::head_front_end(&mut buf, hp, &mut rng);
    if p.interference.rf_on() {
        pal::interference::rf_pickup_add(
            &p.interference,
            g0,
            &mut buf,
            pal::head::nominal_fm_amplitude(pal::head::NOMINAL_CARRIER_HZ, hp.h0_samples()),
        );
    }
    buf
}

fn cpu_pal_segment_field(
    p: &pal::pipeline::Params,
    rf_cache: &HashMap<i64, Vec<f32>>,
    field_n: i64,
) -> CpuFieldRef {
    let w = pal::consts::SEGMENT_WARM_RF as i64;
    let g_a = pal::consts::switch_time(field_n);
    let g_b = pal::consts::switch_time(field_n + 1);
    let (s0, s1) = (g_a - w, g_b + w);
    let mut buf = Vec::with_capacity((s1 - s0) as usize);
    for g in s0..s1 {
        let m = if g < g_a {
            field_n - 1
        } else if g < g_b {
            field_n
        } else {
            field_n + 1
        };
        let (gr, _) = pal_track_window(m);
        buf.push(rf_cache[&m][(g - gr) as usize]);
    }
    let out = pal::electronics::process_segment(&buf, &p.deck, s0);
    let a = (w as usize) / pal::consts::OS;
    let b = (w as usize + pal::consts::FIELD_RF) / pal::consts::OS;
    let doc = out.dropout[a..b].iter().map(|&v| f32::from(v)).sum::<f32>() / (b - a) as f32;
    let mid = &buf[w as usize..w as usize + pal::consts::FIELD_RF];
    let rms = (mid.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / mid.len() as f64).sqrt();
    CpuFieldRef {
        bb_start: g_a / pal::consts::OS as i64,
        luma: out.luma[a..b].to_vec(),
        cunder: out.cunder[a..b].to_vec(),
        dropout: out.dropout[a..b].to_vec(),
        doc_fraction: doc,
        carrier_level: (rms * SQRT_2 * p.deck.fm_gain) as f32,
    }
}

fn assert_field_parity(label: &str, gpu: &FieldOutput, cpu: &CpuFieldRef) {
    assert_eq!(gpu.bb_start, cpu.bb_start, "{label}: bb_start mismatch");
    assert_eq!(gpu.luma.len(), cpu.luma.len(), "{label}: luma len mismatch");
    assert_eq!(gpu.cunder.len(), cpu.cunder.len(), "{label}: cunder len mismatch");
    assert_eq!(gpu.dropout.len(), cpu.dropout.len(), "{label}: dropout len mismatch");

    let mut luma_err = 0.0f32;
    let mut sq_sum = 0.0f64;
    for (&c, &g) in cpu.luma.iter().zip(gpu.luma.iter()) {
        let d = (c - g).abs();
        sq_sum += f64::from(d) * f64::from(d);
        if d > luma_err {
            luma_err = d;
        }
    }
    let luma_rms = (sq_sum / cpu.luma.len() as f64).sqrt();
    let cunder_err = max_abs_error(&cpu.cunder, &gpu.cunder);
    let doc_diffs = cpu
        .dropout
        .iter()
        .zip(gpu.dropout.iter())
        .filter(|(a, b)| a != b)
        .count();
    let doc_frac_err = (gpu.doc_fraction - cpu.doc_fraction).abs();
    let carrier_err = (gpu.carrier_level - cpu.carrier_level).abs();

    eprintln!(
        "{label}: luma_max_abs={luma_err:.5} luma_rms={luma_rms:.6} cunder_max_abs={cunder_err:.5} doc_diffs={doc_diffs} doc_frac_err={doc_frac_err:.6} carrier_err={carrier_err:.6}"
    );

    assert!(
        luma_err <= LUMA_PARITY_TOL_IRE,
        "{label}: luma error {luma_err} > {LUMA_PARITY_TOL_IRE}"
    );
    assert!(
        cunder_err <= CUNDER_PARITY_TOL_IRE,
        "{label}: cunder error {cunder_err} > {CUNDER_PARITY_TOL_IRE}"
    );
    assert!(
        doc_diffs <= MAX_DROPOUT_SAMPLE_DIFFS,
        "{label}: dropout mask differs at {doc_diffs} samples (max {MAX_DROPOUT_SAMPLE_DIFFS})"
    );
    assert!(
        doc_frac_err <= DOC_FRAC_TOL,
        "{label}: doc_fraction {doc_frac_err} > {DOC_FRAC_TOL}"
    );
    assert!(
        carrier_err <= CARRIER_LVL_TOL,
        "{label}: carrier_level {carrier_err} > {CARRIER_LVL_TOL}"
    );
}

#[test]
fn ntsc_sp_multifield_streaming_parity_and_ring_reuse() {
    let Some(gpu) = get_gpu() else {
        return;
    };

    let mut p = ntsc::pipeline::Params {
        seed: 42,
        mech: ntsc::mech::MechParams::default(),
        tape: ntsc::tape::TapeParams {
            defects_per_mm2: 0.12,
            rough_um: 0.04,
            ..Default::default()
        },
        tracking: ntsc::tracking::TrackingParams {
            offset_um: 14.0,
            slope_um: 5.0,
            bow_um: 2.0,
            wander_um: 0.0,
        },
        ..Default::default()
    };
    for h in &mut p.heads {
        h.cnr_db = NOISE_FREE_CNR_DB;
        h.media_am_noise = 0.0;
        h.contour_amp = 0.04;
        h.extra_spacing_um = 0.06;
    }
    p.heads[0].azimuth_error_deg = 0.12;
    p.heads[1].gain = 0.96;
    p.deck.supply = ntsc::electronics::SupplyParams {
        hum_ire: 4.5,
        mains_hz: 60.0,
        ripple_peakiness: 0.6,
        smps_hz: 48_000.0,
        smps_ire: 1.8,
        phase: 0.4,
        lanes: None,
    };
    p.deck.dc_error_ire = 1.25;

    let (trans, td_map) = prepare_ntsc_tracks(&p, -1..=5, 4);
    let mech = ntsc::mech::Mech::new(p.mech.clone(), p.seed);
    let mut tape_p = p.tape.clone();
    tape_p.speed = p.speed;
    let tape = ntsc::tape::Tape::new(tape_p, p.seed);
    let mut cpu_rf = HashMap::new();
    for m in -1..=5 {
        cpu_rf.insert(m, cpu_ntsc_render_track(&p, &mech, &tape, &trans, m));
    }

    let cfg = PlaybackConfig::from_ntsc(&p);
    let mut engine = VramPlaybackEngine::new(&gpu, cfg).expect("engine init");
    let usage = engine.vram_usage();
    eprintln!(
        "NTSC SP VRAM usage: total={:.2} MiB (core+ws={:.2} MiB, staging={:.2} MiB, upload_slots={:.2} MiB)",
        usage.total_bytes as f64 / (1024.0 * 1024.0),
        (usage.ring_and_pipeline_bytes + usage.workspace_bytes) as f64 / (1024.0 * 1024.0),
        usage.staging_bytes as f64 / (1024.0 * 1024.0),
        usage.upload_cache_bytes as f64 / (1024.0 * 1024.0),
    );
    assert!(usage.total_bytes > 25 * 1024 * 1024);

    let mut source = CountingTrackSource::from_ntsc(td_map, &trans);
    for field_n in 0..=4i64 {
        let gpu_out = engine
            .process_field_sync(&gpu, field_n, &mut source)
            .expect("gpu field");
        let cpu_out = cpu_ntsc_segment_field(&p, &cpu_rf, field_n);
        assert_field_parity(&format!("ntsc_sp_f{field_n}"), &gpu_out, &cpu_out);

        if field_n == 0 {
            assert_eq!(engine.tracks_rendered(), 3);
            assert_eq!(engine.ring_cache_hits(), 0);
        } else {
            assert_eq!(engine.tracks_rendered(), 3 + field_n as u64);
            assert_eq!(engine.ring_cache_hits(), 2 * field_n as u64);
        }
    }
    for m in -1..=5 {
        assert_eq!(
            source.fetch_count(m),
            1,
            "track {m} should be fetched from TrackSource exactly once thanks to rf_ring caching"
        );
    }

    let mut noisy = p;
    for h in &mut noisy.heads {
        h.cnr_db = 36.0;
        h.media_am_noise = 0.02;
    }
    let (_, noisy_td) = prepare_ntsc_tracks(&noisy, -1..=3, 3);
    let mut noisy_source = CountingTrackSource::new(noisy_td);
    let mut noisy_engine =
        VramPlaybackEngine::new(&gpu, PlaybackConfig::from_ntsc(&noisy)).expect("noisy engine");
    for field_n in 0..=2i64 {
        let out = noisy_engine
            .process_field_sync(&gpu, field_n, &mut noisy_source)
            .expect("noisy field");
        assert!(out.luma.iter().all(|v| v.is_finite()));
        assert!(out.cunder.iter().all(|v| v.is_finite()));
        assert!(max_abs(&out.luma) > 50.0);
        assert!(out.carrier_level > 0.05 && out.carrier_level < 0.5);
    }
    assert_eq!(noisy_engine.tracks_rendered(), 5);
    assert_eq!(noisy_engine.ring_cache_hits(), 4);
}

#[test]
fn pal_sp_multifield_streaming_parity() {
    let Some(gpu) = get_gpu() else {
        return;
    };

    let mut p = pal::pipeline::Params {
        seed: 77,
        mech: pal::mech::MechParams::default(),
        tape: pal::tape::TapeParams {
            defects_per_mm2: 0.10,
            rough_um: 0.03,
            ..Default::default()
        },
        tracking: pal::tracking::TrackingParams {
            offset_um: 11.0,
            slope_um: -4.0,
            ..Default::default()
        },
        ..Default::default()
    };
    for h in &mut p.heads {
        h.cnr_db = NOISE_FREE_CNR_DB;
        h.media_am_noise = 0.0;
        h.contour_amp = 0.05;
        h.azimuth_error_deg = 0.10;
    }
    p.deck.eq_peaks = vec![(5.8e6, 0.85, 5.5), (7.6e6, 1.3, 3.2)];
    p.deck.supply = pal::electronics::SupplyParams {
        hum_ire: 6.0,
        mains_hz: 50.0,
        ripple_peakiness: 0.75,
        smps_hz: 36_000.0,
        smps_ire: 1.5,
        phase: 0.9,
        lanes: None,
    };
    p.deck.dc_error_ire = -0.85;

    let frames: Vec<pal::video::Baseband> = (0..4)
        .map(|i| {
            let fr = build_colorbar_frame(pal::consts::ACTIVE_W, pal::consts::ACTIVE_H, i);
            pal::video::encode_frame(&fr)
        })
        .collect();
    let src = pal::record::FrameStore::new(frames);
    let mech = pal::mech::Mech::new(p.mech.clone(), p.seed);
    let mut tape_p = p.tape.clone();
    tape_p.speed = p.speed;
    let tape = pal::tape::Tape::new(tape_p, p.seed);

    let mut trans = HashMap::new();
    for m in -3..=6i64 {
        let (g0, len) = pal_track_window(m);
        trans.insert(
            m,
            pal::record::record_track(&src, &p.record, m.rem_euclid(2) as usize, g0, len),
        );
    }
    let mut td_map = HashMap::new();
    let mut cpu_rf = HashMap::new();
    for m in -1..=4i64 {
        td_map.insert(m, TrackData::sample_pal(&p, &mech, &tape, m, &trans[&m]).unwrap());
        cpu_rf.insert(m, cpu_pal_render_track(&p, &mech, &tape, &trans, m));
    }

    let mut engine = VramPlaybackEngine::new(&gpu, PlaybackConfig::from_pal(&p)).expect("pal init");
    assert_eq!(engine.standard(), VideoStandard::Pal);
    assert_eq!(engine.standard().track_len_rf(), 874_965);
    assert_eq!(engine.standard().segment_len_rf(), 864_045);

    let usage = engine.vram_usage();
    eprintln!(
        "PAL SP VRAM usage: total={:.2} MiB (core+ws={:.2} MiB, staging={:.2} MiB)",
        usage.total_bytes as f64 / (1024.0 * 1024.0),
        (usage.ring_and_pipeline_bytes + usage.workspace_bytes) as f64 / (1024.0 * 1024.0),
        usage.staging_bytes as f64 / (1024.0 * 1024.0),
    );

    let mut source = CountingTrackSource::from_pal(td_map, &trans);
    for field_n in 0..=3i64 {
        let gpu_out = engine
            .process_field_sync(&gpu, field_n, &mut source)
            .expect("pal field");
        let cpu_out = cpu_pal_segment_field(&p, &cpu_rf, field_n);
        assert_field_parity(&format!("pal_sp_f{field_n}"), &gpu_out, &cpu_out);
    }
    assert_eq!(engine.tracks_rendered(), 6);
    assert_eq!(engine.ring_cache_hits(), 6);
}

#[test]
fn ntsc_lp_ep_and_hq_sub_deemphasis_parity() {
    let Some(gpu) = get_gpu() else {
        return;
    };

    for (mode_name, speed, hq, offset_um) in [
        ("lp", ntsc::format::TapeSpeed::Lp, false, 6.0),
        ("ep", ntsc::format::TapeSpeed::Ep, false, 4.0),
        ("sp_hq", ntsc::format::TapeSpeed::Sp, true, 10.0),
    ] {
        let sub = if hq && speed == ntsc::format::TapeSpeed::Sp {
            Some(ntsc::emphasis::HQ_FIGURES)
        } else {
            ntsc::emphasis::SubEmphasisParams::for_speed(speed)
        };
        assert!(sub.is_some(), "{mode_name} should enable sub-deemphasis");
        let mut p = ntsc::pipeline::Params {
            seed: 99,
            speed,
            hq,
            ..Default::default()
        };
        p.record.sub_emphasis = sub;
        p.deck.sub_deemphasis = sub;
        p.tracking.offset_um = offset_um;
        for h in &mut p.heads {
            h.width_um = speed.track_pitch_um();
            h.cnr_db = NOISE_FREE_CNR_DB;
            h.media_am_noise = 0.0;
        }

        let (trans, td_map) = prepare_ntsc_tracks(&p, -1..=3, 3);
        let mech = ntsc::mech::Mech::new(p.mech.clone(), p.seed);
        let mut tape_p = p.tape.clone();
        tape_p.speed = p.speed;
        let tape = ntsc::tape::Tape::new(tape_p, p.seed);
        let mut cpu_rf = HashMap::new();
        for m in -1..=3 {
            cpu_rf.insert(m, cpu_ntsc_render_track(&p, &mech, &tape, &trans, m));
        }

        let mut engine =
            VramPlaybackEngine::new(&gpu, PlaybackConfig::from_ntsc(&p)).expect("sub_deemph init");
        let mut source = CountingTrackSource::from_ntsc(td_map, &trans);
        for field_n in 0..=2i64 {
            let gpu_out = engine
                .process_field_sync(&gpu, field_n, &mut source)
                .expect("sub_deemph field");
            let cpu_out = cpu_ntsc_segment_field(&p, &cpu_rf, field_n);
            assert_field_parity(&format!("ntsc_{mode_name}_f{field_n}"), &gpu_out, &cpu_out);
        }
        assert_eq!(engine.tracks_rendered(), 5);
        assert_eq!(engine.ring_cache_hits(), 4);
    }
}

#[test]
fn interference_ntsc_sp_parity() {
    let Some(gpu) = get_gpu() else {
        return;
    };

    for (name, mod_kind) in [("am", RadioMod::Am), ("ssb", RadioMod::Ssb)] {
        let mut p = ntsc::pipeline::Params {
            seed: 123,
            ..Default::default()
        };
        for h in &mut p.heads {
            h.cnr_db = NOISE_FREE_CNR_DB;
            h.media_am_noise = 0.0;
            h.contour_amp = 0.03;
        }
        let mut itf = InterferenceParams {
            seed: 777,
            approach_s: 0.025,
            ..Default::default()
        };
        itf.head_magnet.kind = MagnetKind::Neodymium;
        itf.head_magnet.distance_m = 0.04;
        itf.radio.freq_hz = 2.85e6;
        itf.radio.field_vpm = 4.0;
        itf.radio.modulation = mod_kind;
        itf.radio.depth = 0.65;
        itf.mains.dimmer_angle_deg = 70.0;
        itf.coupling.dimmer_rf_ratio = 0.08;
        itf.coupling.dimmer_rf_hz = 1.6e6;
        itf.coupling.dimmer_rf_tau_s = 2.5e-6;
        assert!(itf.head_magnet_on());
        assert!(itf.rf_on());
        p.interference = itf;

        let (trans, td_map) = prepare_ntsc_tracks(&p, -1..=3, 3);
        let mech = ntsc::mech::Mech::new(p.mech.clone(), p.seed);
        let mut tape_p = p.tape.clone();
        tape_p.speed = p.speed;
        let tape = ntsc::tape::Tape::new(tape_p, p.seed);
        let mut cpu_rf = HashMap::new();
        for m in -1..=3 {
            cpu_rf.insert(m, cpu_ntsc_render_track(&p, &mech, &tape, &trans, m));
        }

        let mut engine = VramPlaybackEngine::new(&gpu, PlaybackConfig::from_ntsc(&p))
            .expect("interference init");
        let mut source = CountingTrackSource::from_ntsc(td_map, &trans);
        for field_n in 0..=2i64 {
            let gpu_out = engine
                .process_field_sync(&gpu, field_n, &mut source)
                .expect("interference field");
            let cpu_out = cpu_ntsc_segment_field(&p, &cpu_rf, field_n);
            assert_field_parity(&format!("itf_{name}_f{field_n}"), &gpu_out, &cpu_out);
        }
        assert_eq!(engine.tracks_rendered(), 5);
        assert_eq!(engine.ring_cache_hits(), 4);
    }
}

#[test]
fn pipelined_double_buffered_streaming_parity() {
    let Some(gpu) = get_gpu() else {
        return;
    };

    let mut p = ntsc::pipeline::Params {
        seed: 313,
        ..Default::default()
    };
    p.tape.defects_per_mm2 = 0.08;
    p.tracking.offset_um = 9.0;
    for h in &mut p.heads {
        h.cnr_db = 36.0;
        h.media_am_noise = 0.02;
        h.contour_amp = 0.03;
    }

    let (_, td_map) = prepare_ntsc_tracks(&p, -1..=6, 4);
    let cfg = PlaybackConfig::from_ntsc(&p);

    let mut sync_engine = VramPlaybackEngine::new(&gpu, cfg.clone()).expect("sync engine");
    let mut sync_src = CountingTrackSource::new(td_map.clone());
    let sync_outputs: Vec<FieldOutput> = (0..=5i64)
        .map(|f| sync_engine.process_field_sync(&gpu, f, &mut sync_src).unwrap())
        .collect();

    let mut pipe_engine = VramPlaybackEngine::new(&gpu, cfg).expect("pipelined engine");
    let mut pipe_src = CountingTrackSource::new(td_map);

    let s0 = pipe_engine.submit_field(&gpu, 0, &mut pipe_src).unwrap();
    let s1 = pipe_engine.submit_field(&gpu, 1, &mut pipe_src).unwrap();
    assert_ne!(s0, s1);
    assert!(
        pipe_engine.submit_field(&gpu, 2, &mut pipe_src).is_err(),
        "3rd concurrent submit should fail cleanly when both staging slots are in flight"
    );

    let mut pipe_outputs = Vec::with_capacity(6);
    let mut slots = [s0, s1];
    for next_field in 2..=5i64 {
        let oldest_idx = (next_field as usize) % 2;
        let finished = pipe_engine
            .collect_field(&gpu, slots[oldest_idx])
            .expect("collect in-flight");
        pipe_outputs.push(finished);
        slots[oldest_idx] = pipe_engine
            .submit_field(&gpu, next_field, &mut pipe_src)
            .expect("submit next overlapped");
    }
    while let Some(drained) = pipe_engine.collect_oldest(&gpu).expect("drain") {
        pipe_outputs.push(drained);
    }

    assert_eq!(pipe_outputs.len(), sync_outputs.len());
    assert_eq!(pipe_engine.tracks_rendered(), sync_engine.tracks_rendered());
    assert_eq!(pipe_engine.ring_cache_hits(), sync_engine.ring_cache_hits());

    for (g_pipe, g_sync) in pipe_outputs.iter().zip(sync_outputs.iter()) {
        assert_eq!(g_pipe.field_n, g_sync.field_n);
        assert_eq!(g_pipe.bb_start, g_sync.bb_start);
        assert_eq!(g_pipe.luma, g_sync.luma);
        assert_eq!(g_pipe.cunder, g_sync.cunder);
        assert_eq!(g_pipe.dropout, g_sync.dropout);
        assert_eq!(g_pipe.doc_fraction, g_sync.doc_fraction);
        assert_eq!(g_pipe.carrier_level, g_sync.carrier_level);
    }
}

fn expected_iir_ws_bytes(max_len: usize, with_scratch: bool) -> usize {
    let num_blocks = max_len.div_ceil(16);
    let num_wg = num_blocks.div_ceil(128);
    let state = (num_blocks * 32).max(4) + 2 * (num_wg * 32).max(4);
    let scratch = if with_scratch {
        (max_len.max(1) * 4).max(4)
    } else {
        0
    };
    state + scratch
}

fn expected_non_discrim_ws_bytes(cfg: &PlaybackConfig) -> usize {
    let std = cfg.standard;
    let n_trk = std.track_len_rf();
    let n_seg = std.segment_len_rf();
    let n_bb = std.segment_len_bb();

    let os = std.os();
    let max_tot_bb = n_trk / os + 2 * cfg.record.pad_bb();
    let max_tot_rf = max_tot_bb * os;
    let max_phase_blocks = max_tot_rf.div_ceil(8).max(1);
    let max_phase_wg = max_phase_blocks.div_ceil(256).max(1);
    let max_fsm_blocks = n_trk.div_ceil(256 * 4).max(1);
    let rec_ws = 5 * (max_tot_bb * 4).max(4)
        + 3 * (max_tot_rf * 4).max(4)
        + expected_iir_ws_bytes(max_tot_rf, false)
        + (max_phase_blocks * 8).max(4)
        + 2 * (max_phase_wg * 8).max(4)
        + 2 * (max_fsm_blocks * 4).max(4)
        + (max_fsm_blocks * 256 * 4).max(4);

    let boxcar_blocks = n_trk.div_ceil(8);
    let boxcar_wg = boxcar_blocks.div_ceil(256);
    let trk_boxcar_ws = (boxcar_blocks * 8).max(8) + 2 * (boxcar_wg * 8).max(8);

    let seg_blocks = n_seg.div_ceil(8);
    let seg_wg = seg_blocks.div_ceil(256);
    let agc_ws = (seg_blocks * 8).max(4) + 2 * (seg_wg * 8).max(4) + 16;
    let doc_ws = 2 * ((seg_blocks * 4).max(4) + 2 * (seg_wg * 4).max(4));

    rec_ws
        + expected_iir_ws_bytes(n_trk, false)
        + trk_boxcar_ws
        + expected_iir_ws_bytes(n_seg, true)
        + expected_iir_ws_bytes(n_bb, false)
        + agc_ws
        + doc_ws
}

#[test]
fn vram_usage_includes_discrim_workspace() {
    let Some(gpu) = get_gpu() else {
        return;
    };

    for cfg in [
        PlaybackConfig::from_ntsc(&ntsc::pipeline::Params::default()),
        PlaybackConfig::from_pal(&pal::pipeline::Params::default()),
    ] {
        let engine = VramPlaybackEngine::new(&gpu, cfg.clone()).expect("engine init");
        let discrim_ws = DiscriminatorWorkspace::new(&gpu, cfg.standard.segment_len_rf())
            .expect("discrim ws");
        let usage = engine.vram_usage();
        let expected_ws = expected_non_discrim_ws_bytes(&cfg) + discrim_ws.size_bytes();
        assert_eq!(
            usage.workspace_bytes, expected_ws,
            "workspace_bytes mismatch for {:?}",
            cfg.standard
        );
    }
}

#[test]
fn head_override_contour_and_resonance_match_direct_engine() {
    let Some(gpu) = get_gpu() else {
        return;
    };

    let mut base_p = ntsc::pipeline::Params {
        seed: 55,
        ..Default::default()
    };
    base_p.tape.defects_per_mm2 = 0.05;
    for h in &mut base_p.heads {
        h.cnr_db = NOISE_FREE_CNR_DB;
        h.media_am_noise = 0.0;
        h.contour_amp = 0.0;
    }

    let mut ov_head = base_p.heads[0].clone();
    ov_head.contour_amp = 0.25;
    ov_head.q_freq_hz = 5.2e6;
    ov_head.q_q = 2.4;
    ov_head.q_gain_db = 4.5;

    let mut ref_p = base_p.clone();
    ref_p.heads[0] = ov_head.clone();

    let (trans, td_map) = prepare_ntsc_tracks(&base_p, -1..=2, 3);
    let mut ov_td_map = td_map.clone();
    let ov_head_gpu = HeadConfig::from_ntsc(&ov_head);
    for even_track in [0i64, 2i64] {
        let td = ov_td_map.remove(&even_track).expect("even track");
        ov_td_map.insert(even_track, td.with_head_override(ov_head_gpu.clone()));
    }

    let mut base_engine =
        VramPlaybackEngine::new(&gpu, PlaybackConfig::from_ntsc(&base_p)).expect("base engine");
    let mut override_engine =
        VramPlaybackEngine::new(&gpu, PlaybackConfig::from_ntsc(&base_p)).expect("override engine");
    let mut ref_engine =
        VramPlaybackEngine::new(&gpu, PlaybackConfig::from_ntsc(&ref_p)).expect("ref engine");

    let mut base_src = CountingTrackSource::from_ntsc(td_map.clone(), &trans);
    let mut ov_src = CountingTrackSource::from_ntsc(ov_td_map, &trans);
    let mut ref_src = CountingTrackSource::from_ntsc(td_map, &trans);

    for field_n in 0..=1i64 {
        let base_out = base_engine
            .process_field_sync(&gpu, field_n, &mut base_src)
            .expect("base field");
        let ov_out = override_engine
            .process_field_sync(&gpu, field_n, &mut ov_src)
            .expect("override field");
        let ref_out = ref_engine
            .process_field_sync(&gpu, field_n, &mut ref_src)
            .expect("ref field");

        let diff_vs_base = max_abs_error(&ov_out.luma, &base_out.luma);
        assert!(
            diff_vs_base > 0.5,
            "field {field_n}: expected contour+resonance head_override to change luma, diff={diff_vs_base}"
        );

        let luma_err = max_abs_error(&ov_out.luma, &ref_out.luma);
        let cunder_err = max_abs_error(&ov_out.cunder, &ref_out.cunder);
        assert_eq!(ov_out.bb_start, ref_out.bb_start);
        assert!(
            luma_err <= 1e-5,
            "field {field_n}: override luma mismatch vs direct engine: {luma_err}"
        );
        assert!(
            cunder_err <= 1e-5,
            "field {field_n}: override cunder mismatch vs direct engine: {cunder_err}"
        );
        assert_eq!(ov_out.dropout, ref_out.dropout);
        assert!((ov_out.doc_fraction - ref_out.doc_fraction).abs() <= 1e-6);
        assert!((ov_out.carrier_level - ref_out.carrier_level).abs() <= 1e-6);
    }

    // Invalid resonance override parameters must be rejected cleanly.
    for (label, bad_freq, bad_q, bad_gain) in [
        ("zero_freq", 0.0, 2.0, 3.0),
        ("nyquist_freq", 0.5 * ntsc::consts::FS_RF, 2.0, 3.0),
        ("zero_q", 5.0e6, 0.0, 3.0),
        ("nan_gain", 5.0e6, 2.0, f64::NAN),
    ] {
        let mut bad_head = ov_head_gpu.clone();
        bad_head.q_freq_hz = bad_freq;
        bad_head.q_q = bad_q;
        bad_head.q_gain_db = bad_gain;
        let mut bad_td = ov_src.tracks.clone();
        let td0 = bad_td.remove(&0).expect("track 0");
        bad_td.insert(0, td0.with_head_override(bad_head));
        let mut bad_src = CountingTrackSource::from_ntsc(bad_td, &trans);
        let mut bad_engine = VramPlaybackEngine::new(&gpu, PlaybackConfig::from_ntsc(&base_p))
            .expect("bad test engine");
        match bad_engine.process_field_sync(&gpu, 0, &mut bad_src) {
            Err(GpuError::InvalidInput(_)) => {}
            other => panic!("{label}: expected InvalidInput for bad resonance override, got {other:?}"),
        }
    }
}

#[test]
fn gpu_playback_accel_skips_dropout_readback_with_parity() {
    let Some(gpu) = get_gpu() else {
        return;
    };
    let gpu = Arc::new(gpu);

    let mut p = ntsc::pipeline::Params {
        seed: 211,
        ..Default::default()
    };
    p.tape.defects_per_mm2 = 0.10;
    for h in &mut p.heads {
        h.cnr_db = 38.0;
        h.media_am_noise = 0.015;
    }

    let (trans, td_map) = prepare_ntsc_tracks(&p, -1..=3, 3);
    let mut engine =
        VramPlaybackEngine::new(&gpu, PlaybackConfig::from_ntsc(&p)).expect("sync engine");
    let mut src = CountingTrackSource::from_ntsc(td_map.clone(), &trans);
    let sync_fields: Vec<FieldOutput> = (0..=2i64)
        .map(|f| engine.process_field_sync(&gpu, f, &mut src).unwrap())
        .collect();

    let mut accel = GpuPlaybackAccel::from_ntsc_params(Arc::clone(&gpu), &p).expect("accel");
    let trans_arc: HashMap<i64, Arc<Vec<ntsc::record::Transition>>> = trans
        .into_iter()
        .map(|(k, v)| (k, Arc::new(v)))
        .collect();

    let accel_fields = accel
        .process_segments(
            &[0, 1, 2],
            &mut |track_n| {
                let td = &td_map[&track_n];
                TrackControlInput {
                    track_n,
                    transitions: Arc::clone(&trans_arc[&track_n]),
                    warp: td.warp.clone(),
                    dd: td.dd.clone(),
                    mag: td.mag.clone(),
                    lateral: td.lateral.clone(),
                    head: p.heads[track_n.rem_euclid(2) as usize].clone(),
                    interference: p.interference.clone(),
                    head_noise: None,
                }
            },
            &mut |track_n| trans_arc.get(&track_n).cloned(),
        )
        .expect("accel process_segments");

    assert_eq!(accel_fields.len(), sync_fields.len());
    for ((field_n, a_out), s_out) in accel_fields.into_iter().zip(sync_fields.iter()) {
        assert_eq!(field_n, s_out.field_n);
        assert_eq!(a_out.bb_start, s_out.bb_start);
        assert_eq!(a_out.luma, s_out.luma);
        assert_eq!(a_out.cunder, s_out.cunder);
        assert_eq!(a_out.doc_fraction, s_out.doc_fraction);
        assert_eq!(a_out.carrier_level, s_out.carrier_level);
    }
}

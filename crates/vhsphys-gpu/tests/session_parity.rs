//! End-to-end CPU vs GPU parity tests for `vhsphys_core::{ntsc, pal}::pipeline::{Session, Chain}`.

mod common;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use common::get_gpu;
use vhsphys_core::automation::{AutomationSchedule, AutomationTrack, Keyframe};
use vhsphys_core::convert::ConverterProfile;
use vhsphys_core::frame::Frame;
use vhsphys_core::interference_params::MagnetKind;
use vhsphys_core::ntsc::consts::{ACTIVE_H as NTSC_H, ACTIVE_W as NTSC_W};
use vhsphys_core::pal::consts::{ACTIVE_H as PAL_H, ACTIVE_W as PAL_W};
use vhsphys_core::rack::{LinkSpec, NamedLink, Rack, RackPlan, StageParams, StageSpec};
use vhsphys_core::signal::Rational;
use vhsphys_core::tube::TubeKind;
use vhsphys_core::{ntsc, pal};
use vhsphys_gpu::playback::{GpuPlaybackAccel, PlaybackAccelStats, VideoStandard};

const NOISE_FREE_CNR_DB: f64 = 400.0;
const STREAM_HEAD: u64 = 1;
const CLIP_FRAMES: usize = 5;
const CHAIN_FRAMES: usize = 4;
const STREAM_BATCH: usize = 2;

// Window inside segment 0 before CPU `head::render_pulses` loses f32 position precision past 2^15 RF samples.
const EARLY_BB_LO: usize = 2_000;
const EARLY_BB_HI: usize = 10_000;
const EARLY_CPU_LUMA_MAX_IRE: f32 = 0.15;
const EARLY_CPU_LUMA_RMS_IRE: f32 = 0.03;
const EARLY_CPU_CUNDER_MAX_IRE: f32 = 0.001;
const EARLY_CPU_CUNDER_RMS_IRE: f32 = 0.0002;

// Strict baseband parity tolerances against f64-exact transition-position CPU reference.
const CLEAN_BB_Y_MAX_IRE: f32 = 0.01;
const CLEAN_BB_Y_RMS_IRE: f32 = 0.001;
const CLEAN_BB_CHROMA_MAX_IRE: f32 = 0.01;
const CLEAN_BB_CHROMA_RMS_IRE: f32 = 0.001;

// Worn-tape tolerances allow single-sample dropout/FM-threshold boundary flips (~0.7 IRE peak).
const WORN_BB_Y_MAX_IRE: f32 = 1.0;
const WORN_BB_Y_RMS_IRE: f32 = 0.01;
const WORN_BB_CHROMA_MAX_IRE: f32 = 1.25;
const WORN_BB_CHROMA_RMS_IRE: f32 = 0.015;

// RGB frame parity tolerances against f64-exact CPU reference.
const SINGLE_GEN_RGB_MEAN_ABS_TOL: f64 = 0.02;
const SINGLE_GEN_RGB_MAX_DIFF: u8 = 4;
const CHAIN_RGB_MEAN_ABS_TOL: f64 = 0.15;

// End-to-end camera Session statistical tolerances (CPU SmallRng vs GPU Philox4x32 noise).
const CAMERA_CLIP_FRAMES: usize = 3;
const CAMERA_FRAME_MEAN_ABS_TOL: f64 = 10.0;
const CAMERA_CHANNEL_MEAN_SHIFT_TOL: f64 = 0.75;
const CAMERA_CHAIN_MEAN_ABS_TOL: f64 = 12.5;
const CAMERA_CHAIN_CHANNEL_MEAN_SHIFT_TOL: f64 = 2.0;

#[derive(Clone, Copy, Default)]
struct BasebandStats {
    max_y_diff: f32,
    rms_y_diff: f32,
    max_cu_diff: f32,
    rms_cu_diff: f32,
    max_cv_diff: f32,
    rms_cv_diff: f32,
}

impl BasebandStats {
    fn worst(self, other: Self) -> Self {
        Self {
            max_y_diff: self.max_y_diff.max(other.max_y_diff),
            rms_y_diff: self.rms_y_diff.max(other.rms_y_diff),
            max_cu_diff: self.max_cu_diff.max(other.max_cu_diff),
            rms_cu_diff: self.rms_cu_diff.max(other.rms_cu_diff),
            max_cv_diff: self.max_cv_diff.max(other.max_cv_diff),
            rms_cv_diff: self.rms_cv_diff.max(other.rms_cv_diff),
        }
    }
}

#[derive(Clone, Copy)]
struct BasebandTol {
    max_y: f32,
    rms_y: f32,
    max_chroma: f32,
    rms_chroma: f32,
}

const CLEAN_BB_TOL: BasebandTol = BasebandTol {
    max_y: CLEAN_BB_Y_MAX_IRE,
    rms_y: CLEAN_BB_Y_RMS_IRE,
    max_chroma: CLEAN_BB_CHROMA_MAX_IRE,
    rms_chroma: CLEAN_BB_CHROMA_RMS_IRE,
};

const WORN_BB_TOL: BasebandTol = BasebandTol {
    max_y: WORN_BB_Y_MAX_IRE,
    rms_y: WORN_BB_Y_RMS_IRE,
    max_chroma: WORN_BB_CHROMA_MAX_IRE,
    rms_chroma: WORN_BB_CHROMA_RMS_IRE,
};

fn color_bars_frame(w: usize, h: usize, frame_idx: usize) -> Frame {
    const BARS: [[u8; 3]; 8] = [
        [235, 235, 235],
        [235, 235, 16],
        [16, 235, 235],
        [16, 235, 16],
        [235, 16, 235],
        [235, 16, 16],
        [16, 16, 235],
        [16, 16, 16],
    ];
    let mut f = Frame::new(w, h);
    let shift = (frame_idx * 17) % w;
    for y in 0..h {
        let ramp = (y * 255 / h.max(1)) as u8;
        for x in 0..w {
            let off = (y * w + x) * 3;
            if y < (h * 3) / 4 {
                let bar = ((x + shift) * BARS.len() / w) % BARS.len();
                f.rgb[off..off + 3].copy_from_slice(&BARS[bar]);
            } else {
                f.rgb[off] = ramp;
                f.rgb[off + 1] = 255 - ramp;
                f.rgb[off + 2] = ((x * 255) / w.max(1)) as u8;
            }
        }
    }
    f
}

fn make_ntsc_clip(n: usize) -> Vec<Frame> {
    (0..n).map(|k| color_bars_frame(NTSC_W, NTSC_H, k)).collect()
}

fn make_pal_clip(n: usize) -> Vec<Frame> {
    (0..n).map(|k| color_bars_frame(PAL_W, PAL_H, k)).collect()
}

fn plane_metrics(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let mut max_d = 0.0f32;
    let mut sum_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > max_d {
            max_d = d;
        }
        sum_sq += f64::from(d) * f64::from(d);
    }
    let rms = (sum_sq / a.len().max(1) as f64).sqrt() as f32;
    (max_d, rms)
}

fn compare_ntsc_baseband(cpu: &ntsc::video::Baseband, gpu: &ntsc::video::Baseband) -> BasebandStats {
    let (max_y_diff, rms_y_diff) = plane_metrics(&cpu.y, &gpu.y);
    let (max_cu_diff, rms_cu_diff) = plane_metrics(&cpu.cu, &gpu.cu);
    let (max_cv_diff, rms_cv_diff) = plane_metrics(&cpu.cv, &gpu.cv);
    BasebandStats {
        max_y_diff,
        rms_y_diff,
        max_cu_diff,
        rms_cu_diff,
        max_cv_diff,
        rms_cv_diff,
    }
}

fn compare_pal_baseband(cpu: &pal::video::Baseband, gpu: &pal::video::Baseband) -> BasebandStats {
    let (max_y_diff, rms_y_diff) = plane_metrics(&cpu.y, &gpu.y);
    let (max_cu_diff, rms_cu_diff) = plane_metrics(&cpu.cu, &gpu.cu);
    let (max_cv_diff, rms_cv_diff) = plane_metrics(&cpu.cv, &gpu.cv);
    BasebandStats {
        max_y_diff,
        rms_y_diff,
        max_cu_diff,
        rms_cu_diff,
        max_cv_diff,
        rms_cv_diff,
    }
}

fn assert_baseband_parity(label: &str, stats: BasebandStats, tol: BasebandTol) {
    assert!(
        stats.max_y_diff <= tol.max_y
            && stats.rms_y_diff <= tol.rms_y
            && stats.max_cu_diff <= tol.max_chroma
            && stats.rms_cu_diff <= tol.rms_chroma
            && stats.max_cv_diff <= tol.max_chroma
            && stats.rms_cv_diff <= tol.rms_chroma,
        "{label} baseband mismatch: max_y={:.5} rms_y={:.5} max_cu={:.5} rms_cu={:.5} max_cv={:.5} rms_cv={:.5}",
        stats.max_y_diff,
        stats.rms_y_diff,
        stats.max_cu_diff,
        stats.rms_cu_diff,
        stats.max_cv_diff,
        stats.rms_cv_diff,
    );
}

fn assert_frame_parity(
    label: &str,
    cpu: &[Frame],
    gpu: &[Frame],
    max_mean_abs: f64,
    max_pixel_diff: Option<u8>,
) {
    assert_eq!(cpu.len(), gpu.len(), "{label}: frame count mismatch");
    for (idx, (cf, gf)) in cpu.iter().zip(gpu.iter()).enumerate() {
        assert_eq!(
            (cf.w, cf.h),
            (gf.w, gf.h),
            "{label} frame {idx}: size mismatch"
        );
        assert_eq!(cf.rgb.len(), gf.rgb.len());
        let mut sum_abs = 0u64;
        let mut peak = 0u8;
        for (&a, &b) in cf.rgb.iter().zip(gf.rgb.iter()) {
            let d = a.abs_diff(b);
            sum_abs += u64::from(d);
            peak = peak.max(d);
        }
        let mean_abs = sum_abs as f64 / cf.rgb.len() as f64;
        assert!(
            mean_abs <= max_mean_abs,
            "{label} frame {idx}: mean RGB abs diff {mean_abs:.5} > {max_mean_abs}"
        );
        if let Some(limit) = max_pixel_diff {
            assert!(
                peak <= limit,
                "{label} frame {idx}: peak RGB abs diff {peak} > {limit}"
            );
        }
    }
}

fn make_noise_free_ntsc(preset: Option<&str>, text: &str, seed: u64) -> ntsc::pipeline::Params {
    let mut p = ntsc::config::build(preset, text, seed).expect("ntsc config");
    for h in &mut p.heads {
        h.cnr_db = NOISE_FREE_CNR_DB;
        h.media_am_noise = 0.0;
    }
    p
}

fn make_noise_free_pal(preset: Option<&str>, text: &str, seed: u64) -> pal::pipeline::Params {
    let mut p = pal::config::build(preset, text, seed).expect("pal config");
    for h in &mut p.heads {
        h.cnr_db = NOISE_FREE_CNR_DB;
        h.media_am_noise = 0.0;
    }
    p
}

// Reference `PlaybackAccel` using exact f64 pulse transition positions (`i as f64 - tc`) instead of
// `head::render_pulses`'s `i as f32 - tc as f32` (which quantizes positions up to 1/16 RF sample
// beyond 524,288 samples), keeping all other CPU stages (`Session`, `TrackControlInput`, front end,
// electronics, baseband/CRT decode) identical.
macro_rules! define_cpu_f64_ref_accel {
    ($name:ident, $mod_name:ident, $std_val:expr) => {
        struct $name {
            params: $mod_name::pipeline::Params,
            rf_cache: HashMap<i64, Vec<f32>>,
        }

        impl $name {
            fn new(params: $mod_name::pipeline::Params) -> Self {
                Self {
                    params,
                    rf_cache: HashMap::new(),
                }
            }

            #[allow(clippy::too_many_arguments)]
            fn render_pulses_f64(
                tr: &[$mod_name::record::Transition],
                shift: f64,
                warp: &[f32],
                dd: &[f32],
                mag: &[f32],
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
                    let m = $mod_name::head::Controls::at(mag, tt);
                    let w = lateral.map_or(1.0, |l| $mod_name::head::Controls::at(l, tt));
                    let amp = 2.0 * f32::from(t.s) * m * w;
                    if amp == 0.0 {
                        continue;
                    }
                    let tc = tt + f64::from($mod_name::head::Controls::at(warp, tt));
                    let h = (h0
                        + f64::from($mod_name::head::Controls::at(dd, tt))
                            / $mod_name::consts::UM_PER_SAMPLE) as f32;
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

            fn ensure_track(
                &mut self,
                track_n: i64,
                prepare_track: &mut dyn FnMut(i64) -> $mod_name::pipeline::TrackControlInput,
                neighbor_transitions: &mut dyn FnMut(
                    i64,
                ) -> Option<
                    Arc<Vec<$mod_name::record::Transition>>,
                >,
            ) {
                if self.rf_cache.contains_key(&track_n) {
                    return;
                }
                let input = prepare_track(track_n);
                let (g0, len) = $std_val.track_window(track_n);
                let hp = &input.head;
                let h0 = hp.h0_samples();
                let mut buf = vec![0.0f32; len];
                Self::render_pulses_f64(
                    &input.transitions,
                    0.0,
                    &input.warp,
                    &input.dd,
                    &input.mag,
                    Some(&input.lateral[2]),
                    h0,
                    &mut buf,
                );
                if hp.azimuth_error_deg > 0.0 {
                    let mean_w =
                        input.lateral[2].iter().sum::<f32>() as f64 / input.lateral[2].len() as f64;
                    $mod_name::head::azimuth_smooth(
                        &mut buf,
                        hp.width_um * mean_w,
                        hp.azimuth_error_deg,
                    );
                }
                let mag_ones = vec![1.0f32; input.mag.len()];
                let adj_off = self.params.speed.adjacent_track_offset_rf();
                for (k, &j) in $mod_name::tracking::NEIGHBOURS.iter().enumerate() {
                    if j == 0 {
                        continue;
                    }
                    let wmax = input.lateral[k].iter().copied().fold(0.0f32, f32::max);
                    if wmax < 0.003 {
                        continue;
                    }
                    let Some(tr) = neighbor_transitions(track_n + j) else {
                        continue;
                    };
                    let mut nb = vec![0.0f32; len];
                    Self::render_pulses_f64(
                        &tr,
                        -(j as f64) * adj_off,
                        &input.warp,
                        &input.dd,
                        &mag_ones,
                        Some(&input.lateral[k]),
                        h0,
                        &mut nb,
                    );
                    if j.abs() % 2 == 1 {
                        $mod_name::head::azimuth_smooth(
                            &mut nb,
                            hp.width_um * wmax as f64,
                            2.0 * $mod_name::consts::AZIMUTH_DEG,
                        );
                    }
                    for (a, b) in buf.iter_mut().zip(nb.iter()) {
                        *a += *b;
                    }
                }
                let itf = &input.interference;
                if itf.head_magnet_on() {
                    let t_mid = (g0 + (len / 2) as i64) as f64 / $mod_name::consts::FS_RF;
                    let gain = $mod_name::interference::head_signal_gain(itf, t_mid) as f32;
                    for v in &mut buf {
                        *v *= gain;
                    }
                }
                let mut rng = vhsphys_core::rng::Rng::new(self.params.seed, STREAM_HEAD, track_n);
                $mod_name::head::head_front_end(&mut buf, hp, &mut rng);
                if itf.rf_on() {
                    $mod_name::interference::rf_pickup_add(
                        itf,
                        g0,
                        &mut buf,
                        $mod_name::head::nominal_fm_amplitude(
                            $mod_name::head::NOMINAL_CARRIER_HZ,
                            hp.h0_samples(),
                        ),
                    );
                }
                self.rf_cache.insert(track_n, buf);
            }
        }

        impl $mod_name::pipeline::PlaybackAccel for $name {
            fn process_segments(
                &mut self,
                fields: &[i64],
                prepare_track: &mut dyn FnMut(i64) -> $mod_name::pipeline::TrackControlInput,
                neighbor_transitions: &mut dyn FnMut(
                    i64,
                ) -> Option<
                    Arc<Vec<$mod_name::record::Transition>>,
                >,
            ) -> Result<Vec<(i64, $mod_name::pipeline::AccelFieldOutput)>, String> {
                let mut out = Vec::with_capacity(fields.len());
                let margin = $std_val.track_margin_rf() as i64;
                let warm = $std_val.segment_warm_rf() as i64;
                let os = $mod_name::consts::OS as i64;
                for &n in fields {
                    self.ensure_track(n - 1, prepare_track, neighbor_transitions);
                    self.ensure_track(n, prepare_track, neighbor_transitions);
                    self.ensure_track(n + 1, prepare_track, neighbor_transitions);

                    let g_a = $std_val.switch_time(n) - warm;
                    let g_s = $std_val.switch_time(n);
                    let g_e = $std_val.switch_time(n + 1);
                    let g_b = g_e + warm;
                    let n_seg = (g_b - g_a) as usize;
                    let mut seg_rf = Vec::with_capacity(n_seg);
                    let prev = &self.rf_cache[&(n - 1)];
                    let cur = &self.rf_cache[&n];
                    let next = &self.rf_cache[&(n + 1)];
                    let prev_g0 = $std_val.switch_time(n - 1) - margin;
                    let cur_g0 = $std_val.switch_time(n) - margin;
                    let next_g0 = $std_val.switch_time(n + 1) - margin;
                    seg_rf
                        .extend_from_slice(&prev[(g_a - prev_g0) as usize..(g_s - prev_g0) as usize]);
                    seg_rf.extend_from_slice(&cur[(g_s - cur_g0) as usize..(g_e - cur_g0) as usize]);
                    seg_rf
                        .extend_from_slice(&next[(g_e - next_g0) as usize..(g_b - next_g0) as usize]);

                    let seg =
                        $mod_name::electronics::process_segment(&seg_rf, &self.params.deck, g_a);
                    let a = (warm / os) as usize;
                    let b = a + $std_val.field_bb();
                    let luma = seg.luma[a..b].to_vec();
                    let cunder = seg.cunder[a..b].to_vec();
                    let doc_cnt = seg.dropout[a..b].iter().filter(|&&d| d != 0).count();
                    let doc_fraction = doc_cnt as f64 / (b - a) as f64;
                    let rms_rf = (seg_rf[warm as usize..warm as usize + $std_val.field_rf()]
                        .iter()
                        .map(|&v| f64::from(v) * f64::from(v))
                        .sum::<f64>()
                        / $std_val.field_rf() as f64)
                        .sqrt();
                    out.push((
                        n,
                        $mod_name::pipeline::AccelFieldOutput {
                            bb_start: g_s / os,
                            luma,
                            cunder,
                            doc_fraction: doc_fraction as f32,
                            carrier_level: rms_rf as f32,
                        },
                    ));
                }
                Ok(out)
            }

            fn set_deck_supply(&mut self, supply: &$mod_name::electronics::SupplyParams) -> bool {
                self.params.deck.supply = supply.clone();
                true
            }

            fn set_interference_lanes(&mut self, itf: &vhsphys_core::interference_params::InterferenceParams) -> bool {
                self.params.interference = itf.clone();
                true
            }
        }
    };
}

define_cpu_f64_ref_accel!(NtscF64RefAccel, ntsc, VideoStandard::Ntsc);
define_cpu_f64_ref_accel!(PalF64RefAccel, pal, VideoStandard::Pal);

macro_rules! define_spy_accel {
    ($name:ident, $mod_name:ident) => {
        struct $name {
            inner: GpuPlaybackAccel,
            captured: Arc<Mutex<HashMap<i64, $mod_name::pipeline::AccelFieldOutput>>>,
        }

        impl $mod_name::pipeline::PlaybackAccel for $name {
            fn process_segments(
                &mut self,
                fields: &[i64],
                prepare_track: &mut dyn FnMut(i64) -> $mod_name::pipeline::TrackControlInput,
                neighbor_transitions: &mut dyn FnMut(
                    i64,
                ) -> Option<
                    Arc<Vec<$mod_name::record::Transition>>,
                >,
            ) -> Result<Vec<(i64, $mod_name::pipeline::AccelFieldOutput)>, String> {
                let res = self
                    .inner
                    .process_segments(fields, prepare_track, neighbor_transitions)?;
                let mut map = self.captured.lock().unwrap();
                for (n, out) in &res {
                    map.insert(*n, out.clone());
                }
                Ok(res)
            }
        }
    };
}

define_spy_accel!(NtscSpyAccel, ntsc);
define_spy_accel!(PalSpyAccel, pal);

fn drain_ntsc_baseband(
    session: &mut ntsc::pipeline::Session,
    clip: &[Frame],
    batch: usize,
) -> Vec<ntsc::video::Baseband> {
    let mut out = Vec::with_capacity(clip.len());
    for f in clip {
        session.push(f);
        while session.ready() > 0 {
            let (_, bbs) = session.process_baseband(batch);
            out.extend(bbs);
        }
    }
    session.finish();
    while session.ready() > 0 {
        let (_, bbs) = session.process_baseband(batch);
        out.extend(bbs);
    }
    out
}

fn drain_pal_baseband(
    session: &mut pal::pipeline::Session,
    clip: &[Frame],
    batch: usize,
) -> Vec<pal::video::Baseband> {
    let mut out = Vec::with_capacity(clip.len());
    for f in clip {
        session.push(f);
        while session.ready() > 0 {
            let (_, bbs) = session.process_baseband(batch);
            out.extend(bbs);
        }
    }
    session.finish();
    while session.ready() > 0 {
        let (_, bbs) = session.process_baseband(batch);
        out.extend(bbs);
    }
    out
}

fn drain_ntsc_frames(
    session: &mut ntsc::pipeline::Session,
    clip: &[Frame],
    batch: usize,
) -> Vec<Frame> {
    let mut out = Vec::with_capacity(clip.len());
    for f in clip {
        session.push(f);
        while session.ready() > 0 {
            out.extend(session.process(batch));
        }
    }
    session.finish();
    while session.ready() > 0 {
        out.extend(session.process(batch));
    }
    out
}

fn drain_pal_frames(
    session: &mut pal::pipeline::Session,
    clip: &[Frame],
    batch: usize,
) -> Vec<Frame> {
    let mut out = Vec::with_capacity(clip.len());
    for f in clip {
        session.push(f);
        while session.ready() > 0 {
            out.extend(session.process(batch));
        }
    }
    session.finish();
    while session.ready() > 0 {
        out.extend(session.process(batch));
    }
    out
}

fn drain_ntsc_chain(chain: &mut ntsc::pipeline::Chain, clip: &[Frame]) -> Vec<Frame> {
    let mut out = Vec::new();
    for f in clip {
        chain.push(f);
        while chain.ready() > 0 {
            out.extend(chain.process(STREAM_BATCH));
        }
    }
    chain.finish();
    while chain.ready() > 0 {
        out.extend(chain.process(STREAM_BATCH));
    }
    out
}

fn drain_pal_chain(chain: &mut pal::pipeline::Chain, clip: &[Frame]) -> Vec<Frame> {
    let mut out = Vec::new();
    for f in clip {
        chain.push(f);
        while chain.ready() > 0 {
            out.extend(chain.process(STREAM_BATCH));
        }
    }
    chain.finish();
    while chain.ready() > 0 {
        out.extend(chain.process(STREAM_BATCH));
    }
    out
}

fn check_early_segment_parity(label: &str, cpu_luma: &[f32], cpu_cu: &[f32], gpu_luma: &[f32], gpu_cu: &[f32]) {
    let (l_max, l_rms) = plane_metrics(&cpu_luma[EARLY_BB_LO..EARLY_BB_HI], &gpu_luma[EARLY_BB_LO..EARLY_BB_HI]);
    let (c_max, c_rms) = plane_metrics(&cpu_cu[EARLY_BB_LO..EARLY_BB_HI], &gpu_cu[EARLY_BB_LO..EARLY_BB_HI]);
    assert!(
        l_max <= EARLY_CPU_LUMA_MAX_IRE
            && l_rms <= EARLY_CPU_LUMA_RMS_IRE
            && c_max <= EARLY_CPU_CUNDER_MAX_IRE
            && c_rms <= EARLY_CPU_CUNDER_RMS_IRE,
        "{label} early-track mismatch against ComputeBackend::Cpu: luma=({l_max:.5},{l_rms:.5}) cunder=({c_max:.5},{c_rms:.5})"
    );
}

fn check_ntsc_case(
    label: &str,
    gpu: &Arc<vhsphys_gpu::Gpu>,
    preset: Option<&str>,
    text: &str,
    seed: u64,
    tol: BasebandTol,
    verify_early_stock_cpu: bool,
) -> PlaybackAccelStats {
    let p = make_noise_free_ntsc(preset, text, seed);
    let clip = make_ntsc_clip(CLIP_FRAMES);

    let mut f64_s =
        ntsc::pipeline::Session::new(p.clone()).with_backend(ntsc::pipeline::ComputeBackend::Gpu);
    f64_s.set_playback_accel(Some(Box::new(NtscF64RefAccel::new(f64_s.params.clone()))));
    let f64_bb = drain_ntsc_baseband(&mut f64_s, &clip, STREAM_BATCH);

    let mut gpu_s = ntsc::pipeline::Session::new(p.clone());
    let accel =
        GpuPlaybackAccel::from_ntsc_params(Arc::clone(gpu), &gpu_s.params).expect("ntsc accel");
    let stats = accel.stats_handle();
    let captured = Arc::new(Mutex::new(HashMap::new()));
    gpu_s.set_playback_accel(Some(Box::new(NtscSpyAccel {
        inner: accel,
        captured: Arc::clone(&captured),
    })));
    let gpu_bb = if verify_early_stock_cpu {
        let mut cpu_s =
            ntsc::pipeline::Session::new(p).with_backend(ntsc::pipeline::ComputeBackend::Cpu);
        for f in &clip {
            cpu_s.push(f);
            gpu_s.push(f);
        }
        cpu_s.finish();
        gpu_s.finish();
        let cpu_seg0 = cpu_s.debug_field(0);
        let (_, bbs) = gpu_s.try_process_baseband(CLIP_FRAMES).expect("gpu baseband");
        let gpu_seg0 = &captured.lock().unwrap()[&0];
        check_early_segment_parity(
            label,
            &cpu_seg0.luma,
            &cpu_seg0.cunder,
            &gpu_seg0.luma,
            &gpu_seg0.cunder,
        );
        bbs
    } else {
        drain_ntsc_baseband(&mut gpu_s, &clip, STREAM_BATCH)
    };

    assert_eq!(f64_bb.len(), gpu_bb.len(), "{label}: frame count mismatch");
    let mut worst = BasebandStats::default();
    for (c, g) in f64_bb.iter().zip(gpu_bb.iter()) {
        worst = worst.worst(compare_ntsc_baseband(c, g));
    }
    assert_baseband_parity(label, worst, tol);
    stats
}

#[test]
fn session_ntsc_sp_lp_ep_hq_and_ring_cache_parity() {
    let Some(gpu) = get_gpu() else {
        return;
    };
    let gpu = Arc::new(gpu);

    let sp_stats = check_ntsc_case(
        "ntsc_sp_worn",
        &gpu,
        Some("worn"),
        "speed = \"sp\"",
        11,
        WORN_BB_TOL,
        true,
    );
    let expected_segments = (CLIP_FRAMES * 2 + 1) as u64;
    let expected_tracks = (CLIP_FRAMES * 2 + 3) as u64;
    assert_eq!(sp_stats.fields_processed(), expected_segments);
    assert_eq!(sp_stats.tracks_rendered(), expected_tracks);
    assert_eq!(
        sp_stats.ring_cache_hits(),
        expected_segments * 3 - expected_tracks,
        "rf_ring should reuse previous and current tracks across sequential fields"
    );

    check_ntsc_case(
        "ntsc_sp_good",
        &gpu,
        Some("good"),
        "speed = \"sp\"",
        11,
        CLEAN_BB_TOL,
        false,
    );
    let lp_stats = check_ntsc_case(
        "ntsc_lp_worn",
        &gpu,
        Some("worn"),
        "speed = \"lp\"",
        22,
        WORN_BB_TOL,
        false,
    );
    assert!(lp_stats.ring_cache_hits() > lp_stats.tracks_rendered());

    let ep_stats = check_ntsc_case(
        "ntsc_ep_worn",
        &gpu,
        Some("worn"),
        "speed = \"ep\"",
        33,
        WORN_BB_TOL,
        false,
    );
    assert!(ep_stats.ring_cache_hits() > ep_stats.tracks_rendered());

    let hq_stats = check_ntsc_case(
        "ntsc_hq_worn",
        &gpu,
        Some("worn"),
        "speed = \"sp\"\nhq = true",
        44,
        WORN_BB_TOL,
        false,
    );
    assert!(hq_stats.ring_cache_hits() > hq_stats.tracks_rendered());
}

#[test]
fn session_pal_sp_parity() {
    let Some(gpu) = get_gpu() else {
        return;
    };
    let gpu = Arc::new(gpu);
    let clip = make_pal_clip(CLIP_FRAMES);

    for (label, preset, tol, verify_early) in [
        ("pal_sp_worn", Some("worn"), WORN_BB_TOL, true),
        ("pal_sp_good", Some("good"), CLEAN_BB_TOL, false),
    ] {
        let p = make_noise_free_pal(preset, "speed = \"sp\"", 55);

        let mut f64_s =
            pal::pipeline::Session::new(p.clone()).with_backend(pal::pipeline::ComputeBackend::Gpu);
        f64_s.set_playback_accel(Some(Box::new(PalF64RefAccel::new(f64_s.params.clone()))));
        let f64_bb = drain_pal_baseband(&mut f64_s, &clip, STREAM_BATCH);

        let mut gpu_s = pal::pipeline::Session::new(p.clone());
        let accel =
            GpuPlaybackAccel::from_pal_params(Arc::clone(&gpu), &gpu_s.params).expect("pal accel");
        let stats = accel.stats_handle();
        let captured = Arc::new(Mutex::new(HashMap::new()));
        gpu_s.set_playback_accel(Some(Box::new(PalSpyAccel {
            inner: accel,
            captured: Arc::clone(&captured),
        })));
        let gpu_bb = if verify_early {
            let mut cpu_s =
                pal::pipeline::Session::new(p).with_backend(pal::pipeline::ComputeBackend::Cpu);
            for f in &clip {
                cpu_s.push(f);
                gpu_s.push(f);
            }
            cpu_s.finish();
            gpu_s.finish();
            let cpu_seg0 = cpu_s.debug_field(0);
            let (_, bbs) = gpu_s.try_process_baseband(CLIP_FRAMES).expect("pal baseband");
            let gpu_seg0 = &captured.lock().unwrap()[&0];
            check_early_segment_parity(
                label,
                &cpu_seg0.luma,
                &cpu_seg0.cunder,
                &gpu_seg0.luma,
                &gpu_seg0.cunder,
            );
            bbs
        } else {
            drain_pal_baseband(&mut gpu_s, &clip, STREAM_BATCH)
        };

        assert_eq!(f64_bb.len(), gpu_bb.len(), "{label}: frame count mismatch");
        let mut worst = BasebandStats::default();
        for (c, g) in f64_bb.iter().zip(gpu_bb.iter()) {
            worst = worst.worst(compare_pal_baseband(c, g));
        }
        assert_baseband_parity(label, worst, tol);
        assert_eq!(stats.fields_processed(), (CLIP_FRAMES * 2 + 1) as u64);
        assert!(stats.ring_cache_hits() > stats.tracks_rendered());
    }

    // End-to-end PAL `Session::process` RGB `Frame` parity.
    let pf = make_noise_free_pal(Some("worn"), "speed = \"sp\"", 56);
    let mut ff =
        pal::pipeline::Session::new(pf.clone()).with_backend(pal::pipeline::ComputeBackend::Gpu);
    ff.set_playback_accel(Some(Box::new(PalF64RefAccel::new(ff.params.clone()))));
    let f64_frames = drain_pal_frames(&mut ff, &clip, STREAM_BATCH);

    let mut gf = pal::pipeline::Session::new(pf).with_backend(pal::pipeline::ComputeBackend::Gpu);
    let af = GpuPlaybackAccel::from_pal_params(Arc::clone(&gpu), &gf.params).expect("pal frames");
    let frame_stats = af.stats_handle();
    gf.set_playback_accel(Some(Box::new(af)));
    let gpu_frames = drain_pal_frames(&mut gf, &clip, STREAM_BATCH);
    assert_frame_parity(
        "pal_sp_worn_frames",
        &f64_frames,
        &gpu_frames,
        SINGLE_GEN_RGB_MEAN_ABS_TOL,
        Some(SINGLE_GEN_RGB_MAX_DIFF),
    );
    assert_eq!(frame_stats.fields_processed(), (CLIP_FRAMES * 2 + 1) as u64);
    assert_eq!(frame_stats.frames_decoded(), CLIP_FRAMES as u64);
    assert_eq!(frame_stats.frames_scanned(), CLIP_FRAMES as u64);
}

fn build_automation_schedule() -> AutomationSchedule {
    let mut sched = AutomationSchedule::new();
    sched.set_track(
        "tracking_offset_um",
        AutomationTrack::linear_ramp(0.0, -8.0, 4.0, 22.0),
    );
    sched.set_track(
        "tracking_slope_um",
        AutomationTrack::linear_ramp(0.0, 1.0, 4.0, 8.0),
    );
    sched.set_track(
        "tracking_bow_um",
        AutomationTrack::linear_ramp(0.0, 0.5, 4.0, 3.0),
    );
    sched.set_track(
        "head_spacing_um",
        AutomationTrack::linear_ramp(0.0, 0.0, 4.0, 0.30),
    );
    sched.set_track(
        "head_wear_um",
        AutomationTrack::linear_ramp(0.0, 0.0, 4.0, 0.25),
    );
    sched.set_track(
        "head_gain",
        AutomationTrack::linear_ramp(0.0, 1.0, 4.0, 0.82),
    );
    sched.set_track("h0_um", AutomationTrack::linear_ramp(0.0, 0.0, 4.0, 0.14));
    sched.set_track(
        "azimuth_error_deg",
        AutomationTrack::new(vec![Keyframe::linear(0.0, 0.0), Keyframe::hold(4.0, 0.18)]),
    );
    sched.set_track(
        "head_magnet_cm",
        AutomationTrack::linear_ramp(0.0, 25.0, 4.0, 6.0),
    );
    sched.set_track(
        "tension_offset",
        AutomationTrack::linear_ramp(0.0, 0.0, 4.0, -1.2),
    );
    sched.set_track("tension_error", AutomationTrack::linear_ramp(0.0, 0.0, 4.0, 0.6));
    sched.set_track("head_clog", AutomationTrack::linear_ramp(0.0, 0.0, 4.0, 0.4));
    sched
}

/// A schedule with a lane on the outside world: the ground loop, rising over the clip.
fn outside_world_schedule() -> AutomationSchedule {
    let mut sched = AutomationSchedule::new();
    sched.set_track("ground_loop_mv", AutomationTrack::linear_ramp(0.0, 0.0, 4.0, 40.0));
    sched
}

/// An accelerator that does not follow the outside world's lanes (the spy keeps the trait's defaults) is passed over
/// for the host, and a GPU-only session refuses the run.
#[test]
fn session_runs_on_the_host_when_a_lane_is_one_the_device_does_not_follow() {
    let Some(gpu) = get_gpu() else {
        return;
    };
    let gpu = Arc::new(gpu);
    let spy = |params: &ntsc::pipeline::Params| {
        let inner = GpuPlaybackAccel::from_ntsc_params(Arc::clone(&gpu), params).expect("ntsc accel");
        let stats = inner.stats_handle();
        (NtscSpyAccel { inner, captured: Arc::new(Mutex::new(HashMap::new())) }, stats)
    };
    let clip = make_ntsc_clip(CLIP_FRAMES);
    let p = make_noise_free_ntsc(Some("worn"), "speed = \"sp\"", 77);

    let mut host = ntsc::pipeline::Session::new(p.clone())
        .with_automation(outside_world_schedule())
        .with_backend(ntsc::pipeline::ComputeBackend::Cpu);
    let host_frames = drain_ntsc_frames(&mut host, &clip, STREAM_BATCH);

    let mut auto = ntsc::pipeline::Session::new(p.clone()).with_automation(outside_world_schedule());
    let (accel, stats) = spy(&auto.params);
    auto.set_playback_accel(Some(Box::new(accel)));
    let auto_frames = drain_ntsc_frames(&mut auto, &clip, STREAM_BATCH);

    assert_eq!(stats.fields_processed(), 0, "the device played fields it cannot follow the lanes of");
    assert_eq!(host_frames.len(), auto_frames.len());
    for (k, (a, b)) in host_frames.iter().zip(&auto_frames).enumerate() {
        assert!(a.rgb == b.rgb, "frame {k} differs from the host's");
    }

    let mut strict = ntsc::pipeline::Session::new(p)
        .with_automation(outside_world_schedule())
        .with_backend(ntsc::pipeline::ComputeBackend::Gpu);
    let (accel, _) = spy(&strict.params);
    strict.set_playback_accel(Some(Box::new(accel)));
    for f in &clip {
        strict.push(f);
    }
    strict.finish();
    let Err(err) = strict.try_process(STREAM_BATCH) else {
        panic!("a GPU-only session played a lane the device does not follow");
    };
    assert!(err.contains("outside world"), "unexpected error: {err}");
}

#[test]
fn session_dynamic_automation_parity() {
    let Some(gpu) = get_gpu() else {
        return;
    };
    let gpu = Arc::new(gpu);
    let sched = build_automation_schedule();
    let clip = make_ntsc_clip(CLIP_FRAMES);
    let p = make_noise_free_ntsc(Some("worn"), "speed = \"sp\"", 77);

    let mut fs = ntsc::pipeline::Session::new(p.clone())
        .with_automation(sched.clone())
        .with_backend(ntsc::pipeline::ComputeBackend::Gpu);
    fs.set_playback_accel(Some(Box::new(NtscF64RefAccel::new(fs.params.clone()))));
    let f64_frames = drain_ntsc_frames(&mut fs, &clip, STREAM_BATCH);

    let mut gs = ntsc::pipeline::Session::new(p)
        .with_automation(sched)
        .with_backend(ntsc::pipeline::ComputeBackend::Gpu);
    let accel =
        GpuPlaybackAccel::from_ntsc_params(Arc::clone(&gpu), &gs.params).expect("ntsc accel");
    let stats = accel.stats_handle();
    gs.set_playback_accel(Some(Box::new(accel)));
    let gpu_frames = drain_ntsc_frames(&mut gs, &clip, STREAM_BATCH);

    assert_frame_parity(
        "ntsc_dynamic_automation",
        &f64_frames,
        &gpu_frames,
        SINGLE_GEN_RGB_MEAN_ABS_TOL,
        Some(SINGLE_GEN_RGB_MAX_DIFF),
    );
    assert_eq!(stats.fields_processed(), (CLIP_FRAMES * 2 + 1) as u64);
    assert_eq!(stats.frames_decoded(), CLIP_FRAMES as u64);
    assert_eq!(stats.frames_scanned(), CLIP_FRAMES as u64);
    assert!(stats.ring_cache_hits() > stats.tracks_rendered());
}

#[test]
fn chain_multigen_ntsc_and_pal_parity() {
    let Some(gpu) = get_gpu() else {
        return;
    };
    let gpu = Arc::new(gpu);

    // 2-generation NTSC chain
    {
        let p0 = make_noise_free_ntsc(Some("worn"), "speed = \"sp\"", 101);
        let p1 = make_noise_free_ntsc(Some("worn"), "speed = \"lp\"", 102);
        let clip = make_ntsc_clip(CHAIN_FRAMES);

        let mut f64_chain = ntsc::pipeline::Chain::new(vec![p0.clone(), p1.clone()])
            .with_backend(ntsc::pipeline::ComputeBackend::Gpu)
            .with_playback_accel(|params| {
                Ok::<Box<dyn ntsc::pipeline::PlaybackAccel>, String>(Box::new(
                    NtscF64RefAccel::new(params.clone()),
                ))
            })
            .expect("attach f64 ntsc chain");
        let f64_frames = drain_ntsc_chain(&mut f64_chain, &clip);

        let mut gpu_chain = ntsc::pipeline::Chain::new(vec![p0, p1])
            .with_backend(ntsc::pipeline::ComputeBackend::Gpu)
            .with_playback_accel(GpuPlaybackAccel::ntsc_factory(Arc::clone(&gpu)))
            .expect("attach ntsc chain accel");
        assert_eq!(gpu_chain.stages().len(), 2);
        let gpu_frames = drain_ntsc_chain(&mut gpu_chain, &clip);

        assert_frame_parity(
            "ntsc_chain_2gen",
            &f64_frames,
            &gpu_frames,
            CHAIN_RGB_MEAN_ABS_TOL,
            None,
        );
    }

    // 2-generation PAL chain
    {
        let p0 = make_noise_free_pal(Some("worn"), "speed = \"sp\"", 201);
        let p1 = make_noise_free_pal(Some("worn"), "speed = \"lp\"", 202);
        let clip = make_pal_clip(CHAIN_FRAMES);

        let mut f64_chain = pal::pipeline::Chain::new(vec![p0.clone(), p1.clone()])
            .with_backend(pal::pipeline::ComputeBackend::Gpu)
            .with_playback_accel(|params| {
                Ok::<Box<dyn pal::pipeline::PlaybackAccel>, String>(Box::new(
                    PalF64RefAccel::new(params.clone()),
                ))
            })
            .expect("attach f64 pal chain");
        let f64_frames = drain_pal_chain(&mut f64_chain, &clip);

        let mut gpu_chain = pal::pipeline::Chain::new(vec![p0, p1])
            .with_backend(pal::pipeline::ComputeBackend::Gpu)
            .with_playback_accel(GpuPlaybackAccel::pal_factory(Arc::clone(&gpu)))
            .expect("attach pal chain accel");
        assert_eq!(gpu_chain.stages().len(), 2);
        let gpu_frames = drain_pal_chain(&mut gpu_chain, &clip);

        assert_frame_parity(
            "pal_chain_2gen",
            &f64_frames,
            &gpu_frames,
            CHAIN_RGB_MEAN_ABS_TOL,
            None,
        );
    }
}

#[test]
fn session_full_vram_frame_and_crt_interference_parity() {
    let Some(gpu) = get_gpu() else {
        return;
    };
    let gpu = Arc::new(gpu);
    let ntsc_clip = make_ntsc_clip(CLIP_FRAMES);

    for (label, speed_toml, seed) in [
        ("ntsc_sp_vram_frames", "speed = \"sp\"", 31),
        ("ntsc_lp_vram_frames", "speed = \"lp\"", 32),
    ] {
        let p = make_noise_free_ntsc(Some("worn"), speed_toml, seed);
        let mut ff =
            ntsc::pipeline::Session::new(p.clone()).with_backend(ntsc::pipeline::ComputeBackend::Gpu);
        ff.set_playback_accel(Some(Box::new(NtscF64RefAccel::new(ff.params.clone()))));
        let f64_frames = drain_ntsc_frames(&mut ff, &ntsc_clip, STREAM_BATCH);

        let mut gf =
            ntsc::pipeline::Session::new(p).with_backend(ntsc::pipeline::ComputeBackend::Gpu);
        let af = GpuPlaybackAccel::from_ntsc_params(Arc::clone(&gpu), &gf.params).expect(label);
        let stats = af.stats_handle();
        gf.set_playback_accel(Some(Box::new(af)));
        let gpu_frames = drain_ntsc_frames(&mut gf, &ntsc_clip, STREAM_BATCH);

        assert_frame_parity(
            label,
            &f64_frames,
            &gpu_frames,
            SINGLE_GEN_RGB_MEAN_ABS_TOL,
            Some(SINGLE_GEN_RGB_MAX_DIFF),
        );
        assert_eq!(stats.fields_processed(), (CLIP_FRAMES * 2 + 1) as u64);
        assert_eq!(stats.frames_decoded(), CLIP_FRAMES as u64);
        assert_eq!(stats.frames_scanned(), CLIP_FRAMES as u64);
        assert!(stats.tracks_recorded() > 0);
    }

    // Verify `try_process_baseband` with direct `GpuPlaybackAccel` uses VRAM `DecodeKernel`
    // without running `CrtKernel`.
    {
        let p = make_noise_free_ntsc(Some("worn"), "speed = \"sp\"", 33);
        let mut ff =
            ntsc::pipeline::Session::new(p.clone()).with_backend(ntsc::pipeline::ComputeBackend::Gpu);
        ff.set_playback_accel(Some(Box::new(NtscF64RefAccel::new(ff.params.clone()))));
        let f64_bb = drain_ntsc_baseband(&mut ff, &ntsc_clip, STREAM_BATCH);

        let mut gb =
            ntsc::pipeline::Session::new(p).with_backend(ntsc::pipeline::ComputeBackend::Gpu);
        let ab = GpuPlaybackAccel::from_ntsc_params(Arc::clone(&gpu), &gb.params)
            .expect("ntsc bb vram");
        let stats = ab.stats_handle();
        gb.set_playback_accel(Some(Box::new(ab)));
        let gpu_bb = drain_ntsc_baseband(&mut gb, &ntsc_clip, STREAM_BATCH);

        let mut worst = BasebandStats::default();
        for (c, g) in f64_bb.iter().zip(gpu_bb.iter()) {
            worst = worst.worst(compare_ntsc_baseband(c, g));
        }
        assert_baseband_parity("ntsc_sp_vram_decode_bb", worst, WORN_BB_TOL);
        assert_eq!(stats.frames_decoded(), CLIP_FRAMES as u64);
        assert_eq!(stats.frames_scanned(), 0);
    }

    // PAL SP end-to-end `Session::process` with stray magnetic field and animated CRT magnet.
    {
        let pal_clip = make_pal_clip(CLIP_FRAMES);
        let mut p = make_noise_free_pal(Some("worn"), "speed = \"sp\"", 64);
        p.interference.mains.stray_field_ut = 80.0;
        p.interference.crt.magnet.kind = MagnetKind::Neodymium;
        p.interference.crt.magnet.rho_m = 0.22;
        p.interference.crt.magnet.z_m = 0.30;

        let mut sched = AutomationSchedule::new();
        sched.set_track(
            "crt_magnet_angle_deg",
            AutomationTrack::linear_ramp(0.0, 0.0, 4.0, 90.0),
        );
        sched.set_track(
            "crt_magnet_cm",
            AutomationTrack::linear_ramp(0.0, 22.0, 4.0, 14.0),
        );
        sched.set_track(
            "crt_magnet_z_cm",
            AutomationTrack::linear_ramp(0.0, 30.0, 4.0, 26.0),
        );

        let mut ff = pal::pipeline::Session::new(p.clone())
            .with_automation(sched.clone())
            .with_backend(pal::pipeline::ComputeBackend::Gpu);
        ff.set_playback_accel(Some(Box::new(PalF64RefAccel::new(ff.params.clone()))));
        let f64_frames = drain_pal_frames(&mut ff, &pal_clip, STREAM_BATCH);

        let mut gf = pal::pipeline::Session::new(p)
            .with_automation(sched)
            .with_backend(pal::pipeline::ComputeBackend::Gpu);
        let af = GpuPlaybackAccel::from_pal_params(Arc::clone(&gpu), &gf.params)
            .expect("pal crt magnet accel");
        let stats = af.stats_handle();
        gf.set_playback_accel(Some(Box::new(af)));
        let gpu_frames = drain_pal_frames(&mut gf, &pal_clip, STREAM_BATCH);

        assert_frame_parity(
            "pal_sp_vram_crt_magnet_stray",
            &f64_frames,
            &gpu_frames,
            0.05,
            None,
        );
        assert_eq!(stats.fields_processed(), (CLIP_FRAMES * 2 + 1) as u64);
        assert_eq!(stats.frames_decoded(), CLIP_FRAMES as u64);
        assert_eq!(stats.frames_scanned(), CLIP_FRAMES as u64);
    }
}

#[test]
fn compute_backend_policy_and_error_guards() {
    let p = make_noise_free_ntsc(Some("worn"), "speed = \"sp\"", 303);
    let clip = make_ntsc_clip(2);

    // Gpu requested without an attached accelerator returns an explicit error instead of falling back.
    let mut missing_gpu =
        ntsc::pipeline::Session::new(p.clone()).with_backend(ntsc::pipeline::ComputeBackend::Gpu);
    for f in &clip {
        missing_gpu.push(f);
    }
    missing_gpu.finish();
    let err = match missing_gpu.try_process_baseband(2) {
        Ok(_) => panic!("Gpu without PlaybackAccel must fail explicitly"),
        Err(err) => err,
    };
    assert!(err.contains("PlaybackAccel"), "unexpected error: {err}");

    // Chain also surfaces explicit error when Gpu is requested without an accelerator.
    let mut missing_chain = ntsc::pipeline::Chain::new(vec![p.clone()])
        .with_backend(ntsc::pipeline::ComputeBackend::Gpu);
    for f in &clip {
        missing_chain.push(f);
    }
    missing_chain.finish();
    let chain_err = match missing_chain.try_process(2) {
        Ok(_) => panic!("Chain with Gpu and no PlaybackAccel must fail explicitly"),
        Err(err) => err,
    };
    assert!(
        chain_err.contains("PlaybackAccel"),
        "unexpected chain error: {chain_err}"
    );

    // ComputeBackend::Auto falls back cleanly to CPU when no accelerator is attached.
    let mut auto_cpu = ntsc::pipeline::Session::new(p.clone());
    assert_eq!(auto_cpu.backend, ntsc::pipeline::ComputeBackend::Auto);
    assert!(!auto_cpu.has_playback_accel());
    let auto_cpu_frames = drain_ntsc_frames(&mut auto_cpu, &clip, 2);
    assert_eq!(auto_cpu_frames.len(), clip.len());

    let Some(gpu) = get_gpu() else {
        return;
    };
    let gpu = Arc::new(gpu);

    // ComputeBackend::Auto dispatches to an attached GPU accelerator.
    let mut auto_gpu = ntsc::pipeline::Session::new(p.clone());
    let auto_accel =
        GpuPlaybackAccel::from_ntsc_params(Arc::clone(&gpu), &auto_gpu.params).expect("auto accel");
    let auto_stats = auto_accel.stats_handle();
    auto_gpu.set_playback_accel(Some(Box::new(auto_accel)));
    assert!(auto_gpu.has_playback_accel());
    let _ = drain_ntsc_frames(&mut auto_gpu, &clip, 2);
    assert!(auto_stats.fields_processed() > 0);

    // ComputeBackend::Cpu bypasses an attached GPU accelerator cleanly.
    let mut cpu_forced =
        ntsc::pipeline::Session::new(p.clone()).with_backend(ntsc::pipeline::ComputeBackend::Cpu);
    let accel =
        GpuPlaybackAccel::from_ntsc_params(Arc::clone(&gpu), &cpu_forced.params).expect("accel");
    let stats = accel.stats_handle();
    cpu_forced.set_playback_accel(Some(Box::new(accel)));
    let _ = drain_ntsc_frames(&mut cpu_forced, &clip, 2);
    assert_eq!(
        stats.fields_processed(),
        0,
        "ComputeBackend::Cpu must not invoke GPU accelerator"
    );

    // Attaching a PAL accelerator to an NTSC session returns an explicit standard-mismatch error.
    let pal_p = make_noise_free_pal(Some("worn"), "speed = \"sp\"", 304);
    let wrong_accel = GpuPlaybackAccel::from_pal_params(gpu, &pal_p).expect("pal accel");
    let mut mismatched = ntsc::pipeline::Session::new(p)
        .with_backend(ntsc::pipeline::ComputeBackend::Gpu)
        .with_playback_accel(Box::new(wrong_accel));
    for f in &clip {
        mismatched.push(f);
    }
    mismatched.finish();
    let err = match mismatched.try_process_baseband(2) {
        Ok(_) => panic!("PAL accelerator attached to NTSC session must error explicitly"),
        Err(err) => err,
    };
    assert!(err.contains("Pal"), "unexpected mismatch error: {err}");
}

fn drain_rack(rack: &mut Rack, clip: &[Frame]) -> Result<Vec<Frame>, String> {
    let mut out = Vec::new();
    for f in clip {
        rack.push(f);
        while rack.ready() > 0 {
            out.extend(rack.try_process(STREAM_BATCH)?);
        }
    }
    rack.try_finish()?;
    while rack.ready() > 0 {
        out.extend(rack.try_process(STREAM_BATCH)?);
    }
    Ok(out)
}

#[test]
fn rack_heterogeneous_ntsc_to_pal_parity() {
    let p_ntsc = make_noise_free_ntsc(Some("good"), "speed = \"sp\"", 401);
    let p_pal = make_noise_free_pal(Some("good"), "speed = \"sp\"", 402);
    let plan = RackPlan {
        stages: vec![
            StageSpec {
                name: "ntsc_gen".to_string(),
                params: StageParams::L525(Box::new(p_ntsc)),
            },
            StageSpec {
                name: "pal_gen".to_string(),
                params: StageParams::L625(Box::new(p_pal)),
            },
        ],
        links: vec![NamedLink {
            name: "ntsc_to_pal".to_string(),
            spec: LinkSpec::StandardsConverter {
                profile: ConverterProfile::BbcFourField,
            },
        }],
    };
    let clip = make_ntsc_clip(CHAIN_FRAMES);

    // Gpu requested without an attached accelerator returns an explicit error via try_finish.
    let mut missing_rack = Rack::new(plan.clone(), Rational::ZERO).expect("missing rack");
    missing_rack.set_backend(ntsc::pipeline::ComputeBackend::Gpu);
    for f in &clip {
        missing_rack.push(f);
    }
    let rack_err = missing_rack
        .try_finish()
        .expect_err("Rack with Gpu and no PlaybackAccel must fail explicitly");
    assert!(
        rack_err.contains("PlaybackAccel"),
        "unexpected rack error: {rack_err}"
    );

    let Some(gpu) = get_gpu() else {
        return;
    };
    let gpu = Arc::new(gpu);

    let mut cpu_rack = Rack::new(plan.clone(), Rational::ZERO).expect("cpu rack");
    cpu_rack.set_backend(ntsc::pipeline::ComputeBackend::Cpu);
    let cpu_frames = drain_rack(&mut cpu_rack, &clip).expect("cpu rack frames");

    let mut f64_rack = Rack::new(plan.clone(), Rational::ZERO).expect("f64 rack");
    f64_rack.set_backend(ntsc::pipeline::ComputeBackend::Gpu);
    f64_rack
        .set_playback_accel(
            |params| {
                Ok(Box::new(NtscF64RefAccel::new(params.clone()))
                    as Box<dyn ntsc::pipeline::PlaybackAccel>)
            },
            |params| {
                Ok(Box::new(PalF64RefAccel::new(params.clone()))
                    as Box<dyn pal::pipeline::PlaybackAccel>)
            },
        )
        .expect("attach f64 rack accel");
    let f64_frames = drain_rack(&mut f64_rack, &clip).expect("f64 rack frames");

    let mut gpu_rack = Rack::new(plan, Rational::ZERO).expect("gpu rack");
    gpu_rack.set_backend(ntsc::pipeline::ComputeBackend::Gpu);
    gpu_rack
        .set_playback_accel(
            GpuPlaybackAccel::ntsc_factory(Arc::clone(&gpu)),
            GpuPlaybackAccel::pal_factory(Arc::clone(&gpu)),
        )
        .expect("attach gpu rack accel");
    let gpu_frames = drain_rack(&mut gpu_rack, &clip).expect("gpu rack frames");

    assert!(!gpu_frames.is_empty());
    assert_frame_parity(
        "rack_ntsc_to_pal_f64_ref",
        &f64_frames,
        &gpu_frames,
        CHAIN_RGB_MEAN_ABS_TOL,
        None,
    );
    assert_eq!(
        cpu_frames.len(),
        gpu_frames.len(),
        "rack_ntsc_to_pal_cpu: frame count mismatch"
    );
}

fn drain_ntsc_field_pairs(
    session: &mut ntsc::pipeline::Session,
    pairs: &[(Frame, Frame)],
    batch: usize,
) -> Vec<Frame> {
    let mut out = Vec::with_capacity(pairs.len());
    for (f0, f1) in pairs {
        session.push_fields(f0, f1);
        while session.ready() > 0 {
            out.extend(session.process(batch));
        }
    }
    session.finish();
    while session.ready() > 0 {
        out.extend(session.process(batch));
    }
    out
}

fn assert_camera_frame_stats_parity(
    label: &str,
    cpu: &[Frame],
    gpu: &[Frame],
    max_mean_abs: f64,
    max_ch_mean_shift: f64,
) {
    assert_eq!(cpu.len(), gpu.len(), "{label}: frame count mismatch");
    for (idx, (cf, gf)) in cpu.iter().zip(gpu.iter()).enumerate() {
        assert_eq!(
            (cf.w, cf.h),
            (gf.w, gf.h),
            "{label} frame {idx}: size mismatch"
        );
        assert_eq!(cf.rgb.len(), gf.rgb.len());
        let mut sum_abs = 0u64;
        let mut c_ch = [0u64; 3];
        let mut g_ch = [0u64; 3];
        for (i, (&a, &b)) in cf.rgb.iter().zip(gf.rgb.iter()).enumerate() {
            sum_abs += u64::from(a.abs_diff(b));
            c_ch[i % 3] += u64::from(a);
            g_ch[i % 3] += u64::from(b);
        }
        let px = (cf.rgb.len() / 3) as f64;
        let mean_abs = sum_abs as f64 / cf.rgb.len() as f64;
        let max_ch_shift = (0..3)
            .map(|ch| ((c_ch[ch] as f64 - g_ch[ch] as f64) / px).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            mean_abs <= max_mean_abs,
            "{label} frame {idx}: mean RGB abs diff {mean_abs:.5} > {max_mean_abs}"
        );
        assert!(
            max_ch_shift <= max_ch_mean_shift,
            "{label} frame {idx}: channel mean shift {max_ch_shift:.5} > {max_ch_mean_shift}"
        );
    }
}

#[test]
fn session_camera_tube_end_to_end_parity_and_controls() {
    let Some(gpu) = get_gpu() else {
        return;
    };
    let gpu = Arc::new(gpu);

    // 1. NTSC ThreeTube PlumbiconAct (`Session::push` + `iris_stops` automation) + CPU fallback check.
    {
        let clip = make_ntsc_clip(CAMERA_CLIP_FRAMES);
        let mut p = make_noise_free_ntsc(Some("good"), "speed = \"sp\"", 71);
        p.camera.tube = TubeKind::PlumbiconAct;
        p.camera.layout = ntsc::camera::Layout::ThreeTube;
        p.camera.processing = ntsc::camera_processing::Processing::Studio;
        p.camera.spectral = true;
        p.camera.geometry = true;
        p.camera.blooming = 0.3;

        let mut iris_sched = AutomationSchedule::new();
        iris_sched.set_track(
            "iris_stops",
            AutomationTrack::linear_ramp(0.0, -0.5, 2.0, 1.5),
        );

        let mut cpu_s = ntsc::pipeline::Session::new(p.clone())
            .with_automation(iris_sched.clone())
            .with_backend(ntsc::pipeline::ComputeBackend::Cpu);
        let fb_accel =
            GpuPlaybackAccel::from_ntsc_params(Arc::clone(&gpu), &cpu_s.params).expect("fb accel");
        let fb_stats = fb_accel.stats_handle();
        cpu_s.set_playback_accel(Some(Box::new(fb_accel)));
        let cpu_frames = drain_ntsc_frames(&mut cpu_s, &clip, STREAM_BATCH);
        assert_eq!(fb_stats.camera_frames_encoded(), 0);
        assert_eq!(fb_stats.frames_scanned(), 0);

        let run_gpu_ntsc = |seed: u64| {
            let mut ps = p.clone();
            ps.seed = seed;
            let mut gs = ntsc::pipeline::Session::new(ps)
                .with_automation(iris_sched.clone())
                .with_backend(ntsc::pipeline::ComputeBackend::Gpu);
            let accel = GpuPlaybackAccel::from_ntsc_params(Arc::clone(&gpu), &gs.params)
                .expect("ntsc cam accel");
            let stats = accel.stats_handle();
            gs.set_playback_accel(Some(Box::new(accel)));
            let frames = drain_ntsc_frames(&mut gs, &clip, STREAM_BATCH);
            (frames, stats)
        };
        let (gpu_a, stats_a) = run_gpu_ntsc(71);
        let (gpu_b, _) = run_gpu_ntsc(71);
        let (gpu_alt, _) = run_gpu_ntsc(999);
        assert_eq!(
            gpu_a.iter().map(|f| &f.rgb).collect::<Vec<_>>(),
            gpu_b.iter().map(|f| &f.rgb).collect::<Vec<_>>(),
            "ntsc camera GPU run must be bit-deterministic for identical seed"
        );
        assert_ne!(
            gpu_a.iter().map(|f| &f.rgb).collect::<Vec<_>>(),
            gpu_alt.iter().map(|f| &f.rgb).collect::<Vec<_>>(),
            "ntsc camera GPU run must vary when seed changes"
        );
        assert_eq!(stats_a.camera_frames_encoded(), CAMERA_CLIP_FRAMES as u64);
        assert_eq!(stats_a.frames_decoded(), CAMERA_CLIP_FRAMES as u64);
        assert_eq!(stats_a.frames_scanned(), CAMERA_CLIP_FRAMES as u64);
        assert_camera_frame_stats_parity(
            "ntsc_three_tube_plumbicon_act_iris",
            &cpu_frames,
            &gpu_a,
            CAMERA_FRAME_MEAN_ABS_TOL,
            CAMERA_CHANNEL_MEAN_SHIFT_TOL,
        );
    }

    // 2. NTSC Stripe Saticon Consumer (`Session::push_fields` interlaced pairs).
    {
        let base_clip = make_ntsc_clip(CAMERA_CLIP_FRAMES + 1);
        let pairs: Vec<(Frame, Frame)> = base_clip
            .windows(2)
            .map(|w| (w[0].clone(), w[1].clone()))
            .collect();
        let mut p = make_noise_free_ntsc(Some("good"), "speed = \"sp\"", 73);
        p.camera.tube = TubeKind::Saticon;
        p.camera.layout = ntsc::camera::Layout::Stripe;
        p.camera.processing = ntsc::camera_processing::Processing::Consumer;
        p.camera.spectral = true;
        p.camera.geometry = true;

        let mut cpu_s = ntsc::pipeline::Session::new(p.clone())
            .with_backend(ntsc::pipeline::ComputeBackend::Cpu);
        let cpu_frames = drain_ntsc_field_pairs(&mut cpu_s, &pairs, STREAM_BATCH);

        let mut gpu_s =
            ntsc::pipeline::Session::new(p).with_backend(ntsc::pipeline::ComputeBackend::Gpu);
        let accel = GpuPlaybackAccel::from_ntsc_params(Arc::clone(&gpu), &gpu_s.params)
            .expect("ntsc stripe accel");
        let stats = accel.stats_handle();
        gpu_s.set_playback_accel(Some(Box::new(accel)));
        let gpu_frames = drain_ntsc_field_pairs(&mut gpu_s, &pairs, STREAM_BATCH);

        assert_eq!(stats.camera_frames_encoded(), pairs.len() as u64);
        assert_eq!(stats.frames_decoded(), pairs.len() as u64);
        assert_eq!(stats.frames_scanned(), pairs.len() as u64);
        assert_camera_frame_stats_parity(
            "ntsc_stripe_saticon_push_fields",
            &cpu_frames,
            &gpu_frames,
            CAMERA_FRAME_MEAN_ABS_TOL,
            CAMERA_CHANNEL_MEAN_SHIFT_TOL,
        );
    }

    // 3. PAL ThreeTube PlumbiconDbc (`try_process_baseband` + full `Session::process`).
    {
        let clip = make_pal_clip(CAMERA_CLIP_FRAMES);
        let mut p = make_noise_free_pal(Some("good"), "speed = \"sp\"", 79);
        p.camera.tube = TubeKind::PlumbiconDbc;
        p.camera.layout = pal::camera::Layout::ThreeTube;
        p.camera.processing = pal::camera_processing::Processing::Studio;
        p.camera.spectral = true;
        p.camera.geometry = true;

        let mut gb =
            pal::pipeline::Session::new(p.clone()).with_backend(pal::pipeline::ComputeBackend::Gpu);
        let ab = GpuPlaybackAccel::from_pal_params(Arc::clone(&gpu), &gb.params)
            .expect("pal bb cam accel");
        let bb_stats = ab.stats_handle();
        gb.set_playback_accel(Some(Box::new(ab)));
        let gpu_bb = drain_pal_baseband(&mut gb, &clip, STREAM_BATCH);
        assert_eq!(gpu_bb.len(), CAMERA_CLIP_FRAMES);
        assert_eq!(bb_stats.camera_frames_encoded(), CAMERA_CLIP_FRAMES as u64);
        assert_eq!(bb_stats.frames_decoded(), CAMERA_CLIP_FRAMES as u64);
        assert_eq!(bb_stats.frames_scanned(), 0);

        let mut cpu_s =
            pal::pipeline::Session::new(p.clone()).with_backend(pal::pipeline::ComputeBackend::Cpu);
        let cpu_frames = drain_pal_frames(&mut cpu_s, &clip, STREAM_BATCH);

        let mut gf = pal::pipeline::Session::new(p).with_backend(pal::pipeline::ComputeBackend::Gpu);
        let af = GpuPlaybackAccel::from_pal_params(Arc::clone(&gpu), &gf.params)
            .expect("pal cam frame accel");
        let f_stats = af.stats_handle();
        gf.set_playback_accel(Some(Box::new(af)));
        let gpu_frames = drain_pal_frames(&mut gf, &clip, STREAM_BATCH);
        assert_eq!(f_stats.camera_frames_encoded(), CAMERA_CLIP_FRAMES as u64);
        assert_eq!(f_stats.frames_decoded(), CAMERA_CLIP_FRAMES as u64);
        assert_eq!(f_stats.frames_scanned(), CAMERA_CLIP_FRAMES as u64);
        assert_camera_frame_stats_parity(
            "pal_three_tube_plumbicon_dbc",
            &cpu_frames,
            &gpu_frames,
            CAMERA_FRAME_MEAN_ABS_TOL,
            CAMERA_CHANNEL_MEAN_SHIFT_TOL,
        );
    }

    // 4. Two-generation NTSC `Chain` (gen 0 camera -> gen 1 VHS dub).
    {
        let clip = make_ntsc_clip(CAMERA_CLIP_FRAMES);
        let mut p0 = make_noise_free_ntsc(Some("good"), "speed = \"sp\"", 83);
        p0.camera.tube = TubeKind::PlumbiconAct;
        p0.camera.layout = ntsc::camera::Layout::ThreeTube;
        p0.camera.processing = ntsc::camera_processing::Processing::Studio;
        p0.camera.spectral = true;
        let p1 = make_noise_free_ntsc(Some("worn"), "speed = \"lp\"", 89);

        let mut sched = AutomationSchedule::new();
        sched.set_track(
            "iris_stops",
            AutomationTrack::linear_ramp(0.0, 0.0, 3.0, 1.0),
        );
        sched.set_track(
            "tracking_offset_um",
            AutomationTrack::linear_ramp(0.0, -4.0, 3.0, 10.0),
        );

        let mut cpu_chain = ntsc::pipeline::Chain::new(vec![p0.clone(), p1.clone()])
            .with_automation(sched.clone())
            .with_backend(ntsc::pipeline::ComputeBackend::Cpu);
        let cpu_frames = drain_ntsc_chain(&mut cpu_chain, &clip);

        let mut gpu_chain = ntsc::pipeline::Chain::new(vec![p0, p1])
            .with_automation(sched)
            .with_backend(ntsc::pipeline::ComputeBackend::Gpu)
            .with_playback_accel(GpuPlaybackAccel::ntsc_factory(Arc::clone(&gpu)))
            .expect("attach cam chain accel");
        assert_eq!(gpu_chain.stages().len(), 2);
        let gpu_frames = drain_ntsc_chain(&mut gpu_chain, &clip);

        assert_camera_frame_stats_parity(
            "ntsc_camera_chain_2gen",
            &cpu_frames,
            &gpu_frames,
            CAMERA_CHAIN_MEAN_ABS_TOL,
            CAMERA_CHAIN_CHANNEL_MEAN_SHIFT_TOL,
        );
    }
}

/// Lanes on the deck's power supply: the mains sag and frequency both move over the clip.
fn supply_schedule() -> AutomationSchedule {
    let mut sched = AutomationSchedule::new();
    sched.set_track("mains_sag", AutomationTrack::linear_ramp(0.0, 0.0, 4.0, 0.15));
    sched.set_track("mains_hz", AutomationTrack::linear_ramp(0.0, 0.0, 4.0, 1.5));
    sched
}

#[test]
fn device_follows_the_supply_lanes() {
    let Some(gpu) = get_gpu() else {
        return;
    };
    let gpu = Arc::new(gpu);

    let p = make_noise_free_ntsc(Some("worn"), "speed = \"sp\"", 55);
    let clip = make_ntsc_clip(CLIP_FRAMES);
    let mut reference = ntsc::pipeline::Session::new(p.clone())
        .with_automation(supply_schedule())
        .with_backend(ntsc::pipeline::ComputeBackend::Gpu);
    reference.set_playback_accel(Some(Box::new(NtscF64RefAccel::new(reference.params.clone()))));
    let reference_bb = drain_ntsc_baseband(&mut reference, &clip, STREAM_BATCH);
    let mut still = ntsc::pipeline::Session::new(p.clone()).with_backend(ntsc::pipeline::ComputeBackend::Gpu);
    still.set_playback_accel(Some(Box::new(NtscF64RefAccel::new(still.params.clone()))));
    let still_bb = drain_ntsc_baseband(&mut still, &clip, STREAM_BATCH);
    // the lanes move the picture by more than the tolerance below, so a device that ignored them would fail
    let moved = compare_ntsc_baseband(&reference_bb[CLIP_FRAMES - 1], &still_bb[CLIP_FRAMES - 1]);
    assert!(
        moved.max_y_diff > WORN_BB_TOL.max_y,
        "the supply lanes hardly move the picture: {} IRE",
        moved.max_y_diff
    );

    let mut device = ntsc::pipeline::Session::new(p).with_automation(supply_schedule());
    let accel = GpuPlaybackAccel::from_ntsc_params(Arc::clone(&gpu), &device.params).expect("ntsc accel");
    let stats = accel.stats_handle();
    device.set_playback_accel(Some(Box::new(accel)));
    let device_bb = drain_ntsc_baseband(&mut device, &clip, STREAM_BATCH);
    assert!(stats.fields_processed() > 0, "the supply lanes sent the run to the host");
    assert_eq!(reference_bb.len(), device_bb.len());
    for (k, (r, d)) in reference_bb.iter().zip(&device_bb).enumerate() {
        assert_baseband_parity(&format!("ntsc_supply_lanes_{k}"), compare_ntsc_baseband(r, d), WORN_BB_TOL);
    }

    let p = make_noise_free_pal(Some("worn"), "speed = \"sp\"", 56);
    let clip = make_pal_clip(CLIP_FRAMES);
    let mut reference = pal::pipeline::Session::new(p.clone())
        .with_automation(supply_schedule())
        .with_backend(pal::pipeline::ComputeBackend::Gpu);
    reference.set_playback_accel(Some(Box::new(PalF64RefAccel::new(reference.params.clone()))));
    let reference_bb = drain_pal_baseband(&mut reference, &clip, STREAM_BATCH);
    let mut device = pal::pipeline::Session::new(p).with_automation(supply_schedule());
    let accel = GpuPlaybackAccel::from_pal_params(Arc::clone(&gpu), &device.params).expect("pal accel");
    let stats = accel.stats_handle();
    device.set_playback_accel(Some(Box::new(accel)));
    let device_bb = drain_pal_baseband(&mut device, &clip, STREAM_BATCH);
    assert!(stats.fields_processed() > 0, "the supply lanes sent the PAL run to the host");
    assert_eq!(reference_bb.len(), device_bb.len());
    for (k, (r, d)) in reference_bb.iter().zip(&device_bb).enumerate() {
        assert_baseband_parity(&format!("pal_supply_lanes_{k}"), compare_pal_baseband(r, d), WORN_BB_TOL);
    }
}

/// Lowest PSNR a frame of the card's camera may have against the host's when both read the same camera noise, dB. The
/// recorder after the camera agrees to about 88 dB with the head noise off, and frames whose camera noise differs agree
/// to about 25 dB, so this is met only when the noise is the host's sample for sample.
const CAMERA_HOST_NOISE_PSNR_DB: f64 = 60.0;

/// PSNR of frame `b` against frame `a` over all three channels, dB (infinite when they are equal).
fn frame_psnr_db(a: &Frame, b: &Frame) -> f64 {
    assert_eq!(a.rgb.len(), b.rgb.len());
    let se: f64 = a.rgb.iter().zip(&b.rgb).map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2)).sum();
    let mse = se / a.rgb.len() as f64;
    if mse == 0.0 { f64::INFINITY } else { 10.0 * (255.0f64 * 255.0 / mse).log10() }
}

fn assert_camera_frames_match(label: &str, host: &[Frame], card: &[Frame]) {
    assert_eq!(host.len(), card.len(), "{label}: frame count");
    for (k, (h, c)) in host.iter().zip(card).enumerate() {
        let psnr = frame_psnr_db(h, c);
        eprintln!("{label}: frame {k} PSNR {psnr:.1} dB");
        assert!(psnr >= CAMERA_HOST_NOISE_PSNR_DB, "{label}: frame {k} PSNR {psnr:.1} dB, below {CAMERA_HOST_NOISE_PSNR_DB} dB");
    }
}

#[test]
fn card_camera_reads_the_host_camera_noise() {
    let Some(gpu) = get_gpu() else {
        return;
    };
    let gpu = Arc::new(gpu);

    // NTSC three-tube Plumbicon, studio processing, frames pushed whole.
    let clip = make_ntsc_clip(CAMERA_CLIP_FRAMES);
    let mut p = make_noise_free_ntsc(Some("good"), "speed = \"sp\"", 81);
    p.camera.tube = TubeKind::Plumbicon;
    p.camera.layout = ntsc::camera::Layout::ThreeTube;
    p.camera.processing = ntsc::camera_processing::Processing::Studio;
    let mut host = ntsc::pipeline::Session::new(p.clone()).with_backend(ntsc::pipeline::ComputeBackend::Cpu);
    let host_frames = drain_ntsc_frames(&mut host, &clip, STREAM_BATCH);
    let mut card = ntsc::pipeline::Session::new(p).with_backend(ntsc::pipeline::ComputeBackend::Gpu);
    let accel = GpuPlaybackAccel::from_ntsc_params(Arc::clone(&gpu), &card.params).expect("ntsc camera accel");
    let stats = accel.stats_handle();
    card.set_playback_accel(Some(Box::new(accel)));
    let card_frames = drain_ntsc_frames(&mut card, &clip, STREAM_BATCH);
    assert_eq!(stats.camera_frames_encoded(), CAMERA_CLIP_FRAMES as u64, "the tube did not run on the card");
    assert_camera_frames_match("ntsc_three_tube_plumbicon", &host_frames, &card_frames);

    // PAL stripe Saticon, consumer processing.
    let clip = make_pal_clip(CAMERA_CLIP_FRAMES);
    let mut p = make_noise_free_pal(Some("good"), "speed = \"sp\"", 82);
    p.camera.tube = TubeKind::Saticon;
    p.camera.layout = pal::camera::Layout::Stripe;
    p.camera.processing = pal::camera_processing::Processing::Consumer;
    let mut host = pal::pipeline::Session::new(p.clone()).with_backend(pal::pipeline::ComputeBackend::Cpu);
    let host_frames = drain_pal_frames(&mut host, &clip, STREAM_BATCH);
    let mut card = pal::pipeline::Session::new(p).with_backend(pal::pipeline::ComputeBackend::Gpu);
    let accel = GpuPlaybackAccel::from_pal_params(Arc::clone(&gpu), &card.params).expect("pal camera accel");
    let stats = accel.stats_handle();
    card.set_playback_accel(Some(Box::new(accel)));
    let card_frames = drain_pal_frames(&mut card, &clip, STREAM_BATCH);
    assert_eq!(stats.camera_frames_encoded(), CAMERA_CLIP_FRAMES as u64, "the PAL tube did not run on the card");
    assert_camera_frames_match("pal_stripe_saticon", &host_frames, &card_frames);
}

/// Every source in the room switched on: a GSM phone, an AM station, a ground loop, a stray field and a dimmer.
const ROOM_ON: &str = "speed = \"sp\"\n[condition]\nphone_mode = \"gsm\"\nphone_distance_cm = 60.0\nradio_mod = \"am\"\n\
radio_freq_mhz = 0.9\nradio_field_vpm = 6.0\nground_loop_mv = 150.0\nstray_field_ut = 40.0\ndimmer_angle_deg = 90.0\n";

/// Lanes on the outside world's knobs, each moving over the clip.
fn room_schedule() -> AutomationSchedule {
    let mut sched = AutomationSchedule::new();
    for (name, to) in [
        ("phone_distance_cm", -30.0),
        ("radio_field_vpm", 3.0),
        ("radio_freq_mhz", 0.2),
        ("shielding_db", 6.0),
        ("ground_loop_mv", 100.0),
        ("stray_field_ut", 20.0),
        ("dimmer_angle_deg", 30.0),
        ("mains_hz", 1.0),
    ] {
        sched.set_track(name, AutomationTrack::linear_ramp(0.0, 0.0, 4.0, to));
    }
    sched
}

/// Mean absolute difference of two runs' frames, levels per byte.
fn frames_mean_abs(a: &[Frame], b: &[Frame]) -> f64 {
    assert_eq!(a.len(), b.len(), "frame count");
    let (sum, n) = a.iter().zip(b).fold((0.0f64, 0usize), |(s, n), (x, y)| {
        (s + x.rgb.iter().zip(&y.rgb).map(|(p, q)| f64::from(p.abs_diff(*q))).sum::<f64>(), n + x.rgb.len())
    });
    sum / n as f64
}

/// The card follows the outside world's lanes as closely as it follows the same room without them, and the lanes move
/// the picture by far more than that, so a card that ignored them would fail.
fn assert_room_lanes_followed(label: &str, ref_still: &[Frame], card_still: &[Frame], ref_lanes: &[Frame], card_lanes: &[Frame]) {
    let still = frames_mean_abs(ref_still, card_still);
    let with_lanes = frames_mean_abs(ref_lanes, card_lanes);
    let moved = frames_mean_abs(ref_lanes, ref_still);
    let bar = (1.5 * still).max(SINGLE_GEN_RGB_MEAN_ABS_TOL);
    eprintln!("{label}: card against host {still:.4} without lanes, {with_lanes:.4} with; lanes move the picture {moved:.4}");
    assert!(moved > 10.0 * bar, "{label}: the lanes hardly move the picture ({moved:.4} levels)");
    assert!(with_lanes <= bar, "{label}: the card is {with_lanes:.4} levels from the host with lanes, above {bar:.4}");
}

#[test]
fn card_follows_the_outside_world_lanes() {
    let Some(gpu) = get_gpu() else {
        return;
    };
    let gpu = Arc::new(gpu);

    let p = make_noise_free_ntsc(Some("worn"), ROOM_ON, 91);
    let clip = make_ntsc_clip(CLIP_FRAMES);
    let host = |schedule: Option<AutomationSchedule>| {
        let mut s = ntsc::pipeline::Session::new(p.clone()).with_backend(ntsc::pipeline::ComputeBackend::Gpu);
        s.set_automation(schedule);
        s.set_playback_accel(Some(Box::new(NtscF64RefAccel::new(s.params.clone()))));
        drain_ntsc_frames(&mut s, &clip, STREAM_BATCH)
    };
    let card = |schedule: Option<AutomationSchedule>| {
        let mut s = ntsc::pipeline::Session::new(p.clone());
        s.set_automation(schedule);
        let accel = GpuPlaybackAccel::from_ntsc_params(Arc::clone(&gpu), &s.params).expect("ntsc accel");
        let stats = accel.stats_handle();
        s.set_playback_accel(Some(Box::new(accel)));
        let frames = drain_ntsc_frames(&mut s, &clip, STREAM_BATCH);
        assert!(stats.fields_processed() > 0, "the outside world's lanes sent the run to the host");
        assert_eq!(stats.frames_decoded(), CLIP_FRAMES as u64, "decoded off the card");
        assert_eq!(stats.frames_scanned(), CLIP_FRAMES as u64, "scanned off the card");
        frames
    };
    let (ref_still, card_still) = (host(None), card(None));
    let (ref_lanes, card_lanes) = (host(Some(room_schedule())), card(Some(room_schedule())));
    assert_room_lanes_followed("ntsc_room_lanes", &ref_still, &card_still, &ref_lanes, &card_lanes);

    let p = make_noise_free_pal(Some("worn"), ROOM_ON, 92);
    let clip = make_pal_clip(CLIP_FRAMES);
    let host = |schedule: Option<AutomationSchedule>| {
        let mut s = pal::pipeline::Session::new(p.clone()).with_backend(pal::pipeline::ComputeBackend::Gpu);
        s.set_automation(schedule);
        s.set_playback_accel(Some(Box::new(PalF64RefAccel::new(s.params.clone()))));
        drain_pal_frames(&mut s, &clip, STREAM_BATCH)
    };
    let card = |schedule: Option<AutomationSchedule>| {
        let mut s = pal::pipeline::Session::new(p.clone());
        s.set_automation(schedule);
        let accel = GpuPlaybackAccel::from_pal_params(Arc::clone(&gpu), &s.params).expect("pal accel");
        let stats = accel.stats_handle();
        s.set_playback_accel(Some(Box::new(accel)));
        let frames = drain_pal_frames(&mut s, &clip, STREAM_BATCH);
        assert!(stats.fields_processed() > 0, "the outside world's lanes sent the PAL run to the host");
        assert_eq!(stats.frames_decoded(), CLIP_FRAMES as u64, "PAL decoded off the card");
        assert_eq!(stats.frames_scanned(), CLIP_FRAMES as u64, "PAL scanned off the card");
        frames
    };
    let (ref_still, card_still) = (host(None), card(None));
    let (ref_lanes, card_lanes) = (host(Some(room_schedule())), card(Some(room_schedule())));
    assert_room_lanes_followed("pal_room_lanes", &ref_still, &card_still, &ref_lanes, &card_lanes);
}

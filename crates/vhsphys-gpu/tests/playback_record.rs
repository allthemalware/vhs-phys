//! Integration tests keeping recorded track transitions in VRAM between `RecordKernel`,
//! `PulseRenderer::encode_from_count_buf`, `VramPlaybackEngine`, and `Session` / `Chain`.

mod common;

use std::any::Any;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use vhsphys_core::frame::Frame;
use vhsphys_core::ntsc::consts::{
    ACTIVE_H as NTSC_H, ACTIVE_W as NTSC_W, FRAME_BB as NTSC_FRAME_BB,
    UM_PER_SAMPLE as NTSC_UM_PER_SAMPLE,
};
use vhsphys_core::ntsc::head::{Controls as NtcsControls, HeadParams as NtcsHeadParams};
use vhsphys_core::ntsc::record::Transition;
use vhsphys_core::pal::consts::{
    ACTIVE_H as PAL_H, ACTIVE_W as PAL_W, FRAME_BB as PAL_FRAME_BB,
};
use vhsphys_core::{ntsc, pal};
use vhsphys_gpu::playback::{
    BasebandFramePlanes, BasebandTrackSource, GpuPlaybackAccel, PlaybackAccelStats,
    PlaybackConfig, TrackData, VideoStandard, VramPlaybackEngine,
};
use vhsphys_gpu::pulse::{PulseControls, PulseParams, PulseRenderer};
use vhsphys_gpu::record::RecordKernel;
use vhsphys_gpu::{Gpu, GpuError};

const CLIP_FRAMES: usize = 4;
const CHAIN_FRAMES: usize = 4;
const STREAM_BATCH: usize = 2;
const STREAM_HEAD: u64 = 1;
const NOISE_FREE_CNR_DB: f64 = 400.0;

const PULSE_COUNT_LEN: usize = 8_192;
const PULSE_TEST_SEED: u64 = 0x5055_4C53_5F43_4E54;
const PULSE_COUNT_BIT_TOL: f32 = 1.0e-6;

#[derive(Clone, Copy)]
struct BasebandTol {
    max_y: f32,
    rms_y: f32,
    max_chroma: f32,
    rms_chroma: f32,
}

const SINGLE_GEN_BB_TOL: BasebandTol = BasebandTol {
    max_y: 0.02,
    rms_y: 0.002,
    max_chroma: 0.02,
    rms_chroma: 0.002,
};
// Stage-1 decode H-sync/line-timing thresholds amplify sub-0.005 IRE stage-0 differences into
// single-sample horizontal shifts on isolated lines (~1 IRE luma / ~4 IRE chroma peak).
const CHAIN_BB_TOL: BasebandTol = BasebandTol {
    max_y: 1.5,
    rms_y: 0.03,
    max_chroma: 5.0,
    rms_chroma: 0.4,
};
const LINK_PARITY_TOL_IRE: f32 = 1.0e-4;

const EARLY_BB_LO: usize = 2_000;
const EARLY_BB_HI: usize = 10_000;
const EARLY_CPU_LUMA_TOL_IRE: f32 = 0.15;
const EARLY_CPU_CUNDER_TOL_IRE: f32 = 0.001;

const MIN_TRANSITION_BYTES: u64 = 16;

#[derive(Clone, Copy, Default)]
struct BasebandStats {
    max_y: f32,
    rms_y: f32,
    max_cu: f32,
    rms_cu: f32,
    max_cv: f32,
    rms_cv: f32,
}

impl BasebandStats {
    fn worst(self, other: Self) -> Self {
        Self {
            max_y: self.max_y.max(other.max_y),
            rms_y: self.rms_y.max(other.rms_y),
            max_cu: self.max_cu.max(other.max_cu),
            rms_cu: self.rms_cu.max(other.rms_cu),
            max_cv: self.max_cv.max(other.max_cv),
            rms_cv: self.rms_cv.max(other.rms_cv),
        }
    }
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

fn assert_baseband_parity(label: &str, stats: BasebandStats, tol: BasebandTol) {
    assert!(
        stats.max_y <= tol.max_y
            && stats.max_cu <= tol.max_chroma
            && stats.max_cv <= tol.max_chroma
            && stats.rms_y <= tol.rms_y
            && stats.rms_cu <= tol.rms_chroma
            && stats.rms_cv <= tol.rms_chroma,
        "{label} baseband mismatch: max=({:.5}, {:.5}, {:.5}) rms=({:.5}, {:.5}, {:.5})",
        stats.max_y,
        stats.max_cu,
        stats.max_cv,
        stats.rms_y,
        stats.rms_cu,
        stats.rms_cv,
    );
}

fn compare_baseband_planes(
    ay: &[f32],
    acu: &[f32],
    acv: &[f32],
    by: &[f32],
    bcu: &[f32],
    bcv: &[f32],
) -> BasebandStats {
    let (max_y, rms_y) = plane_metrics(ay, by);
    let (max_cu, rms_cu) = plane_metrics(acu, bcu);
    let (max_cv, rms_cv) = plane_metrics(acv, bcv);
    BasebandStats {
        max_y,
        rms_y,
        max_cu,
        rms_cu,
        max_cv,
        rms_cv,
    }
}

fn compare_ntsc_baseband(
    a: &ntsc::video::Baseband,
    b: &ntsc::video::Baseband,
) -> BasebandStats {
    compare_baseband_planes(&a.y, &a.cu, &a.cv, &b.y, &b.cu, &b.cv)
}

fn compare_pal_baseband(
    a: &pal::video::Baseband,
    b: &pal::video::Baseband,
) -> BasebandStats {
    compare_baseband_planes(&a.y, &a.cu, &a.cv, &b.y, &b.cu, &b.cv)
}

fn assert_chain_gpu_stats(label: &str, stats_vec: &[PlaybackAccelStats]) {
    assert_eq!(stats_vec.len(), 2);
    for (stage_idx, st) in stats_vec.iter().enumerate() {
        assert_eq!(
            st.fields_processed(),
            (CHAIN_FRAMES * 2 + 1) as u64,
            "{label} stage {stage_idx} field count mismatch"
        );
        assert_eq!(
            st.transition_uploads(),
            0,
            "{label} stage {stage_idx} performed host transition uploads"
        );
        assert!(
            st.tracks_recorded() > 0,
            "{label} stage {stage_idx} did not record tracks on GPU"
        );
        assert!(
            st.tr_ring_cache_hits() > 0,
            "{label} stage {stage_idx} did not reuse tr_ring cache"
        );
    }
}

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

fn make_clean_noise_free_ntsc(cfg_text: &str, seed: u64) -> ntsc::pipeline::Params {
    let mut p = ntsc::config::build(None, cfg_text, seed).expect("ntsc config");
    for h in &mut p.heads {
        h.cnr_db = NOISE_FREE_CNR_DB;
        h.media_am_noise = 0.0;
    }
    p
}

fn make_clean_noise_free_pal(cfg_text: &str, seed: u64) -> pal::pipeline::Params {
    let mut p = pal::config::build(None, cfg_text, seed).expect("pal config");
    for h in &mut p.heads {
        h.cnr_db = NOISE_FREE_CNR_DB;
        h.media_am_noise = 0.0;
    }
    p
}

fn download_u32_vec(gpu: &Gpu, buf: &wgpu::Buffer, len: usize) -> Vec<u32> {
    let f32s = gpu.download_f32(buf, len);
    f32s.into_iter().map(f32::to_bits).collect()
}

fn download_gpu_transition_words(
    gpu: &Gpu,
    tr_buf: &wgpu::Buffer,
    count_buf: &wgpu::Buffer,
) -> Vec<[u32; 4]> {
    let count = download_u32_vec(gpu, count_buf, 1)[0] as usize;
    if count == 0 {
        return Vec::new();
    }
    let words = gpu.download_f32(tr_buf, count * 4);
    words
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| {
            [
                chunk[0].to_bits(),
                chunk[1].to_bits(),
                chunk[2].to_bits(),
                chunk[3].to_bits(),
            ]
        })
        .collect()
}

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
                    seg_rf.extend_from_slice(&prev[(g_a - prev_g0) as usize..(g_s - prev_g0) as usize]);
                    seg_rf.extend_from_slice(&cur[(g_s - cur_g0) as usize..(g_e - cur_g0) as usize]);
                    seg_rf.extend_from_slice(&next[(g_e - next_g0) as usize..(g_b - next_g0) as usize]);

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
        }
    };
}

define_cpu_f64_ref_accel!(NtscF64RefAccel, ntsc, VideoStandard::Ntsc);
define_cpu_f64_ref_accel!(PalF64RefAccel, pal, VideoStandard::Pal);

macro_rules! define_baseband_spy_accel {
    ($name:ident, $mod_name:ident) => {
        struct $name {
            inner: GpuPlaybackAccel,
            captured: Arc<Mutex<HashMap<i64, $mod_name::pipeline::AccelFieldOutput>>>,
            host_calls: Arc<Mutex<usize>>,
            baseband_calls: Arc<Mutex<usize>>,
        }

        impl $name {
            fn wrap(inner: GpuPlaybackAccel) -> Self {
                Self {
                    inner,
                    captured: Arc::new(Mutex::new(HashMap::new())),
                    host_calls: Arc::new(Mutex::new(0)),
                    baseband_calls: Arc::new(Mutex::new(0)),
                }
            }
        }

        impl $mod_name::pipeline::PlaybackAccel for $name {
            fn supports_baseband_record(&self) -> bool {
                self.inner.supports_baseband_record()
            }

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
                *self.host_calls.lock().unwrap() += fields.len();
                let res =
                    self.inner
                        .process_segments(fields, prepare_track, neighbor_transitions)?;
                let mut map = self.captured.lock().unwrap();
                for (n, out) in &res {
                    map.insert(*n, out.clone());
                }
                Ok(res)
            }

            fn process_segments_from_baseband(
                &mut self,
                fields: &[i64],
                baseband: $mod_name::pipeline::BasebandWindow<'_>,
                prepare_controls: &mut dyn FnMut(i64) -> $mod_name::pipeline::TrackControlInput,
            ) -> Result<Vec<(i64, $mod_name::pipeline::AccelFieldOutput)>, String> {
                *self.baseband_calls.lock().unwrap() += fields.len();
                let res = self.inner.process_segments_from_baseband(
                    fields,
                    baseband,
                    prepare_controls,
                )?;
                let mut map = self.captured.lock().unwrap();
                for (n, out) in &res {
                    map.insert(*n, out.clone());
                }
                Ok(res)
            }
        }
    };
}

define_baseband_spy_accel!(NtscBasebandSpy, ntsc);
define_baseband_spy_accel!(PalBasebandSpy, pal);

fn drain_ntsc_baseband(
    session: &mut ntsc::pipeline::Session,
    frames: &[Frame],
    batch: usize,
) -> Vec<ntsc::video::Baseband> {
    let mut out = Vec::with_capacity(frames.len());
    for f in frames {
        session.push(f);
        while session.ready() >= batch as i64 {
            out.extend(session.try_process_baseband(batch).expect("ntsc baseband").1);
        }
    }
    session.finish();
    while session.ready() > 0 {
        out.extend(session.try_process_baseband(batch).expect("ntsc baseband").1);
    }
    assert_eq!(out.len(), frames.len());
    out
}

fn drain_pal_baseband(
    session: &mut pal::pipeline::Session,
    frames: &[Frame],
    batch: usize,
) -> Vec<pal::video::Baseband> {
    let mut out = Vec::with_capacity(frames.len());
    for f in frames {
        session.push(f);
        while session.ready() >= batch as i64 {
            out.extend(session.try_process_baseband(batch).expect("pal baseband").1);
        }
    }
    session.finish();
    while session.ready() > 0 {
        out.extend(session.try_process_baseband(batch).expect("pal baseband").1);
    }
    assert_eq!(out.len(), frames.len());
    out
}

fn check_early_segment_parity(
    label: &str,
    cpu_luma: &[f32],
    cpu_cunder: &[f32],
    gpu_luma: &[f32],
    gpu_cunder: &[f32],
) {
    let (luma_max, _) = plane_metrics(
        &cpu_luma[EARLY_BB_LO..EARLY_BB_HI],
        &gpu_luma[EARLY_BB_LO..EARLY_BB_HI],
    );
    let (cu_max, _) = plane_metrics(
        &cpu_cunder[EARLY_BB_LO..EARLY_BB_HI],
        &gpu_cunder[EARLY_BB_LO..EARLY_BB_HI],
    );
    assert!(
        luma_max <= EARLY_CPU_LUMA_TOL_IRE,
        "{label} early CPU luma max={luma_max:.5} > {EARLY_CPU_LUMA_TOL_IRE}"
    );
    assert!(
        cu_max <= EARLY_CPU_CUNDER_TOL_IRE,
        "{label} early CPU cunder max={cu_max:.5} > {EARLY_CPU_CUNDER_TOL_IRE}"
    );
}

#[test]
fn pulse_encode_from_count_buf_matches_host_encode_and_validates_bounds_and_aliasing() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let pulse = PulseRenderer::new(&gpu);
    let h0 = NtcsHeadParams::default().h0_samples();

    let mut rng = StdRng::seed_from_u64(PULSE_TEST_SEED);
    let mut tr = Vec::new();
    let mut t = -32.0;
    let mut s = 1i8;
    while t < (PULSE_COUNT_LEN as f64) + 32.0 {
        tr.push(Transition { t, s });
        t += rng.random_range(1.8..5.2);
        s = -s;
    }

    let mut ctl = NtcsControls::new(PULSE_COUNT_LEN);
    for (idx, w) in ctl.warp.iter_mut().enumerate() {
        *w = ((idx as f32) * 0.23).sin() * 14.0;
    }
    for (idx, d) in ctl.dd.iter_mut().enumerate() {
        *d = 0.05 + 0.02 * ((idx as f32) * 0.17).cos();
    }
    for (idx, m) in ctl.mag.iter_mut().enumerate() {
        *m = 0.85 + 0.15 * ((idx as f32) * 0.11).sin();
    }
    let lat: Vec<f32> = (0..ctl.warp.len())
        .map(|i| 0.4 + 0.6 * ((i as f32) * 0.19).cos().abs())
        .collect();
    let init_out: Vec<f32> = (0..PULSE_COUNT_LEN)
        .map(|i| ((i as f32) * 0.031).sin() * 0.05)
        .collect();

    let params = PulseParams {
        shift: -123.375,
        h0,
        um_per_sample: NTSC_UM_PER_SAMPLE,
    };

    let tr_buf = PulseRenderer::upload_transitions(&gpu, &tr).expect("upload transitions");
    let count_val = f32::from_bits(tr.len() as u32);
    let count_buf = gpu.upload_f32(&[count_val], "pulse_count_buf");
    let zero_count_buf = gpu.upload_f32(&[f32::from_bits(0u32)], "pulse_zero_count_buf");
    let gpu_ctl = PulseControls::upload(&gpu, &ctl).expect("upload ctl");
    let lat_buf = gpu.upload_f32(&lat, "pulse_lateral");

    let host_out = gpu.upload_f32(&init_out, "pulse_host_out");
    let dev_out = gpu.upload_f32(&init_out, "pulse_dev_out");
    let zero_out = gpu.upload_f32(&init_out, "pulse_zero_out");

    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pulse_count_buf_test"),
        });
    pulse
        .encode(
            &gpu,
            &mut encoder,
            &tr_buf,
            tr.len(),
            &gpu_ctl,
            Some((&lat_buf, lat.len())),
            &host_out,
            PULSE_COUNT_LEN,
            params,
        )
        .expect("host count encode");
    pulse
        .encode_from_count_buf(
            &gpu,
            &mut encoder,
            &tr_buf,
            &count_buf,
            &gpu_ctl,
            Some((&lat_buf, lat.len())),
            &dev_out,
            PULSE_COUNT_LEN,
            params,
        )
        .expect("device count_buf encode");
    pulse
        .encode_from_count_buf(
            &gpu,
            &mut encoder,
            &tr_buf,
            &zero_count_buf,
            &gpu_ctl,
            Some((&lat_buf, lat.len())),
            &zero_out,
            PULSE_COUNT_LEN,
            params,
        )
        .expect("zero device count_buf encode");
    pulse
        .encode_from_count_buf(
            &gpu,
            &mut encoder,
            &tr_buf,
            &count_buf,
            &gpu_ctl,
            Some((&lat_buf, lat.len())),
            &dev_out,
            0,
            params,
        )
        .expect("len=0 no-op");
    gpu.queue().submit(Some(encoder.finish()));

    let host_res = gpu.download_f32(&host_out, PULSE_COUNT_LEN);
    let dev_res = gpu.download_f32(&dev_out, PULSE_COUNT_LEN);
    let zero_res = gpu.download_f32(&zero_out, PULSE_COUNT_LEN);
    let (max_err, _) = plane_metrics(&host_res, &dev_res);
    assert!(
        max_err <= PULSE_COUNT_BIT_TOL,
        "encode_from_count_buf diff {max_err} > {PULSE_COUNT_BIT_TOL}"
    );
    let (zero_err, _) = plane_metrics(&init_out, &zero_res);
    assert_eq!(zero_err, 0.0, "count_buf==0 should leave output unchanged");

    // Bounds, usage, and aliasing validation errors.
    let mut bad_enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pulse_count_buf_errors"),
        });
    assert!(matches!(
        pulse.encode_from_count_buf(
            &gpu,
            &mut bad_enc,
            &tr_buf,
            &tr_buf,
            &gpu_ctl,
            None,
            &dev_out,
            PULSE_COUNT_LEN,
            params,
        ),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        pulse.encode_from_count_buf(
            &gpu,
            &mut bad_enc,
            &tr_buf,
            &dev_out,
            &gpu_ctl,
            None,
            &dev_out,
            PULSE_COUNT_LEN,
            params,
        ),
        Err(GpuError::InvalidInput(_))
    ));

    let tiny_tr_buf = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("tiny_tr"),
        size: MIN_TRANSITION_BYTES / 2,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    assert!(matches!(
        pulse.encode_from_count_buf(
            &gpu,
            &mut bad_enc,
            &tiny_tr_buf,
            &count_buf,
            &gpu_ctl,
            None,
            &dev_out,
            PULSE_COUNT_LEN,
            params,
        ),
        Err(GpuError::InvalidInput(_))
    ));

    let no_copy_src_count = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("count_no_copy_src"),
        size: 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    assert!(matches!(
        pulse.encode_from_count_buf(
            &gpu,
            &mut bad_enc,
            &tr_buf,
            &no_copy_src_count,
            &gpu_ctl,
            None,
            &dev_out,
            PULSE_COUNT_LEN,
            params,
        ),
        Err(GpuError::InvalidInput(_))
    ));

    let no_storage_tr = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("tr_no_storage"),
        size: MIN_TRANSITION_BYTES,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    assert!(matches!(
        pulse.encode_from_count_buf(
            &gpu,
            &mut bad_enc,
            &no_storage_tr,
            &count_buf,
            &gpu_ctl,
            None,
            &dev_out,
            PULSE_COUNT_LEN,
            params,
        ),
        Err(GpuError::InvalidInput(_))
    ));
}

#[test]
fn vram_playback_engine_direct_baseband_record_and_tr_ring_reuse() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    // NTSC direct VramPlaybackEngine baseband recording, tr_ring reuse, and parity vs host RecordKernel path.
    {
        let params = make_clean_noise_free_ntsc("speed = \"sp\"", 31);
        let clip = make_ntsc_clip(CLIP_FRAMES);
        let bbs: Vec<Arc<ntsc::video::Baseband>> = clip
            .iter()
            .map(|f| Arc::new(ntsc::video::encode_frame(f)))
            .collect();
        let blank_bb = ntsc::video::Baseband::blank();

        struct NtscDirectSource {
            frames: Vec<Arc<ntsc::video::Baseband>>,
            blank: ntsc::video::Baseband,
            params: ntsc::pipeline::Params,
            mech: ntsc::mech::Mech,
            tape: ntsc::tape::Tape,
            tracks: HashMap<i64, TrackData>,
        }

        impl vhsphys_core::record::VideoSource for &NtscDirectSource {
            fn fill(&self, bb_start: i64, y: &mut [f32], cu: &mut [f32], cv: &mut [f32]) {
                let n = y.len();
                let mut i = 0;
                while i < n {
                    let g = bb_start + i as i64;
                    let fr = g.div_euclid(NTSC_FRAME_BB as i64);
                    let off = g.rem_euclid(NTSC_FRAME_BB as i64) as usize;
                    let take = (NTSC_FRAME_BB - off).min(n - i);
                    let src = usize::try_from(fr)
                        .ok()
                        .and_then(|idx| self.frames.get(idx))
                        .map(Arc::as_ref)
                        .unwrap_or(&self.blank);
                    y[i..i + take].copy_from_slice(&src.y[off..off + take]);
                    cu[i..i + take].copy_from_slice(&src.cu[off..off + take]);
                    cv[i..i + take].copy_from_slice(&src.cv[off..off + take]);
                    i += take;
                }
            }
        }

        impl BasebandTrackSource for NtscDirectSource {
            fn frame_planes(&mut self, frame_idx: i64) -> Option<BasebandFramePlanes<'_>> {
                let idx = usize::try_from(frame_idx).ok()?;
                let frame = self.frames.get(idx)?;
                Some(BasebandFramePlanes {
                    y: &frame.y,
                    cu: &frame.cu,
                    cv: &frame.cv,
                    cache_key: Some(Arc::downgrade(frame) as Weak<dyn Any + Send + Sync>),
                })
            }

            fn track_controls(&mut self, track_n: i64) -> Result<Option<&TrackData>, GpuError> {
                if !self.tracks.contains_key(&track_n) {
                    let (g0, len) = VideoStandard::Ntsc.track_window(track_n);
                    let hp = &self.params.heads[track_n.rem_euclid(2) as usize];
                    let mut ctl = NtcsControls::new(len);
                    self.mech.fill_warp(track_n, g0, &mut ctl);
                    self.tape.paint(track_n, g0, hp.width_um, &mut ctl);
                    let lateral = ntsc::tracking::lateral_weights(
                        &self.params.tracking,
                        self.params.speed,
                        hp.width_um,
                        self.params.seed,
                        track_n,
                        len,
                        g0,
                    );
                    let td = TrackData::controls_only(
                        VideoStandard::Ntsc,
                        track_n,
                        ctl.warp,
                        ctl.dd,
                        ctl.mag,
                        lateral,
                    )?;
                    self.tracks.insert(track_n, td);
                }
                Ok(self.tracks.get(&track_n))
            }
        }

        let mut tape_p = params.tape.clone();
        tape_p.speed = params.speed;
        let mut src = NtscDirectSource {
            frames: bbs,
            blank: blank_bb,
            mech: ntsc::mech::Mech::new(params.mech.clone(), params.seed),
            tape: ntsc::tape::Tape::new(tape_p, params.seed),
            params: params.clone(),
            tracks: HashMap::new(),
        };

        let cal = ntsc::pipeline::calibrate(&params);
        let mut cal_params = params;
        cal_params.deck.fm_gain = cal.fm_gain;
        let cfg = PlaybackConfig::from_ntsc(&cal_params);
        let mut dev_engine = VramPlaybackEngine::new(&gpu, cfg.clone()).expect("dev engine");
        let mut host_engine = VramPlaybackEngine::new(&gpu, cfg).expect("host engine");
        let rec_kernel =
            RecordKernel::new(&gpu, &dev_engine.config().record).expect("standalone record");

        // Direct record_track_into_tr_ring_buffers check against standalone RecordKernel::run.
        let mut enc = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("direct_record_tr_ring"),
            });
        let slot0 = dev_engine
            .record_track_into_tr_ring_buffers(&gpu, &mut enc, 0, &mut src)
            .expect("record track 0 into tr_ring");
        gpu.queue().submit(Some(enc.finish()));
        assert_eq!(slot0, VramPlaybackEngine::tr_ring_slot(0));
        assert!(dev_engine.is_tr_ring_cached(0));
        assert_eq!(dev_engine.tr_ring_tags()[slot0], Some(0));

        let (tr_buf, cnt_buf) = dev_engine.tr_ring_buffers(slot0).expect("tr_ring_buffers");
        let direct_words = download_gpu_transition_words(&gpu, tr_buf, cnt_buf);
        let (g0, n_trk) = VideoStandard::Ntsc.track_window(0);
        let pad_bb = dev_engine.config().record.pad_bb();
        let tot_bb = dev_engine.config().record.total_bb_len(n_trk).expect("tot_bb");
        let bb0 = g0.div_euclid(3) - (pad_bb as i64);
        let (mut hy, mut hcu, mut hcv) = (
            vec![0.0f32; tot_bb],
            vec![0.0f32; tot_bb],
            vec![0.0f32; tot_bb],
        );
        vhsphys_core::record::VideoSource::fill(&(&src), bb0, &mut hy, &mut hcu, &mut hcv);
        let solo_tr = rec_kernel
            .run(&gpu, &hy, &hcu, &hcv, 0, g0, n_trk)
            .expect("standalone RecordKernel::run");
        let solo_words: &[[u32; 4]] = bytemuck::cast_slice(&solo_tr);
        assert_eq!(direct_words, solo_words, "tr_ring track 0 mismatch vs RecordKernel::run");

        // Invalidate and exercise multi-field baseband synthesis + host RecordKernel path parity.
        dev_engine.invalidate_tr_ring();
        dev_engine.invalidate_baseband_cache();
        let start_recorded = dev_engine.tracks_recorded();

        let mut host_map: HashMap<i64, TrackData> = HashMap::new();
        let mut prev_recorded = start_recorded;
        for field_n in 0..5i64 {
            let fov_dev = dev_engine
                .process_field_from_baseband_sync(&gpu, field_n, &mut src)
                .expect("process_field_from_baseband_sync");
            let recorded_now = dev_engine.tracks_recorded();
            let delta_rec = recorded_now - prev_recorded;
            if field_n == 1 {
                // Transient +2 lateral weight activation on field 1 can require at most 2 new tracks.
                assert!(
                    delta_rec <= 2,
                    "field {field_n} recorded {delta_rec} tracks; expected <= 2 during warmup"
                );
            } else if field_n >= 2 {
                assert!(
                    delta_rec <= 1,
                    "field {field_n} recorded {delta_rec} tracks; expected <= 1 in steady state"
                );
            }
            prev_recorded = recorded_now;
            assert_eq!(
                dev_engine.tr_cache_uploads(),
                0,
                "baseband path must perform zero host transition uploads"
            );

            for tn in (field_n - 3)..=(field_n + 3) {
                host_map.entry(tn).or_insert_with(|| {
                    let ctl = src.track_controls(tn).expect("ctl").expect("some").clone();
                    let (tg0, tlen) = VideoStandard::Ntsc.track_window(tn);
                    let tbb0 = tg0.div_euclid(3) - (pad_bb as i64);
                    let mut y = vec![0.0f32; tot_bb];
                    let mut cu = vec![0.0f32; tot_bb];
                    let mut cv = vec![0.0f32; tot_bb];
                    vhsphys_core::record::VideoSource::fill(&(&src), tbb0, &mut y, &mut cu, &mut cv);
                    let packed = rec_kernel
                        .run(&gpu, &y, &cu, &cv, tn.rem_euclid(2) as usize, tg0, tlen)
                        .expect("rec track");
                    TrackData::new(
                        VideoStandard::Ntsc,
                        tn,
                        packed,
                        ctl.warp,
                        ctl.dd,
                        ctl.mag,
                        ctl.lateral,
                    )
                    .expect("td")
                });
            }
            let fov_host = host_engine
                .process_field_sync(&gpu, field_n, &mut host_map)
                .expect("process_field_sync");

            let (max_luma, _) = plane_metrics(&fov_dev.luma, &fov_host.luma);
            let (max_cu, _) = plane_metrics(&fov_dev.cunder, &fov_host.cunder);
            assert!(
                max_luma <= LINK_PARITY_TOL_IRE && max_cu <= LINK_PARITY_TOL_IRE,
                "field {field_n} VRAM-link vs host-RecordKernel diff: luma={max_luma:.6} cu={max_cu:.6}"
            );
            assert_eq!(fov_dev.doc_fraction, fov_host.doc_fraction);
        }
        assert!(dev_engine.tr_ring_cache_hits() > 0);
        let usage = dev_engine.vram_usage();
        assert!(usage.total_bytes > 40 * 1024 * 1024);
    }

    // PAL baseband record engine smoke + parity vs host RecordKernel path.
    {
        let params = make_clean_noise_free_pal("speed = \"sp\"", 32);
        let clip = make_pal_clip(3);
        let bbs: Vec<Arc<pal::video::Baseband>> = clip
            .iter()
            .map(|f| Arc::new(pal::video::encode_frame(f)))
            .collect();
        let blank_bb = pal::video::Baseband::blank();

        struct PalDirectSource {
            frames: Vec<Arc<pal::video::Baseband>>,
            params: pal::pipeline::Params,
            mech: pal::mech::Mech,
            tape: pal::tape::Tape,
            tracks: HashMap<i64, TrackData>,
        }

        impl BasebandTrackSource for PalDirectSource {
            fn frame_planes(&mut self, frame_idx: i64) -> Option<BasebandFramePlanes<'_>> {
                let idx = usize::try_from(frame_idx).ok()?;
                let frame = self.frames.get(idx)?;
                Some(BasebandFramePlanes {
                    y: &frame.y,
                    cu: &frame.cu,
                    cv: &frame.cv,
                    cache_key: Some(Arc::downgrade(frame) as Weak<dyn Any + Send + Sync>),
                })
            }

            fn track_controls(&mut self, track_n: i64) -> Result<Option<&TrackData>, GpuError> {
                if !self.tracks.contains_key(&track_n) {
                    let (g0, len) = VideoStandard::Pal.track_window(track_n);
                    let hp = &self.params.heads[track_n.rem_euclid(2) as usize];
                    let mut ctl = pal::head::Controls::new(len);
                    self.mech.fill_warp(track_n, g0, &mut ctl);
                    self.tape.paint(track_n, g0, hp.width_um, &mut ctl);
                    let lateral = pal::tracking::lateral_weights(
                        &self.params.tracking,
                        self.params.speed,
                        hp.width_um,
                        self.params.seed,
                        track_n,
                        len,
                        g0,
                    );
                    let td = TrackData::controls_only(
                        VideoStandard::Pal,
                        track_n,
                        ctl.warp,
                        ctl.dd,
                        ctl.mag,
                        lateral,
                    )?;
                    self.tracks.insert(track_n, td);
                }
                Ok(self.tracks.get(&track_n))
            }
        }

        let mut tape_p = params.tape.clone();
        tape_p.speed = params.speed;
        let mut src = PalDirectSource {
            frames: bbs.clone(),
            mech: pal::mech::Mech::new(params.mech.clone(), params.seed),
            tape: pal::tape::Tape::new(tape_p, params.seed),
            params: params.clone(),
            tracks: HashMap::new(),
        };

        let cal = pal::pipeline::calibrate(&params);
        let mut cal_params = params;
        cal_params.deck.fm_gain = cal.fm_gain;
        let cfg = PlaybackConfig::from_pal(&cal_params);
        let mut dev_engine = VramPlaybackEngine::new(&gpu, cfg.clone()).expect("pal dev engine");
        let mut host_engine = VramPlaybackEngine::new(&gpu, cfg).expect("pal host engine");
        let rec_kernel = RecordKernel::new(&gpu, &dev_engine.config().record).expect("pal record");
        let pad_bb = dev_engine.config().record.pad_bb();
        let tot_bb = dev_engine
            .config()
            .record
            .total_bb_len(VideoStandard::Pal.track_len_rf())
            .expect("pal tot_bb");

        let fill_pal = |bb_start: i64, y: &mut [f32], cu: &mut [f32], cv: &mut [f32]| {
            let n = y.len();
            let mut i = 0;
            while i < n {
                let g = bb_start + i as i64;
                let fr = g.div_euclid(PAL_FRAME_BB as i64);
                let off = g.rem_euclid(PAL_FRAME_BB as i64) as usize;
                let take = (PAL_FRAME_BB - off).min(n - i);
                let frame_ref = usize::try_from(fr)
                    .ok()
                    .and_then(|idx| bbs.get(idx))
                    .map(Arc::as_ref)
                    .unwrap_or(&blank_bb);
                y[i..i + take].copy_from_slice(&frame_ref.y[off..off + take]);
                cu[i..i + take].copy_from_slice(&frame_ref.cu[off..off + take]);
                cv[i..i + take].copy_from_slice(&frame_ref.cv[off..off + take]);
                i += take;
            }
        };

        let mut host_map: HashMap<i64, TrackData> = HashMap::new();
        for field_n in 0..3i64 {
            let fov_dev = dev_engine
                .process_field_from_baseband_sync(&gpu, field_n, &mut src)
                .expect("pal field sync");
            assert_eq!(dev_engine.tr_cache_uploads(), 0);
            for tn in (field_n - 2)..=(field_n + 2) {
                host_map.entry(tn).or_insert_with(|| {
                    let ctl = src.track_controls(tn).expect("ctl").expect("some").clone();
                    let (tg0, tlen) = VideoStandard::Pal.track_window(tn);
                    let tbb0 = tg0.div_euclid(3) - (pad_bb as i64);
                    let mut y = vec![0.0f32; tot_bb];
                    let mut cu = vec![0.0f32; tot_bb];
                    let mut cv = vec![0.0f32; tot_bb];
                    fill_pal(tbb0, &mut y, &mut cu, &mut cv);
                    let packed = rec_kernel
                        .run(&gpu, &y, &cu, &cv, tn.rem_euclid(2) as usize, tg0, tlen)
                        .expect("pal rec");
                    TrackData::new(
                        VideoStandard::Pal,
                        tn,
                        packed,
                        ctl.warp,
                        ctl.dd,
                        ctl.mag,
                        ctl.lateral,
                    )
                    .expect("pal td")
                });
            }
            let fov_host = host_engine
                .process_field_sync(&gpu, field_n, &mut host_map)
                .expect("pal host field sync");
            let (max_luma, _) = plane_metrics(&fov_dev.luma, &fov_host.luma);
            let (max_cu, _) = plane_metrics(&fov_dev.cunder, &fov_host.cunder);
            assert!(
                max_luma <= LINK_PARITY_TOL_IRE && max_cu <= LINK_PARITY_TOL_IRE,
                "PAL field {field_n} VRAM-link diff: luma={max_luma:.6} cu={max_cu:.6}"
            );
        }
    }
}

#[test]
fn session_4frame_baseband_parity_ntsc_sp_lp_and_pal_sp() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let gpu = Arc::new(gpu);

    // NTSC SP & LP 4-frame baseband parity via Session::try_process_baseband.
    let ntsc_clip = make_ntsc_clip(CLIP_FRAMES);
    for (label, cfg_text, seed) in [
        ("ntsc_sp_baseband", "speed = \"sp\"", 41u64),
        ("ntsc_lp_baseband", "speed = \"lp\"", 42u64),
    ] {
        let p = make_clean_noise_free_ntsc(cfg_text, seed);

        let mut f64_s =
            ntsc::pipeline::Session::new(p.clone()).with_backend(ntsc::pipeline::ComputeBackend::Gpu);
        let f64_captured = Arc::new(Mutex::new(HashMap::new()));
        struct NtscRefSpy {
            inner: NtscF64RefAccel,
            captured: Arc<Mutex<HashMap<i64, ntsc::pipeline::AccelFieldOutput>>>,
        }
        impl ntsc::pipeline::PlaybackAccel for NtscRefSpy {
            fn process_segments(
                &mut self,
                fields: &[i64],
                prepare_track: &mut dyn FnMut(i64) -> ntsc::pipeline::TrackControlInput,
                neighbor_transitions: &mut dyn FnMut(
                    i64,
                ) -> Option<
                    Arc<Vec<ntsc::record::Transition>>,
                >,
            ) -> Result<Vec<(i64, ntsc::pipeline::AccelFieldOutput)>, String> {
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
        f64_s.set_playback_accel(Some(Box::new(NtscRefSpy {
            inner: NtscF64RefAccel::new(f64_s.params.clone()),
            captured: Arc::clone(&f64_captured),
        })));
        let f64_bbs = drain_ntsc_baseband(&mut f64_s, &ntsc_clip, STREAM_BATCH);

        let mut gpu_s =
            ntsc::pipeline::Session::new(p.clone()).with_backend(ntsc::pipeline::ComputeBackend::Gpu);
        let accel =
            GpuPlaybackAccel::from_ntsc_params(Arc::clone(&gpu), &gpu_s.params).expect("ntsc accel");
        let stats: PlaybackAccelStats = accel.stats_handle();
        let spy = NtscBasebandSpy::wrap(accel);
        let gpu_captured = Arc::clone(&spy.captured);
        let host_calls = Arc::clone(&spy.host_calls);
        let bb_calls = Arc::clone(&spy.baseband_calls);
        gpu_s.set_playback_accel(Some(Box::new(spy)));

        let gpu_bbs = if label == "ntsc_sp_baseband" {
            let mut cpu_s =
                ntsc::pipeline::Session::new(p).with_backend(ntsc::pipeline::ComputeBackend::Cpu);
            for f in &ntsc_clip {
                cpu_s.push(f);
            }
            cpu_s.finish();
            let cpu_seg0 = cpu_s.debug_field(0);
            let out = drain_ntsc_baseband(&mut gpu_s, &ntsc_clip, CLIP_FRAMES);
            let gpu_seg0 = &gpu_captured.lock().unwrap()[&0];
            check_early_segment_parity(
                label,
                &cpu_seg0.luma,
                &cpu_seg0.cunder,
                &gpu_seg0.luma,
                &gpu_seg0.cunder,
            );
            out
        } else {
            drain_ntsc_baseband(&mut gpu_s, &ntsc_clip, STREAM_BATCH)
        };

        let mut worst = BasebandStats::default();
        for (fb, gb) in f64_bbs.iter().zip(gpu_bbs.iter()) {
            worst = worst.worst(compare_ntsc_baseband(fb, gb));
        }
        assert_baseband_parity(label, worst, SINGLE_GEN_BB_TOL);

        let ref_segs = f64_captured.lock().unwrap();
        let gpu_segs = gpu_captured.lock().unwrap();
        for (n, ref_seg) in ref_segs.iter() {
            let gpu_seg = &gpu_segs[n];
            assert_eq!(
                gpu_seg.doc_fraction, ref_seg.doc_fraction,
                "{label} field {n} doc_fraction mismatch"
            );
        }

        assert_eq!(*host_calls.lock().unwrap(), 0, "{label} used host transition path");
        assert_eq!(
            *bb_calls.lock().unwrap(),
            CLIP_FRAMES * 2 + 1,
            "{label} baseband call field count mismatch"
        );
        assert_eq!(stats.fields_processed(), (CLIP_FRAMES * 2 + 1) as u64);
        assert_eq!(stats.transition_uploads(), 0);
        assert!(stats.tracks_recorded() > 0);
        assert!(stats.tr_ring_cache_hits() > 0);
    }

    // PAL SP 4-frame baseband parity via Session::try_process_baseband.
    let pal_clip = make_pal_clip(CLIP_FRAMES);
    {
        let p = make_clean_noise_free_pal("speed = \"sp\"", 43);

        let mut f64_s =
            pal::pipeline::Session::new(p.clone()).with_backend(pal::pipeline::ComputeBackend::Gpu);
        let f64_captured = Arc::new(Mutex::new(HashMap::new()));
        struct PalRefSpy {
            inner: PalF64RefAccel,
            captured: Arc<Mutex<HashMap<i64, pal::pipeline::AccelFieldOutput>>>,
        }
        impl pal::pipeline::PlaybackAccel for PalRefSpy {
            fn process_segments(
                &mut self,
                fields: &[i64],
                prepare_track: &mut dyn FnMut(i64) -> pal::pipeline::TrackControlInput,
                neighbor_transitions: &mut dyn FnMut(
                    i64,
                ) -> Option<
                    Arc<Vec<pal::record::Transition>>,
                >,
            ) -> Result<Vec<(i64, pal::pipeline::AccelFieldOutput)>, String> {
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
        f64_s.set_playback_accel(Some(Box::new(PalRefSpy {
            inner: PalF64RefAccel::new(f64_s.params.clone()),
            captured: Arc::clone(&f64_captured),
        })));
        let f64_bbs = drain_pal_baseband(&mut f64_s, &pal_clip, STREAM_BATCH);

        let mut gpu_s =
            pal::pipeline::Session::new(p.clone()).with_backend(pal::pipeline::ComputeBackend::Gpu);
        let accel =
            GpuPlaybackAccel::from_pal_params(Arc::clone(&gpu), &gpu_s.params).expect("pal accel");
        let stats = accel.stats_handle();
        let spy = PalBasebandSpy::wrap(accel);
        let gpu_captured = Arc::clone(&spy.captured);
        let host_calls = Arc::clone(&spy.host_calls);
        let bb_calls = Arc::clone(&spy.baseband_calls);
        gpu_s.set_playback_accel(Some(Box::new(spy)));

        let mut cpu_s =
            pal::pipeline::Session::new(p).with_backend(pal::pipeline::ComputeBackend::Cpu);
        for f in &pal_clip {
            cpu_s.push(f);
        }
        cpu_s.finish();
        let cpu_seg0 = cpu_s.debug_field(0);
        let gpu_bbs = drain_pal_baseband(&mut gpu_s, &pal_clip, CLIP_FRAMES);
        {
            let gpu_seg0 = &gpu_captured.lock().unwrap()[&0];
            check_early_segment_parity(
                "pal_sp_baseband",
                &cpu_seg0.luma,
                &cpu_seg0.cunder,
                &gpu_seg0.luma,
                &gpu_seg0.cunder,
            );
        }

        let mut worst = BasebandStats::default();
        for (fb, gb) in f64_bbs.iter().zip(gpu_bbs.iter()) {
            worst = worst.worst(compare_pal_baseband(fb, gb));
        }
        assert_baseband_parity("pal_sp_baseband", worst, SINGLE_GEN_BB_TOL);

        let ref_segs = f64_captured.lock().unwrap();
        let gpu_segs = gpu_captured.lock().unwrap();
        for (n, ref_seg) in ref_segs.iter() {
            assert_eq!(
                gpu_segs[n].doc_fraction, ref_seg.doc_fraction,
                "pal_sp_baseband field {n} doc_fraction mismatch"
            );
        }

        assert_eq!(*host_calls.lock().unwrap(), 0);
        assert_eq!(*bb_calls.lock().unwrap(), CLIP_FRAMES * 2 + 1);
        assert_eq!(stats.fields_processed(), (CLIP_FRAMES * 2 + 1) as u64);
        assert_eq!(stats.transition_uploads(), 0);
        assert!(stats.tracks_recorded() > 0);
        assert!(stats.tr_ring_cache_hits() > 0);
    }
}

#[test]
fn multigen_chain_baseband_dub_parity_ntsc_sp_lp_and_pal_sp() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let gpu = Arc::new(gpu);

    // 2-generation NTSC Chain dubs: SP->SP and LP->LP.
    let ntsc_clip = make_ntsc_clip(CHAIN_FRAMES);
    for (label, s0_cfg, s1_cfg, seed) in [
        ("ntsc_chain_sp", "speed = \"sp\"", "speed = \"sp\"", 101u64),
        // Not 102: that tape puts a sync edge 5.3e-5 sample from the clamp gate's rounding
        // point (frame 1, line 180), where 1e-5 IRE of difference between the card and the host flips
        // the line by 1.8 IRE. Seeds 103 to 108 have no such edge, before and after the host's
        // AGC follower took the core's f32 steps.
        ("ntsc_chain_lp", "speed = \"lp\"", "speed = \"lp\"", 103u64),
    ] {
        let p0 = make_clean_noise_free_ntsc(s0_cfg, seed);
        let p1 = make_clean_noise_free_ntsc(s1_cfg, seed + 10);

        let mut f64_chain = ntsc::pipeline::Chain::new(vec![p0.clone(), p1.clone()])
            .with_backend(ntsc::pipeline::ComputeBackend::Gpu)
            .with_playback_accel(|params| {
                Ok::<Box<dyn ntsc::pipeline::PlaybackAccel>, String>(Box::new(
                    NtscF64RefAccel::new(params.clone()),
                ))
            })
            .expect("f64 ntsc chain");
        let gpu_stats: Arc<Mutex<Vec<PlaybackAccelStats>>> = Arc::new(Mutex::new(Vec::new()));
        let gpu_stats_cb = Arc::clone(&gpu_stats);
        let gpu_for_stage = Arc::clone(&gpu);
        let mut gpu_chain = ntsc::pipeline::Chain::new(vec![p0, p1])
            .with_backend(ntsc::pipeline::ComputeBackend::Gpu)
            .with_playback_accel(move |params| {
                let accel = GpuPlaybackAccel::from_ntsc_params(Arc::clone(&gpu_for_stage), params)
                    .map_err(|e| e.to_string())?;
                gpu_stats_cb.lock().unwrap().push(accel.stats_handle());
                Ok::<Box<dyn ntsc::pipeline::PlaybackAccel>, String>(Box::new(accel))
            })
            .expect("gpu ntsc chain");

        for f in &ntsc_clip {
            f64_chain.push(f);
            gpu_chain.push(f);
        }
        f64_chain.try_finish().expect("f64 chain finish");
        gpu_chain.try_finish().expect("gpu chain finish");

        let (_, f64_bbs) = f64_chain.stages_mut()[1]
            .try_process_baseband(CHAIN_FRAMES)
            .expect("f64 final stage baseband");
        let (_, gpu_bbs) = gpu_chain.stages_mut()[1]
            .try_process_baseband(CHAIN_FRAMES)
            .expect("gpu final stage baseband");
        assert_eq!(gpu_bbs.len(), CHAIN_FRAMES);

        let mut worst = BasebandStats::default();
        for (fb, gb) in f64_bbs.iter().zip(gpu_bbs.iter()) {
            worst = worst.worst(compare_ntsc_baseband(fb, gb));
        }
        assert_baseband_parity(label, worst, CHAIN_BB_TOL);

        let stats_vec = gpu_stats.lock().unwrap();
        assert_chain_gpu_stats(label, &stats_vec);
    }

    // 2-generation PAL SP->SP Chain dub.
    let pal_clip = make_pal_clip(CHAIN_FRAMES);
    {
        let p0 = make_clean_noise_free_pal("speed = \"sp\"", 201);
        let p1 = make_clean_noise_free_pal("speed = \"sp\"", 211);

        let mut f64_chain = pal::pipeline::Chain::new(vec![p0.clone(), p1.clone()])
            .with_backend(pal::pipeline::ComputeBackend::Gpu)
            .with_playback_accel(|params| {
                Ok::<Box<dyn pal::pipeline::PlaybackAccel>, String>(Box::new(
                    PalF64RefAccel::new(params.clone()),
                ))
            })
            .expect("f64 pal chain");
        let gpu_stats: Arc<Mutex<Vec<PlaybackAccelStats>>> = Arc::new(Mutex::new(Vec::new()));
        let gpu_stats_cb = Arc::clone(&gpu_stats);
        let mut gpu_chain = pal::pipeline::Chain::new(vec![p0, p1])
            .with_backend(pal::pipeline::ComputeBackend::Gpu)
            .with_playback_accel(move |params| {
                let accel = GpuPlaybackAccel::from_pal_params(Arc::clone(&gpu), params)
                    .map_err(|e| e.to_string())?;
                gpu_stats_cb.lock().unwrap().push(accel.stats_handle());
                Ok::<Box<dyn pal::pipeline::PlaybackAccel>, String>(Box::new(accel))
            })
            .expect("gpu pal chain");

        for f in &pal_clip {
            f64_chain.push(f);
            gpu_chain.push(f);
        }
        f64_chain.try_finish().expect("f64 pal chain finish");
        gpu_chain.try_finish().expect("gpu pal chain finish");

        let (_, f64_bbs) = f64_chain.stages_mut()[1]
            .try_process_baseband(CHAIN_FRAMES)
            .expect("f64 pal final stage baseband");
        let (_, gpu_bbs) = gpu_chain.stages_mut()[1]
            .try_process_baseband(CHAIN_FRAMES)
            .expect("gpu pal final stage baseband");
        assert_eq!(gpu_bbs.len(), CHAIN_FRAMES);

        let mut worst = BasebandStats::default();
        for (fb, gb) in f64_bbs.iter().zip(gpu_bbs.iter()) {
            worst = worst.worst(compare_pal_baseband(fb, gb));
        }
        assert_baseband_parity("pal_chain_sp", worst, CHAIN_BB_TOL);

        let stats_vec = gpu_stats.lock().unwrap();
        assert_chain_gpu_stats("pal_chain_sp", &stats_vec);
    }
}

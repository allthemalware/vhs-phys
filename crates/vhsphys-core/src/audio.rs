//! VHS audio: the linear track read by the stationary audio/control head.
//!
//! The sound fails for the same physical reasons as the picture, because it comes from
//! the same simulated tape and deck: the capstan's speed error (`Mech::wow`/`flutter`)
//! is wow and flutter, the supply ripple that makes hum bars in the picture is hum in
//! the sound, head wear and the tape speed set the wavelength-limited bandwidth, tape
//! age and quality set the hiss, and defects lift the tape off the head (spacing loss
//! costs the high frequencies first, `54.6 d / lambda` dB). See
//! `docs/AUDIO.md` for the model and its parameters.
//!
//! Chain, per channel unless noted:
//! record (level control, tape saturation) -> variable delay (one capstan for all channels)
//! -> spacing loss from head wear and tape defects (and level loss from voids) -> head and
//! playback equaliser (high-pass, low-pass at a corner proportional to the tape speed),
//! with hiss entering before the equaliser -> hum (one supply for all channels) -> clip.
//!
//! With `hifi` on and the deck holding lock on the FM carriers (1.3 / 1.7 MHz at 525 lines,
//! 1.4 / 1.8 MHz at 625 lines), the sound comes instead from the helical tracks: recorded at
//! constant level (no level control or saturation), free of the tape speed's band limit, mostly
//! freed of the capstan's speed error by the drum servo, with FM noise set by the carrier
//! level, a small share of the hum, and without the audio head, its spacing loss and the
//! tape-edge dropouts. What the rotating heads add is the head-switch buzz at the field
//! rate. On each field, the carrier level follows the head's share over its own track, the
//! tape's magnetisation, and Wallace's spacing loss at the carrier wavelength; a brief dip
//! below the threshold holds the last sample, while a dip longer than 2 ms on two
//! consecutive fields crossfades to the linear track until 30 fields pass without a pair of
//! lost fields.
//!
//! Every time-dependent quantity is a pure function of the absolute sample index, so a
//! processor can start anywhere in the programme and any split of the input gives the
//! same output.

use crate::dsp::Biquad;
use crate::interference_params::InterferenceParams;
use crate::tape_audio::{alpha_of, read_delayed, saturate, Alc, NoiseGen, SpacingLoss};
use crate::standard::TvStandard;
use super::consts::{switch_time, FIELD_RF, FRAME_RATE, HEAD_SPEED, STANDARD, TRACK_PITCH_UM};
use super::electronics::SupplyParams;
use super::head::{Controls, HeadParams};
use super::interference::{audio_add, audio_gain};
use super::mech::{Mech, TensionLane};
use super::pipeline::Params;
use super::tape::{Defect, Kind, Tape};
use super::tracking::{self, TrackingParams};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::f64::consts::PI;
use std::sync::Arc;

/// Frames processed per internal step (bounds the scratch memory of one call).
const CHUNK: usize = 2048;
/// Rng streams of the audio path (the other modules use 11..15, 31..33, 51).
const STREAM_HISS: u64 = 71;
/// Half length of the spacing-loss FIR at `REF_RATE` (taps `2 * half + 1`); it also delays the
/// signal by this much. At higher rates it grows with the rate so the filter spans the same time.
const FIR_HALF: usize = 24;
/// Sample rate at which the hiss levels, the spacing-loss bank and the filter length are set. At
/// other rates the hiss keeps its spectral density and the bank its range of spacings, so the
/// sound depends on the tape and the deck, not on the host's rate.
const REF_RATE: f64 = 48_000.0;
/// The linear audio track occupies this band at the tape edge (um across the tape).
const BAND_UM: f64 = 1000.0;
/// Each of the two stereo tracks is this wide, at the two ends of the band (um).
const STEREO_TRACK_UM: f64 = 350.0;
/// The lift of the tape's top edge falls by `1/e` over this distance across the tape (um): the
/// picture's 5-line decay at the start of its tracks, about 40 um of tape width per line. [est]
pub const EDGE_DECAY_UM: f64 = 200.0;
/// Equal strips of a track, each read through its own spacing (midpoint rule, numerical).
const EDGE_STRIPS: usize = 16;
/// Spacing of the instants at which a tension lane's edge lift is read (s, numerical); the sound
/// between two of them is blended.
const EDGE_GRID_S: f64 = 0.004;
/// Q of the Butterworth sections.
const Q_BUTTER: f64 = std::f64::consts::FRAC_1_SQRT_2;
/// Picture CNR (dB, `heads[*].cnr_db`) and media AM noise at which the hiss level parameters apply.
const CNR_REF_DB: f64 = 40.0;
const MEDIA_REF: f64 = 0.02;
/// Share of the capstan's delay deviation that reaches the Hi-Fi carriers: the drum servo
/// follows the capstan, so only what it leaves over is heard.
const HIFI_DELAY_SHARE: f64 = 0.05;
/// Hi-Fi FM carrier frequencies (left, right) in Hz: 1.3 / 1.7 MHz at 525 lines,
/// 1.4 / 1.8 MHz at 625 lines (even channels = L, odd = R, mono = L).
const HIFI_CARRIER_HZ: [f64; 2] = match STANDARD {
    TvStandard::Pal => [1.4e6, 1.8e6],
    TvStandard::Ntsc | TvStandard::Pal60 => [1.3e6, 1.7e6],
};
/// Hi-Fi FM noise rms at full carrier level (-80 dBFS, before the 2:1 compander). [est]
const HIFI_NOISE_RMS: f64 = 1.0e-4;
/// Longest carrier dip (`A < A_th`) bridged by the dropout hold before a field is called lost, s. [est]
const HIFI_HOLD_MAX_S: f64 = 0.002;
/// Consecutive-field recovery window: `plays_hifi(n)` is false when any pair `(m - 1, m)` in
/// `n - HIFI_RECOVER_FIELDS ..= n` is lost. [est]
const HIFI_RECOVER_FIELDS: i64 = 30;
/// Linear crossfade duration when `plays_hifi` changes, s. [est]
const HIFI_XFADE_S: f64 = 0.005;
/// Number of per-field carrier entries cached by `AudioProcessor` (see `set_field_cache_capacity`).
const HIFI_CACHE_CAP: usize = 64;
/// Defects under the linear head that the working buffers make room for at the start; they grow past it if a stretch of tape needs more.
const DEFECTS_RESERVE: usize = 64;
/// Share of the supply hum in the Hi-Fi output (the carriers are frequency modulated, so ripple barely reaches them).
const HIFI_HUM_SHARE: f64 = 0.1;
/// Decay time of the head-switch transient, seconds.
const HEAD_SWITCH_DECAY_S: f64 = 0.0004;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioParams {
    /// When false the processor returns its input unchanged.
    pub enabled: bool,

    // ---- record deck ----
    /// Automatic level control: above this envelope (full scale = 1) the gain falls so that
    /// `ratio` dB of input give 1 dB of output; time constants in ms. [est]
    pub alc_threshold: f64,
    pub alc_ratio: f64,
    pub alc_attack_ms: f64,
    pub alc_release_ms: f64,
    /// Tape saturation `tanh(drive x) / drive`: drive 1 saturates smoothly near full scale. [est]
    pub sat_drive: f64,
    /// Bias asymmetry per unit of the record deck's `drive_offset` (even harmonics from a
    /// drifting bias). [est]
    pub bias_coupling: f64,

    // ---- head and tape response ----
    /// Corner of the playback response at SP, Hz (about 10 kHz in the format sheets). The
    /// corner is proportional to the tape speed, so it is 5 kHz at LP and 3.5 kHz at EP.
    pub corner_sp_hz: f64,
    /// Low-frequency roll-off of the head, Hz. [est]
    pub low_cut_hz: f64,
    /// Audio head gap and the nominal head-to-tape spacing the equaliser is aligned for, um. [est]
    pub gap_um: f64,
    pub nominal_spacing_um: f64,

    // ---- hiss ----
    /// Rms of the white hiss at the equaliser input at SP (full scale = 1) from the head
    /// amplifier when the picture's `cnr_db` is 40 dB, and from the tape when `media_am_noise`
    /// is 0.02. The two add in power. Tuned so that a good SP tape measures about 42 dB SNR.
    pub hiss_head: f64,
    pub hiss_tape: f64,

    // ---- transport ----
    /// Delay of the audio per second of `Mech::wow` and of `Mech::flutter`. The video's
    /// timebase error is what is left after the drum servo has followed the capstan; the
    /// audio head sees the capstan directly, so the audio error is a few tens of times larger.
    /// Constants: the wear of the deck already enters through the `Mech` parameters that
    /// `condition.rs` derives for the picture. Real VHS linear audio is specified around
    /// 0.1 to 0.2 % wow and flutter. [est]
    pub wow_gain: f64,
    pub flutter_gain: f64,
    /// Largest delay deviation allowed, ms (it sets the latency). [est]
    pub max_delay_ms: f64,
    /// The transport model is evaluated every this many samples and interpolated. [est]
    pub transport_step: u32,

    // ---- hum ----
    /// Hum amplitude (full scale = 1) of the second harmonic of the mains per IRE of peak-to-peak
    /// hum in the picture (`deck.supply.hum_ire`). [est]
    pub hum_per_ire: f64,
    /// Amplitude of the mains fundamental relative to the second harmonic (the transformer's
    /// stray field, not the rectified ripple). [est]
    pub hum_fundamental: f64,

    // ---- hi-fi depth-multiplex audio ----
    /// When true, models depth-multiplexed rotating Hi-Fi audio heads (default: false = linear track only).
    pub hifi: bool,
    /// Amplitude of the 59.94/50 Hz head-switch transient buzz (nominal 0.002 = -54 dB).
    pub head_switch_buzz: f64,
    /// Tracking offset in micrometres at the SP track pitch that sets the Hi-Fi carrier detector
    /// threshold `A_th = 1 - hifi_tracking_threshold_um / TRACK_PITCH_UM` (same fraction at LP
    /// and EP). When the carrier stays below `A_th` for longer than the 2 ms dropout hold on
    /// two consecutive fields, the deck switches back to the linear track.
    pub hifi_tracking_threshold_um: f64,
}

impl Default for AudioParams {
    fn default() -> Self {
        Self {
            enabled: true,
            alc_threshold: 0.5,
            alc_ratio: 4.0,
            alc_attack_ms: 10.0,
            alc_release_ms: 500.0,
            sat_drive: 1.0,
            bias_coupling: 1.0,
            corner_sp_hz: 10_500.0,
            low_cut_hz: 80.0,
            gap_um: 1.0,
            nominal_spacing_um: 0.36,
            hiss_head: 3.0e-4,
            hiss_tape: 3.0e-4,
            wow_gain: 65.0,
            flutter_gain: 4.0,
            max_delay_ms: 1.5,
            transport_step: 16,
            hum_per_ire: 1.3e-4,
            hum_fundamental: 0.4,
            hifi: false,
            head_switch_buzz: 0.002,
            hifi_tracking_threshold_um: 18.0,
        }
    }
}

/// Supply hum: the mains fundamental and the full-wave ripple at twice the mains frequency
/// with its harmonics (more of them for peaky ripple), as sinusoids of absolute time.
struct Hum {
    rate: f64,
    /// (frequency Hz, amplitude, phase rad); with `moving`, (harmonic of the mains, amplitude
    /// relative to the second harmonic, phase rad)
    lines: Vec<(f64, f64, f64)>,
    /// The supply when lanes move its level and frequency while the clip plays, and the hum
    /// amplitude per IRE.
    moving: Option<(SupplyParams, f64)>,
}

impl Hum {
    fn new(p: &Params, rate: f64) -> Self {
        let (s, a) = (&p.deck.supply, &p.audio);
        let moving = s.lanes.is_some().then(|| (s.clone(), a.hum_per_ire));
        let mut lines = vec![];
        // a sag lane can raise the ripple from nothing, so the knob's level does not rule out hum
        if s.mains_hz > 0.0 && (moving.is_some() || s.hum_ire > 0.0) {
            let amp = s.hum_ire * a.hum_per_ire;
            let peaky = s.ripple_peakiness.clamp(0.0, 1.0);
            for (k, (harmonic, rel)) in [(1.0, a.hum_fundamental), (2.0, 1.0), (4.0, 0.5 * peaky), (6.0, 0.25 * peaky)].into_iter().enumerate() {
                let f = harmonic * s.mains_hz;
                if f < rate / 2.0 && rel > 0.0 {
                    let ph = harmonic * s.phase + 0.9 * k as f64;
                    lines.push(if moving.is_some() { (harmonic, rel, ph) } else { (f, amp * rel, ph) });
                }
            }
        }
        Self { rate, lines, moving }
    }

    /// Hum for samples `k0 .. k0 + out.len()`. Each sample is taken from its absolute index,
    /// not by rotating a phasor from the start of the call, so the rounding does not depend on
    /// where the host splits the stream.
    fn fill(&self, k0: i64, out: &mut [f64]) {
        out.iter_mut().for_each(|v| *v = 0.0);
        if let Some((supply, per_ire)) = &self.moving {
            if self.lines.is_empty() {
                return;
            }
            for (i, o) in out.iter_mut().enumerate() {
                let t = (k0 + i as i64) as f64 / self.rate;
                let amp = supply.ripple_ire_at(t).0 * per_ire;
                // the ripple's angle runs at twice the mains, so half of it is the mains itself,
                // and it stays continuous while the frequency moves
                let mains = (supply.hum_angle_at(t) - supply.phase) / 2.0;
                *o = self.lines.iter().map(|&(harmonic, rel, ph)| amp * rel * (harmonic * mains + ph).sin()).sum();
            }
            return;
        }
        for &(f, amp, ph) in &self.lines {
            for (i, o) in out.iter_mut().enumerate() {
                let k = k0 + i as i64;
                *o += amp * (2.0 * PI * (f * k as f64 / self.rate).fract() + ph).sin();
            }
        }
    }
}

/// Lateral band of the tape (um) read by channel `c` of `channels`: the whole band for mono,
/// two separate tracks at the ends of the band for stereo.
fn track_band(c: usize, channels: usize) -> (f64, f64) {
    if channels == 1 {
        (0.0, BAND_UM)
    } else if c % 2 == 0 {
        (0.0, STEREO_TRACK_UM)
    } else {
        (BAND_UM - STEREO_TRACK_UM, BAND_UM)
    }
}

/// Lift (um) of the tape off the head `y_um` from its top edge, when the edge lifts `edge_um`.
pub fn edge_lift_um(edge_um: f64, y_um: f64) -> f64 {
    edge_um * (-y_um / EDGE_DECAY_UM).exp()
}

/// Loss rate of each strip of the track `band` (um from the top edge) with the edge lifted by
/// `edge_um`, on top of the permanent rate `alpha_static`.
fn strip_alphas(alpha_static: f64, band: (f64, f64), edge_um: f64, rate: f64, speed: f64) -> [f64; EDGE_STRIPS] {
    let width = (band.1 - band.0) / EDGE_STRIPS as f64;
    std::array::from_fn(|j| alpha_static + alpha_of(edge_lift_um(edge_um, band.0 + (j as f64 + 0.5) * width), rate, speed))
}

/// The spacing loss of one channel's track with the edge lifted by `edge_um`, kept while the
/// blocks ask for the same lift.
struct EdgeBank {
    edge_um: f64,
    loss: SpacingLoss,
}

// ---------------------------------------------------------------- processor

/// Per-channel state.
struct Chan {
    alc: Alc,
    /// Recorded signal before the variable delay (history for the interpolator).
    hist_rec: Vec<f32>,
    /// Signal before the spacing-loss FIR.
    hist_z: Vec<f32>,
    /// Loss filters with the tape's edge lifted: none while it never is, one for a fixed lift,
    /// two (the ends of a grid interval) under a tension lane.
    edge: Vec<EdgeBank>,
    /// Hi-Fi recorded signal before the variable delay.
    hifi_hist_rec: Vec<f32>,
    /// Hi-Fi signal before the alignment delay of the spacing-loss filter's length.
    hifi_hist_z: Vec<f32>,
    /// Last Hi-Fi output sample before a carrier dip (dropout hold).
    hifi_hold: f64,
    hp: Biquad,
    lp: Biquad,
    shelf: Biquad,
    noise: NoiseGen,
}

/// Hi-Fi carrier levels and loss state of one field, as `HifiFields::compute` returns them.
pub struct HifiField {
    field: i64,
    levels: [Option<Vec<f32>>; 2],
    lost: bool,
}

impl HifiField {
    /// The field these levels belong to.
    pub fn field(&self) -> i64 {
        self.field
    }
}

/// What the Hi-Fi carrier level of a field depends on: the tape, the tracking, the sample rate
/// and the channel count, apart from the rest of the processor. A field is a pure function of
/// its index, so a host can compute fields on another thread ahead of the playhead and hand
/// them to the processor with `AudioProcessor::offer_field`; the sound is the same as when the
/// processor computes them itself.
#[derive(Clone)]
pub struct HifiFields {
    rate: f64,
    channels: usize,
    seed: u64,
    tracking: TrackingParams,
    tape: Tape,
    /// Samples per field, the period of the head-switch buzz and the Hi-Fi tracks.
    field_period: f64,
    /// Detector threshold `A_th` below which the carrier triggers the dropout hold.
    threshold: f32,
}

impl HifiFields {
    /// Sample bounds `[k0, k1)` belonging to field `n`.
    pub fn field_bounds(&self, n: i64) -> (i64, i64) {
        let k0 = (n as f64 * self.field_period).ceil() as i64;
        let k1 = ((n + 1) as f64 * self.field_period).ceil() as i64;
        (k0, k1)
    }

    /// Field `n` containing absolute sample `k` (`floor(k / P)`), adjusted at boundaries so
    /// `k` always falls inside `field_bounds(n)`.
    pub fn field_of_sample(&self, k: i64) -> i64 {
        let mut n = (k as f64 / self.field_period).floor() as i64;
        while k < (n as f64 * self.field_period).ceil() as i64 {
            n -= 1;
        }
        while k >= ((n + 1) as f64 * self.field_period).ceil() as i64 {
            n += 1;
        }
        n
    }

    /// The fields that processing `frames` frames from absolute sample `start` reads: from the
    /// start of the switching window of its first field to its last field.
    pub fn fields_for(&self, start: i64, frames: usize) -> std::ops::RangeInclusive<i64> {
        let first = self.field_of_sample(start);
        let last = self.field_of_sample(start + frames.max(1) as i64 - 1);
        // `chunk` asks `plays_hifi(n - 1)`, which looks back over `HIFI_RECOVER_FIELDS + 1` more fields.
        first - HIFI_RECOVER_FIELDS - 2..=last
    }

    /// The carrier level(s) and loss flag of field `n`, for every channel of the processor.
    pub fn compute(&self, n: i64) -> HifiField {
        self.compute_for(n, false)
    }

    /// As `compute`, with the right carrier also for a mono processor when `need_right`.
    fn compute_for(&self, n: i64, need_right: bool) -> HifiField {
        let (k0, k1) = self.field_bounds(n);
        let nf = (k1 - k0).max(0) as usize;
        let width = self.tape.p.speed.track_pitch_um();
        let w = tracking::lateral_weights(&self.tracking, self.tape.p.speed, width, self.seed, n, FIELD_RF, switch_time(n));
        let mut ctl = Controls::new(FIELD_RF);
        self.tape.paint(n, switch_time(n), width, &mut ctl);

        let build_car = |f_c: f64| -> Vec<f32> {
            let k_scale = -2.0 * PI * 1.0e-6 * f_c / HEAD_SPEED;
            (0..nf)
                .map(|j| {
                    let k = k0 + j as i64;
                    let s = ((k as f64 - n as f64 * self.field_period) / self.field_period).clamp(0.0, 1.0);
                    let t_rf = s * FIELD_RF as f64;
                    let w0 = Controls::at(&w[2], t_rf) as f64;
                    let mag = Controls::at(&ctl.mag, t_rf) as f64;
                    let dd = Controls::at(&ctl.dd, t_rf) as f64;
                    (w0 * mag * (k_scale * dd).exp()) as f32
                })
                .collect()
        };

        let car_l = build_car(HIFI_CARRIER_HZ[0]);
        let car_r = if need_right || self.channels >= 2 {
            Some(build_car(HIFI_CARRIER_HZ[1]))
        } else {
            None
        };

        let a_th = self.threshold;
        let hold_limit = HIFI_HOLD_MAX_S * self.rate;
        let is_lost = |car: &[f32]| -> bool {
            let mut run = 0usize;
            for &a in car {
                if a < a_th {
                    run += 1;
                    if run as f64 > hold_limit {
                        return true;
                    }
                } else {
                    run = 0;
                }
            }
            false
        };
        let lost = is_lost(&car_l) || (self.channels >= 2 && car_r.as_deref().is_some_and(is_lost));

        HifiField { field: n, levels: [Some(car_l), car_r], lost }
    }
}

/// Working buffers of one chunk, sized once so that processing allocates nothing.
#[derive(Default)]
struct Scratch {
    grid: Vec<f64>,
    delays: Vec<f64>,
    hum: Vec<f64>,
    pre_eq: Vec<f64>,
    post_eq: Vec<f64>,
    /// Gain of the signal from the tape (a magnet at the heads).
    gain: Vec<f64>,
    g_xfade: Vec<f64>,
    hifi_playing: Vec<bool>,
    car_l: Vec<f32>,
    car_r: Vec<f32>,
    rec: Vec<f32>,
    z: Vec<f32>,
    w: Vec<f32>,
    hiss: Vec<f32>,
    rec_hifi: Vec<f32>,
    z_hifi: Vec<f32>,
    buf_rec: Vec<f32>,
    buf_rec_hifi: Vec<f32>,
    buf: Vec<f32>,
    buf_hifi: Vec<f32>,
    /// Defects under the audio head and the fields `defect_fields_into` builds from them.
    defects: Vec<Defect>,
    cover: Vec<f64>,
    lift: Vec<f64>,
    alpha: Vec<f32>,
    cover32: Vec<f32>,
    mag: Vec<f32>,
    /// Output through the filters of the next edge lift, to blend into `w`.
    blend: Vec<f32>,
}

impl Scratch {
    fn new(hist_rec: usize, half: usize) -> Self {
        let v32 = |n: usize| Vec::with_capacity(n);
        let v64 = |n: usize| Vec::with_capacity(n);
        Self {
            grid: v64(CHUNK + 3),
            delays: v64(CHUNK),
            hum: v64(CHUNK),
            pre_eq: v64(CHUNK),
            post_eq: v64(CHUNK),
            gain: v64(CHUNK),
            g_xfade: v64(CHUNK),
            hifi_playing: Vec::with_capacity(CHUNK),
            car_l: v32(CHUNK),
            car_r: v32(CHUNK),
            rec: v32(CHUNK),
            z: v32(CHUNK),
            w: v32(CHUNK),
            hiss: v32(CHUNK),
            rec_hifi: v32(CHUNK),
            z_hifi: v32(CHUNK),
            buf_rec: v32(hist_rec + CHUNK),
            buf_rec_hifi: v32(hist_rec + CHUNK),
            buf: v32(2 * half + CHUNK),
            buf_hifi: v32(2 * half + CHUNK),
            defects: Vec::with_capacity(DEFECTS_RESERVE),
            cover: v64(CHUNK),
            lift: v64(CHUNK),
            alpha: v32(CHUNK),
            cover32: v32(CHUNK),
            mag: v32(CHUNK),
            blend: v32(CHUNK),
        }
    }
}

/// Empty `v` and fill it with `len` copies of `x` (within its capacity, so without allocating).
#[inline]
fn refill<T: Copy>(v: &mut Vec<T>, len: usize, x: T) {
    v.clear();
    v.resize(len, x);
}

/// The audio path of the deck and tape described by a `Params`.
pub struct AudioProcessor {
    a: AudioParams,
    rate: f64,
    channels: usize,
    /// The Hi-Fi tracks (and the tape they share with the linear track).
    fields: HifiFields,
    mech: Mech,
    /// Spacing loss with the tape's edge flat on the head.
    loss: SpacingLoss,
    /// Its permanent loss rate.
    alpha_static: f64,
    /// The lane that moves the lift of the tape's top edge while the programme plays.
    tension_lane: Option<Arc<TensionLane>>,
    hum: Hum,
    /// Fields and signals from outside the circuit that reach the audio path.
    itf: InterferenceParams,
    chan: Vec<Chan>,
    hifi_cache: RefCell<VecDeque<HifiField>>,
    /// Largest number of fields the cache holds.
    cache_cap: usize,
    scratch: Scratch,
    /// Tape speed (m/s) and the tape position of programme time zero (um).
    speed: f64,
    pos_um: f64,
    /// Fixed part of the transport delay (samples) and its largest deviation (s).
    base_delay: usize,
    max_dev: f64,
    /// White hiss rms at the equaliser input (this speed and rate) and the Hi-Fi FM noise rms at
    /// full carrier level (this rate).
    sigma: f64,
    hifi_noise: f64,
    bias: f64,
    /// Absolute index expected by the next call (None: fresh).
    next: Option<i64>,
}

impl AudioProcessor {
    /// `channels` interleaved channels at `rate` Hz.
    pub fn new(p: &Params, rate: f64, channels: usize) -> Self {
        let a = p.audio.clone();
        let channels = channels.max(1);
        let v = p.speed.tape_speed_m_s();
        let ratio = p.speed.ratio();
        let corner = a.corner_sp_hz * ratio;

        // Permanent extra spacing: worn head tips and a film on the head (the picture's
        // `h0_um` above its new value and `extra_spacing_um`, averaged over the two heads)
        // plus the mean roughness of the oxide.
        let h_new = HeadParams::default().h0_um;
        let wear_um = p.heads.iter().map(|h| (h.h0_um - h_new).max(0.0) + h.extra_spacing_um).sum::<f64>() / p.heads.len() as f64;
        let spacing_um = wear_um + 0.8 * p.tape.rough_um;
        let rate_scale = rate / REF_RATE;
        let half = ((FIR_HALF as f64 * rate_scale).round() as usize).max(FIR_HALF);
        let alpha_static = alpha_of(spacing_um, rate, v);
        let loss = SpacingLoss::new(alpha_static, half, rate_scale);

        // The playback equaliser boosts the nominal spacing and gap loss up to the corner;
        // that boost is what raises the hiss entering before it.
        let x = (PI * a.gap_um * 1e-6 * corner / v).min(2.5);
        let boost_db = 54.6 * a.nominal_spacing_um * 1e-6 * corner / v - 20.0 * (x.sin() / x).log10();
        let g = 10f64.powf(boost_db / 20.0).max(1.0);
        let mid = corner / 2.0;
        let shelf = Biquad::first_order_pz(2.0 * PI * mid / g.sqrt(), 2.0 * PI * mid * g.sqrt(), rate);

        // Hiss level from the picture's noise parameters.
        let n = p.heads.len() as f64;
        let cnr = p.heads.iter().map(|h| h.cnr_db).sum::<f64>() / n;
        let media = p.heads.iter().map(|h| h.media_am_noise).sum::<f64>() / n;
        let s_head = a.hiss_head * 10f64.powf((CNR_REF_DB - cnr) / 20.0);
        let s_tape = a.hiss_tape * media / MEDIA_REF;
        // The head's output voltage is proportional to the tape speed, the hiss is not. The levels
        // are rms at `REF_RATE`; white noise of a fixed density has an rms that grows with the
        // square root of the rate.
        let sigma = (s_head * s_head + s_tape * s_tape).sqrt() / ratio * rate_scale.sqrt();

        let mut tape_p = p.tape.clone();
        tape_p.speed = p.speed;

        let max_dev = a.max_delay_ms.max(0.0) * 1e-3;
        let base_delay = (max_dev * rate).ceil() as usize + 2;
        let edge_um = p.tape.edge_top_um;
        let tension_lane = p.mech.tension_lane.clone();
        let banks = if tension_lane.is_some() { 2 } else { usize::from(edge_um > 0.0) };
        // under a lane the first block that needs a bank rebuilds it for its own lift
        let built_for = if tension_lane.is_some() { f64::NAN } else { edge_um };
        let edge_banks = |c: usize| -> Vec<EdgeBank> {
            let alphas = strip_alphas(alpha_static, track_band(c, channels), edge_um, rate, v);
            (0..banks).map(|_| EdgeBank { edge_um: built_for, loss: SpacingLoss::with_strips(&alphas, half, rate_scale) }).collect()
        };
        let chan = (0..channels)
            .map(|c| Chan {
                alc: Alc::new(a.alc_threshold, a.alc_ratio, a.alc_attack_ms, a.alc_release_ms, rate),
                hist_rec: vec![],
                hist_z: vec![],
                edge: edge_banks(c),
                hifi_hist_rec: vec![],
                hifi_hist_z: vec![],
                hifi_hold: 0.0,
                hp: Biquad::highpass(a.low_cut_hz, Q_BUTTER, rate),
                lp: Biquad::lowpass(corner, Q_BUTTER, rate),
                shelf,
                noise: NoiseGen::new(p.seed, STREAM_HISS + c as u64),
            })
            .collect();
        let fields = HifiFields {
            rate,
            channels,
            seed: p.seed,
            tracking: p.tracking.clone(),
            tape: Tape::new(tape_p, p.seed),
            field_period: rate / (2.0 * FRAME_RATE),
            threshold: (1.0 - a.hifi_tracking_threshold_um / TRACK_PITCH_UM) as f32,
        };
        let mut s = Self {
            rate,
            channels,
            fields,
            mech: Mech::new(p.mech.clone(), p.seed),
            loss,
            alpha_static,
            tension_lane,
            hum: Hum::new(p, rate),
            itf: p.interference.clone(),
            chan,
            hifi_cache: RefCell::new(VecDeque::with_capacity(HIFI_CACHE_CAP)),
            cache_cap: HIFI_CACHE_CAP,
            scratch: Scratch::default(),
            speed: v,
            pos_um: p.tape.position_m * 1e6,
            base_delay,
            max_dev,
            sigma,
            hifi_noise: HIFI_NOISE_RMS * rate_scale.sqrt(),
            bias: a.bias_coupling * p.record.drive_offset,
            next: None,
            a,
        };
        s.scratch = Scratch::new(s.hist_rec_len(), s.loss.half);
        s.reset();
        s
    }

    /// Samples by which the output lags the input: the fixed transport delay that leaves room
    /// for the wow and flutter excursions plus the delay of the spacing-loss filter. The first
    /// `latency()` output samples hold the empty tape; drop them to line the sound up with the
    /// picture. The other filters add under 0.3 ms of group delay (at EP).
    pub fn latency(&self) -> usize {
        if self.a.enabled {
            self.base_delay + self.loss.half
        } else {
            0
        }
    }

    /// Length of the history kept ahead of the variable delay.
    fn hist_rec_len(&self) -> usize {
        self.base_delay + (self.max_dev * self.rate).ceil() as usize + 4
    }

    fn reset(&mut self) {
        let hist_rec = self.hist_rec_len();
        let half = self.loss.half;
        // the buffers keep their size, so a seek allocates nothing after the first reset
        for c in self.chan.iter_mut() {
            c.alc.env = 0.0;
            refill(&mut c.hist_rec, hist_rec, 0.0);
            refill(&mut c.hist_z, 2 * half, 0.0);
            refill(&mut c.hifi_hist_rec, hist_rec, 0.0);
            refill(&mut c.hifi_hist_z, 2 * half, 0.0);
            c.hifi_hold = 0.0;
            c.hp.reset();
            c.lp.reset();
            c.shelf.reset();
        }
    }

    /// Start again from empty tape on the next call, wherever it starts (the cached Hi-Fi
    /// fields stay: they depend only on the tape).
    pub fn restart(&mut self) {
        self.next = None;
    }

    /// True when this processor plays the Hi-Fi tracks (`audio.hifi`) and so needs their fields.
    pub fn uses_hifi(&self) -> bool {
        self.a.enabled && self.a.hifi
    }

    /// The part of this processor that computes Hi-Fi fields, to run on another thread.
    pub fn hifi_fields(&self) -> HifiFields {
        self.fields.clone()
    }

    /// The fields a call `process(.., start)` of `frames` frames reads: from the start of the
    /// switching window of its first field to its last field. `None` without Hi-Fi.
    pub fn fields_touched(&self, start: i64, frames: usize) -> Option<std::ops::RangeInclusive<i64>> {
        self.uses_hifi().then(|| self.fields.fields_for(start, frames))
    }

    /// Whether the cache holds field `n` with every carrier this processor reads.
    pub fn has_field(&self, n: i64) -> bool {
        let need_right = self.channels >= 2;
        self.hifi_cache.borrow().iter().any(|e| e.field == n && (!need_right || e.levels[1].is_some()))
    }

    /// Hold up to `cap` fields (at least the switching window twice over).
    pub fn set_field_cache_capacity(&mut self, cap: usize) {
        let cap = cap.max(2 * (HIFI_RECOVER_FIELDS as usize + 2));
        self.cache_cap = cap;
        let mut cache = self.hifi_cache.borrow_mut();
        let extra = cap.saturating_sub(cache.len());
        cache.reserve(extra);
    }

    /// Hand the processor a field computed elsewhere (by `hifi_fields().compute(n)`). Returns
    /// what the cache gives up: the offered field itself when it was already there, or the
    /// field it evicted to make room, so that the caller can drop it off the audio thread.
    pub fn offer_field(&self, f: HifiField) -> Option<HifiField> {
        if self.has_field(f.field) {
            return Some(f);
        }
        self.cache_insert(f).1
    }

    /// Give up every cached field for which `keep` is false, handing each to `spent` (a host
    /// that keeps the fields of several places, a loop start and the playhead, says which).
    pub fn release_fields(&self, keep: impl Fn(i64) -> bool, mut spent: impl FnMut(HifiField)) {
        let mut cache = self.hifi_cache.borrow_mut();
        while let Some(i) = cache.iter().position(|e| !keep(e.field)) {
            if let Some(e) = cache.remove(i) {
                spent(e);
            }
        }
    }

    /// Put `e` in the cache in place of any entry for the same field. When the cache is full
    /// the entry farthest from the samples being processed makes room. Returns the index of
    /// `e` and the entry evicted for it.
    fn cache_insert(&self, e: HifiField) -> (usize, Option<HifiField>) {
        let mut cache = self.hifi_cache.borrow_mut();
        let mut evicted = None;
        if let Some(pos) = cache.iter().position(|x| x.field == e.field) {
            evicted = cache.remove(pos);
        }
        if cache.len() >= self.cache_cap {
            let centre = self.next.map_or(e.field, |k| self.fields.field_of_sample(k));
            let far = cache.iter().enumerate().max_by_key(|(_, x)| (x.field - centre).abs()).map(|(i, _)| i);
            if let Some(i) = far {
                evicted = cache.remove(i);
            }
        }
        cache.push_back(e);
        (cache.len() - 1, evicted)
    }

    /// Read a cached field entry, computing it on miss (or when the right channel is requested
    /// for a mono-cached entry). `f` must not touch `self.hifi_cache`.
    fn with_field<R>(&self, n: i64, need_right: bool, f: impl FnOnce(&HifiField) -> R) -> R {
        {
            let cache = self.hifi_cache.borrow();
            if let Some(e) = cache.iter().find(|e| e.field == n) {
                if !need_right || e.levels[1].is_some() {
                    return f(e);
                }
            }
        }
        let (i, _) = self.cache_insert(self.fields.compute_for(n, need_right));
        f(&self.hifi_cache.borrow()[i])
    }

    fn field_lost(&self, n: i64) -> bool {
        self.with_field(n, false, |e| e.lost)
    }

    /// Hi-Fi carrier level `A` at every sample of `field` for `channel` (even = L, odd = R),
    /// relative to a clean tape with a centred head (1.0).
    pub fn hifi_carrier(&self, field: i64, channel: usize) -> Vec<f32> {
        let parity = channel % 2;
        self.with_field(field, parity == 1, |e| e.levels[parity].as_ref().unwrap().clone())
    }

    /// True when the deck plays the Hi-Fi track on `field`: false when `hifi` is off, or when
    /// any two consecutive fields `m - 1` and `m` in `field - HIFI_RECOVER_FIELDS ..= field` are
    /// lost.
    pub fn plays_hifi(&self, field: i64) -> bool {
        if !self.a.hifi {
            return false;
        }
        let mut prev_lost = self.field_lost(field - HIFI_RECOVER_FIELDS - 1);
        for m in (field - HIFI_RECOVER_FIELDS)..=field {
            let cur_lost = self.field_lost(m);
            if prev_lost && cur_lost {
                return false;
            }
            prev_lost = cur_lost;
        }
        true
    }

    /// Process `interleaved` (frames x channels), whose first frame is absolute sample
    /// `start` of the programme (at the construction rate). Everything stochastic is a
    /// pure function of (seed, absolute sample index), so a processor started at any
    /// `start` reproduces the same tape. Calling `process` again continues the stream.
    /// Returns the same number of samples, delayed by `latency()`.
    pub fn process(&mut self, interleaved: &[f32], start: i64) -> Vec<f32> {
        let mut out = vec![0.0f32; interleaved.len()];
        self.process_into(interleaved, start, &mut out);
        out
    }

    /// As `process`, into `out` (the same length as `interleaved`). Allocates nothing once the
    /// Hi-Fi fields it reads are in the cache (see `offer_field`) and the tape under the
    /// linear head has no more defects than the processor has met before.
    pub fn process_into(&mut self, interleaved: &[f32], start: i64, out: &mut [f32]) {
        assert_eq!(out.len(), interleaved.len(), "output and input lengths differ");
        if !self.a.enabled {
            out.copy_from_slice(interleaved);
            return;
        }
        let ch = self.channels;
        let frames = interleaved.len() / ch;
        out[frames * ch..].iter_mut().for_each(|v| *v = 0.0);
        if self.next != Some(start) {
            self.reset();
        }
        let mut done = 0;
        while done < frames {
            let len = (frames - done).min(CHUNK);
            self.chunk(&interleaved[done * ch..(done + len) * ch], start + done as i64, &mut out[done * ch..(done + len) * ch]);
            done += len;
        }
        self.next = Some(start + frames as i64);
    }

    /// Delay of the transport in samples for samples `n0 .. n0 + len`: the base delay plus
    /// `wow_gain * wow + flutter_gain * flutter`, evaluated on a grid anchored at absolute
    /// sample zero and interpolated linearly.
    fn transport_delay(&self, n0: i64, len: usize, grid: &mut Vec<f64>, out: &mut Vec<f64>) {
        if self.a.wow_gain == 0.0 && self.a.flutter_gain == 0.0 {
            refill(out, len, self.base_delay as f64);
            return;
        }
        let step = self.a.transport_step.max(1) as i64;
        let (g0, g1) = (n0.div_euclid(step), (n0 + len as i64 - 1).div_euclid(step) + 1);
        grid.clear();
        grid.extend((g0..=g1).map(|g| {
            let t = (g * step) as f64 / self.rate;
            self.a.wow_gain * self.mech.wow(t) + self.a.flutter_gain * self.mech.flutter(t)
        }));
        out.clear();
        out.extend((0..len as i64).map(|i| {
            let k = n0 + i;
            let (g, f) = (k.div_euclid(step), k.rem_euclid(step) as f64 / step as f64);
            let j = (g - g0) as usize;
            let d = (grid[j] * (1.0 - f) + grid[j + 1] * f).clamp(-self.max_dev, self.max_dev);
            self.base_delay as f64 + d * self.rate
        }));
    }

    /// Extra loss rate (`alpha`), covered fraction of the track and level factor along the
    /// track of channel `c` for samples `k0 .. k0 + len`, from the defects of the tape under
    /// the head, into `s.alpha`, `s.cover32` and `s.mag`. False (and the fields untouched) when
    /// nothing touches this stretch. A defect is a disc of radius `r` on the tape; at each
    /// instant its lateral chord overlaps the track's band by some fraction of the band width
    /// (as `Tape::paint` does with the head width). Debris lifts the tape by `strength` um with
    /// the envelope `(1 - x^2)^2` along the footprint, but only over that covered fraction; a
    /// void removes the covered fraction of the level. Where several defects overlap, the lift
    /// is the coverage-weighted mean.
    fn defect_fields_into(&self, c: usize, k0: i64, len: usize, s: &mut Scratch) -> bool {
        let tape = &self.fields.tape;
        if tape.p.defects_per_mm2 <= 0.0 {
            return false;
        }
        let (v0, v1) = track_band(c, self.channels);
        let (centre, half) = ((v0 + v1) / 2.0, (v1 - v0) / 2.0);
        let r_max = tape.p.r_max_um;
        let um_per_sample = self.speed * 1e6 / self.rate;
        let u_at = |k: i64| self.pos_um + k as f64 * um_per_sample;
        tape.defects_in_band_into(u_at(k0) - r_max, u_at(k0 + len as i64) + r_max, v0 - r_max, v1 + r_max, &mut s.defects);
        // (covered fraction, coverage-weighted lift in um, level factor)
        let mut touched = false;
        for d in s.defects.iter() {
            let rho = d.v - centre;
            if rho.abs() >= d.r + half {
                continue;
            }
            let ka = (((d.u - d.r - self.pos_um) / um_per_sample).ceil() as i64).max(k0);
            let kb = (((d.u + d.r - self.pos_um) / um_per_sample).floor() as i64).min(k0 + len as i64 - 1);
            for k in ka..=kb {
                if !touched {
                    refill(&mut s.cover, len, 0.0);
                    refill(&mut s.lift, len, 0.0);
                    refill(&mut s.mag, len, 1.0);
                    touched = true;
                }
                let i = (k - k0) as usize;
                let ds = u_at(k) - d.u;
                let hc = (d.r * d.r - ds * ds).max(0.0).sqrt();
                let frac = ((rho + hc).min(half) - (rho - hc).max(-half)).max(0.0) / (2.0 * half);
                match d.kind {
                    Kind::Debris => {
                        let x = ds / d.r;
                        s.cover[i] += frac;
                        s.lift[i] += frac * d.strength * (1.0 - x * x).powi(2);
                    }
                    Kind::Void => s.mag[i] *= (1.0 - d.strength * frac.min(1.0)) as f32,
                }
            }
        }
        if touched {
            s.alpha.clear();
            s.alpha.extend(s.lift.iter().zip(&s.cover).map(|(l, c)| if *c > 0.0 { alpha_of(l / c, self.rate, self.speed) as f32 } else { 0.0 }));
            s.cover32.clear();
            s.cover32.extend(s.cover.iter().map(|c| c.min(1.0) as f32));
        }
        touched
    }

    /// `defect_fields_into` as owned vectors.
    #[cfg(test)]
    fn defect_fields(&self, c: usize, k0: i64, len: usize) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let mut s = Scratch::default();
        self.defect_fields_into(c, k0, len, &mut s).then(|| (s.alpha, s.cover32, s.mag))
    }

    /// Which of `banks` holds the filters for an edge lift of `edge_um`, building them if need
    /// be in a bank other than the one for `keep_um`. `None` for a flat edge: `self.loss`.
    /// A rebuilt bank has only its clean filter; `spacing_loss` builds the rest where dirt is.
    fn edge_bank(&self, banks: &mut [EdgeBank], c: usize, edge_um: f64, keep_um: f64) -> Option<usize> {
        if edge_um <= 0.0 {
            return None;
        }
        if let Some(i) = banks.iter().position(|b| b.edge_um.to_bits() == edge_um.to_bits()) {
            return Some(i);
        }
        let i = banks.iter().position(|b| b.edge_um.to_bits() != keep_um.to_bits()).expect("two banks under a lane");
        banks[i].loss.set_clean_strips(&strip_alphas(self.alpha_static, track_band(c, self.channels), edge_um, self.rate, self.speed));
        banks[i].edge_um = edge_um;
        Some(i)
    }

    /// Spacing loss of channel `c` for the input samples `k0 .. k0 + w.len()`, with `buf` and
    /// `dirt` as `SpacingLoss::apply` takes them. Under a tension lane the edge lift is read on a
    /// grid of instants and the outputs for the two ends of each interval are blended.
    #[allow(clippy::too_many_arguments)]
    fn spacing_loss(&self, banks: &mut [EdgeBank], c: usize, k0: i64, buf: &[f32], dirt: Option<(&[f32], &[f32])>, w: &mut [f32], blend: &mut Vec<f32>) {
        let Some(lane) = &self.tension_lane else {
            banks.first().map_or(&self.loss, |b| &b.loss).apply(buf, dirt, w);
            return;
        };
        let time = |i: usize| (k0 + i as i64) as f64 / self.rate;
        let interval = |i: usize| (time(i) / EDGE_GRID_S).floor();
        let mut a = 0;
        while a < w.len() {
            let g = interval(a);
            let mut b = a + 1;
            while b < w.len() && interval(b) == g {
                b += 1;
            }
            let t_g = g * EDGE_GRID_S;
            let (e0, e1) = (lane.edge_top_um_at(t_g), lane.edge_top_um_at((g + 1.0) * EDGE_GRID_S));
            let i0 = self.edge_bank(banks, c, e0, e1);
            let i1 = self.edge_bank(banks, c, e1, e0);
            let part = dirt.map(|(e, cover)| (&e[a..b], &cover[a..b]));
            if part.is_some_and(|(e, cover)| e.iter().zip(cover).any(|(&e, &cover)| SpacingLoss::is_dirty(e, cover))) {
                for i in [i0, i1].into_iter().flatten() {
                    banks[i].loss.build_dirt_nodes();
                }
            }
            i0.map_or(&self.loss, |i| &banks[i].loss).apply(&buf[a..], part, &mut w[a..b]);
            if i1 != i0 {
                refill(blend, b - a, 0.0);
                i1.map_or(&self.loss, |i| &banks[i].loss).apply(&buf[a..], part, blend);
                for (j, (o, next)) in w[a..b].iter_mut().zip(blend.iter()).enumerate() {
                    let f = ((time(a + j) - t_g) / EDGE_GRID_S) as f32;
                    *o = (1.0 - f) * *o + f * next;
                }
            }
            a = b;
        }
    }

    fn chunk(&mut self, x: &[f32], n0: i64, out: &mut [f32]) {
        let ch = self.channels;
        let len = out.len() / ch;
        let mut s = std::mem::take(&mut self.scratch);
        self.transport_delay(n0, len, &mut s.grid, &mut s.delays);
        refill(&mut s.hum, len, 0.0);
        self.hum.fill(n0, &mut s.hum);
        // The outside world, the same for every channel: what enters at the head and is shaped
        // by the equaliser like the hiss, what enters after the filters like the hum, and how
        // much a magnet at the heads weakens the signal from the tape. The gain is constant
        // once the magnet has arrived; during its approach it is taken at every sample, so it
        // does not depend on where the stream is split.
        refill(&mut s.pre_eq, len, 0.0);
        refill(&mut s.post_eq, len, 0.0);
        refill(&mut s.gain, len, 1.0);
        if self.itf.audio_on() {
            audio_add(&self.itf, n0, self.rate, &mut s.pre_eq, &mut s.post_eq);
            if self.itf.head_magnet_on() {
                let t0 = n0 as f64 / self.rate;
                if self.itf.approach_s <= 0.0 || t0 >= self.itf.approach_s {
                    refill(&mut s.gain, len, audio_gain(&self.itf, t0));
                } else {
                    for (i, g) in s.gain.iter_mut().enumerate() {
                        *g = audio_gain(&self.itf, (n0 + i as i64) as f64 / self.rate);
                    }
                }
            }
        }
        let hifi = self.a.hifi;
        let a_th = self.fields.threshold;
        if hifi {
            refill(&mut s.g_xfade, len, 0.0);
            refill(&mut s.hifi_playing, len, false);
            refill(&mut s.car_l, len, 1.0);
            if ch >= 2 {
                refill(&mut s.car_r, len, 1.0);
            }
            let xfade_samples = HIFI_XFADE_S * self.rate;
            let mut pos = 0;
            while pos < len {
                let k = n0 + pos as i64;
                let n = self.fields.field_of_sample(k);
                let cur = self.plays_hifi(n);
                let prev = self.plays_hifi(n - 1);
                let (k0, k1) = self.fields.field_bounds(n);
                let take = ((k1 - k) as usize).min(len - pos);
                let j0 = (k - k0) as usize;
                let (car_l, car_r) = (&mut s.car_l, &mut s.car_r);
                self.with_field(n, ch >= 2, |e| {
                    let l = e.levels[0].as_ref().unwrap();
                    car_l[pos..pos + take].copy_from_slice(&l[j0..j0 + take]);
                    if ch >= 2 {
                        let r = e.levels[1].as_ref().unwrap();
                        car_r[pos..pos + take].copy_from_slice(&r[j0..j0 + take]);
                    }
                });
                for m in 0..take {
                    let km = k + m as i64;
                    s.hifi_playing[pos + m] = cur;
                    s.g_xfade[pos + m] = if cur == prev {
                        if cur { 1.0 } else { 0.0 }
                    } else {
                        let ramp = ((km - k0) as f64 / xfade_samples).clamp(0.0, 1.0);
                        if cur { ramp } else { 1.0 - ramp }
                    };
                }
                pos += take;
            }
        }
        let mut chans = std::mem::take(&mut self.chan);
        let (drive, bias) = (self.a.sat_drive.max(1e-3), self.bias);
        refill(&mut s.rec, len, 0.0);
        refill(&mut s.z, len, 0.0);
        refill(&mut s.w, len, 0.0);
        refill(&mut s.hiss, len, 0.0);
        if hifi {
            refill(&mut s.rec_hifi, len, 0.0);
            refill(&mut s.z_hifi, len, 0.0);
        }
        for (c, st) in chans.iter_mut().enumerate() {
            // 1. record: level control and tape saturation for the linear track; the Hi-Fi
            //    carrier is frequency modulated and recorded at constant amplitude
            for i in 0..len {
                let v = x[i * ch + c];
                let v = if v.is_finite() { v as f64 } else { 0.0 };
                s.rec[i] = saturate(st.alc.tick(v), drive, bias) as f32;
                if hifi {
                    s.rec_hifi[i] = v as f32;
                }
            }
            // 2. the capstan's speed error: a variable delay, shared by all channels
            let h = st.hist_rec.len();
            s.buf_rec.clear();
            s.buf_rec.extend_from_slice(&st.hist_rec);
            s.buf_rec.extend_from_slice(&s.rec);
            for i in 0..len {
                s.z[i] = read_delayed(&s.buf_rec, h + i, s.delays[i]);
            }
            st.hist_rec.copy_from_slice(&s.buf_rec[len..]);

            if hifi {
                s.buf_rec_hifi.clear();
                s.buf_rec_hifi.extend_from_slice(&st.hifi_hist_rec);
                s.buf_rec_hifi.extend_from_slice(&s.rec_hifi);
                for i in 0..len {
                    let d_dev = s.delays[i] - self.base_delay as f64;
                    let d = self.base_delay as f64 + d_dev * HIFI_DELAY_SHARE;
                    s.z_hifi[i] = read_delayed(&s.buf_rec_hifi, h + i, d);
                }
                st.hifi_hist_rec.copy_from_slice(&s.buf_rec_hifi[len..]);
            }

            // 3. spacing loss (with the edge lift) and dropouts, centred on the sample `half` back. The Hi-Fi
            //    carriers are on the helical tracks, so the audio band's defects and the audio
            //    head's spacing do not touch them; they only keep the same delay.
            s.buf.clear();
            s.buf.extend_from_slice(&st.hist_z);
            s.buf.extend_from_slice(&s.z);
            let half = self.loss.half;
            let dirty = self.defect_fields_into(c, n0 - half as i64, len, &mut s);
            let dirt = if dirty { Some((&s.alpha[..], &s.cover32[..])) } else { None };
            self.spacing_loss(&mut st.edge, c, n0 - half as i64, &s.buf, dirt, &mut s.w, &mut s.blend);
            if dirty {
                s.w.iter_mut().zip(&s.mag).for_each(|(a, m)| *a *= m);
            }
            let keep = s.buf.len() - 2 * half;
            st.hist_z.copy_from_slice(&s.buf[keep..]);

            if hifi {
                s.buf_hifi.clear();
                s.buf_hifi.extend_from_slice(&st.hifi_hist_z);
                s.buf_hifi.extend_from_slice(&s.z_hifi);
                st.hifi_hist_z.copy_from_slice(&s.buf_hifi[keep..]);
            }

            // 4. head response and playback equaliser; the hiss and the pick-up at the head enter
            //    before the equaliser, the hum and what enters after the filters follow it
            st.noise.fill(n0, &mut s.hiss);
            if hifi {
                let car = if c % 2 == 0 { &s.car_l } else { &s.car_r };
                // The audio head and its preamplifier are not in the Hi-Fi path: no `pre_eq`.
                for i in 0..len {
                    let sv = st.hp.tick(s.w[i] as f64 * s.gain[i]) + st.shelf.tick(s.hiss[i] as f64 * self.sigma + s.pre_eq[i]);
                    let y_lin = (st.lp.tick(sv) + s.hum[i] + s.post_eq[i]).clamp(-1.0, 1.0);

                    let k = n0 + i as i64;
                    let phase = (k as f64).rem_euclid(self.fields.field_period);
                    let buzz = (-(phase / (HEAD_SWITCH_DECAY_S * self.rate))).exp() * self.a.head_switch_buzz;
                    let a = car[i];
                    let hifi_hiss = s.hiss[i] as f64 * self.hifi_noise / (a.max(a_th)) as f64;
                    let field_plays_hifi = s.hifi_playing[i];
                    let y_hifi = if a < a_th && field_plays_hifi {
                        st.hifi_hold
                    } else {
                        let sig = s.buf_hifi[half + i] as f64 * s.gain[i];
                        let y = (sig + hifi_hiss + s.hum[i] * HIFI_HUM_SHARE + s.post_eq[i] + buzz).clamp(-1.0, 1.0);
                        st.hifi_hold = y;
                        y
                    };

                    let g = s.g_xfade[i];
                    let y = if g == 1.0 {
                        y_hifi
                    } else if g == 0.0 {
                        y_lin
                    } else {
                        g * y_hifi + (1.0 - g) * y_lin
                    };
                    out[i * ch + c] = y.clamp(-1.0, 1.0) as f32;
                }
            } else {
                for i in 0..len {
                    let sv = st.hp.tick(s.w[i] as f64 * s.gain[i]) + st.shelf.tick(s.hiss[i] as f64 * self.sigma + s.pre_eq[i]);
                    let y = st.lp.tick(sv) + s.hum[i] + s.post_eq[i];
                    out[i * ch + c] = y.clamp(-1.0, 1.0) as f32;
                }
            }
        }
        self.chan = chans;
        self.scratch = s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::condition::Condition;
    use crate::tape_audio::{dot, spacing_taps};

    fn params(preset: &str, seed: u64) -> Params {
        Condition::preset(preset).unwrap().to_params(seed)
    }

    fn db(r: f64) -> f64 {
        20.0 * r.max(1e-12).log10()
    }

    /// Gain (dB) of an FIR at frequency `f` for sample rate `fs`.
    fn fir_gain_db(h: &[f32], f: f64, fs: f64) -> f64 {
        let w = 2.0 * PI * f / fs;
        let (mut re, mut im) = (0.0, 0.0);
        for (n, v) in h.iter().enumerate() {
            re += *v as f64 * (w * n as f64).cos();
            im -= *v as f64 * (w * n as f64).sin();
        }
        db((re * re + im * im).sqrt())
    }

    #[test]
    fn the_delay_line_delays_a_tone_by_the_requested_fraction() {
        let fs = 48_000.0;
        let f = 1000.0;
        let x: Vec<f32> = (0..400).map(|n| (2.0 * PI * f * n as f64 / fs).sin() as f32).collect();
        for delay in [4.0, 4.25, 4.5, 7.9] {
            for n in 100..200 {
                let want = (2.0 * PI * f * (n as f64 - delay) / fs).sin();
                let got = read_delayed(&x, n, delay) as f64;
                assert!((want - got).abs() < 2e-3, "delay {delay} at {n}: {got} vs {want}");
            }
        }
        // a whole-sample delay is exact
        assert_eq!(read_delayed(&x, 150, 5.0), x[145]);
    }

    #[test]
    fn the_spacing_filter_follows_the_exponential_loss() {
        let fs = 48_000.0;
        for alpha in [0.1, 0.4, 1.0, 2.0] {
            let h = spacing_taps(alpha, FIR_HALF);
            assert_eq!(h.len(), 2 * FIR_HALF + 1);
            assert!((h.iter().sum::<f32>() - 1.0).abs() < 1e-5, "unit gain at DC");
            assert!(h.iter().zip(h.iter().rev()).all(|(a, b)| (a - b).abs() < 1e-7), "symmetric: no phase distortion");
            for f in [2000.0, 5000.0, 9000.0] {
                let want = -alpha * 2.0 * PI * f / fs * 20.0 / std::f64::consts::LN_10;
                let got = fir_gain_db(&h, f, fs) - fir_gain_db(&h, 0.0, fs);
                // the filter is a short approximation of a Lorentzian (its tail is cut, which
                // matters for the deepest losses): stay within 1.5 dB or a tenth of the loss
                assert!((got - want).abs() < 1.5f64.max(want.abs() * 0.1), "alpha {alpha} at {f} Hz: {got:.2} vs {want:.2} dB");
            }
        }
        assert_eq!(spacing_taps(0.0, 4), vec![0., 0., 0., 0., 1., 0., 0., 0., 0.]);
    }

    #[test]
    fn the_strip_filters_follow_the_width_average_of_the_edge_loss() {
        let (fs, speed) = (48_000.0, params("pristine", 1).speed.tape_speed_m_s());
        let alpha_static = alpha_of(0.1, fs, speed);
        for band in [track_band(0, 1), track_band(0, 2), track_band(1, 2)] {
            for edge in [0.2, 0.5, 1.0, 1.4] {
                let bank = SpacingLoss::with_strips(&strip_alphas(alpha_static, band, edge, fs, speed), FIR_HALF, 1.0);
                // the filter's impulse response
                let mut impulse = vec![0.0f32; 4 * FIR_HALF + 1];
                impulse[2 * FIR_HALF] = 1.0;
                let mut h = vec![0.0f32; 2 * FIR_HALF + 1];
                bank.apply(&impulse, None, &mut h);
                for step in 0..=16 {
                    let f = 0.4 * fs * step as f64 / 16.0;
                    let w = 2.0 * PI * f / fs;
                    let points = 4000;
                    let sum: f64 = (0..points)
                        .map(|j| {
                            let y = band.0 + (j as f64 + 0.5) * (band.1 - band.0) / points as f64;
                            (-(alpha_static + alpha_of(edge_lift_um(edge, y), fs, speed)) * w).exp()
                        })
                        .sum();
                    let (got, want) = (fir_gain_db(&h, f, fs), db(sum / points as f64));
                    assert!((got - want).abs() < 1.5, "band {band:?}, edge {edge} um at {f} Hz: {got:.2} vs {want:.2} dB");
                }
            }
        }
    }

    #[test]
    fn the_loss_bank_is_exact_without_dirt_and_a_blend_with_it() {
        let alpha0 = 0.05;
        let bank = SpacingLoss::new(alpha0, FIR_HALF, 1.0);
        let x: Vec<f32> = (0..300).map(|n| ((n * 37 % 11) as f32 - 5.0) * 0.1).collect();
        let len = x.len() - 2 * FIR_HALF;
        let (mut clean, mut zero) = (vec![0.0; len], vec![0.0; len]);
        bank.apply(&x, None, &mut clean);
        bank.apply(&x, Some((&vec![0.0; len], &vec![1.0; len])), &mut zero);
        assert_eq!(clean, zero, "no extra loss means the static filter, bit for bit");
        let direct = spacing_taps(alpha0, FIR_HALF);
        assert_eq!(clean[10], dot(&direct, &x[10..10 + 2 * FIR_HALF + 1]));
        // more loss, less high-frequency energy
        let hf: Vec<f32> = (0..300).map(|n| if n % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let (mut a, mut b) = (vec![0.0; len], vec![0.0; len]);
        bank.apply(&hf, None, &mut a);
        bank.apply(&hf, Some((&vec![0.5; len], &vec![1.0; len])), &mut b);
        assert!(b[50].abs() < 0.3 * a[50].abs().max(1e-9) || b[50].abs() < 0.02, "{} vs {}", b[50], a[50]);
        // the blend between two nodes lies between them
        let mut m = vec![0.0; len];
        bank.apply(&hf, Some((&vec![0.09; len], &vec![1.0; len])), &mut m);
        let (mut n1, mut n2) = (vec![0.0; len], vec![0.0; len]);
        bank.apply(&hf, Some((&vec![0.064; len], &vec![1.0; len])), &mut n1);
        bank.apply(&hf, Some((&vec![0.1024; len], &vec![1.0; len])), &mut n2);
        assert!(m[50].abs() <= n1[50].abs() + 1e-6 && m[50].abs() >= n2[50].abs() - 1e-6);
        // half the track covered: the mean of the clean and the lossy amplitude
        let mut half = vec![0.0; len];
        bank.apply(&hf, Some((&vec![0.5; len], &vec![0.5; len])), &mut half);
        assert!((half[50] - 0.5 * (a[50] + b[50])).abs() < 1e-6);
    }

    #[test]
    fn the_noise_depends_on_absolute_position_only() {
        let mut a = NoiseGen::new(3, STREAM_HISS);
        let mut whole = vec![0.0; 5000];
        a.fill(-1500, &mut whole);
        let mut b = NoiseGen::new(3, STREAM_HISS);
        let mut parts = vec![0.0; 5000];
        b.fill(-1500, &mut parts[..777]);
        b.fill(-1500 + 777, &mut parts[777..]);
        assert_eq!(whole, parts, "a split of the request does not change the noise");
        let mut c = NoiseGen::new(3, STREAM_HISS);
        let mut late = vec![0.0; 1000];
        c.fill(2000, &mut late);
        assert_eq!(&whole[3500..4500], &late[..], "nor does where the generator started");
        let mean = whole.iter().sum::<f32>() / 5000.0;
        let var = whole.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 5000.0;
        assert!(mean.abs() < 0.06 && (var - 1.0).abs() < 0.08, "unit Gaussian: {mean} {var}");
        let mut other = NoiseGen::new(3, STREAM_HISS + 1);
        let mut o = vec![0.0; 5000];
        other.fill(-1500, &mut o);
        let corr = whole.iter().zip(&o).map(|(x, y)| x * y).sum::<f32>() / 5000.0;
        assert!(corr.abs() < 0.06, "channels have their own hiss: {corr}");
    }

    #[test]
    fn the_level_control_passes_small_signals_untouched() {
        let a = AudioParams::default();
        let mut alc = Alc::new(a.alc_threshold, a.alc_ratio, a.alc_attack_ms, a.alc_release_ms, 48_000.0);
        for n in 0..1000 {
            let x = 0.4 * (n as f64 * 0.1).sin();
            assert_eq!(alc.tick(x), x);
        }
        let mut loud = 0.0f64;
        for n in 0..48_000 {
            let y = alc.tick(1.5 * (n as f64 * 0.05).sin()).abs();
            if n > 40_000 {
                loud = loud.max(y);
            }
        }
        assert!(loud < 1.0, "a loud signal is compressed: {loud}");
    }

    #[test]
    fn hum_follows_the_supply_and_is_continuous_across_calls() {
        let mut p = params("dry-caps", 1);
        p.deck.supply.mains_hz = 60.0;
        let hum = Hum::new(&p, 48_000.0);
        let mut whole = vec![0.0; 4000];
        hum.fill(10_000, &mut whole);
        let mut a = vec![0.0; 1500];
        let mut b = vec![0.0; 2500];
        hum.fill(10_000, &mut a);
        hum.fill(11_500, &mut b);
        for (x, y) in whole.iter().zip(a.iter().chain(b.iter())) {
            assert!((x - y).abs() < 1e-9);
        }
        let peak = whole.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(peak > 0.5 * p.deck.supply.hum_ire * p.audio.hum_per_ire && peak < 3.0 * p.deck.supply.hum_ire * p.audio.hum_per_ire);
        p.deck.supply.hum_ire = 0.0;
        assert!(Hum::new(&p, 48_000.0).lines.is_empty());
    }

    #[test]
    fn stereo_tracks_see_different_defects_and_a_clean_tape_sees_none() {
        let mut p = params("worn", 3);
        p.tape.defects_per_mm2 = 20.0;
        let ap = AudioProcessor::new(&p, 48_000.0, 2);
        let (l, r) = (ap.defect_fields(0, 0, 96_000), ap.defect_fields(1, 0, 96_000));
        let (l, r) = (l.expect("defects on the left track").0, r.expect("defects on the right track").0);
        assert_ne!(l, r);
        assert!(l.iter().all(|a| *a >= 0.0));
        p.tape.defects_per_mm2 = 0.0;
        assert!(AudioProcessor::new(&p, 48_000.0, 2).defect_fields(0, 0, 96_000).is_none());
    }

    #[test]
    fn the_hifi_lock_follows_the_track_pitch_of_the_recording_speed() {
        use super::super::format::TapeSpeed;
        let mut p = params("pristine", 1);
        p.audio.hifi = true;
        p.tracking = TrackingParams::default();
        for speed in TapeSpeed::ALL {
            p.speed = speed;
            let limit = p.audio.hifi_tracking_threshold_um * speed.track_pitch_um() / TRACK_PITCH_UM;
            p.tracking.offset_um = 0.9 * limit;
            assert!(AudioProcessor::new(&p, 48_000.0, 1).plays_hifi(0), "{speed:?}: inside the track");
            p.tracking.offset_um = -1.1 * limit;
            assert!(!AudioProcessor::new(&p, 48_000.0, 1).plays_hifi(0), "{speed:?}: on the neighbouring track");
            p.audio.hifi = false;
            p.tracking.offset_um = 0.0;
            assert!(!AudioProcessor::new(&p, 48_000.0, 1).plays_hifi(0), "{speed:?}: Hi-Fi is off");
            p.audio.hifi = true;
        }
    }

    #[test]
    fn a_worn_tape_keeps_its_hifi_sound_a_bad_one_drops_in_and_out_and_a_ruined_one_loses_it() {
        // the sign of the stretch slope is drawn from the seed, so try a few; the share of fields
        // on Hi-Fi over 10 s, at least and at most. A bad tape may lose Hi-Fi for a whole 10 s on
        // one seed, but over all of them it still plays it on some fields.
        let mut bad_total = 0.0;
        for seed in 1..9 {
            for (preset, lo, hi) in [("worn", 0.99, 1.0), ("bad", 0.0, 0.5), ("ruined", 0.0, 0.1)] {
                let mut p = params(preset, seed);
                p.audio.hifi = true;
                let a = AudioProcessor::new(&p, 48_000.0, 1);
                let f = (0..600).filter(|n| a.plays_hifi(*n)).count() as f64 / 600.0;
                assert!(f >= lo && f <= hi, "{preset}, seed {seed}: Hi-Fi on {f:.3} of the fields");
                if preset == "bad" {
                    bad_total += f / 8.0;
                }
            }
        }
        assert!(bad_total > 0.01, "a bad tape should still play Hi-Fi on some fields: {bad_total:.3}");
    }

    #[test]
    fn the_latency_is_the_delay_of_an_impulse_on_a_steady_deck() {
        let mut p = params("pristine", 1);
        p.audio.wow_gain = 0.0;
        p.audio.flutter_gain = 0.0;
        p.tape.defects_per_mm2 = 0.0;
        p.audio.hiss_head = 0.0;
        p.audio.hiss_tape = 0.0;
        p.deck.supply.hum_ire = 0.0;
        let mut ap = AudioProcessor::new(&p, 48_000.0, 1);
        let mut x = vec![0.0f32; 2000];
        x[100] = 0.2;
        let y = ap.process(&x, 0);
        let peak = y.iter().enumerate().fold((0, 0.0f32), |m, (i, v)| if v.abs() > m.1 { (i, v.abs()) } else { m });
        let lat = ap.latency();
        // the equaliser adds a little group delay on top
        assert!(peak.0 >= 100 + lat && peak.0 < 100 + lat + 40, "peak at {} for latency {lat}", peak.0);
    }
}

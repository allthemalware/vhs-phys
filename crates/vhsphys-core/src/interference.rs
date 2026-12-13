//! Physics of the outside world: what a phone, a radio transmitter, the mains, a dimmer and a
//! magnet do to the signals of a VHS deck and its TV. The full derivations, the coupling
//! estimates and their provenance are in `docs/INTERFERENCE.md`.
//!
//! The structure is always the same: a *source* has a field at the equipment (closed-form
//! physics: free-space fields, dipole fields, mains waveforms), a *coupling* turns the field into
//! a voltage at a node of the circuit (loop pickup, square-law rectification, induction), and
//! the voltage is added at that node, where the existing signal chain (FM discriminator, sync
//! slicer, clamp, colour decoder, audio filters) reacts to it as it would in a real set.
//!
//! Names, signatures and the semantics written here are fixed; `tests/interference_physics.rs` and
//! `tests/interference_signal.rs` pin the behaviour.

use super::consts::{FS_RF, OS, SYNC_IRE, WHITE_IRE};
use crate::interference_params::*;
use crate::rng::hash3;
use std::f64::consts::PI;

const TAU: f64 = 2.0 * PI;

pub const MU0: f64 = 4.0e-7 * PI;
pub const C_LIGHT: f64 = 299_792_458.0;
pub const E_CHARGE: f64 = 1.602_176_634e-19;
pub const M_ELECTRON: f64 = 9.109_383_701_5e-31;

/// GSM TDMA frame (120/26 ms = 4.615 ms, 216.7 Hz), slot (15/26 ms = 577 us) and the raised-cosine
/// ramp of a burst (the power/time template of the standard allows 28 us).
pub const GSM_FRAME_S: f64 = 120.0e-3 / 26.0;
pub const GSM_SLOT_S: f64 = 15.0e-3 / 26.0;
pub const GSM_RAMP_S: f64 = 28.0e-6;
/// LTE subframe, the probability that one carries an uplink transmission, and its ramp.
pub const LTE_SUBFRAME_S: f64 = 1.0e-3;
pub const LTE_ON_PROBABILITY: f64 = 0.3;
pub const LTE_RAMP_S: f64 = 10.0e-6;
/// 1 V peak to peak of composite video, sync tip to peak white, is `WHITE_IRE - SYNC_IRE` units
/// (140 IRE in the 525-line format).
pub const VOLTS_PER_IRE: f64 = 1.0 / (WHITE_IRE - SYNC_IRE) as f64;
/// The mains waveform is a fundamental with a 3rd and 5th harmonic (a rectifier-loaded line).
pub const MAINS_H3: f64 = 0.2;
pub const MAINS_H5: f64 = 0.1;

/// Hash streams of this module (see `rng::hash3`): programme phases, LTE scheduling, the carrier phase.
const STREAM_PROGRAM: u64 = 81;
const STREAM_LTE: u64 = 82;
const STREAM_CARRIER: u64 = 83;

/// The synthetic programme: partial `k` sits at `PROGRAM_BASE_HZ * PROGRAM_RATIO^k` (a spread over the speech band)
/// and its amplitude falls as `f^PROGRAM_SLOPE` (a speech-like spectral tilt).
const PROGRAM_PARTIALS: usize = 10;
const PROGRAM_BASE_HZ: f64 = 180.0;
const PROGRAM_RATIO: f64 = 1.35;
const PROGRAM_SLOPE: f64 = -0.5;

/// The head amplifier and the sampler cannot carry a radio signal above this share of the RF sample rate
/// (the anti-alias margin below Nyquist).
const RF_PICKUP_LIMIT: f64 = 0.45;

/// A dimmer's ring is gone (e^-10) after this many time constants; later events are not summed.
const DIMMER_WINDOW_TAUS: f64 = 10.0;

/// Finding the time at which the mains' angle reaches a value (`angle_time_s`): how many times the bracket may double outwards,
/// how many refinements are allowed, and how close the angle must come (relative to its own size, a few rounding errors of it).
const ANGLE_BRACKET_STEPS: usize = 64;
const ANGLE_ITERATIONS: usize = 100;
const ANGLE_TOLERANCE: f64 = 4.0 * f64::EPSILON;

/// The tones of the radio are evaluated by rotating phasors, set again from the absolute sample index at every multiple of this
/// many RF samples. Each rotation rounds by a few 1e-16, so within a block a phasor stays within about 1e-12 of its amplitude
/// of the exact value (closer than the direct formula itself gets once its argument is large), and because the anchors are
/// fixed in the global index a buffer split anywhere gives the same values.
const PHASOR_BLOCK: i64 = 1024;

/// One partial of the programme: frequency (Hz), amplitude, phase (rad).
type Partial = (f64, f64, f64);

/// A deterministic number in `[0, 1)` from three integers: the top 53 bits of `hash3`, so it is exact in an `f64`.
pub fn hash_unit(a: u64, b: u64, c: u64) -> f64 {
    (hash3(a, b, c) >> 11) as f64 / (1u64 << 53) as f64
}

/// The sine-shaped rise from 0 to 1 over `ramp_s` of a switched carrier (a raised cosine keeps the spectrum of the
/// burst narrow); 1 once `x_s >= ramp_s`.
fn raised_cosine(x_s: f64, ramp_s: f64) -> f64 {
    if x_s >= ramp_s {
        1.0
    } else {
        0.5 * (1.0 - (PI * x_s / ramp_s).cos())
    }
}

/// Envelope of one transmission of length `len_s` seen `u_s` after its start, ramped at both ends.
fn burst_envelope(u_s: f64, len_s: f64) -> f64 {
    if !(0.0..len_s).contains(&u_s) {
        return 0.0;
    }
    raised_cosine(u_s, GSM_RAMP_S) * raised_cosine(len_s - u_s, GSM_RAMP_S)
}

// ------------------------------------------------------------------------- time and distance

/// How far a moving source still is from its final distance, as a factor of that distance:
/// 1 when `approach_s <= 0` or once `t_s >= approach_s`, else `1 + 3 (1 - t/approach_s)` (four times
/// as far at t = 0, closing in linearly).
pub fn approach_scale(approach_s: f64, t_s: f64) -> f64 {
    if approach_s <= 0.0 || t_s >= approach_s {
        1.0
    } else {
        1.0 + 3.0 * (1.0 - t_s / approach_s)
    }
}

// ------------------------------------------------------------------------------ the phone

/// Peak field of a transmitter at distance `distance_m`, V/m: `sqrt(30 P G) / d` times the
/// broadside near-field factor of a short dipole, `sqrt(1 - 1/(kd)^2 + 1/(kd)^4)` with `k = 2 pi f / c`.
pub fn phone_field_vpm(power_w: f64, gain: f64, distance_m: f64, freq_hz: f64) -> f64 {
    let kd = 2.0 * PI * freq_hz / C_LIGHT * distance_m;
    let kd2 = kd * kd;
    let near_field = (1.0 - 1.0 / kd2 + 1.0 / (kd2 * kd2)).sqrt();
    (30.0 * power_w * gain).sqrt() / distance_m * near_field
}

/// The field inside the case: `e * 10^(-shielding_db / 20)`.
pub fn shielded_vpm(e_vpm: f64, shielding_db: f64) -> f64 {
    e_vpm * 10f64.powf(-shielding_db / 20.0)
}

/// Power envelope (0..1) of the phone's transmissions at time `t_s`. `Off` is 0.
///
/// * `Gsm`: periodic with `GSM_FRAME_S`; the burst occupies `[0, GSM_SLOT_S)` of each frame with
///   raised-cosine ramps of `GSM_RAMP_S` inside both ends of the slot.
/// * `Gprs`: the same with two adjacent slots, `[0, 2 GSM_SLOT_S)`.
/// * `Lte`: subframe `s = floor(t / LTE_SUBFRAME_S)` is on when a hash of `(seed, s)` is below
///   `LTE_ON_PROBABILITY`; ramps of `LTE_RAMP_S` where a subframe borders an off one.
pub fn phone_envelope(mode: PhoneMode, t_s: f64, seed: u64) -> f64 {
    match mode {
        PhoneMode::Off => 0.0,
        PhoneMode::Gsm => burst_envelope(t_s.rem_euclid(GSM_FRAME_S), GSM_SLOT_S),
        PhoneMode::Gprs => burst_envelope(t_s.rem_euclid(GSM_FRAME_S), 2.0 * GSM_SLOT_S),
        PhoneMode::Lte => lte_envelope(t_s, seed),
    }
}

/// Mean of `phone_envelope` over a long time (what AC coupling removes): GSM
/// `(GSM_SLOT_S - GSM_RAMP_S) / GSM_FRAME_S`, GPRS `(2 GSM_SLOT_S - GSM_RAMP_S) / GSM_FRAME_S`,
/// LTE `LTE_ON_PROBABILITY (1 - LTE_RAMP_S / LTE_SUBFRAME_S)`, Off 0.
pub fn phone_mean_envelope(mode: PhoneMode) -> f64 {
    match mode {
        PhoneMode::Off => 0.0,
        PhoneMode::Gsm => (GSM_SLOT_S - GSM_RAMP_S) / GSM_FRAME_S,
        PhoneMode::Gprs => (2.0 * GSM_SLOT_S - GSM_RAMP_S) / GSM_FRAME_S,
        PhoneMode::Lte => LTE_ON_PROBABILITY * (1.0 - LTE_RAMP_S / LTE_SUBFRAME_S),
    }
}

/// Whether the scheduler gave subframe `s` to the phone.
fn lte_subframe_on(seed: u64, s: i64) -> bool {
    hash_unit(seed, STREAM_LTE, s as u64) < LTE_ON_PROBABILITY
}

/// A subframe is ramped only at an edge that borders a silent one: two sent subframes in a row are one continuous burst.
fn lte_envelope(t_s: f64, seed: u64) -> f64 {
    let s = (t_s / LTE_SUBFRAME_S).floor();
    let index = s as i64;
    if !lte_subframe_on(seed, index) {
        return 0.0;
    }
    let u = t_s - s * LTE_SUBFRAME_S;
    let rise = if u < LTE_RAMP_S && !lte_subframe_on(seed, index - 1) { raised_cosine(u, LTE_RAMP_S) } else { 1.0 };
    let left = LTE_SUBFRAME_S - u;
    let fall = if left < LTE_RAMP_S && !lte_subframe_on(seed, index + 1) { raised_cosine(left, LTE_RAMP_S) } else { 1.0 };
    rise * fall
}

// ------------------------------------------------------------------------------ the radio

/// Partials `(frequency_hz, amplitude, phase_rad)` of the synthetic programme (a stand-in for
/// speech or music, stationary and deterministic in `seed`): 10 partials at `180 * 1.35^k` Hz,
/// amplitudes proportional to `(f/180)^-0.5` scaled so that they sum to 1, phases from a hash of
/// `(seed, k)`.
pub fn program_partials(seed: u64) -> Vec<(f64, f64, f64)> {
    partials(seed).to_vec()
}

/// `sum amp_k sin(2 pi f_k t + phase_k)`: between -1 and 1, zero mean.
pub fn program(t_s: f64, seed: u64) -> f64 {
    sum_sines(&partials(seed), t_s)
}

/// Envelope of the received carrier: `Am` = `1 + depth * program`, `Cw` = 1, others 0.
pub fn radio_envelope(m: RadioMod, depth: f64, t_s: f64, seed: u64) -> f64 {
    match m {
        RadioMod::Am => 1.0 + depth * program(t_s, seed),
        RadioMod::Cw => 1.0,
        RadioMod::Off | RadioMod::Ssb => 0.0,
    }
}

/// Amplitude of the carrier induced in the head leads relative to the nominal head signal:
/// `E_eff * (2 pi f / c) * loop_area * |H(f)| / head_signal_v`, with `E_eff` the shielded field and
/// `|H| = 1 / sqrt(1 + (f / preamp_lpf_hz)^4)`.
pub fn radio_carrier_ratio(r: &RadioParams, shielding_db: f64, c: &Coupling) -> f64 {
    carrier_ratio(r.field_vpm, r.freq_hz, shielding_db, c)
}

/// `radio_carrier_ratio` for a field and a carrier frequency other than the knob's: the ones the lanes give at the time. The
/// frequency enters twice, in the loop's pickup (proportional to it) and in the roll-off of the head amplifier.
fn carrier_ratio(field_vpm: f64, freq_hz: f64, shielding_db: f64, c: &Coupling) -> f64 {
    let e_eff = shielded_vpm(field_vpm, shielding_db);
    let preamp = 1.0 / (1.0 + (freq_hz / c.preamp_lpf_hz).powi(4)).sqrt();
    e_eff * (TAU * freq_hz / C_LIGHT) * c.rf_loop_area_m2 * preamp / c.head_signal_v
}

/// The partials of the programme. The amplitudes are a geometric series, normalised to sum to 1 so the programme never exceeds 1.
fn partials(seed: u64) -> [Partial; PROGRAM_PARTIALS] {
    let step = PROGRAM_RATIO.powf(PROGRAM_SLOPE);
    let mut raw = [0.0; PROGRAM_PARTIALS];
    let mut amp = 1.0;
    for a in raw.iter_mut() {
        *a = amp;
        amp *= step;
    }
    let total: f64 = raw.iter().sum();
    let mut out = [(0.0, 0.0, 0.0); PROGRAM_PARTIALS];
    for (k, (slot, a)) in out.iter_mut().zip(raw).enumerate() {
        let phase = TAU * hash_unit(seed, STREAM_PROGRAM, k as u64);
        *slot = (PROGRAM_BASE_HZ * PROGRAM_RATIO.powi(k as i32), a / total, phase);
    }
    out
}

fn sum_sines(parts: &[Partial], t_s: f64) -> f64 {
    parts.iter().map(|&(f, a, phi)| a * (TAU * f * t_s + phi).sin()).sum()
}

// -------------------------------------------------------------------------------- the mains

/// The mains as a unit-rms waveform: `(sin th + MAINS_H3 sin 3 th + MAINS_H5 sin 5 th) / sqrt((1 + H3^2 + H5^2) / 2)`
/// with `th = 2 pi f t + phase`.
pub fn mains_waveform(t_s: f64, freq_hz: f64, phase: f64) -> f64 {
    mains_waveform_at_angle(TAU * freq_hz * t_s + phase)
}

/// `mains_waveform` at the phase angle `th` itself, rad. A mains frequency that moves has no `2 pi f t`: its angle is the
/// integral of the frequency, which `InterferenceParams::mains_angle_at` gives.
pub fn mains_waveform_at_angle(th: f64) -> f64 {
    let s = th.sin();
    // the harmonics from the fundamental by the multiple-angle identities (exact): one transcendental call instead of three
    let s3 = s * s * s;
    let sin3 = 3.0 * s - 4.0 * s3;
    let sin5 = 5.0 * s - 20.0 * s3 + 16.0 * s3 * s * s;
    (s + MAINS_H3 * sin3 + MAINS_H5 * sin5) / mains_rms_norm()
}

/// Rms of the unnormalised line; dividing by it gives the waveform unit rms.
fn mains_rms_norm() -> f64 {
    ((1.0 + MAINS_H3 * MAINS_H3 + MAINS_H5 * MAINS_H5) / 2.0).sqrt()
}

/// Time derivative of `mains_waveform`, per second.
pub fn mains_waveform_derivative(t_s: f64, freq_hz: f64, phase: f64) -> f64 {
    mains_waveform_derivative_at_angle(TAU * freq_hz * t_s + phase, freq_hz)
}

/// `mains_waveform_derivative` at the phase angle `th`, rad, while the mains runs at `freq_hz` (the rate at which the angle
/// advances is `2 pi freq_hz`, the frequency at that moment when a lane moves it).
pub fn mains_waveform_derivative_at_angle(th: f64, freq_hz: f64) -> f64 {
    TAU * freq_hz * (th.cos() + 3.0 * MAINS_H3 * (3.0 * th).cos() + 5.0 * MAINS_H5 * (5.0 * th).cos()) / mains_rms_norm()
}

/// The ringing that a phase-cut dimmer leaves in a circuit, unit amplitude at a firing angle of 90 degrees.
///
/// Events: zero crossings of the mains are at `t = (k pi - phase) / (2 pi f)`; the dimmer fires `dimmer_angle_deg`
/// after each, at `t_k = (k + angle/180) / (2 f) - phase / (2 pi f)`. Each event contributes, for `tau = t - t_k >= 0`,
/// `(-1)^k sin(angle) exp(-tau / tau_s) sin(2 pi ring_hz tau)`; events older than `10 tau_s` are ignored. Zero when the dimmer is off.
pub fn dimmer_ring(t_s: f64, mains: &MainsParams, ring_hz: f64, tau_s: f64) -> f64 {
    match DimmerEvents::new(mains) {
        Some(events) => ring_sum(&events, t_s, ring_hz, tau_s),
        None => 0.0,
    }
}

/// `dimmer_ring` of a whole parameter set: the same, except that while a lane moves the firing angle each half cycle fires at the
/// angle its own zero crossing has, and while a lane moves the mains frequency the zero crossings and the firings are where the
/// mains' angle passes them.
fn dimmer_ring_of(t_s: f64, p: &InterferenceParams, ring_hz: f64, tau_s: f64) -> f64 {
    match DimmerEvents::of(p) {
        Some(events) => ring_sum(&events, t_s, ring_hz, tau_s),
        None => 0.0,
    }
}

fn ring_sum(events: &DimmerEvents, t_s: f64, ring_hz: f64, tau_s: f64) -> f64 {
    let window_s = DIMMER_WINDOW_TAUS * tau_s;
    let first = events.first_index_in(t_s - window_s);
    let last = events.index_at(t_s).floor() as i64;
    let mut sum = 0.0;
    for k in first..=last {
        // the step height is the mains voltage at the firing angle
        let (fired_s, step) = events.event(k);
        let age = t_s - fired_s;
        if (0.0..=window_s).contains(&age) {
            // successive half cycles are opposite in polarity
            let sign = if k.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            sum += sign * step * (-age / tau_s).exp() * (TAU * ring_hz * age).sin();
        }
    }
    sum
}

/// When the dimmer fires. Event `k` is at `(k + angle/180) / (2 f) - phase / (2 pi f)`; the inverse gives the (fractional)
/// event index reached at a time, so that the events inside a window can be enumerated. `None` while the dimmer is off.
///
/// With a lane on the firing angle the angle is not one number: half cycle `k` takes the angle the lane gives at its own zero
/// crossing, `k / (2 f) - phase / (2 pi f)`, and fires that long after it. Every firing then lies inside its own half cycle
/// (the angle never reaches 180 degrees), which is what bounds the events to look at.
///
/// With a lane on the mains frequency the closed forms above do not hold: the zero crossings are where the mains' angle
/// (`mains_angle_at`, the integral of the frequency) passes `k pi`, and a firing `angle/180` of a half cycle later is where it
/// passes `(k + angle/180) pi`. Each time is found from the angle, which grows with time as long as the frequency is positive.
struct DimmerEvents<'a> {
    freq_hz: f64,
    /// The knob's angle over 180 degrees; 0 with a lane, so that `index_at` then counts zero crossings.
    fraction: f64,
    shift_s: f64,
    /// The height of the step at the knob's angle (`sin` of it).
    step: f64,
    /// The parameters whose lane gives each half cycle its angle.
    lane: Option<&'a InterferenceParams>,
    /// The parameters whose lane moves the mains frequency, so that the times come from its angle.
    mains_lane: Option<&'a InterferenceParams>,
}

impl<'a> DimmerEvents<'a> {
    fn new(mains: &MainsParams) -> Option<Self> {
        if mains.dimmer_angle_deg <= 0.0 || mains.freq_hz <= 0.0 {
            return None;
        }
        Some(Self {
            freq_hz: mains.freq_hz,
            fraction: mains.dimmer_angle_deg / 180.0,
            shift_s: mains.phase / (TAU * mains.freq_hz),
            step: mains.dimmer_angle_deg.to_radians().sin(),
            lane: None,
            mains_lane: None,
        })
    }

    /// The events of a parameter set: as `new` without a lane on the angle or the mains frequency, one angle per half cycle with
    /// the first (a lane switches the dimmer on, however far down the knob stands), their times from the mains' angle with the
    /// second.
    fn of(p: &'a InterferenceParams) -> Option<Self> {
        let (angle_lane, mains_lane) = (has_dimmer_lane(p), has_mains_lane(p));
        if !angle_lane && !mains_lane {
            return Self::new(&p.mains);
        }
        let mains = &p.mains;
        if mains.freq_hz <= 0.0 || (!angle_lane && mains.dimmer_angle_deg <= 0.0) {
            return None;
        }
        Some(Self {
            freq_hz: mains.freq_hz,
            fraction: if angle_lane { 0.0 } else { mains.dimmer_angle_deg / 180.0 },
            shift_s: mains.phase / (TAU * mains.freq_hz),
            step: if angle_lane { 0.0 } else { mains.dimmer_angle_deg.to_radians().sin() },
            lane: angle_lane.then_some(p),
            mains_lane: mains_lane.then_some(p),
        })
    }

    /// Time at which event `k` fires and the height of its step.
    fn event(&self, k: i64) -> (f64, f64) {
        match self.lane {
            None => (self.fire_s(k, self.fraction), self.step),
            Some(p) => {
                let angle_deg = p.dimmer_angle_deg_at(self.crossing_s(k));
                (self.fire_s(k, angle_deg / 180.0), angle_deg.to_radians().sin())
            }
        }
    }

    /// When half cycle `k` fires at `fraction` (its angle over 180 degrees) of the half cycle.
    fn fire_s(&self, k: i64, fraction: f64) -> f64 {
        match self.mains_lane {
            None => (k as f64 + fraction) / (2.0 * self.freq_hz) - self.shift_s,
            Some(p) => angle_time_s(p, (k as f64 + fraction) * PI),
        }
    }

    /// Time of the zero crossing that half cycle `k` starts at.
    fn crossing_s(&self, k: i64) -> f64 {
        match self.mains_lane {
            None => k as f64 / (2.0 * self.freq_hz) - self.shift_s,
            Some(p) => angle_time_s(p, k as f64 * PI),
        }
    }

    /// When event `k` fires, whichever angle it has.
    fn fired_s(&self, k: i64) -> f64 {
        self.event(k).0
    }

    fn index_at(&self, t_s: f64) -> f64 {
        match self.mains_lane {
            None => (t_s + self.shift_s) * 2.0 * self.freq_hz - self.fraction,
            Some(p) => p.mains_angle_at(t_s) / PI - self.fraction,
        }
    }

    /// The oldest event that can have fired at or after `t_s`. With a lane an event fires up to one half cycle after its zero
    /// crossing, so the search starts a whole index earlier than the crossings found at that time.
    fn first_index_in(&self, t_s: f64) -> i64 {
        match self.lane {
            None => self.index_at(t_s).ceil() as i64,
            Some(_) => self.index_at(t_s).floor() as i64 - 1,
        }
    }
}

/// Whether a lane moves the dimmer's firing angle.
fn has_dimmer_lane(p: &InterferenceParams) -> bool {
    p.lanes.as_deref().is_some_and(|l| l.dimmer_angle_deg.is_some())
}

/// Whether a lane moves the mains frequency.
fn has_mains_lane(p: &InterferenceParams) -> bool {
    p.lanes.as_deref().is_some_and(|l| l.mains_hz.is_some())
}

/// Whether a lane moves the radio carrier's frequency.
fn has_radio_freq_lane(p: &InterferenceParams) -> bool {
    p.lanes.as_deref().is_some_and(|l| l.radio_freq_mhz.is_some())
}

/// The time at which the mains' angle (`mains_angle_at`) reaches `target`, rad. The angle grows with time while the frequency is
/// positive, so the root is bracketed by stepping out from where the knob's frequency alone would put it, then found by Newton's
/// method (the rate of the angle is `2 pi` times the frequency) with a bisection wherever a step would leave the bracket, such as
/// at a corner of the lane.
fn angle_time_s(p: &InterferenceParams, target: f64) -> f64 {
    let f0 = p.mains.freq_hz;
    let angle = |t: f64| p.mains_angle_at(t);
    let guess = (target - p.mains.phase) / (TAU * f0);
    // the first step out is half a cycle; each further one doubles it
    let half_cycle_s = 0.5 / f0;
    let (mut lo, mut hi) = (guess, guess);
    let mut reach = half_cycle_s;
    for _ in 0..ANGLE_BRACKET_STEPS {
        if angle(lo) <= target {
            break;
        }
        lo -= reach;
        reach *= 2.0;
    }
    reach = half_cycle_s;
    for _ in 0..ANGLE_BRACKET_STEPS {
        if angle(hi) >= target {
            break;
        }
        hi += reach;
        reach *= 2.0;
    }
    let tolerance = ANGLE_TOLERANCE * target.abs().max(1.0);
    let mut t = guess.clamp(lo, hi);
    for _ in 0..ANGLE_ITERATIONS {
        let error = angle(t) - target;
        if error.abs() <= tolerance || hi - lo <= f64::EPSILON * t.abs().max(half_cycle_s) {
            break;
        }
        if error > 0.0 {
            hi = t;
        } else {
            lo = t;
        }
        let rate = TAU * p.mains_hz_at(t);
        let newton = t - error / rate;
        let next = if rate > 0.0 && newton > lo && newton < hi { newton } else { 0.5 * (lo + hi) };
        // no further progress: the angle is as close as rounding lets it get
        if next == t {
            break;
        }
        t = next;
    }
    t
}

/// The RF sample ranges inside `[g_lo, g_hi]` on which `dimmer_ring` can be other than zero: a window of `DIMMER_WINDOW_TAUS * tau_s`
/// after each firing, widened by one sample at each end against rounding, merged where they overlap. Between the ranges every
/// event is older than the window and the ring is exactly zero, so those samples need no evaluation.
fn dimmer_spans(p: &InterferenceParams, tau_s: f64, g_lo: i64, g_hi: i64) -> Vec<(i64, i64)> {
    let mut spans = Vec::new();
    let Some(events) = DimmerEvents::of(p) else {
        return spans;
    };
    if g_hi < g_lo {
        return spans;
    }
    let window_s = DIMMER_WINDOW_TAUS * tau_s;
    // the oldest event whose window can reach the first sample, the newest fired by the last sample; one spare on each side
    let first = events.index_at(rf_time(g_lo) - window_s).floor() as i64 - 1;
    let last = events.index_at(rf_time(g_hi)).ceil() as i64 + 1;
    for k in first..=last {
        let fired_s = events.fired_s(k);
        let lo = ((fired_s * FS_RF).floor() as i64 - 1).max(g_lo);
        let hi = (((fired_s + window_s) * FS_RF).ceil() as i64 + 1).min(g_hi);
        if lo > hi {
            continue;
        }
        match spans.last_mut() {
            Some((_, end)) if lo <= *end + 1 => *end = hi.max(*end),
            _ => spans.push((lo, hi)),
        }
    }
    spans
}

// ------------------------------------------------------------------------------- magnetism

/// Field in tesla at `r` (metres from the dipole) of a point dipole of moment `moment_am2` along the unit vector `axis`:
/// `mu0 / (4 pi) * (3 (m . rhat) rhat - m) / r^3`.
pub fn dipole_field(moment_am2: f64, axis: [f64; 3], r: [f64; 3]) -> [f64; 3] {
    let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    if r2 == 0.0 {
        return [0.0; 3];
    }
    let dist = r2.sqrt();
    let m_dot_rhat = moment_am2 * (axis[0] * r[0] + axis[1] * r[1] + axis[2] * r[2]) / dist;
    let scale = MU0 / (4.0 * PI) / (dist * dist * dist);
    let mut b = [0.0; 3];
    for i in 0..3 {
        b[i] = scale * (3.0 * m_dot_rhat * r[i] / dist - moment_am2 * axis[i]);
    }
    b
}

/// Relativistic momentum of an electron accelerated through `anode_kv`, kg m/s:
/// `sqrt((eV)^2 + 2 eV m c^2) / c`.
pub fn electron_momentum(anode_kv: f64) -> f64 {
    let ev = E_CHARGE * anode_kv * 1.0e3;
    let rest_energy = M_ELECTRON * C_LIGHT * C_LIGHT;
    (ev * ev + 2.0 * ev * rest_energy).sqrt() / C_LIGHT
}

/// Complementary error function, to about 1e-15 relative: a power series where it converges quickly, a continued fraction
/// in the tail. (std has none, and the tape's switching-field distribution needs the far tail to stay positive.)
fn erfc(x: f64) -> f64 {
    const SERIES_LIMIT: f64 = 3.0;
    const FRACTION_TERMS: u32 = 60;
    let two_over_sqrt_pi = 2.0 / PI.sqrt();
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x < SERIES_LIMIT {
        // erf(x) = 2/sqrt(pi) e^-x^2 sum_n 2^n x^(2n+1) / (2n+1)!!, all terms positive so nothing cancels
        let (mut term, mut sum) = (x, x);
        let mut n = 0u32;
        while term > 1.0e-17 * sum && n < 200 {
            n += 1;
            term *= 2.0 * x * x / (2 * n + 1) as f64;
            sum += term;
        }
        return 1.0 - two_over_sqrt_pi * (-x * x).exp() * sum;
    }
    // erfc(x) = e^-x^2 / sqrt(pi) / (x + (1/2) / (x + (2/2) / (x + (3/2) / ...)))
    let mut tail = x;
    for n in (1..=FRACTION_TERMS).rev() {
        tail = x + 0.5 * n as f64 / tail;
    }
    (-x * x).exp() / PI.sqrt() / tail
}

/// Fraction of the particles of a tape that a field `h_a_per_m` switches: the normal distribution function
/// of `(h - hc) / (sfd * hc)` (a switching-field distribution of relative width `sfd`).
pub fn erase_fraction(h_a_per_m: f64, hc_a_per_m: f64, sfd: f64) -> f64 {
    let z = (h_a_per_m - hc_a_per_m) / (sfd * hc_a_per_m);
    0.5 * erfc(-z / std::f64::consts::SQRT_2)
}

/// Incremental permeability of a ferrite core relative to its unbiased value when an external flux density biases it:
/// `sech^2(mu_i * coupling * b_ext / b_sat)` (from `B = B_sat tanh(mu_i mu0 H / B_sat)`); even in `b_ext`.
pub fn core_gain(b_ext_t: f64, mu_i: f64, b_sat_t: f64, coupling: f64) -> f64 {
    let c = (mu_i * coupling * b_ext_t / b_sat_t).cosh();
    1.0 / (c * c)
}

/// Output of the playback head relative to normal while a magnet is near it, at time `t_s`: the core gain at the on-axis
/// field of the magnet times the fraction of the tape that the field has not erased. The magnet is `distance_m * approach_scale`
/// away; the field is `mu0 / (4 pi) * 2 m / d^3` on its axis and `H = B / mu0`. 1 without a magnet.
pub fn head_signal_gain(p: &InterferenceParams, t_s: f64) -> f64 {
    if !p.head_magnet_on() {
        return 1.0;
    }
    let h = &p.head_magnet;
    let d = h.distance_m * approach_scale(p.approach_s, t_s);
    let b = dipole_field(h.kind.moment_am2(), [0.0, 0.0, 1.0], [0.0, 0.0, d])[2];
    core_gain(b, h.core_mu_i, h.core_b_sat_t, h.core_coupling) * (1.0 - erase_fraction(b / MU0, h.tape_hc_a_per_m, h.tape_sfd))
}

// ------------------------------------------------------------------------------- the nodes

/// Add to the head signal (after the head amplifier, before the deck electronics) what is picked up there. `g0` is the global RF
/// sample index of `buf[0]` (time `g / FS_RF`) and `a_nom` the nominal carrier amplitude in the units of `buf`.
///
/// * radio below `0.45 FS_RF`: `a_nom * radio_carrier_ratio * env(t) * cos(2 pi f t + phi0)`, `env` = `radio_envelope`
///   (AM, CW); for `Ssb` the upper sideband of the programme, `sum amp_k cos(2 pi (f + f_k) t + phi_k)` times the same amplitude
///   (no carrier); `phi0` from a hash of the seed. Nothing at or above `0.45 FS_RF`.
/// * dimmer: `a_nom * dimmer_rf_ratio * dimmer_ring(t, mains, dimmer_rf_hz, dimmer_rf_tau_s)`.
///
/// A function of the absolute index only: calling it on consecutive pieces equals one call on the whole.
pub fn rf_pickup_add(p: &InterferenceParams, g0: i64, buf: &mut [f32], a_nom: f64) {
    // a lane on the carrier's frequency is checked against the limit at every sample instead
    if p.radio_on() && (has_radio_freq_lane(p) || p.radio.freq_hz < RF_PICKUP_LIMIT * FS_RF) {
        add_radio_carrier(p, g0, buf, a_nom);
    }
    if p.dimmer_on() && !buf.is_empty() {
        let c = &p.coupling;
        let scale = a_nom * c.dimmer_rf_ratio;
        // the ring is exactly zero except in a short window after each firing: only those samples are evaluated
        for (lo, hi) in dimmer_spans(p, c.dimmer_rf_tau_s, g0, g0 + buf.len() as i64 - 1) {
            for g in lo..=hi {
                buf[(g - g0) as usize] += (scale * dimmer_ring_of(rf_time(g), p, c.dimmer_rf_hz, c.dimmer_rf_tau_s)) as f32;
            }
        }
    }
}

/// `video_gain` and `video_add_ire` for every pixel of one line at once. Pixel `x` sits at the global RF sample
/// `round((base + x) * OS)`, where the decoder places it; `gain[x]` receives `video_gain(p, g)` and `add[x]` `video_add_ire(p, g)`.
///
/// Equal to the per-pixel functions to better than 1e-6 of each term's amplitude: the phone's field and the shielding are
/// evaluated once per line (or once per distance while the phone approaches), the programme of the AM station by rotating
/// phasors stepping one pixel at a time (set from the absolute index at the first pixel and wherever the pixel spacing is not
/// `OS`), and the dimmer only inside the windows where its ring is other than zero. All of it is rounding, none approximation.
/// A lane on a level (the phone's distance, the radio field, the shielding, the ground loop) is read at every pixel instead.
pub fn video_line_terms(p: &InterferenceParams, base: f64, gain: &mut [f32], add: &mut [f32]) {
    assert_eq!(gain.len(), add.len(), "one gain and one offset per pixel");
    gain.fill(0.0);
    add.fill(0.0);
    if gain.is_empty() || !p.video_on() {
        return;
    }
    let c = &p.coupling;
    let pixel_rf = |x: usize| ((base + x as f64) * OS as f64).round() as i64;
    let mut phone = p.phone_on().then(|| PhonePulses::new(p));
    let mut am = (p.radio_on() && p.radio.modulation == RadioMod::Am).then(|| AmDetector::new(p));
    let dimmer = if p.dimmer_on() { dimmer_spans(p, c.dimmer_ring_tau_s, pixel_rf(0), pixel_rf(gain.len() - 1)) } else { Vec::new() };
    for (x, (gn, ad)) in gain.iter_mut().zip(add.iter_mut()).enumerate() {
        let g = pixel_rf(x);
        let t = rf_time(g);
        let pulse = phone.as_mut().map_or(0.0, |ph| ph.vpm2(t));
        let rectified = am.as_mut().map_or(0.0, |am| am.vpm2(g));
        let mut ire = c.video_ire_per_vpm2 * (pulse + rectified);
        if p.ground_on() {
            let hum = mains_waveform_at_angle(p.mains_angle_at(t));
            let hum_ire = ground_hum_ire(p, t);
            ire += hum_ire * c.clamp_residual * hum;
            *gn = (c.ground_gain_per_ire * hum_ire * hum) as f32;
        }
        if dimmer.iter().any(|&(lo, hi)| (lo..=hi).contains(&g)) {
            ire += c.dimmer_video_ire * dimmer_ring_of(t, p, c.dimmer_ring_hz, c.dimmer_ring_tau_s);
        }
        *ad = ire as f32;
    }
}

/// What the outside world adds to the picture **after the TV's clamp** (the video stages and the cathode drive, which
/// no clamp follows), in IRE, at global RF sample `g` (time `g / FS_RF`):
///
/// * phone: `video_ire_per_vpm2 * E_eff^2 * (phone_envelope - phone_mean_envelope)` with `E_eff` the shielded field at the distance
///   `distance_m * approach_scale(approach_s, t)`;
/// * AM radio (square-law detection of the envelope): `video_ire_per_vpm2 * E_eff^2 * (radio_envelope^2 - 1)`;
/// * ground loop, what the clamp leaves: `ground_loop_mv * 1e-3 * ground_to_video * clamp_residual / VOLTS_PER_IRE * mains_waveform(t, mains.freq_hz, mains.phase)`,
///   the waveform at `mains_angle_at(t)` while a lane moves the mains frequency;
/// * dimmer: `dimmer_video_ire * dimmer_ring(t, mains, dimmer_ring_hz, dimmer_ring_tau_s)`.
pub fn video_add_ire(p: &InterferenceParams, g: i64) -> f32 {
    let t = rf_time(g);
    let c = &p.coupling;
    let mut ire = c.video_ire_per_vpm2 * (phone_pulse_vpm2(p, t) + am_rectified_vpm2(p, t));
    if p.ground_on() {
        ire += ground_hum_ire(p, t) * c.clamp_residual * mains_waveform_at_angle(p.mains_angle_at(t));
    }
    if p.dimmer_on() {
        ire += c.dimmer_video_ire * dimmer_ring_of(t, p, c.dimmer_ring_hz, c.dimmer_ring_tau_s);
    }
    ire as f32
}

/// Fractional gain modulation of the video stages at global RF sample `g`: the ground loop moves the bias of the amplifiers, so
/// whites move while black stays: `ground_gain_per_ire * ground_loop_mv * 1e-3 * ground_to_video / VOLTS_PER_IRE * mains_waveform`.
/// The picture is `(y - clamp) * (1 + video_gain) + video_add_ire`.
pub fn video_gain(p: &InterferenceParams, g: i64) -> f32 {
    if !p.ground_on() {
        return 0.0;
    }
    let t = rf_time(g);
    let hum = mains_waveform_at_angle(p.mains_angle_at(t));
    (p.coupling.ground_gain_per_ire * ground_hum_ire(p, t) * hum) as f32
}

/// Add to the audio path (full scale = 1) over `out.len()` samples starting at sample `start` of a signal at `rate`:
/// `pre_eq` is what enters at the head and is shaped by the playback equaliser, `post_eq` what enters after it. Adds, never overwrites.
///
/// * `pre_eq`: phone `audio_fs_per_vpm2 * E_eff^2 * (env - mean)`; AM radio `audio_fs_per_vpm2 * E_eff^2 * (env^2 - 1)`;
///   stray field `head_emf_v_per_ut_hz / (2 pi) * stray_field_ut * mains_waveform_derivative / audio_head_ref_v`;
/// * `post_eq`: ground loop `ground_loop_mv * 1e-3 * ground_to_audio * mains_waveform`; dimmer
///   `dimmer_audio_fs * dimmer_ring(t, mains, dimmer_audio_hz, dimmer_audio_tau_s)`.
pub fn audio_add(p: &InterferenceParams, start: i64, rate: f64, pre_eq: &mut [f64], post_eq: &mut [f64]) {
    let c = &p.coupling;
    for (i, (pre, post)) in pre_eq.iter_mut().zip(post_eq.iter_mut()).enumerate() {
        let t = (start + i as i64) as f64 / rate;
        *pre += c.audio_fs_per_vpm2 * (phone_pulse_vpm2(p, t) + am_rectified_vpm2(p, t));
        if p.stray_on() {
            *pre += c.head_emf_v_per_ut_hz / TAU * p.stray_field_ut_at(t) * mains_waveform_derivative_at_angle(p.mains_angle_at(t), p.mains_hz_at(t)) / c.audio_head_ref_v;
        }
        if p.ground_on() {
            *post += p.ground_loop_mv_at(t) * 1.0e-3 * c.ground_to_audio * mains_waveform_at_angle(p.mains_angle_at(t));
        }
        if p.dimmer_on() {
            *post += c.dimmer_audio_fs * dimmer_ring_of(t, p, c.dimmer_audio_hz, c.dimmer_audio_tau_s);
        }
    }
}

/// Gain of the audio signal from the tape while a magnet is near the heads: `head_signal_gain`.
pub fn audio_gain(p: &InterferenceParams, t_s: f64) -> f64 {
    head_signal_gain(p, t_s)
}

// ---------------------------------------------------------------------------------- helpers

/// Time of a global RF sample, seconds. Always from the absolute index, so no phase accumulates and any split of a buffer agrees.
fn rf_time(g: i64) -> f64 {
    g as f64 / FS_RF
}

/// Square of the field inside the case, (V/m)^2, times the part of the phone's envelope that AC coupling does not remove.
fn phone_pulse_vpm2(p: &InterferenceParams, t_s: f64) -> f64 {
    if !p.phone_on() {
        return 0.0;
    }
    let ph = &p.phone;
    let d = p.phone_distance_m_at(t_s) * approach_scale(p.approach_s, t_s);
    let e = shielded_vpm(phone_field_vpm(ph.peak_power_w, ph.antenna_gain, d, ph.freq_hz), p.shielding_db_at(t_s));
    e * e * (phone_envelope(ph.mode, t_s, p.seed) - phone_mean_envelope(ph.mode))
}

/// What a square-law stage makes of an AM carrier: the field squared times `env^2 - 1` (the carrier's own rectified
/// level is a constant that AC coupling removes).
fn am_rectified_vpm2(p: &InterferenceParams, t_s: f64) -> f64 {
    if !p.radio_on() || p.radio.modulation != RadioMod::Am {
        return 0.0;
    }
    let e = shielded_vpm(p.radio_field_vpm_at(t_s), p.shielding_db_at(t_s));
    let env = radio_envelope(RadioMod::Am, p.radio.depth, t_s, p.seed);
    e * e * (env * env - 1.0)
}

/// The ground-loop voltage across the video input at time `t_s`, in IRE rms.
fn ground_hum_ire(p: &InterferenceParams, t_s: f64) -> f64 {
    p.ground_loop_mv_at(t_s) * 1.0e-3 * p.coupling.ground_to_video / VOLTS_PER_IRE
}

/// Add the radio carrier (or, for single sideband, the voice sidebands) induced in the head leads:
/// `amp * cos(2 pi f t + phi0)` for CW, `amp * (1 + depth * programme(t)) * cos(2 pi f t + phi0)` for AM,
/// `amp * sum amp_k cos(2 pi (f + f_k) t + phi_k)` for SSB (each partial shifted up by the carrier, the carrier itself suppressed).
///
/// The amplitude is one number for the buffer; while a lane moves the field, the shielding or the carrier's frequency it is the
/// one the lanes give at each sample (the frequency enters the pickup of the leads and the roll-off of the head amplifier, and
/// nothing is carried once it passes `RF_PICKUP_LIMIT`). A lane on the frequency also turns the carrier, and the sidebands of a
/// single-sideband programme with it, by the cycles it has added (the integral of the lane), so the phase stays continuous.
fn add_radio_carrier(p: &InterferenceParams, g0: i64, buf: &mut [f32], a_nom: f64) {
    let r = &p.radio;
    let phi0 = TAU * hash_unit(p.seed, STREAM_CARRIER, 0);
    let carrier = ToneBank::new([r.freq_hz], [phi0], [1.0], 1);
    let turned_by = has_radio_freq_lane(p).then_some(p);
    if radio_level_moves(p) || turned_by.is_some() {
        let amp = |g: i64| {
            let t = rf_time(g);
            let freq_hz = p.radio_freq_hz_at(t);
            if freq_hz >= RF_PICKUP_LIMIT * FS_RF {
                return 0.0;
            }
            a_nom * carrier_ratio(p.radio_field_vpm_at(t), freq_hz, p.shielding_db_at(t), &p.coupling)
        };
        add_carrier_with(p, carrier, g0, buf, amp, turned_by);
    } else {
        let amp = a_nom * radio_carrier_ratio(r, p.shielding_db, &p.coupling);
        add_carrier_with(p, carrier, g0, buf, |_| amp, turned_by);
    }
}

/// `add_radio_carrier` for an amplitude `amp(g)` at global sample `g`; `turned_by` holds the parameters whose lane on the
/// carrier's frequency turns the phase, `None` without one.
fn add_carrier_with(p: &InterferenceParams, carrier: ToneBank<1>, g0: i64, buf: &mut [f32], amp: impl Fn(i64) -> f64, turned_by: Option<&InterferenceParams>) {
    let r = &p.radio;
    match r.modulation {
        RadioMod::Cw => add_rotating(&mut CwSignal(carrier), g0, buf, amp, turned_by),
        RadioMod::Am => {
            let programme = programme_bank(&partials(p.seed), 0.0, 1);
            add_rotating(&mut AmSignal { carrier, programme, depth: r.depth }, g0, buf, amp, turned_by);
        }
        RadioMod::Ssb => add_rotating(&mut SsbSignal(programme_bank(&partials(p.seed), r.freq_hz, 1)), g0, buf, amp, turned_by),
        RadioMod::Off => {}
    }
}

/// Whether a lane moves the level of the radio signal inside the case (its field or the shielding of the case).
fn radio_level_moves(p: &InterferenceParams) -> bool {
    p.lanes.as_deref().is_some_and(|l| l.radio_field_vpm.is_some() || l.shielding_db.is_some())
}

/// Add `amp(g) * signal` over `buf`, `g0` being the global index of `buf[0]` and `g` the index of the sample. The phasors are set
/// from the absolute index at every multiple of `PHASOR_BLOCK`, including the one before `g0`, and rotated from there: the value
/// at a sample does not depend on where the buffer starts, so consecutive pieces equal the whole.
///
/// `turned_by` holds the parameters whose lane on the carrier's frequency adds `radio_extra_cycles_at(t)` cycles of phase by time
/// `t`: every phasor is turned by that much at each sample, only the fraction of a cycle (the cycles themselves are huge, and
/// the rest is a whole turn). `None` leaves the phasors as they rotate.
fn add_rotating<S: Rotating>(signal: &mut S, g0: i64, buf: &mut [f32], amp: impl Fn(i64) -> f64, turned_by: Option<&InterferenceParams>) {
    let end = g0 + buf.len() as i64;
    let mut block = g0.div_euclid(PHASOR_BLOCK) * PHASOR_BLOCK;
    while block < end {
        signal.anchor(block);
        for _ in block..g0 {
            signal.advance();
        }
        let (lo, hi) = (block.max(g0), (block + PHASOR_BLOCK).min(end));
        for (g, v) in (lo..hi).zip(&mut buf[(lo - g0) as usize..(hi - g0) as usize]) {
            let value = match turned_by {
                None => signal.value(),
                Some(p) => {
                    let (sin, cos) = (TAU * p.radio_extra_cycles_at(rf_time(g)).fract()).sin_cos();
                    signal.value_turned(cos, sin)
                }
            };
            *v += (amp(g) * value) as f32;
            signal.advance();
        }
        block += PHASOR_BLOCK;
    }
}

/// A signal evaluated sample by sample by rotating phasors.
trait Rotating {
    /// Set the phasors from the absolute RF sample index `g`.
    fn anchor(&mut self, g: i64);
    /// Move on by one RF sample.
    fn advance(&mut self);
    /// The signal at the current sample.
    fn value(&self) -> f64;
    /// The signal at the current sample with every phasor turned by the angle whose cosine and sine are given.
    fn value_turned(&self, cos: f64, sin: f64) -> f64;
}

/// The plain carrier.
struct CwSignal(ToneBank<1>);

impl Rotating for CwSignal {
    fn anchor(&mut self, g: i64) {
        self.0.anchor(g);
    }
    fn advance(&mut self) {
        self.0.advance();
    }
    fn value(&self) -> f64 {
        self.0.re[0]
    }
    fn value_turned(&self, cos: f64, sin: f64) -> f64 {
        self.0.re[0] * cos - self.0.im[0] * sin
    }
}

/// The carrier with the programme on its envelope.
struct AmSignal {
    carrier: ToneBank<1>,
    programme: ToneBank<PROGRAM_PARTIALS>,
    depth: f64,
}

impl Rotating for AmSignal {
    fn anchor(&mut self, g: i64) {
        self.carrier.anchor(g);
        self.programme.anchor(g);
    }
    fn advance(&mut self) {
        self.carrier.advance();
        self.programme.advance();
    }
    fn value(&self) -> f64 {
        (1.0 + self.depth * self.programme.sin_sum()) * self.carrier.re[0]
    }
    // the programme is the envelope: it does not turn with the carrier
    fn value_turned(&self, cos: f64, sin: f64) -> f64 {
        (1.0 + self.depth * self.programme.sin_sum()) * (self.carrier.re[0] * cos - self.carrier.im[0] * sin)
    }
}

/// The upper sideband: the partials shifted up by the carrier, no carrier.
struct SsbSignal(ToneBank<PROGRAM_PARTIALS>);

impl Rotating for SsbSignal {
    fn anchor(&mut self, g: i64) {
        self.0.anchor(g);
    }
    fn advance(&mut self) {
        self.0.advance();
    }
    fn value(&self) -> f64 {
        self.0.cos_sum()
    }
    fn value_turned(&self, cos: f64, sin: f64) -> f64 {
        self.0.cos_sum() * cos - self.0.sin_sum() * sin
    }
}

/// Tones `amp_k (cos, sin)(2 pi f_k t + phi_k)` at the RF samples, by rotating phasors: one complex multiplication per sample and
/// tone instead of a transcendental call. `anchor` sets every phasor with the very expression of the direct formula; `advance`
/// moves them on by `stride` samples. Real and imaginary parts are kept in separate arrays so the rotation vectorises across the tones.
struct ToneBank<const N: usize> {
    freq_hz: [f64; N],
    phase: [f64; N],
    amp: [f64; N],
    /// The rotation of one step, `(cos, sin)(2 pi f_k stride / FS_RF)`.
    step_cos: [f64; N],
    step_sin: [f64; N],
    /// The phasors at the current sample.
    re: [f64; N],
    im: [f64; N],
}

impl<const N: usize> ToneBank<N> {
    fn new(freq_hz: [f64; N], phase: [f64; N], amp: [f64; N], stride: i64) -> Self {
        let step_cos = freq_hz.map(|f| (TAU * f * rf_time(stride)).cos());
        let step_sin = freq_hz.map(|f| (TAU * f * rf_time(stride)).sin());
        Self { freq_hz, phase, amp, step_cos, step_sin, re: [1.0; N], im: [0.0; N] }
    }

    fn anchor(&mut self, g: i64) {
        let t = rf_time(g);
        for k in 0..N {
            let (s, c) = (TAU * self.freq_hz[k] * t + self.phase[k]).sin_cos();
            self.re[k] = c;
            self.im[k] = s;
        }
    }

    fn advance(&mut self) {
        for k in 0..N {
            let (re, im) = (self.re[k], self.im[k]);
            self.re[k] = re * self.step_cos[k] - im * self.step_sin[k];
            self.im[k] = re * self.step_sin[k] + im * self.step_cos[k];
        }
    }

    fn cos_sum(&self) -> f64 {
        weighted_sum(&self.amp, &self.re)
    }

    fn sin_sum(&self) -> f64 {
        weighted_sum(&self.amp, &self.im)
    }
}

/// `sum amp_k x_k`, accumulated in two interleaved chains: a single chain of ten dependent additions would set the pace of the
/// RF loop. The order of the additions changes the result by rounding only.
fn weighted_sum<const N: usize>(amp: &[f64; N], x: &[f64; N]) -> f64 {
    let (mut even, mut odd) = (0.0, 0.0);
    for k in (0..N).step_by(2) {
        even += amp[k] * x[k];
    }
    for k in (1..N).step_by(2) {
        odd += amp[k] * x[k];
    }
    even + odd
}

/// The partials of the programme as a tone bank, every frequency raised by `shift_hz` (the carrier for single sideband, 0 for the
/// programme itself), stepping `stride` RF samples at a time.
fn programme_bank(parts: &[Partial; PROGRAM_PARTIALS], shift_hz: f64, stride: i64) -> ToneBank<PROGRAM_PARTIALS> {
    ToneBank::new(parts.map(|(f, _, _)| shift_hz + f), parts.map(|(_, _, phi)| phi), parts.map(|(_, a, _)| a), stride)
}

/// `phone_pulse_vpm2` along a line: the field is found again only when the distance or the shielding has moved, which without
/// a lane is once per line (or once per distance while the phone approaches) and with one is at every sample.
struct PhonePulses<'a> {
    p: &'a InterferenceParams,
    mean: f64,
    distance_m: f64,
    shielding_db: f64,
    e2: f64,
}

impl<'a> PhonePulses<'a> {
    fn new(p: &'a InterferenceParams) -> Self {
        Self { p, mean: phone_mean_envelope(p.phone.mode), distance_m: f64::NAN, shielding_db: f64::NAN, e2: 0.0 }
    }

    fn vpm2(&mut self, t_s: f64) -> f64 {
        let ph = &self.p.phone;
        let d = self.p.phone_distance_m_at(t_s) * approach_scale(self.p.approach_s, t_s);
        let shielding_db = self.p.shielding_db_at(t_s);
        if d != self.distance_m || shielding_db != self.shielding_db {
            let e = phone_field_vpm(ph.peak_power_w, ph.antenna_gain, d, ph.freq_hz) * 10f64.powf(-shielding_db / 20.0);
            self.distance_m = d;
            self.shielding_db = shielding_db;
            self.e2 = e * e;
        }
        self.e2 * (phone_envelope(ph.mode, t_s, self.p.seed) - self.mean)
    }
}

/// `am_rectified_vpm2` along a line: the programme by rotating phasors stepping one pixel (`OS` RF samples) at a time, set from the
/// absolute index at the first pixel and wherever the spacing to the previous pixel is not `OS`. The field inside the case is
/// found once for the line, or at every pixel while a lane moves the field or the shielding.
struct AmDetector<'a> {
    p: &'a InterferenceParams,
    programme: ToneBank<PROGRAM_PARTIALS>,
    depth: f64,
    e2: f64,
    moves: bool,
    previous_g: Option<i64>,
}

impl<'a> AmDetector<'a> {
    fn new(p: &'a InterferenceParams) -> Self {
        let e = shielded_vpm(p.radio.field_vpm, p.shielding_db);
        Self { p, programme: programme_bank(&partials(p.seed), 0.0, OS as i64), depth: p.radio.depth, e2: e * e, moves: radio_level_moves(p), previous_g: None }
    }

    fn vpm2(&mut self, g: i64) -> f64 {
        match self.previous_g {
            Some(previous) if g - previous == OS as i64 => self.programme.advance(),
            _ => self.programme.anchor(g),
        }
        self.previous_g = Some(g);
        let env = 1.0 + self.depth * self.programme.sin_sum();
        if self.moves {
            let t = rf_time(g);
            let e = shielded_vpm(self.p.radio_field_vpm_at(t), self.p.shielding_db_at(t));
            self.e2 = e * e;
        }
        self.e2 * (env * env - 1.0)
    }
}

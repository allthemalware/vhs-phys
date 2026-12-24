//! Streaming simulation session: frames in, VHS-degraded frames out.
//!
//! Work is organised per *field*, because a field is exactly one helical track:
//!
//! 1. `record_track`        (parallel)  video -> magnetisation reversals on track n
//! 2. `render_rf`           (parallel)  playback head output of track n (+ neighbours)
//! 3. `segment`             (parallel)  head switch + common deck electronics
//! 4. `decode_frame`        (parallel)  sync/AFC/colour decoding (+ optional composite stage)
//!
//! Intermediate results are cached per field and evicted when no longer needed.

use serde::{Deserialize, Serialize};
use crate::automation::AutomationSchedule;
use super::condition::{TensionTerms, TransportKnobs};
use super::audio::AudioParams;
use super::camera::{CameraParams, CameraTube};
use super::composite::CompositeParams;
use super::consts::*;
use super::crt;
use super::decode::{decode_baseband, demod_chroma, DecodeParams, StreamView, BURST_MEASURE_LEN, BURST_MEASURE_START};
use super::electronics::{process_segment, DeckParams, SupplyLanes};
use super::format::TapeSpeed;
use super::head::*;
use super::interference::{head_signal_gain, rf_pickup_add};
use crate::interference_params::{InterferenceLanes, InterferenceParams, MagnetKind};
use super::mech::{Mech, MechParams, MechTerms, TensionLane};
use super::record::*;
use crate::rng::Rng;
use super::tape::{Tape, TapeParams};
use super::tracking::{lateral_weights, TrackingParams, NEIGHBOURS};
use super::video::{encode_frame, weave_fields, Baseband, Frame};
use crate::rf_rate::RfRate;
use crate::standard::TvStandard;
use rayon::prelude::*;
use rayon::Scope;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, OnceLock,
};

const STREAM_HEAD: u64 = 1;

/// Input frames a session must have seen past an output frame before it can decode it:
/// the frame itself and the two after it (tracks and segments reach into the next frames).
const LOOKAHEAD: i64 = 3;

/// Batch size used to drain the earlier generations of a chain when the clip ends.
const DRAIN_BATCH: usize = 8;

/// A stage of the batch graph and the stages released when it finishes.
struct GraphTask<'a> {
    remaining: AtomicUsize,
    dependants: Vec<usize>,
    work: Box<dyn Fn() + Send + Sync + 'a>,
}

/// Schedule a ready stage immediately so workers never wait at a stage boundary.
fn spawn_ready<'scope>(scope: &Scope<'scope>, tasks: &'scope [GraphTask<'scope>], id: usize) {
    scope.spawn(move |scope| {
        (tasks[id].work)();
        for &dependent in &tasks[id].dependants {
            if tasks[dependent].remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                spawn_ready(scope, tasks, dependent);
            }
        }
    });
}

fn take_slot<T>(slot: Arc<OnceLock<T>>) -> T {
    Arc::try_unwrap(slot)
        .unwrap_or_else(|_| unreachable!())
        .into_inner()
        .unwrap_or_else(|| unreachable!())
}

fn take_value<T>(value: Arc<T>) -> T {
    Arc::try_unwrap(value).unwrap_or_else(|_| unreachable!())
}

/// The schedule tracks that belong to the camera that shot the picture. In a dub only the first generation is fed
/// with camera frames, so it is the only one that takes these from the schedule.
pub const CAMERA_TRACKS: &[&str] = &["iris_stops", "camera_temperature_c", "camera_beam_ratio", "camera_blooming"];

/// The camera lanes that move the tube's operating point rather than its iris.
const CAMERA_OPERATING_POINT_TRACKS: &[&str] = &["camera_temperature_c", "camera_beam_ratio", "camera_blooming"];

/// Faceplate temperatures a camera lane may take the tube to, deg C: from absolute zero, below which the dark-current
/// law has no meaning, to the boiling point of water, past which a sealed tube is no longer the one the law was fitted
/// to. A knob outside this range stays where it is: a lane never takes a value further out than the knob already is.
const CAMERA_TEMPERATURE_RANGE_C: (f64, f64) = (-273.15, 100.0);

/// Beam ratios a camera lane may take the tube to. The config takes any ratio above 0; the floor keeps a lane that
/// overshoots from turning the beam off or reversing it (`CameraTube::set_beam_on` is the switch for that).
const CAMERA_BEAM_RATIO_RANGE: (f64, f64) = (0.05, f64::MAX);

/// Blooming strengths a camera lane may take the tube to: the config takes 0 or more.
const CAMERA_BLOOMING_RANGE: (f64, f64) = (0.0, f64::MAX);

/// A camera knob with its lane added, kept in `range`. A knob outside `range` widens it to itself, so a lane that
/// is zero leaves the knob as it is.
fn knob_with_lane(knob: f64, lane: Option<f64>, range: (f64, f64)) -> f64 {
    match lane {
        Some(offset) => (knob + offset).clamp(range.0.min(knob), range.1.max(knob)),
        None => knob,
    }
}

/// Smallest pulse half-width automation may leave a head with, micrometres: the half-width must stay positive,
/// because a pulse of zero width divides by zero and a negative one is turned upside down.
const MIN_AUTOMATED_H0_UM: f64 = 0.05;

/// Displacement of the lines just after the head takes over, per unit of slack on the tension
/// track, seconds `[est]` (`docs/MEASUREMENTS_WANTED.md`).
const TENSION_SKEW_S: f64 = 0.8e-6;

/// Extra head-to-tape spacing per unit of head wear, micrometres `[est]` (`docs/MEASUREMENTS_WANTED.md`).
const HEAD_WEAR_SPACING_UM: f64 = 0.06;

/// Pulse half-width growth per unit of head wear, micrometres `[est]` (`docs/MEASUREMENTS_WANTED.md`).
const HEAD_WEAR_H0_UM: f64 = 0.25;

/// Share of head gain lost per unit of head wear, dimensionless `[est]` (`docs/MEASUREMENTS_WANTED.md`).
const HEAD_WEAR_GAIN_LOSS: f64 = 0.35;

/// Everything that defines a deck, a tape and how worn they are.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Params {
    pub seed: u64,
    pub record: RecordParams,
    pub heads: [HeadParams; 2],
    pub deck: DeckParams,
    pub decode: DecodeParams,
    pub tape: TapeParams,
    pub mech: MechParams,
    pub tracking: TrackingParams,
    /// Tape speed: sets the track pitch, the tape advance and the audio bandwidth.
    pub speed: TapeSpeed,
    /// The decks are HQ models: the recorder and the player use the HQ non-linear sub-emphasis
    /// network. HQ is an SP feature, so `config::build` takes the network in only at SP. A switch
    /// on the equipment, not part of the tape's condition.
    pub hq: bool,
    /// The television standard this engine was built for (`consts::STANDARD`); `config::build` refuses another.
    pub standard: TvStandard,
    /// The RF sample rate this engine was built for (`consts::RF_RATE`); `config::build` refuses another.
    pub rf_rate: RfRate,
    /// The camera's pickup tubes: lag and comet tails ahead of the recorder (off by default).
    pub camera: CameraParams,
    /// Composite video stage after the deck's decode (off by default).
    pub composite: CompositeParams,
    /// The audio path of the same deck and tape.
    pub audio: AudioParams,
    /// Fields and signals from outside the circuit (off by default).
    pub interference: InterferenceParams,
    /// The condition's tension and clog knobs, kept so a lane can move them per track
    /// (`None` when the parameters did not come from a condition: the knobs are then taken as 0).
    #[serde(skip)]
    pub transport_knobs: Option<TransportKnobs>,
    /// The condition's supply knobs, kept so a lane can move the mains sag and frequency
    /// (`None` when the parameters did not come from a condition: the supply lanes then do nothing).
    #[serde(skip)]
    pub supply_knobs: Option<super::electronics::SupplyKnobs>,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            seed: 1,
            record: RecordParams::default(),
            heads: [HeadParams::default(), HeadParams::default()],
            deck: DeckParams::default(),
            decode: DecodeParams::default(),
            tape: TapeParams::default(),
            mech: MechParams::default(),
            tracking: TrackingParams::default(),
            speed: TapeSpeed::default(),
            hq: false,
            standard: STANDARD,
            rf_rate: RF_RATE,
            camera: CameraParams::default(),
            composite: CompositeParams::default(),
            audio: AudioParams::default(),
            interference: InterferenceParams::default(),
            transport_knobs: None,
            supply_knobs: None,
        }
    }
}

impl Params {
    /// Give the sound built from these parameters the lanes of `schedule` on this deck's supply (the mains sag and
    /// frequency) and transport (the tension error), at this engine's frame rate. Each is `None` when the schedule
    /// has no such track, or when these parameters did not come from a condition: the lanes move a condition's knobs.
    pub fn attach_sound_deck_lanes(&mut self, schedule: &AutomationSchedule) {
        self.deck.supply.lanes = match &self.supply_knobs {
            Some(knobs) => SupplyLanes::from_schedule(knobs.clone(), schedule, FRAME_RATE).map(Arc::new),
            None => None,
        };
        let configured = TensionTerms {
            edge_top_um: self.tape.edge_top_um,
            edge_bottom_um: self.tape.edge_bottom_um,
            tension_ns: self.mech.tension_ns,
            flag_us: self.mech.flag_us,
            switch_us: self.mech.switch_us,
        };
        self.mech.tension_lane = match &self.transport_knobs {
            Some(knobs) => TensionLane::from_schedule(knobs.clone(), configured, schedule, FRAME_RATE).map(Arc::new),
            None => None,
        };
    }

    /// Give the sound built from these parameters every lane of `schedule` that acts on it: the outside world's, and
    /// those on this deck's supply and transport. These are the lanes of the deck that plays to the viewer; a chain or
    /// a rack gives them to its last generation only, as its picture does.
    pub fn attach_sound_lanes(&mut self, schedule: &AutomationSchedule) {
        self.interference.lanes = InterferenceLanes::from_schedule(schedule, FRAME_RATE).map(Arc::new);
        self.attach_sound_deck_lanes(schedule);
    }
}

/// Parameters plus the objects built from them.
struct Ctx {
    p: Params,
    mech: Mech,
    tape: Tape,
}

impl Ctx {
    fn new(p: Params) -> Self {
        let mut tape_p = p.tape.clone();
        tape_p.speed = p.speed;
        let (mech, tape) = (Mech::new(p.mech.clone(), p.seed), Tape::new(tape_p, p.seed));
        Self { p, mech, tape }
    }
}

/// Deck alignment measured against a reference signal (as a technician would
/// with a test tape): fixes the playback level and the burst reference.
#[derive(Clone, Copy, Debug)]
pub struct Calibration {
    pub fm_gain: f64,
    pub burst_nominal: f64,
    /// Chroma-path delay relative to luma, baseband samples.
    pub chroma_delay: f64,
}

struct WindowSource {
    first: i64,
    frames: Vec<Arc<Baseband>>,
    blank: Baseband,
}

/// Input kept until a parallel batch can encode it without blocking the caller.
enum PendingInput {
    Picture(Frame),
    Signal(Baseband),
}

impl VideoSource for WindowSource {
    fn fill(&self, bb_start: i64, y: &mut [f32], cu: &mut [f32], cv: &mut [f32]) {
        let n = y.len();
        let mut i = 0;
        while i < n {
            let g = bb_start + i as i64;
            let fr = g.div_euclid(FRAME_BB as i64);
            let off = g.rem_euclid(FRAME_BB as i64) as usize;
            let take = (FRAME_BB - off).min(n - i);
            let rel = fr - self.first;
            let src: &Baseband = if rel >= 0 && (rel as usize) < self.frames.len() { &self.frames[rel as usize] } else { &self.blank };
            y[i..i + take].copy_from_slice(&src.y[off..off + take]);
            cu[i..i + take].copy_from_slice(&src.cu[off..off + take]);
            cv[i..i + take].copy_from_slice(&src.cv[off..off + take]);
            i += take;
        }
    }
}

/// Execution backend selection for tape-playback simulation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ComputeBackend {
    /// Use an attached hardware accelerator when present, falling back to CPU otherwise.
    #[default]
    Auto,
    /// Always run tape-playback simulation on CPU.
    Cpu,
    /// Require an attached hardware accelerator and report an error if unavailable.
    Gpu,
}

/// Host-prepared tape transitions, controls, lateral weights, and resolved per-track overrides
/// for one track window `[g0 .. g0 + len)`.
#[derive(Clone, Debug)]
pub struct TrackControlInput {
    pub track_n: i64,
    pub transitions: Arc<Vec<Transition>>,
    pub warp: Vec<f32>,
    pub dd: Vec<f32>,
    pub mag: Vec<f32>,
    pub lateral: [Vec<f32>; NEIGHBOURS.len()],
    pub head: HeadParams,
    pub interference: InterferenceParams,
    /// The head front end's noise for the track, drawn by the host's generator as the host draws it
    /// (`head::front_end_noise`), so that a backend's noise is the host's sample for sample. `None`
    /// leaves the backend to draw its own.
    pub head_noise: Option<Arc<Vec<f32>>>,
}

/// One active continuous baseband segment returned by a `PlaybackAccel` backend.
#[derive(Clone, Debug)]
pub struct AccelFieldOutput {
    pub bb_start: i64,
    pub luma: Vec<f32>,
    pub cunder: Vec<f32>,
    pub doc_fraction: f32,
    pub carrier_level: f32,
}

/// Summary telemetry for one synthesized active field segment.
#[derive(Clone, Copy, Debug)]
pub struct AccelFieldStats {
    pub bb_start: i64,
    pub doc_fraction: f32,
    pub carrier_level: f32,
}

/// Deferred camera exposure input kept until encoded to `Baseband` on CPU or GPU.
#[derive(Clone)]
pub struct CameraFrameInput {
    pub f0: Arc<Frame>,
    /// `Some(f1)` when queued via `push_fields`; `None` when both fields saw `f0`.
    pub f1: Option<Arc<Frame>>,
    /// Effective lens iris exposure in stops for this frame.
    pub iris_stops: f64,
}

/// Borrowed window of continuous source `Baseband` frames `[first_frame .. first_frame + frames.len())`
/// and optional raw RGB `Frame` / camera inputs supplied to [`PlaybackAccel`].
pub struct BasebandWindow<'a> {
    pub first_frame: i64,
    pub frames: &'a [Arc<Baseband>],
    pub raw_frames: Option<&'a HashMap<i64, Arc<Frame>>>,
    pub camera_frames: Option<&'a HashMap<i64, Arc<CameraFrameInput>>>,
}

/// Acyclic acceleration hook injected into `Session` / `Chain`.
///
/// Implementations live outside `vhsphys-core` (for example in `vhsphys-gpu`) so the core crate
/// stays free of GPU dependencies.
pub trait PlaybackAccel: Send {
    /// Synthesizes active deck segments `fields`, calling `prepare_track` only for tracks missing
    /// from the accelerator's ring cache and `neighbor_transitions` when crosstalk rendering needs
    /// adjacent tracks.
    fn process_segments(
        &mut self,
        fields: &[i64],
        prepare_track: &mut dyn FnMut(i64) -> TrackControlInput,
        neighbor_transitions: &mut dyn FnMut(i64) -> Option<Arc<Vec<Transition>>>,
    ) -> Result<Vec<(i64, AccelFieldOutput)>, String>;

    /// Gives the accelerator the deck supply the session plays with, the lanes on its mains sag and frequency included
    /// (`self.params.deck.supply`; a session hands it over whenever the schedule or the accelerator changes). Returns
    /// `true` when the accelerator follows it. An accelerator that cannot follow supply lanes keeps this default, and
    /// the session then plays on the host whenever the supply has lanes.
    fn set_deck_supply(&mut self, _supply: &super::electronics::SupplyParams) -> bool {
        false
    }

    /// Gives the accelerator the outside world the session plays with, the lanes on it included
    /// (`self.params.interference`; a session hands it over whenever the schedule or the accelerator changes). Returns
    /// `true` when the accelerator follows those lanes in the head's pickup, the video stages and the picture tube. An
    /// accelerator that cannot keeps this default, and the session then plays on the host whenever the schedule has a
    /// lane on the outside world.
    fn set_interference_lanes(&mut self, _itf: &crate::interference_params::InterferenceParams) -> bool {
        false
    }

    /// Returns `true` if the accelerator can record tracks from source `Baseband` frames on
    /// device without running CPU `record_track` or transferring `Transition` vectors.
    fn supports_baseband_record(&self) -> bool {
        false
    }

    /// Returns `true` if the accelerator can encode raw RGB `Frame` inputs into `Baseband` on
    /// device when passed via `BasebandWindow::raw_frames`.
    fn supports_gpu_frame_encode(&self) -> bool {
        false
    }

    /// Returns `true` if the accelerator can run the pickup-tube camera simulation and encode
    /// continuous `Baseband` outputs on device when passed via `BasebandWindow::camera_frames`.
    fn supports_gpu_camera(&self) -> bool {
        false
    }

    /// Returns `true` if the accelerator can decode continuous `Baseband` frames `[k0..k1)` on
    /// device directly from synthesized VRAM field segments.
    fn supports_gpu_decode(&self) -> bool {
        false
    }

    /// Returns `true` if the accelerator can run both baseband decode and CRT beam scan on
    /// device for `[k0..k1)`, returning packed RGB `Frame`s directly.
    fn supports_gpu_crt(&self) -> bool {
        false
    }

    /// Synthesizes active deck segments `fields` directly from continuous source `Baseband`
    /// frames, keeping recorded track transitions resident in device memory across fields.
    fn process_segments_from_baseband(
        &mut self,
        _fields: &[i64],
        _baseband: BasebandWindow<'_>,
        _prepare_controls: &mut dyn FnMut(i64) -> TrackControlInput,
    ) -> Result<Vec<(i64, AccelFieldOutput)>, String> {
        Err("PlaybackAccel does not support on-device baseband recording".to_string())
    }

    /// Synthesizes, stitches, and decodes continuous `Baseband` frames `[k0..k1)` on device
    /// from source `Baseband` or raw `Frame` inputs.
    fn decode_frames_from_baseband(
        &mut self,
        _k0: i64,
        _k1: i64,
        _baseband: BasebandWindow<'_>,
        _prepare_controls: &mut dyn FnMut(i64) -> TrackControlInput,
    ) -> Result<(Vec<Baseband>, Vec<(i64, AccelFieldStats)>), String> {
        Err("PlaybackAccel does not support on-device baseband decoding".to_string())
    }

    /// Runs full on-device playback (`Frame`/`Baseband` -> Record -> Playback -> Decode -> CRT)
    /// for frames `[k0..k1)`, supporting per-frame `InterferenceParams` overrides for CRT magnet automation.
    fn render_frames_from_baseband(
        &mut self,
        _k0: i64,
        _k1: i64,
        _baseband: BasebandWindow<'_>,
        _prepare_controls: &mut dyn FnMut(i64) -> TrackControlInput,
        _crt_interference: &mut dyn FnMut(i64) -> Option<InterferenceParams>,
    ) -> Result<(Vec<Frame>, Vec<(i64, AccelFieldStats)>), String> {
        Err("PlaybackAccel does not support on-device CRT scanning".to_string())
    }
}

/// Window (global RF start, length) of the track recorded/played by head `n`.
fn track_window(n: i64) -> (i64, usize) {
    (switch_time(n) - TRACK_MARGIN_RF as i64, FIELD_RF + 2 * TRACK_MARGIN_RF)
}

/// Render the playback-head RF of track `n`: the track itself plus the
/// neighbouring tracks the head partly overlaps (azimuth crosstalk), with
/// timebase warp, head-to-tape spacing and oxide defects applied, then the
/// head amplifier noise and resonance.
fn render_rf<F>(cx: &Ctx, trans: F, n: i64, auto: Option<&AutomationSchedule>) -> Vec<f32>
where
    F: Fn(i64) -> Option<Arc<Vec<Transition>>>,
{
    let p = &cx.p;
    let (g0, len) = track_window(n);
    let (hp, tracking, itf, tension_terms) = resolve_track_state(p, n, auto);
    let (ctl, w) = sample_track_controls(cx, n, &hp, &tracking, tension_terms.as_ref(), auto, g0, len);
    let h0 = hp.h0_samples();
    let mut buf = vec![0.0f32; len];
    render_pulses(
        &trans(n).expect("record task dependency"),
        0.0,
        &ctl,
        Some(&w[2]),
        h0,
        &mut buf,
    );
    if hp.azimuth_error_deg > 0.0 {
        let mean_w = w[2].iter().sum::<f32>() as f64 / w[2].len() as f64;
        azimuth_smooth(&mut buf, hp.width_um * mean_w, hp.azimuth_error_deg);
    }
    // neighbours: opposite azimuth (n +/- 1) is smoothed by the 12 degree sinc
    // law, same azimuth (n +/- 2) is read at full strength (ghost field)
    let mut nb_ctl: Option<Controls> = None;
    for (k, &j) in NEIGHBOURS.iter().enumerate() {
        if j == 0 {
            continue;
        }
        let wmax = w[k].iter().cloned().fold(0.0f32, f32::max);
        let Some(tr) = trans(n + j) else { continue };
        if wmax < 0.003 {
            continue;
        }
        let nctl = nb_ctl.get_or_insert_with(|| {
            let mut c = ctl.clone();
            c.mag.iter_mut().for_each(|v| *v = 1.0);
            c
        });
        let mut nb = vec![0.0f32; len];
        render_pulses(&tr, -(j as f64) * p.speed.adjacent_track_offset_rf(), nctl, Some(&w[k]), h0, &mut nb);
        if j.abs() % 2 == 1 {
            azimuth_smooth(&mut nb, hp.width_um * wmax as f64, 2.0 * AZIMUTH_DEG);
        }
        for (a, b) in buf.iter_mut().zip(nb.iter()) {
            *a += *b;
        }
    }
    if itf.head_magnet_on() {
        // A magnet at the drum saturates the head core and erases part of the track: the tape
        // signal falls, the amplifier noise does not, so this goes in before the front end. The
        // gain changes on the time scale of the approach (seconds): one value per track.
        let t_mid = (g0 + (len / 2) as i64) as f64 / FS_RF;
        let gain = head_signal_gain(&itf, t_mid) as f32;
        for v in buf.iter_mut() {
            *v *= gain;
        }
    }
    let mut rng = Rng::new(p.seed, STREAM_HEAD, n);
    head_front_end(&mut buf, &hp, &mut rng);
    if itf.rf_on() {
        // What the head leads pick up is compared with the nominal, unworn head signal: a worn
        // head sees relatively more of it.
        rf_pickup_add(&itf, g0, &mut buf, nominal_fm_amplitude(NOMINAL_CARRIER_HZ, hp.h0_samples()));
    }
    buf
}

/// Head, tracking and interference parameters of track `n`, with the automation applied.
fn resolve_track_state(
    p: &Params,
    n: i64,
    auto: Option<&AutomationSchedule>,
) -> (HeadParams, TrackingParams, InterferenceParams, Option<TensionTerms>) {
    let mut hp = p.heads[n.rem_euclid(2) as usize].clone();
    let mut tracking = p.tracking.clone();
    let mut itf = p.interference.clone();
    // The tape-edge lift and the transport terms of this track when a tension lane moves them.
    let mut tension_terms: Option<TensionTerms> = None;

    if let Some(schedule) = auto {
        let frame_pos = n as f64 / 2.0;
        // The clog and tension lanes move the condition's own knobs, so they act on the configured
        // values before the offsets below are added on top.
        let knobs = p.transport_knobs.clone().unwrap_or_default();
        if n.rem_euclid(2) as usize == knobs.clog_head {
            if let Some(lane) = schedule.value_at("head_clog", frame_pos) {
                (hp.extra_spacing_um, hp.gain) = knobs.clog_moved(hp.extra_spacing_um, hp.gain, lane);
            }
        }
        if let Some(lane) = schedule.value_at("tension_error", frame_pos) {
            if lane != 0.0 {
                let configured = TensionTerms {
                    edge_top_um: p.tape.edge_top_um,
                    edge_bottom_um: p.tape.edge_bottom_um,
                    tension_ns: p.mech.tension_ns,
                    flag_us: p.mech.flag_us,
                    switch_us: p.mech.switch_us,
                };
                tension_terms = Some(knobs.tension_moved(&configured, lane));
            }
        }
        if let Some(off) = schedule.tracking_offset(frame_pos) {
            tracking.offset_um += off;
        }
        if let Some(wander) = schedule.value_at("tracking_wander_um", frame_pos) {
            tracking.wander_um += wander;
        }
        if let Some(slope) = schedule.value_at("tracking_slope_um", frame_pos) {
            tracking.slope_um += slope;
        }
        if let Some(bow) = schedule.value_at("tracking_bow_um", frame_pos) {
            tracking.bow_um += bow;
        }
        if let Some(sp) = schedule.head_spacing(frame_pos) {
            hp.extra_spacing_um += sp;
        }
        if let Some(wear) = schedule.head_wear(frame_pos) {
            hp.extra_spacing_um += HEAD_WEAR_SPACING_UM * wear;
            hp.h0_um += HEAD_WEAR_H0_UM * wear;
            hp.gain *= (1.0 - HEAD_WEAR_GAIN_LOSS * wear).max(0.0);
        }
        if let Some(gain_mod) = schedule.value_at("head_gain", frame_pos) {
            hp.gain *= gain_mod;
        }
        if let Some(dh0) = schedule.value_at("h0_um", frame_pos) {
            hp.h0_um += dh0;
        }
        if let Some(az) = schedule.value_at("azimuth_error_deg", frame_pos) {
            hp.azimuth_error_deg += az;
        }
        if let Some(dist_cm) = schedule.head_magnet_cm(frame_pos) {
            itf.head_magnet.distance_m = dist_cm / 100.0;
            if itf.head_magnet.kind == MagnetKind::Absent {
                itf.head_magnet.kind = MagnetKind::Neodymium;
            }
        }
        // automation adds to what the head model was configured with and can drive a value out of its range
        hp.h0_um = hp.h0_um.max(MIN_AUTOMATED_H0_UM);
        hp.extra_spacing_um = hp.extra_spacing_um.max(0.0);
        hp.gain = hp.gain.max(0.0);
        tracking.wander_um = tracking.wander_um.max(0.0);
    }

    (hp, tracking, itf, tension_terms)
}

/// Timebase warp, spacing and magnetisation controls and the lateral weights of track `n`.
fn sample_track_controls(
    cx: &Ctx,
    n: i64,
    hp: &HeadParams,
    tracking: &TrackingParams,
    tension_terms: Option<&TensionTerms>,
    auto: Option<&AutomationSchedule>,
    g0: i64,
    len: usize,
) -> (Controls, [Vec<f32>; NEIGHBOURS.len()]) {
    let p = &cx.p;
    let mut ctl = Controls::new(len);
    match tension_terms {
        Some(t) => cx.mech.fill_warp_with(n, g0, MechTerms { tension_ns: t.tension_ns, flag_us: t.flag_us, switch_us: t.switch_us }, &mut ctl),
        None => cx.mech.fill_warp(n, g0, &mut ctl),
    }
    if let Some(schedule) = auto {
        let frame_pos = n as f64 / 2.0;
        if let Some(tension) = schedule.tension(frame_pos) {
            if tension != 0.0 {
                let tf = p.mech.flag_lines * RF_PER_LINE as f64;
                let extra_flag = TENSION_SKEW_S * (-tension).max(0.0);
                let g_in = switch_time(n);
                for (i, w) in ctl.warp.iter_mut().enumerate() {
                    let g = g0 + (i * STRIDE) as i64;
                    if g >= g_in {
                        *w += (extra_flag * FS_RF * (-((g - g_in) as f64) / tf).exp()) as f32;
                    }
                }
            }
        }
    }
    match tension_terms {
        Some(t) => cx.tape.paint_with(n, g0, hp.width_um, t.edge_top_um, t.edge_bottom_um, &mut ctl),
        None => cx.tape.paint(n, g0, hp.width_um, &mut ctl),
    }
    if hp.extra_spacing_um != 0.0 {
        for v in ctl.dd.iter_mut() {
            *v += hp.extra_spacing_um as f32;
        }
    }
    let w = lateral_weights(tracking, p.speed, hp.width_um, p.seed, n, len, g0);
    (ctl, w)

}

/// Assemble host-prepared track controls, lateral weights, and per-track overrides without transitions.
fn prepare_track_controls(
    cx: &Ctx,
    n: i64,
    auto: Option<&AutomationSchedule>,
) -> TrackControlInput {
    let (g0, len) = track_window(n);
    let (hp, tracking, itf, tension_terms) = resolve_track_state(&cx.p, n, auto);
    let (ctl, lateral) = sample_track_controls(cx, n, &hp, &tracking, tension_terms.as_ref(), auto, g0, len);
    let head_noise = Some(Arc::new(front_end_noise(&mut Rng::new(cx.p.seed, STREAM_HEAD, n), len)));
    TrackControlInput {
        track_n: n,
        transitions: Arc::new(Vec::new()),
        warp: ctl.warp,
        dd: ctl.dd,
        mag: ctl.mag,
        lateral,
        head: hp,
        interference: itf,
        head_noise,
    }
}

/// Assemble host-prepared track inputs for an external `PlaybackAccel` implementation.
fn prepare_track_input(
    cx: &Ctx,
    trans: &HashMap<i64, Arc<Vec<Transition>>>,
    n: i64,
    auto: Option<&AutomationSchedule>,
) -> TrackControlInput {
    let mut input = prepare_track_controls(cx, n, auto);
    input.transitions = Arc::clone(&trans[&n]);
    input
}

fn precompute_controls_range(
    cx: &Ctx,
    auto: Option<&AutomationSchedule>,
    prepared: &mut HashSet<i64>,
    min_trk: i64,
    max_trk: i64,
) -> HashMap<i64, TrackControlInput> {
    let need_trk: Vec<i64> = (min_trk..=max_trk).filter(|n| !prepared.contains(n)).collect();
    let out: HashMap<i64, TrackControlInput> = need_trk
        .par_iter()
        .map(|&n| (n, prepare_track_controls(cx, n, auto)))
        .collect();
    prepared.extend(need_trk);
    out
}

/// Intermediate signals for analysis.
pub struct DebugField {
    pub doc_fraction: f32,
    pub carrier_level: f32,
    pub g0: i64,
    pub bb_start: i64,
    pub n_transitions: usize,
    pub rf: Vec<f32>,
    pub luma: Vec<f32>,
    pub cunder: Vec<f32>,
}

struct SegMid {
    bb_start: i64,
    luma: Vec<f32>,
    cunder: Vec<f32>,
    /// Fraction of the field during which the dropout compensator was active.
    doc_fraction: f32,
    /// RMS-based carrier amplitude at the limiter input (1.0 = alignment level).
    carrier_level: f32,
}

/// The picture tube's interference for frame `k` when the schedule moves the magnet, `None` when it does not.
fn crt_interference_for_frame(
    base: &InterferenceParams,
    auto: Option<&AutomationSchedule>,
    k: i64,
) -> Option<InterferenceParams> {
    let schedule = auto?;
    let mut itf = base.clone();
    let mut changed = false;
    if let Some(angle) = schedule.value_at("crt_magnet_angle_deg", k as f64) {
        itf.crt.magnet.angle_deg = angle;
        changed = true;
    }
    if let Some(dist_cm) = schedule.value_at("crt_magnet_cm", k as f64) {
        itf.crt.magnet.rho_m = dist_cm / 100.0;
        changed = true;
    }
    if let Some(z_cm) = schedule.value_at("crt_magnet_z_cm", k as f64) {
        itf.crt.magnet.z_m = z_cm / 100.0;
        changed = true;
    }
    if !changed {
        return None;
    }
    if itf.crt.magnet.kind == MagnetKind::Absent {
        itf.crt.magnet.kind = MagnetKind::Neodymium;
    }
    Some(itf)
}

/// Scan decoded continuous video through the picture tube as the final signal step.
fn scan_frame(
    bb: &Baseband,
    k: i64,
    base: &InterferenceParams,
    auto: Option<&AutomationSchedule>,
) -> Frame {
    match crt_interference_for_frame(base, auto, k) {
        Some(itf) => crt::scan_to_frame(bb, k, &itf),
        None => crt::scan_to_frame(bb, k, base),
    }
}

fn segment<F>(p: &Params, rf: F, n: i64) -> SegMid
where
    F: Fn(i64) -> Option<Arc<Vec<f32>>>,
{
    let w = SEGMENT_WARM_RF as i64;
    let (g_a, g_b) = (switch_time(n), switch_time(n + 1));
    let (s0, s1) = (g_a - w, g_b + w);
    let mut buf = Vec::with_capacity((s1 - s0) as usize);
    // The head-switched RF is three contiguous runs, one per track, so look each track up once.
    let mut push_run = |m: i64, lo: i64, hi: i64| {
        let (gr, _) = track_window(m);
        buf.extend_from_slice(
            &rf(m).expect("RF task dependency")[(lo - gr) as usize..(hi - gr) as usize],
        );
    };
    push_run(n - 1, s0, g_a);
    push_run(n, g_a, g_b);
    push_run(n + 1, g_b, s1);
    let out = process_segment(&buf, &p.deck, s0);
    let (a, b) = ((w as usize) / OS, (w as usize + FIELD_RF) / OS);
    let doc = out.dropout[a..b].iter().map(|v| *v as f32).sum::<f32>() / (b - a) as f32;
    let mid = &buf[w as usize..w as usize + FIELD_RF];
    let rms = (mid.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / mid.len() as f64).sqrt();
    SegMid {
        bb_start: g_a / OS as i64,
        luma: out.luma[a..b].to_vec(),
        cunder: out.cunder[a..b].to_vec(),
        doc_fraction: doc,
        carrier_level: (rms * 2f64.sqrt() * p.deck.fm_gain) as f32,
    }
}

/// Measure the deck alignment on a clean synthetic signal.
pub fn calibrate(p: &Params) -> Calibration {
    // clean heads, nominal deck, black picture with sync + burst on every line
    let mut clean = p.clone();
    for h in clean.heads.iter_mut() {
        // The bench alignment is made with the deck's own heads; a narrower head gives less signal
        // and the alignment takes that up.
        *h = HeadParams { width_um: h.width_um, cnr_db: 400.0, media_am_noise: 0.0, ..HeadParams::default() };
    }
    clean.deck = DeckParams::default();
    clean.tape = TapeParams::default();
    clean.mech = MechParams::none();
    clean.tracking = TrackingParams::default();
    // the alignment is done on the bench, away from phones, transmitters and magnets
    clean.interference = InterferenceParams::default();
    let cx = Ctx::new(clean.clone());
    let black = Arc::new(encode_frame(&Frame::new(ACTIVE_W, ACTIVE_H)));
    let src = WindowSource { first: -2, frames: vec![black.clone(); 8], blank: Baseband::blank() };
    let n = 2i64;
    let (g0, len) = track_window(n);
    let tr = record_track(&src, &clean.record, (n % 2) as usize, g0, len);
    let mut trans = HashMap::new();
    trans.insert(n, Arc::new(tr));
    let mut rf = render_rf(&cx, |m| trans.get(&m).cloned(), n, None);
    // equaliser, then measure the carrier amplitude on the black active area
    let mut x = rf.clone();
    for &(f, q, g) in &clean.deck.eq_peaks {
        crate::dsp::Biquad::peaking(f, q, g, FS_RF).process(&mut x);
    }
    // choose lines well inside the active picture of the field
    let line0 = (60 * RF_PER_LINE) as i64 + (switch_time(n) - g0) + SWITCH_LEAD_RF as i64;
    let seg = &x[line0 as usize..line0 as usize + 40 * RF_PER_LINE];
    let rms = (seg.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / seg.len() as f64).sqrt();
    let fm_gain = 1.0 / (rms * 2f64.sqrt());

    // burst magnitude through the whole chain
    let mut deck = clean.deck.clone();
    deck.fm_gain = fm_gain;
    let out = process_segment(&rf, &deck, g0);
    let view = StreamView { bb0: g0 / OS as i64, luma: &out.luma, cunder: &out.cunder };
    // demodulate 30 lines in the middle of the field; find where the burst
    // actually lands (path delay) and how large it is there
    let start = (g0 / OS as i64) + (100 * BB_PER_LINE) as i64;
    let line_start = (start / BB_PER_LINE as i64 + 1) * BB_PER_LINE as i64;
    let dp = DecodeParams::default();
    let (re, im) = demod_chroma(&view, line_start - 200, 30 * BB_PER_LINE + 400, &dp);
    let (mut wsum, mut csum) = (0.0f64, 0.0f64);
    for l in 2..28 {
        for c in 40..200 {
            let i = 200 + l * BB_PER_LINE + c;
            let m2 = (re[i] as f64).powi(2) + (im[i] as f64).powi(2);
            wsum += m2;
            csum += m2 * c as f64;
        }
    }
    let centroid = csum / wsum;
    let chroma_delay = centroid - (BURST_START + BURST_LEN / 2) as f64;
    let (mut acc, mut cnt) = (0.0, 0);
    for l in 2..28 {
        let b0 = 200 + l * BB_PER_LINE + BURST_MEASURE_START + chroma_delay.round() as usize;
        let (mut br, mut bi) = (0.0f64, 0.0f64);
        for i in 0..BURST_MEASURE_LEN {
            br += re[b0 + i] as f64;
            bi += im[b0 + i] as f64;
        }
        acc += (br * br + bi * bi).sqrt() / BURST_MEASURE_LEN as f64;
        cnt += 1;
    }
    rf.clear();
    Calibration { fm_gain, burst_nominal: acc / cnt as f64, chroma_delay }
}

/// Streaming session.
pub struct Session {
    pub params: Params,
    cx: Ctx,
    pub cal: Calibration,
    /// The camera stage, built only when there is a tube. Its memory (the charge on the tube
    /// targets) starts at dark equilibrium when the session starts, so a render that starts
    /// part-way into a clip with the tube on needs a pre-roll of frames before its first
    /// output frame to match a render of the whole clip.
    camera: Option<CameraTube>,
    /// Optional parameter automation schedule for time-varying curves. A session reads it in four places: `push`
    /// takes the camera's `iris_stops` and its tube's temperature, beam ratio and blooming, `render_rf` the tracking,
    /// head and transport tracks, `process` the picture tube's `crt_magnet_*` tracks, and the outside world's tracks
    /// reach the head's pickup, the video stages and the tube as the lanes of `params.interference`. A session in a
    /// `Chain` holds only the part of the schedule that belongs to it.
    pub automation: Option<Arc<AutomationSchedule>>,
    /// Execution backend preference (`Auto`, `Cpu`, or `Gpu`).
    pub backend: ComputeBackend,
    accel: Option<Box<dyn PlaybackAccel>>,
    /// Whether the attached accelerator follows the lanes on the deck's supply (false without an accelerator).
    accel_follows_supply: bool,
    /// Whether the attached accelerator follows the lanes on the outside world (false without an accelerator).
    accel_follows_interference: bool,
    frames: VecDeque<Arc<Baseband>>,
    /// Inputs queued for the host, all older than any input held for the accelerator below.
    pending_inputs: Vec<PendingInput>,
    /// Pictures held for an accelerator that encodes them on the device, by frame index.
    raw_frames: HashMap<i64, Arc<Frame>>,
    /// Camera exposures held for an accelerator that runs the tube on the device, by frame index.
    raw_camera_frames: HashMap<i64, Arc<CameraFrameInput>>,
    /// The iris the camera takes the next frame with.
    camera_iris_stops: f64,
    first_idx: i64,
    pushed: i64,
    finished: bool,
    next_out: i64,
    trans: HashMap<i64, Arc<Vec<Transition>>>,
    rf: HashMap<i64, Arc<Vec<f32>>>,
    seg: HashMap<i64, Arc<SegMid>>,
    gpu_tracks_prepared: HashSet<i64>,
}

impl Session {
    pub fn new(params: Params) -> Self {
        Self::with_start(params, 0)
    }

    /// Start the session at absolute frame `start` of the timeline. Tape
    /// position, defects and timebase error are functions of the absolute frame
    /// index, so a plugin host can render any part of a clip and get the same
    /// tape every time. Frames pushed are numbered from `start`.
    pub fn with_start(params: Params, start: i64) -> Self {
        let cal = calibrate(&params);
        let mut params = params;
        params.deck.fm_gain = cal.fm_gain;
        params.decode.burst_nominal = cal.burst_nominal;
        params.decode.burst_boost = params.record.burst_boost as f64;
        params.decode.chroma_delay = cal.chroma_delay;
        let camera = CameraTube::seeded(&params.camera, params.seed);
        let camera_iris_stops = params.camera.iris_stops;
        let cx = Ctx::new(params.clone());
        Self {
            params,
            cx,
            cal,
            camera,
            automation: None,
            backend: ComputeBackend::Auto,
            accel: None,
            accel_follows_supply: false,
            accel_follows_interference: false,
            frames: VecDeque::new(),
            pending_inputs: Vec::new(),
            raw_frames: HashMap::new(),
            raw_camera_frames: HashMap::new(),
            camera_iris_stops,
            first_idx: start,
            pushed: start,
            finished: false,
            next_out: start,
            trans: HashMap::new(),
            rf: HashMap::new(),
            seg: HashMap::new(),
            gpu_tracks_prepared: HashSet::new(),
        }
    }

    /// Set the schedule this session reads. The session reads all of it: the camera track (when the session has a
    /// camera tube), the tracking and head tracks, the picture tube's magnet tracks and the outside world's tracks.
    pub fn set_automation(&mut self, schedule: Option<AutomationSchedule>) {
        self.set_shared_automation(schedule.map(Arc::new));
    }

    /// As `set_automation`, for a schedule shared with other sessions (the decks of a rack).
    pub fn set_shared_automation(&mut self, schedule: Option<Arc<AutomationSchedule>>) {
        self.automation = schedule;
        self.attach_lanes();
    }

    /// Give the outside world and the deck's supply the lanes of the schedule this session now holds (none for no schedule,
    /// or one without such tracks), in the parameters the picture tube and the decoder read and in those the head's signal
    /// is rendered from. The context the RF is rendered from holds its own copy of the parameters, so both are set. The
    /// supply lanes move the knobs the condition gave, so parameters that did not come from a condition get none.
    fn attach_lanes(&mut self) {
        let lanes = self.automation.as_deref().and_then(|s| InterferenceLanes::from_schedule(s, FRAME_RATE)).map(Arc::new);
        self.params.interference.lanes = lanes.clone();
        self.cx.p.interference.lanes = lanes;
        let supply = match (&self.params.supply_knobs, self.automation.as_deref()) {
            (Some(knobs), Some(schedule)) => SupplyLanes::from_schedule(knobs.clone(), schedule, FRAME_RATE).map(Arc::new),
            _ => None,
        };
        self.params.deck.supply.lanes = supply.clone();
        self.cx.p.deck.supply.lanes = supply;
        self.hand_lanes_to_accel();
    }

    /// Give the attached accelerator the deck's supply and the outside world as they now stand and note whether it
    /// follows each, whichever of the schedule and the accelerator came first.
    fn hand_lanes_to_accel(&mut self) {
        (self.accel_follows_supply, self.accel_follows_interference) = match self.accel.as_mut() {
            Some(accel) => (
                accel.set_deck_supply(&self.params.deck.supply),
                accel.set_interference_lanes(&self.params.interference),
            ),
            None => (false, false),
        };
    }

    pub fn with_automation(mut self, schedule: AutomationSchedule) -> Self {
        self.set_automation(Some(schedule));
        self
    }

    /// Select whether tape playback prefers an attached accelerator, CPU, or requires GPU.
    pub fn set_backend(&mut self, backend: ComputeBackend) {
        self.backend = backend;
    }

    /// Builder variant of [`Session::set_backend`].
    pub fn with_backend(mut self, backend: ComputeBackend) -> Self {
        self.set_backend(backend);
        self
    }

    /// Attach or detach an external hardware playback accelerator.
    pub fn set_playback_accel(&mut self, accel: Option<Box<dyn PlaybackAccel>>) {
        self.accel = accel;
        self.gpu_tracks_prepared.clear();
        self.hand_lanes_to_accel();
    }

    /// Builder variant of [`Session::set_playback_accel`].
    pub fn with_playback_accel(mut self, accel: Box<dyn PlaybackAccel>) -> Self {
        self.set_playback_accel(Some(accel));
        self
    }

    /// Returns whether a playback accelerator is currently attached to this session.
    pub fn has_playback_accel(&self) -> bool {
        self.accel.is_some()
    }

    /// Returns cached `(carrier_level, doc_fraction)` telemetry for field `field_n`, if still retained.
    pub fn field_stats(&self, field_n: i64) -> Option<(f32, f32)> {
        self.seg.get(&field_n).map(|s| (s.carrier_level, s.doc_fraction))
    }

    /// The attached accelerator, when the backend lets it run and it records from the source signal on the device.
    fn device_recorder(&self) -> Option<&dyn PlaybackAccel> {
        if !self.accel_may_run() {
            return None;
        }
        self.accel.as_deref().filter(|a| a.supports_baseband_record())
    }

    /// Whether an attached accelerator may play the tape: the backend allows it and the device follows every lane of
    /// the schedule. A device that does not follow the lanes on the outside world, or those on the deck's supply, leaves
    /// a schedule with such lanes to the host.
    fn accel_may_run(&self) -> bool {
        self.backend != ComputeBackend::Cpu && self.accel.is_some() && self.lanes_unsupported_on_device().is_none()
    }

    /// The first group of lanes in the schedule that the accelerator does not follow, if any.
    fn lanes_unsupported_on_device(&self) -> Option<&'static str> {
        if self.outside_world_lanes_need_host() {
            Some("the outside world")
        } else if self.params.deck.supply.lanes.is_some() && !self.accel_follows_supply {
            Some("the deck's power supply")
        } else {
            None
        }
    }

    /// Whether the schedule holds a lane on the outside world that only the host follows: false once the accelerator
    /// follows them. The mains frequency lane is the supply's as well (`mains_hz` names both), and it moves nothing
    /// outside the deck unless a ground loop, a stray field or a dimmer is there to hum at that frequency, so on its own
    /// over a quiet room it asks nothing of an accelerator that does not follow the outside world's lanes.
    fn outside_world_lanes_need_host(&self) -> bool {
        if self.accel_follows_interference {
            return false;
        }
        let itf = &self.params.interference;
        let Some(lanes) = itf.lanes.as_deref() else {
            return false;
        };
        let mains_is_read = itf.ground_on() || itf.stray_on() || itf.dimmer_on();
        if lanes.mains_hz.is_some() && !mains_is_read {
            let mut others = lanes.clone();
            others.mains_hz = None;
            !others.is_empty()
        } else {
            true
        }
    }

    /// Whether the schedule moves the camera tube's operating point, which only the host's tube follows.
    fn camera_operating_point_automated(&self) -> bool {
        self.automation.as_deref().is_some_and(|auto| {
            CAMERA_OPERATING_POINT_TRACKS.iter().any(|name| auto.tracks.contains_key(*name))
        })
    }

    /// Pictures go to the device unencoded when the accelerator encodes them there.
    fn defer_pictures(&self) -> bool {
        self.device_recorder().is_some_and(|a| a.supports_gpu_frame_encode())
    }

    /// Camera exposures go to the device when the accelerator runs the tube there.
    fn defer_camera(&self) -> bool {
        !self.camera_operating_point_automated() && self.device_recorder().is_some_and(|a| a.supports_gpu_camera())
    }

    /// Take the iris for the frame about to be pushed from the schedule, and hand it to the host's tube.
    fn update_camera_iris(&mut self) -> f64 {
        if let Some(d_iris) = self.automation.as_deref().and_then(|auto| auto.iris_stops(self.pushed as f64)) {
            self.camera_iris_stops = self.params.camera.iris_stops + d_iris;
            if let Some(cam) = self.camera.as_mut() {
                cam.set_iris_stops(self.camera_iris_stops);
            }
        }
        self.camera_iris_stops
    }

    /// An input for the host must not overtake inputs held for the device, so those are encoded here first.
    fn settle_deferred(&mut self) {
        if !self.raw_frames.is_empty() || !self.raw_camera_frames.is_empty() {
            self.materialize_cpu_baseband();
        }
    }

    fn push_frame_or_fields(&mut self, f0: &Frame, f1: Option<&Frame>) {
        let iris_stops = self.update_camera_iris();
        self.update_camera_operating_point();
        if self.camera.is_some() {
            if self.defer_camera() {
                self.raw_camera_frames.insert(
                    self.pushed,
                    Arc::new(CameraFrameInput {
                        f0: Arc::new(f0.clone()),
                        f1: f1.map(|f| Arc::new(f.clone())),
                        iris_stops,
                    }),
                );
                self.pushed += 1;
                return;
            }
            self.settle_deferred();
            let camera = self.camera.as_mut().expect("checked above");
            let bb = match f1 {
                Some(f1) => camera.encode_fields(f0, f1),
                None => camera.encode_baseband(f0),
            };
            self.push_baseband(bb);
            return;
        }
        let picture = match f1 {
            Some(f1) => weave_fields(f0, f1),
            None => f0.clone(),
        };
        if self.defer_pictures() {
            self.raw_frames.insert(self.pushed, Arc::new(picture));
        } else {
            self.settle_deferred();
            self.pending_inputs.push(PendingInput::Picture(picture));
        }
        self.pushed += 1;
    }

    /// Move the camera tube's temperature, beam ratio and blooming to the look's values plus the lanes at this frame.
    /// A knob with no lane keeps the look's value, and a session whose schedule has none of the three leaves the tube
    /// alone.
    fn update_camera_operating_point(&mut self) {
        let Some(auto) = &self.automation else { return };
        let frame = self.pushed as f64;
        let temperature = auto.value_at("camera_temperature_c", frame);
        let beam_ratio = auto.value_at("camera_beam_ratio", frame);
        let blooming = auto.value_at("camera_blooming", frame);
        if temperature.is_none() && beam_ratio.is_none() && blooming.is_none() {
            return;
        }
        let Some(cam) = self.camera.as_mut() else { return };
        let knobs = &self.params.camera;
        cam.set_operating_point(
            knob_with_lane(knobs.beam_ratio, beam_ratio, CAMERA_BEAM_RATIO_RANGE),
            knob_with_lane(knobs.temperature_c, temperature, CAMERA_TEMPERATURE_RANGE_C),
            knob_with_lane(knobs.blooming, blooming, CAMERA_BLOOMING_RANGE),
        );
    }

    /// Queue an input frame (must be ACTIVE_W x ACTIVE_H RGB).
    pub fn push(&mut self, f: &Frame) {
        self.push_frame_or_fields(f, None);
    }

    /// Queue two consecutive fields (sampled at t0 and t1 = t0 + 1/field_rate) as one
    /// interlaced frame. With a camera tube on, `camera.encode_fields(f0, f1)` holds each
    /// picture over its own field interval so the scanned target integrates `f0` then `f1`
    /// without weaving. Without a camera tube, the fields are woven first and encoded as a
    /// frame (`encode_frame(&weave_fields(f0, f1))`). Camera automation applies as for `push`.
    pub fn push_fields(&mut self, f0: &Frame, f1: &Frame) {
        self.push_frame_or_fields(f0, Some(f1));
    }

    /// Queue a continuous `Baseband` frame directly (used when dubbing from an upstream VCR deck
    /// in `Chain` without converting to an intermediate `u8` RGB `Frame` or running through a camera).
    pub fn push_baseband(&mut self, bb: Baseband) {
        self.settle_deferred();
        self.pending_inputs.push(PendingInput::Signal(bb));
        self.pushed += 1;
    }

    /// Tell the session no more frames will arrive.
    pub fn finish(&mut self) {
        self.finished = true;
    }

    /// Number of output frames that can be produced right now.
    pub fn ready(&self) -> i64 {
        self.ready_with(0)
    }

    /// Output frames that would be ready if `extra` more frames were pushed. Frame `k`
    /// needs input up to frame `k + LOOKAHEAD - 1`, unless the clip is finished.
    fn ready_with(&self, extra: i64) -> i64 {
        let pushed = self.pushed + extra;
        let end = if self.finished { pushed } else { pushed - LOOKAHEAD + 1 };
        (end - self.next_out).max(0)
    }

    /// Input frames still to be pushed before `out` output frames are ready.
    fn input_needed(&self, out: i64) -> i64 {
        if self.finished || out <= 0 {
            return 0;
        }
        (self.next_out + out + LOOKAHEAD - 1 - self.pushed).max(0)
    }

    /// Encode the inputs queued for the host, in parallel, onto the end of the source window.
    fn encode_pending(&mut self) {
        let pending = std::mem::take(&mut self.pending_inputs);
        self.frames.extend(
            pending
                .into_par_iter()
                .map(|input| match input {
                    PendingInput::Picture(frame) => encode_frame(&frame),
                    PendingInput::Signal(signal) => signal,
                })
                .map(Arc::new)
                .collect::<Vec<_>>(),
        );
    }

    /// Encode every queued input on the host, including those held for the device, so the source
    /// window covers every pushed frame.
    pub fn materialize_cpu_baseband(&mut self) {
        self.encode_pending();
        if !self.raw_frames.is_empty() {
            let mut held: Vec<(i64, Arc<Frame>)> = self.raw_frames.drain().collect();
            held.sort_unstable_by_key(|(idx, _)| *idx);
            let end = self.first_idx + self.frames.len() as i64;
            let encoded: Vec<Arc<Baseband>> = held
                .into_par_iter()
                .filter(|(idx, _)| *idx >= end)
                .map(|(_, f)| Arc::new(encode_frame(&f)))
                .collect();
            self.frames.extend(encoded);
        }
        if !self.raw_camera_frames.is_empty() {
            let mut held: Vec<(i64, Arc<CameraFrameInput>)> = self.raw_camera_frames.drain().collect();
            held.sort_unstable_by_key(|(idx, _)| *idx);
            let end = self.first_idx + self.frames.len() as i64;
            // the tube carries charge from one exposure to the next, so it takes them in order
            if let Some(camera) = self.camera.as_mut() {
                for (idx, inp) in held {
                    if idx < end {
                        continue;
                    }
                    camera.set_iris_stops(inp.iris_stops);
                    let bb = match inp.f1 {
                        Some(ref f1) => camera.encode_fields(&inp.f0, f1),
                        None => camera.encode_baseband(&inp.f0),
                    };
                    self.frames.push_back(Arc::new(bb));
                }
            }
        }
    }

    /// Run every needed stage in one graph so a worker can move directly to the next ready stage.
    fn process_inner(&mut self, max_frames: usize, scan: bool) -> Result<(i64, Vec<Baseband>, Vec<Frame>), String> {
        if self.backend == ComputeBackend::Gpu && self.accel.is_none() {
            return Err("ComputeBackend::Gpu requested, but no PlaybackAccel is attached".to_string());
        }
        if self.backend == ComputeBackend::Gpu {
            if let Some(group) = self.lanes_unsupported_on_device() {
                return Err(format!("ComputeBackend::Gpu requested, but the device does not follow lanes on {group}"));
            }
        }
        let count = (self.ready() as usize).min(max_frames) as i64;
        if count == 0 {
            self.encode_pending();
            return Ok((self.next_out, vec![], vec![]));
        }
        let (k0, k1) = (self.next_out, self.next_out + count);
        let use_gpu = self.accel_may_run();
        let recorder = self.device_recorder();
        let use_gpu_vram_record = recorder.is_some();
        let use_gpu_decode = recorder.is_some_and(|a| a.supports_gpu_decode());
        let use_gpu_crt = scan && recorder.is_some_and(|a| a.supports_gpu_crt());
        let use_gpu_frame_encode = recorder.is_some_and(|a| a.supports_gpu_frame_encode());
        let use_gpu_camera = recorder.is_some_and(|a| a.supports_gpu_camera());
        if (!use_gpu_frame_encode && !self.raw_frames.is_empty())
            || (!use_gpu_camera && !self.raw_camera_frames.is_empty())
        {
            self.materialize_cpu_baseband();
        } else {
            self.encode_pending();
        }

        if use_gpu_crt || use_gpu_decode {
            let mut precomputed = precompute_controls_range(
                &self.cx,
                self.automation.as_deref(),
                &mut self.gpu_tracks_prepared,
                2 * k0 - 1,
                2 * k1 + 1,
            );
            let first_frame = self.first_idx;
            let cx = &self.cx;
            let auto = self.automation.as_deref();
            let base_itf = &self.params.interference;
            let window = BasebandWindow {
                first_frame,
                frames: self.frames.make_contiguous(),
                raw_frames: Some(&self.raw_frames),
                camera_frames: Some(&self.raw_camera_frames),
            };
            let accel = self.accel.as_mut().expect("checked is_some above");
            let mut prepare = |track_n| {
                precomputed
                    .remove(&track_n)
                    .unwrap_or_else(|| prepare_track_controls(cx, track_n, auto))
            };
            let (bbs, frames, field_stats) = if use_gpu_crt {
                let (frames, stats) = accel.render_frames_from_baseband(
                    k0,
                    k1,
                    window,
                    &mut prepare,
                    &mut |k| crt_interference_for_frame(base_itf, auto, k),
                )?;
                (Vec::new(), frames, stats)
            } else {
                let (bbs, stats) = accel.decode_frames_from_baseband(k0, k1, window, &mut prepare)?;
                let frames = if scan {
                    bbs.par_iter()
                        .enumerate()
                        .map(|(i, bb)| scan_frame(bb, k0 + i as i64, base_itf, auto))
                        .collect()
                } else {
                    Vec::new()
                };
                (bbs, frames, stats)
            };
            self.record_accel_field_stats(field_stats);
            self.next_out = k1;
            self.evict_consumed();
            return Ok((k0, bbs, frames));
        }

        if use_gpu {
            if !use_gpu_vram_record {
                // the accelerator plays back transitions recorded on the host
                let src = WindowSource {
                    first: self.first_idx,
                    frames: self.frames.iter().cloned().collect(),
                    blank: Baseband::blank(),
                };
                let rec = &self.params.record;
                let made: Vec<(i64, Arc<Vec<Transition>>)> = (2 * k0 - 3..=2 * k1 + 3)
                    .filter(|n| !self.trans.contains_key(n))
                    .collect::<Vec<_>>()
                    .into_par_iter()
                    .map(|n| {
                        let (g0, len) = track_window(n);
                        (n, Arc::new(record_track(&src, rec, n.rem_euclid(2) as usize, g0, len)))
                    })
                    .collect();
                self.trans.extend(made);
            }
            let need_seg: Vec<i64> = (2 * k0..=2 * k1).filter(|n| !self.seg.contains_key(n)).collect();
            if !need_seg.is_empty() {
                let min_trk = need_seg[0] - 1;
                let max_trk = need_seg[need_seg.len() - 1] + 1;
                let need_trk: Vec<i64> = (min_trk..=max_trk)
                    .filter(|n| !self.gpu_tracks_prepared.contains(n))
                    .collect();
                let cx = &self.cx;
                let auto = self.automation.as_deref();
                let trans = &self.trans;
                let mut precomputed: HashMap<i64, TrackControlInput> = need_trk
                    .par_iter()
                    .map(|&n| {
                        let input = if use_gpu_vram_record {
                            prepare_track_controls(cx, n, auto)
                        } else {
                            prepare_track_input(cx, trans, n, auto)
                        };
                        (n, input)
                    })
                    .collect();
                self.gpu_tracks_prepared.extend(need_trk);
                let accel = self.accel.as_mut().expect("checked is_some above");
                let produced = if use_gpu_vram_record {
                    accel.process_segments_from_baseband(
                        &need_seg,
                        BasebandWindow {
                            first_frame: self.first_idx,
                            frames: self.frames.make_contiguous(),
                            raw_frames: Some(&self.raw_frames),
                            camera_frames: Some(&self.raw_camera_frames),
                        },
                        &mut |track_n| {
                            precomputed
                                .remove(&track_n)
                                .unwrap_or_else(|| prepare_track_controls(cx, track_n, auto))
                        },
                    )?
                } else {
                    accel.process_segments(
                        &need_seg,
                        &mut |track_n| {
                            precomputed
                                .remove(&track_n)
                                .unwrap_or_else(|| prepare_track_input(cx, trans, track_n, auto))
                        },
                        &mut |nb_n| trans.get(&nb_n).cloned(),
                    )?
                };
                for (n, out) in produced {
                    self.seg.insert(
                        n,
                        Arc::new(SegMid {
                            bb_start: out.bb_start,
                            luma: out.luma,
                            cunder: out.cunder,
                            doc_fraction: out.doc_fraction,
                            carrier_level: out.carrier_level,
                        }),
                    );
                }
            }
        }

        let src = WindowSource {
            first: self.first_idx,
            frames: self.frames.iter().cloned().collect(),
            blank: Baseband::blank(),
        };
        let p = &self.params;
        let cx = &self.cx;

        // With an accelerator the segments are already made: only decode (and scan) run here.
        let t_need: Vec<i64> = (2 * k0 - 3..=2 * k1 + 3)
            .filter(|n| !use_gpu && !self.trans.contains_key(n))
            .collect();
        let r_need: Vec<i64> = (2 * k0 - 1..=2 * k1 + 1)
            .filter(|n| !use_gpu && !self.rf.contains_key(n))
            .collect();
        let s_need: Vec<i64> = (2 * k0..=2 * k1)
            .filter(|n| !self.seg.contains_key(n))
            .collect();
        let mut work: Vec<Box<dyn Fn() + Send + Sync>> = Vec::new();
        let mut deps: Vec<Vec<usize>> = Vec::new();
        let mut tids = HashMap::new();
        let mut rids = HashMap::new();
        let mut sids = HashMap::new();
        let mut tslots = HashMap::new();
        let mut rslots = HashMap::new();
        let mut sslots = HashMap::new();
        let mut dslots = HashMap::new();
        let mut fslots = HashMap::new();
        let base_itf = &p.interference;
        let scan_auto = self.automation.clone();

        for &n in &t_need {
            let id = work.len();
            let slot = Arc::new(OnceLock::new());
            let out = slot.clone();
            let (g0, len) = track_window(n);
            let src = &src;
            let rec = &p.record;
            work.push(Box::new(move || {
                out.set(Arc::new(record_track(
                    src,
                    rec,
                    n.rem_euclid(2) as usize,
                    g0,
                    len,
                )))
                .ok()
                .unwrap();
            }));
            deps.push(Vec::new());
            tids.insert(n, id);
            tslots.insert(n, slot);
        }
        for &n in &r_need {
            let id = work.len();
            let slot = Arc::new(OnceLock::new());
            let out = slot.clone();
            let cx = cx;
            let cache = &self.trans;
            let pending = tslots.clone();
            let auto = self.automation.clone();
            work.push(Box::new(move || {
                let signal = |m| {
                    cache
                        .get(&m)
                        .cloned()
                        .or_else(|| pending.get(&m).and_then(|s| s.get().cloned()))
                };
                out.set(Arc::new(render_rf(cx, signal, n, auto.as_deref())))
                    .ok()
                    .unwrap();
            }));
            deps.push(Vec::new());
            rids.insert(n, id);
            rslots.insert(n, slot);
        }
        for &n in &s_need {
            let id = work.len();
            let slot = Arc::new(OnceLock::new());
            let out = slot.clone();
            let p = p;
            let cache = &self.rf;
            let pending = rslots.clone();
            work.push(Box::new(move || {
                let signal = |m| {
                    cache
                        .get(&m)
                        .cloned()
                        .or_else(|| pending.get(&m).and_then(|s| s.get().cloned()))
                };
                out.set(Arc::new(segment(p, signal, n))).ok().unwrap();
            }));
            deps.push(Vec::new());
            sids.insert(n, id);
            sslots.insert(n, slot);
        }
        for &k in &(k0..k1).collect::<Vec<_>>() {
            let id = work.len();
            let slot = Arc::new(OnceLock::new());
            let out = slot.clone();
            let frame_slot = Arc::new(OnceLock::new());
            let frame_out = frame_slot.clone();
            let pending = sslots.clone();
            let cache = &self.seg;
            let p = p;
            let scan_auto = scan_auto.clone();
            work.push(Box::new(move || {
                let get = |n| {
                    cache
                        .get(&n)
                        .cloned()
                        .or_else(|| pending.get(&n).and_then(|s| s.get().cloned()))
                        .expect("segment task dependency")
                };
                let parts = [get(2 * k), get(2 * k + 1), get(2 * k + 2)];
                let mut luma = Vec::with_capacity(parts.iter().map(|s| s.luma.len()).sum());
                let mut cu = Vec::with_capacity(parts.iter().map(|s| s.cunder.len()).sum());
                for s in &parts {
                    luma.extend_from_slice(&s.luma);
                    cu.extend_from_slice(&s.cunder);
                }
                let view = StreamView {
                    bb0: parts[0].bb_start,
                    luma: &luma,
                    cunder: &cu,
                };
                let bb = Arc::new(decode_baseband(
                    k,
                    &view,
                    &p.decode,
                    &p.composite,
                    &p.interference,
                ));
                if scan {
                    frame_out
                        .set(Arc::new(scan_frame(&bb, k, base_itf, scan_auto.as_deref())))
                        .ok()
                        .unwrap();
                }
                out.set(bb).ok().unwrap();
            }));
            deps.push(Vec::new());
            for n in 2 * k..=2 * k + 2 {
                if let Some(&dep) = sids.get(&n) {
                    deps[id].push(dep);
                }
            }
            dslots.insert(k, slot);
            fslots.insert(k, frame_slot);
        }
        for &n in &r_need {
            for j in NEIGHBOURS {
                if let Some(&dep) = tids.get(&(n + j)) {
                    deps[rids[&n]].push(dep);
                }
            }
        }
        for &n in &s_need {
            for m in n - 1..=n + 1 {
                if let Some(&dep) = rids.get(&m) {
                    deps[sids[&n]].push(dep);
                }
            }
        }
        let mut dependants = vec![Vec::new(); work.len()];
        for (id, inputs) in deps.iter().enumerate() {
            for &input in inputs {
                dependants[input].push(id);
            }
        }
        let tasks: Vec<GraphTask<'_>> = work
            .into_iter()
            .enumerate()
            .map(|(id, f)| GraphTask {
                remaining: AtomicUsize::new(deps[id].len()),
                dependants: std::mem::take(&mut dependants[id]),
                work: f,
            })
            .collect();
        // RF waits for every recorded neighbour so it sees the same tracks as the former full pass.
        rayon::scope(|scope| {
            for (id, task) in tasks.iter().enumerate() {
                if task.remaining.load(Ordering::Acquire) == 0 {
                    spawn_ready(scope, &tasks, id);
                }
            }
        });
        drop(tasks);
        self.trans
            .extend(tslots.into_iter().map(|(n, slot)| (n, take_slot(slot))));
        self.rf
            .extend(rslots.into_iter().map(|(n, slot)| (n, take_slot(slot))));
        self.seg.extend(
            sslots
                .into_iter()
                .filter(|(n, _)| *n >= 2 * k0 && *n <= 2 * k1)
                .map(|(n, slot)| (n, take_slot(slot))),
        );
        let bbs: Vec<Baseband> = (k0..k1)
            .map(|k| take_value(take_slot(dslots.remove(&k).unwrap())))
            .collect();
        let frames = if scan {
            (k0..k1)
                .map(|k| take_value(take_slot(fslots.remove(&k).unwrap())))
                .collect()
        } else {
            Vec::new()
        };

        self.next_out = k1;
        self.evict_consumed();
        Ok((k0, bbs, frames))
    }

    fn evict_consumed(&mut self) {
        let keep_from = 2 * self.next_out - 6;
        self.trans.retain(|&n, _| n >= keep_from - 3);
        self.rf.retain(|&n, _| n >= keep_from - 1);
        self.gpu_tracks_prepared.retain(|&n| n >= keep_from - 1);
        self.seg.retain(|&n, _| n >= keep_from);
        while self.first_idx < self.next_out - 3 && self.first_idx < self.pushed {
            if self.frames.pop_front().is_none() {
                self.raw_frames.remove(&self.first_idx);
                self.raw_camera_frames.remove(&self.first_idx);
            }
            self.first_idx += 1;
        }
    }

    fn record_accel_field_stats(&mut self, field_stats: Vec<(i64, AccelFieldStats)>) {
        for (n, st) in field_stats {
            self.seg.insert(
                n,
                Arc::new(SegMid {
                    bb_start: st.bb_start,
                    luma: Vec::new(),
                    cunder: Vec::new(),
                    doc_fraction: st.doc_fraction,
                    carrier_level: st.carrier_level,
                }),
            );
        }
    }

    /// Fallible variant of [`Session::process_baseband`] that surfaces backend errors instead of panicking.
    pub fn try_process_baseband(&mut self, max_frames: usize) -> Result<(i64, Vec<Baseband>), String> {
        let (k0, bbs, _) = self.process_inner(max_frames, false)?;
        Ok((k0, bbs))
    }

    /// Produce up to `max_frames` continuous `Baseband` outputs ahead of the CRT picture tube.
    /// Used by intermediate stages in `Chain` (multi-generation dubbing) and by `process`.
    pub fn process_baseband(&mut self, max_frames: usize) -> (i64, Vec<Baseband>) {
        self.try_process_baseband(max_frames).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible variant of [`Session::process`] that surfaces backend errors instead of panicking.
    pub fn try_process(&mut self, max_frames: usize) -> Result<Vec<Frame>, String> {
        Ok(self.process_inner(max_frames, true)?.2)
    }

    /// Produce up to `max_frames` output frames. Scanning the continuous baseband through the CRT
    /// beam and writing the `Frame` to video is strictly the final step.
    pub fn process(&mut self, max_frames: usize) -> Vec<Frame> {
        self.try_process(max_frames).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Intermediate signals of one field, for analysis (requires the clip to be
    /// finished or at least 3 frames beyond the field).
    pub fn debug_field(&mut self, n: i64) -> DebugField {
        self.materialize_cpu_baseband();
        let src = WindowSource {
            first: self.first_idx,
            frames: self.frames.iter().cloned().collect(),
            blank: Baseband::blank(),
        };
        let p = &self.params;
        let cx = &self.cx;
        let mut trans = HashMap::new();
        let mut rf = HashMap::new();
        for m in n - 2..=n + 2 {
            let (g0, len) = track_window(m);
            trans.insert(
                m,
                Arc::new(record_track(
                    &src,
                    &p.record,
                    m.rem_euclid(2) as usize,
                    g0,
                    len,
                )),
            );
        }
        for m in n - 1..=n + 1 {
            rf.insert(
                m,
                Arc::new(render_rf(
                    cx,
                    |track| trans.get(&track).cloned(),
                    m,
                    self.automation.as_deref(),
                )),
            );
        }
        let seg = segment(p, |track| rf.get(&track).cloned(), n);
        let (g0, _) = track_window(n);
        DebugField {
            doc_fraction: seg.doc_fraction,
            carrier_level: seg.carrier_level,
            g0,
            n_transitions: trans[&n].len(),
            rf: rf[&n].to_vec(),
            luma: seg.luma,
            cunder: seg.cunder,
            bb_start: seg.bb_start,
        }
    }

    /// Convenience: run a whole clip.
    pub fn run(params: Params, input: &[Frame]) -> Vec<Frame> {
        let mut s = Session::new(params);
        let mut out = Vec::new();
        for f in input {
            s.push(f);
            while s.ready() > 0 {
                out.extend(s.process(4));
            }
        }
        s.finish();
        while s.ready() > 0 {
            out.extend(s.process(4));
        }
        out
    }

    /// Convenience: run a whole clip through one session with dynamic parameter automation.
    pub fn run_with_automation(params: Params, input: &[Frame], automation: AutomationSchedule) -> Vec<Frame> {
        let mut s = Session::new(params).with_automation(automation);
        let mut out = Vec::new();
        for f in input {
            s.push(f);
            while s.ready() > 0 {
                out.extend(s.process(4));
            }
        }
        s.finish();
        while s.ready() > 0 {
            out.extend(s.process(4));
        }
        out
    }
}

/// A chain of decks: each generation re-records the previous generation's playback, the
/// way a dub does ("a copy of a copy"). Stage 0 sees the source; every later stage sees the
/// picture the stage before it played back. One stage is exactly a plain `Session`.
pub struct Chain {
    stages: Vec<Session>,
    /// The whole schedule, as given to `set_automation`. Each stage holds only the part that belongs to it.
    pub automation: Option<Arc<AutomationSchedule>>,
}

impl Chain {
    pub fn new(stages: Vec<Params>) -> Self {
        Self::with_start(stages, 0)
    }

    /// As `Session::with_start`: the tapes are functions of the absolute frame index.
    /// Every generation starts at the same absolute frame, so a dub lines up with its source.
    pub fn with_start(stages: Vec<Params>, start: i64) -> Self {
        assert!(!stages.is_empty(), "a chain needs at least one generation");
        Self {
            stages: stages.into_iter().map(|p| Session::with_start(p, start)).collect(),
            automation: None,
        }
    }

    /// Set the automation schedule. A schedule describes the camera that shot the picture and the deck and television
    /// the viewer is watching, so it is not handed to every generation. With one stage that stage takes the whole
    /// schedule. With more, the first stage (the only one fed with camera frames) takes only the camera tracks, the last
    /// stage (the deck and picture tube the viewer sees) takes the whole schedule and the stages between take none. The
    /// outside world's tracks (the phone, the radio, the shielding, the ground loop, the stray field, the dimmer) and the
    /// supply's (the mains sag and frequency) go with the last stage, as the head magnet's do.
    pub fn set_automation(&mut self, schedule: Option<AutomationSchedule>) {
        let whole = schedule.map(Arc::new);
        self.automation = whole.clone();
        let camera = whole.as_deref().map(|s| s.subset(CAMERA_TRACKS)).filter(|s| !s.tracks.is_empty()).map(Arc::new);
        let last = self.stages.len() - 1;
        for (i, stage) in self.stages.iter_mut().enumerate() {
            stage.automation = if i == last {
                whole.clone()
            } else if i == 0 {
                camera.clone()
            } else {
                None
            };
            // the outside world's and the supply's tracks go where the rest of the deck's and the television's do
            stage.attach_lanes();
        }
    }

    pub fn with_automation(mut self, schedule: AutomationSchedule) -> Self {
        self.set_automation(Some(schedule));
        self
    }

    /// Borrow all per-generation sessions in chain order.
    pub fn stages(&self) -> &[Session] {
        &self.stages
    }

    /// Mutably borrow all per-generation sessions in chain order.
    pub fn stages_mut(&mut self) -> &mut [Session] {
        &mut self.stages
    }

    /// Set the compute backend preference across every generation in the chain.
    pub fn set_backend(&mut self, backend: ComputeBackend) {
        for stage in &mut self.stages {
            stage.set_backend(backend);
        }
    }

    /// Builder variant of [`Chain::set_backend`].
    pub fn with_backend(mut self, backend: ComputeBackend) -> Self {
        self.set_backend(backend);
        self
    }

    /// Attach a dedicated hardware accelerator to each generation in the chain using its calibrated `Params`.
    pub fn set_playback_accel<E: Into<String>>(
        &mut self,
        mut make_accel: impl FnMut(&Params) -> Result<Box<dyn PlaybackAccel>, E>,
    ) -> Result<(), String> {
        for stage in &mut self.stages {
            let accel = make_accel(&stage.params).map_err(Into::into)?;
            stage.set_playback_accel(Some(accel));
        }
        Ok(())
    }

    /// Builder variant of [`Chain::set_playback_accel`].
    pub fn with_playback_accel<E: Into<String>>(
        mut self,
        make_accel: impl FnMut(&Params) -> Result<Box<dyn PlaybackAccel>, E>,
    ) -> Result<Self, String> {
        self.set_playback_accel(make_accel)?;
        Ok(self)
    }

    pub fn push(&mut self, f: &Frame) {
        self.stages[0].push(f);
    }

    /// Fallible variant of [`Chain::finish`] propagating backend errors across generations.
    pub fn try_finish(&mut self) -> Result<(), String> {
        for i in 0..self.stages.len() {
            self.stages[i].finish();
            if i + 1 < self.stages.len() {
                while self.stages[i].ready() > 0 {
                    let (_, bbs) = self.stages[i].try_process_baseband(DRAIN_BATCH)?;
                    for bb in bbs {
                        self.stages[i + 1].push_baseband(bb);
                    }
                }
            }
        }
        Ok(())
    }

    /// No more frames will arrive: finish each generation in turn and hand its continuous
    /// `Baseband` output directly to the next VCR deck, so only the final generation puts the
    /// signal through the CRT beam and writes `Frame` to video.
    pub fn finish(&mut self) {
        self.try_finish().unwrap_or_else(|e| panic!("{e}"))
    }

    /// Output frames that can be produced right now, counting the frames each earlier
    /// generation could already play back into the next one.
    pub fn ready(&self) -> i64 {
        self.stages.iter().fold(0, |handed_on, s| s.ready_with(handed_on))
    }

    /// Fallible variant of [`Chain::process`] propagating backend errors across generations.
    pub fn try_process(&mut self, max_frames: usize) -> Result<Vec<Frame>, String> {
        let n = self.stages.len();
        // work backwards: how many frames each generation must hand to the next
        let mut demand = vec![0i64; n];
        demand[n - 1] = max_frames as i64;
        for i in (1..n).rev() {
            demand[i - 1] = self.stages[i].input_needed(demand[i]);
        }
        for i in 0..n - 1 {
            if demand[i] > 0 {
                let (_, bbs) = self.stages[i].try_process_baseband(demand[i] as usize)?;
                for bb in bbs {
                    self.stages[i + 1].push_baseband(bb);
                }
            }
        }
        self.stages[n - 1].try_process(max_frames)
    }

    /// Produce up to `max_frames` output frames. Each earlier generation plays back continuous
    /// `Baseband` directly into the next deck's input; only the final stage scans through the
    /// CRT electron beam and writes the output `Frame` to video.
    pub fn process(&mut self, max_frames: usize) -> Vec<Frame> {
        self.try_process(max_frames).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Convenience: run a whole clip through every generation.
    pub fn run(stages: Vec<Params>, input: &[Frame]) -> Vec<Frame> {
        let mut c = Chain::new(stages);
        let mut out = Vec::new();
        for f in input {
            c.push(f);
            while c.ready() > 0 {
                out.extend(c.process(4));
            }
        }
        c.finish();
        while c.ready() > 0 {
            out.extend(c.process(4));
        }
        out
    }

    /// Convenience: run a whole clip through every generation with dynamic parameter automation, scoped as in
    /// `set_automation`.
    pub fn run_with_automation(stages: Vec<Params>, input: &[Frame], automation: AutomationSchedule) -> Vec<Frame> {
        let mut c = Chain::new(stages).with_automation(automation);
        let mut out = Vec::new();
        for f in input {
            c.push(f);
            while c.ready() > 0 {
                out.extend(c.process(4));
            }
        }
        c.finish();
        while c.ready() > 0 {
            out.extend(c.process(4));
        }
        out
    }
}

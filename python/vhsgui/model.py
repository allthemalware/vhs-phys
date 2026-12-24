# CONTRACT
"""Shared vocabulary of the vhs-phys GUI.

The backend (no Qt) and the window (Qt) both import this module, and so do the
tests. It is frozen: change it only deliberately, because both sides depend on it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# The core works at the frame timing of its television standard whatever the frame rate of the
# input is: NTSC (and PAL-60, an NTSC tape) at 30000/1001, PAL at 25. FPS is the NTSC rate.
FPS_NUM = 30000
FPS_DEN = 1001
FPS = FPS_NUM / FPS_DEN

# The television standards of the core: the 525-line NTSC chain, the 625-line PAL chain, and
# an NTSC tape played into a PAL television.
STANDARDS = ("ntsc", "pal", "pal60")
DEFAULT_STANDARD = "ntsc"
FRAME_RATES: dict[str, tuple[int, int]] = {"ntsc": (FPS_NUM, FPS_DEN), "pal": (25, 1), "pal60": (FPS_NUM, FPS_DEN)}
# How finely the core samples the tape signal (`--rf-rate`), as a multiple of the colour
# subcarrier: 12x is the reference, 8x quicker and coarser, 16x slower and closer to the
# continuous signal.
RF_RATES = ("8x", "12x", "16x")
DEFAULT_RF_RATE = "12x"

# The camera's pickup tube ahead of the recorder (`--camera-tube`), and how far its iris is
# opened beyond normal exposure (`--iris-stops`): overexposed highlights leave comet tails.
# The four lead-oxide Plumbicons come first, then the other target materials.
CAMERA_TUBES = (
    "off", "plumbicon", "plumbicon-bias", "plumbicon-act", "plumbicon-dbc", "vidicon", "newvicon", "saticon", "chalnicon",
)
IRIS_STOPS_RANGE = (-2.0, 6.0)
# How the camera sees colour (`--camera-layout`): a prism and a tube per colour, or one tube
# behind a colour stripe filter. The first entry is the engine's default.
CAMERA_LAYOUTS = ("three-tube", "stripe")
DEFAULT_CAMERA_LAYOUT = "three-tube"
# The camera's electronics (`--camera-processing`): a studio processing amplifier or a home camera's.
CAMERA_PROCESSING = ("studio", "consumer")
DEFAULT_CAMERA_PROCESSING = "studio"
# Temperature of the tube targets (`--camera-temperature`), deg C: the engine's default and the
# range the window offers.
DEFAULT_CAMERA_TEMPERATURE_C = 25.0
CAMERA_TEMPERATURE_RANGE = (0.0, 60.0)
# Beam current of the tubes as a multiple of what peak white needs (`--camera-beam-ratio`): the data
# sheet's setting and the range the window offers, from a starved beam to a strong one.
DEFAULT_CAMERA_BEAM_RATIO = 2.0
CAMERA_BEAM_RATIO_RANGE = (0.5, 4.0)
# Beam bending (`--camera-blooming`): 0 is off, the engine's default. No measurement sets its scale.
DEFAULT_CAMERA_BLOOMING = 0.0
CAMERA_BLOOMING_RANGE = (0.0, 3.0)
# Faceplate temperature at switch-on (`--camera-cold-start`), deg C, when the cold-start switch is on.
DEFAULT_CAMERA_COLD_START_C = 10.0
CAMERA_COLD_START_RANGE = (-20.0, 60.0)
# Switching the camera on (`--camera-idle`, `--camera-beam-off`), s: lens-capped time before the shot,
# long enough for a cold camera to warm up, and the beam held off at its start. 0 is none.
DEFAULT_CAMERA_IDLE_S = 0.0
CAMERA_IDLE_RANGE = (0.0, 1800.0)
DEFAULT_CAMERA_BEAM_OFF_S = 0.0
CAMERA_BEAM_OFF_RANGE = (0.0, 60.0)

# A frame needs two frames of context on each side, so the first frames of a fresh
# render are not representative. A render that starts mid-file therefore begins this
# many frames early and discards them.
LEAD_FRAMES = 3

PREVIEW_MAX_SIZE = (640, 400)  # largest preview frame (width, height)
PREVIEW_DEFAULT_SECONDS = 2.0
LOG_CHARS = 4000  # how much of a process's stderr JobState.log keeps

# How the picture reaches the screen: the deck's own Y/C, or summed into a composite signal and
# separated again by a TV (a notch filter or a one- or two-line comb).
SIGNALS = ("svideo", "notch", "comb1h", "comb2h")
# What happens to the sound: simulated by the same tape and deck, left alone, or removed.
AUDIO_MODES = ("process", "copy", "none")
# Which compute backend runs the tape-playback simulation (`--backend`).
BACKENDS = ("auto", "cpu", "gpu")
DEFAULT_BACKEND = "cpu"
MAX_GENERATIONS = 8


def fps_of(standard: str = DEFAULT_STANDARD) -> float:
    """Frames per second of the core for a standard."""
    num, den = FRAME_RATES[standard]
    return num / den


def frame_time(index: int, standard: str = DEFAULT_STANDARD) -> float:
    """Start time in seconds of frame `index` at the standard's rate."""
    num, den = FRAME_RATES[standard]
    return index * den / num


class GuiError(Exception):
    """A problem the user can act on; str(error) is shown to them as it is."""


# ---------------------------------------------------------------------------
# The condition: the high-level knobs of the core (`[condition]` in a config file)
# ---------------------------------------------------------------------------

GROUPS = (
    "Tape",
    "Heads and drum",
    "Playback deck",
    "Transport and tracking",
    "Recording deck",
    "Interference: phone and radio",
    "Interference: mains and ground",
    "Interference: magnets",
    "Interference: coupling",
)


@dataclass(frozen=True)
class FieldSpec:
    """One control of the condition: how to label it and which range it takes."""

    key: str  # name in the core's [condition] table
    label: str
    group: str  # one of GROUPS
    kind: str  # "float", "bool" or "choice"
    lo: float = 0.0
    hi: float = 1.0
    step: float = 0.01
    unit: str = ""
    help: str = ""
    choices: tuple[str, ...] = ()  # the values of a "choice" field, in menu order


CONDITION_FIELDS: tuple[FieldSpec, ...] = (
    # ---- tape ----
    FieldSpec("tape_age_years", "Tape age", "Tape", "float", 0, 50, 0.5, "years", "Years since the recording was made."),
    FieldSpec("tape_storage", "Storage", "Tape", "float", 0, 1, 0.01, "", "0 = cool dry shelf, 1 = hot humid attic."),
    FieldSpec("tape_quality", "Tape quality", "Tape", "float", 0, 1, 0.01, "", "0 = cheap tape, 1 = premium (smoother, better calendered coating)."),
    FieldSpec("tape_passes", "Earlier plays", "Tape", "float", 0, 200, 1, "", "How often the tape has been played already; loose debris wears off."),
    FieldSpec("tape_speed", "Tape speed", "Tape", "choice", help="SP, LP or EP: slower tapes have narrower tracks, so more noise and crosstalk, and less audio bandwidth.", choices=("sp", "lp", "ep")),
    FieldSpec("tape_stretch", "Stretch and edge damage", "Tape", "float", 0, 1, 0.01, "", "0 = fine, 1 = stretched, creased and edge damaged."),
    FieldSpec("tape_position_m", "Position on tape", "Tape", "float", 0, 400, 1, "m", "Where the clip sits on the tape. Other positions give other defects."),
    # ---- heads and drum ----
    FieldSpec("head_wear", "Head wear", "Heads and drum", "float", 0, 1, 0.01, "", "Worn heads lose signal and resolution and drift in azimuth."),
    FieldSpec("head_clog", "Head clog", "Heads and drum", "float", 0, 1, 0.01, "", "Debris on one head: one noisy field and dropouts."),
    FieldSpec("drum_wear", "Drum wear", "Heads and drum", "float", 0, 1, 0.01, "", "Bearing wear: timebase wobble."),
    # ---- playback deck ----
    FieldSpec("deck_age_years", "Deck age", "Playback deck", "float", 0, 50, 0.5, "years", "Ages the electrolytic capacitors and resistors of the playback deck."),
    FieldSpec("deck_temp_c", "Capacitor temperature", "Playback deck", "float", 20, 90, 1, "°C", "Temperature around the capacitors; their life halves per 10 °C."),
    FieldSpec("deck_humidity", "Humidity", "Playback deck", "float", 0, 1, 0.01, "", "Drifts resistor values: emphasis network, detuned discriminator."),
    FieldSpec("psu_smps", "Switch-mode supply", "Playback deck", "bool", help="Switch-mode instead of a linear supply: fine herringbone instead of hum bars."),
    # ---- transport and tracking ----
    FieldSpec("tracking_error_um", "Tracking error", "Transport and tracking", "float", -40, 40, 0.5, "µm", "Head offset from the track centre: noise band and crosstalk."),
    FieldSpec("tracking_slope_um", "Tracking slope", "Transport and tracking", "float", -100, 100, 1, "µm", "Change of the offset along each track: sweeps a noise band across the picture."),
    FieldSpec("tension_error", "Tape tension error", "Transport and tracking", "float", -1, 1, 0.05, "", "Negative = slack (noise and flagging at the top), positive = too tight."),
    # ---- recording deck ----
    FieldSpec("rec_deck_age_years", "Recorder age", "Recording deck", "float", 0, 50, 0.5, "years", "Age of the deck that made the recording."),
    FieldSpec("rec_deck_temp_c", "Recorder temperature", "Recording deck", "float", 20, 90, 1, "°C", "Temperature around that deck's capacitors."),
    # ---- outside the circuit: phone and radio ----
    FieldSpec("phone_mode", "Phone", "Interference: phone and radio", "choice", help="A mobile phone transmitting near the equipment. GSM makes the classic 217 Hz buzz, GPRS uses two slots per frame, LTE sends random 1 ms bursts.", choices=("off", "gsm", "gprs", "lte")),
    FieldSpec("phone_distance_cm", "Phone distance", "Interference: phone and radio", "float", 2, 200, 1, "cm", "How far the phone is from the equipment. The field falls with distance, the rectified buzz with its square."),
    FieldSpec("radio_mod", "Radio", "Interference: phone and radio", "choice", help="A radio transmitter nearby: an AM broadcast, a plain carrier or single-sideband voice.", choices=("off", "am", "cw", "ssb")),
    FieldSpec("radio_freq_mhz", "Radio frequency", "Interference: phone and radio", "float", 0.5, 19, 0.05, "MHz", "Carrier frequency. Near 3.4 to 4.4 MHz it beats with the luma FM carrier, near 0.63 MHz with the colour-under carrier."),
    FieldSpec("radio_field_vpm", "Radio field", "Interference: phone and radio", "float", 0, 40, 0.1, "V/m", "Field strength at the equipment, before the shielding of the case."),
    # ---- outside the circuit: mains and ground ----
    FieldSpec("mains_hz", "Mains frequency", "Interference: mains and ground", "float", 47, 63, 0.05, "Hz", "The real mains frequency. The video runs on its own crystal at 59.94 Hz, so hum bars crawl at the difference."),
    FieldSpec("mains_sag", "Mains sag", "Interference: mains and ground", "float", 0, 0.2, 0.005, "", "Fraction the mains is low (0.1 = 10 %); tips a tired supply into ripple."),
    FieldSpec("ground_loop_mv", "Ground loop", "Interference: mains and ground", "float", 0, 500, 5, "mV", "Voltage between the grounds of the deck and the TV: hum bars from the mains in the picture and the sound."),
    FieldSpec("stray_field_ut", "Stray hum field", "Interference: mains and ground", "float", 0, 200, 1, "µT", "Stray mains-frequency magnetic field from a transformer or motor: it induces hum in the audio head and waves the picture on the tube."),
    FieldSpec("dimmer_angle_deg", "Dimmer firing", "Interference: mains and ground", "float", 0, 170, 1, "°", "A phase-cut dimmer on the same circuit rings the supply and the head leads twice per mains cycle. 0 = none."),
    # ---- outside the circuit: magnets ----
    FieldSpec("crt_magnet", "Tube magnet", "Interference: magnets", "choice", help="A magnet near the picture tube bends the electron beam: the picture warps and the colours stain.", choices=("none", "fridge", "neodymium", "speaker")),
    FieldSpec("crt_magnet_z_cm", "Tube magnet position", "Interference: magnets", "float", 0, 35, 0.5, "cm", "Along the tube from the electron gun (0) to the screen (35)."),
    FieldSpec("crt_magnet_cm", "Tube magnet distance", "Interference: magnets", "float", 0, 40, 0.5, "cm", "Distance of the magnet from the axis of the tube."),
    FieldSpec("crt_magnet_angle_deg", "Tube magnet angle", "Interference: magnets", "float", 0, 360, 5, "°", "Position around the tube: 0 = right, 90 = top."),
    FieldSpec("head_magnet", "Head magnet", "Interference: magnets", "choice", help="A magnet near the head drum saturates the head core and erases tape: the signal fades, then the picture is lost.", choices=("none", "fridge", "neodymium", "speaker")),
    FieldSpec("head_magnet_cm", "Head magnet distance", "Interference: magnets", "float", 0.5, 30, 0.5, "cm", "Distance of the magnet from the head drum."),
    # ---- outside the circuit: coupling ----
    FieldSpec("shielding_db", "Shielding", "Interference: coupling", "float", 0, 40, 1, "dB", "How well the case and the cables shield against radio fields."),
    FieldSpec("approach_s", "Approach time", "Interference: coupling", "float", 0, 60, 0.5, "s", "Seconds, from the start of the video, over which the phone and the magnets close in from four times their distance. 0 = already there."),
)


# ---------------------------------------------------------------------------
# Data passed between the backend and the window
# ---------------------------------------------------------------------------


# Knobs a lane can move while the clip plays: condition keys and Look fields. A lane holds offsets in the
# knob's own units, added to the knob (the knob stays live). The list grows as the engine learns to move more.
AUTOMATABLE_KEYS: tuple[str, ...] = (
    "tracking_error_um",
    "tracking_slope_um",
    "phone_distance_cm",
    "radio_field_vpm",
    "shielding_db",
    "ground_loop_mv",
    "stray_field_ut",
    "dimmer_angle_deg",
    "crt_magnet_z_cm",
    "crt_magnet_cm",
    "crt_magnet_angle_deg",
    "head_magnet_cm",
    "iris_stops",
    "camera_temperature_c",
    "camera_beam_ratio",
    "camera_blooming",
    "tension_error",
    "head_clog",
    "radio_freq_mhz",
    "mains_hz",
    "mains_sag",
)
# The curve from a lane point to the next, as the engine's automation reads it.
LANE_INTERPOLATIONS = ("hold", "linear", "smooth", "cosine")
DEFAULT_LANE_INTERPOLATION = "linear"


@dataclass(frozen=True)
class LanePoint:
    frame: float  # absolute frame of the input (0 = its first frame)
    value: float  # offset added to the knob, in the knob's units
    interp: str = DEFAULT_LANE_INTERPOLATION  # one of LANE_INTERPOLATIONS: the curve to the next point


@dataclass(frozen=True)
class PresetInfo:
    name: str
    summary: str  # the description printed by `vhsphys presets`


@dataclass(frozen=True)
class MediaInfo:
    path: str
    width: int  # display size: rotation metadata is already applied
    height: int
    fps: float  # average frame rate; 0.0 when unknown
    duration: float  # seconds; 0.0 when unknown
    has_audio: bool

    @property
    def frames(self) -> int:
        """Frames the core will see: the duration at the NTSC rate."""
        return int(round(self.duration * FPS))

    def frames_at(self, standard: str = DEFAULT_STANDARD) -> int:
        """Frames the core will see at the rate of `standard`."""
        return int(round(self.duration * fps_of(standard)))


@dataclass
class Look:
    """Everything that defines the look. Preview and final render use the same one."""

    preset: str = "worn"
    seed: int = 1
    # Overrides of the preset's condition: any subset of the CONDITION_FIELDS keys.
    condition: dict[str, float | bool] = field(default_factory=dict)
    # TOML text with raw parameter tables, e.g. "[tape]\ncreases_per_m = 0.5\n".
    advanced: str = ""
    generations: int = 1  # dubs: 1 is the original recording, 2 a copy of it, ...
    signal: str = "svideo"  # one of SIGNALS
    audio: str = "process"  # one of AUDIO_MODES
    standard: str = DEFAULT_STANDARD  # one of STANDARDS
    rf_rate: str = DEFAULT_RF_RATE  # one of RF_RATES
    camera_tube: str = "off"  # one of CAMERA_TUBES
    iris_stops: float = 0.0  # within IRIS_STOPS_RANGE; only matters with a tube
    camera_layout: str = DEFAULT_CAMERA_LAYOUT  # one of CAMERA_LAYOUTS; only matters with a tube
    camera_processing: str = DEFAULT_CAMERA_PROCESSING  # one of CAMERA_PROCESSING; only matters with a tube
    camera_temperature_c: float = DEFAULT_CAMERA_TEMPERATURE_C  # within CAMERA_TEMPERATURE_RANGE
    camera_spectral: bool = False  # the prism, filter and target responses instead of ideal colour
    camera_geometry: bool = False  # deflection, registration, shading, flare and corner focus
    camera_beam_ratio: float = DEFAULT_CAMERA_BEAM_RATIO  # within CAMERA_BEAM_RATIO_RANGE; only matters with a tube
    camera_blooming: float = DEFAULT_CAMERA_BLOOMING  # within CAMERA_BLOOMING_RANGE; only matters with a tube
    camera_cold_start: bool = False  # warm up from camera_cold_start_c; only matters with a tube
    camera_cold_start_c: float = DEFAULT_CAMERA_COLD_START_C  # within CAMERA_COLD_START_RANGE; only matters with cold start
    camera_idle_s: float = DEFAULT_CAMERA_IDLE_S  # within CAMERA_IDLE_RANGE; only matters with a tube
    camera_beam_off_s: float = DEFAULT_CAMERA_BEAM_OFF_S  # within CAMERA_BEAM_OFF_RANGE; only matters with a tube
    # Lanes: an AUTOMATABLE_KEYS key to its points in frame order. A key is present only while its lane exists.
    automation: dict[str, tuple[LanePoint, ...]] = field(default_factory=dict)


@dataclass
class RunRequest:
    input: str
    output: str
    look: Look
    start: float = 0.0  # seconds into the input; the backend snaps it to a frame
    duration: float | None = None  # seconds; None renders to the end
    size: tuple[int, int] | None = None  # output (width, height); None keeps the input size
    crf: int = 18
    threads: int | None = None
    backend: str = DEFAULT_BACKEND


@dataclass(frozen=True)
class BackendInfo:
    """Detected CPU/GPU compute backend capability from the CLI."""

    gpu_compiled: bool
    gpu_available: bool
    adapter: str = ""
    driver_backend: str = ""
    device_type: str = ""
    shader_f64: bool | None = None
    precision: str = "CPU only"
    detail: str = ""

    @property
    def summary(self) -> str:
        """One-line description of the detected GPU adapter and precision mode."""
        if not self.gpu_compiled:
            return "CPU only (built without GPU compute support)"
        if not self.gpu_available:
            return "CPU only (no compatible GPU adapter found)"
        mode = "FP64 (SHADER_F64)" if self.shader_f64 else "portable f32/df32"
        driver = f", {self.driver_backend}" if self.driver_backend else ""
        return f"GPU: {self.adapter}{driver} [{mode}]"


@dataclass(frozen=True)
class Progress:
    frames: int  # frames written so far
    fps: float  # processing speed


@dataclass(frozen=True)
class JobState:
    running: bool
    returncode: int | None  # None until the process has exited
    cancelled: bool
    progress: Progress | None
    log: str  # the end of the process's stderr, at most LOG_CHARS characters


@dataclass(frozen=True)
class PreviewPlan:
    """What to render and show for one preview, derived from a position and a length."""

    start_frame: int  # absolute index of the first frame shown
    lead_frames: int  # rendered before it and thrown away (LEAD_FRAMES, fewer near the start of the file)
    frames: int  # frames shown, at least 1
    start: float  # seconds to hand to the CLI: frame_time(start_frame - lead_frames)
    # seconds to render: (lead_frames + frames) frame periods. ffmpeg ends a clip at the nearest
    # whole frame, so an exact number of periods is the value that survives rounding.
    duration: float
    size: tuple[int, int]  # width, height of every preview frame: even, input aspect, within the maximum


@dataclass(frozen=True)
class Frames:
    """Decoded video: packed RGB24 frames one after another."""

    width: int
    height: int
    data: bytes

    @property
    def count(self) -> int:
        return len(self.data) // (self.width * self.height * 3)

    def frame(self, index: int) -> bytes:
        size = self.width * self.height * 3
        if not 0 <= index < self.count:
            raise IndexError(f"frame {index} of {self.count}")
        return self.data[index * size : (index + 1) * size]

    def skip(self, n: int) -> "Frames":
        """The same video without its first `n` frames."""
        return Frames(self.width, self.height, self.data[n * self.width * self.height * 3 :])

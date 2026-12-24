"""Everything the window needs that is not Qt: locating the tools, asking the CLI about
presets, probing media, frame arithmetic, configuration text, command lines and background
processes. Standard library only, so it can be tested and reused without a display."""
from __future__ import annotations

import codecs
import datetime
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vhsgui.model import (
    AUTOMATABLE_KEYS,
    DEFAULT_STANDARD,
    FRAME_RATES,
    LANE_INTERPOLATIONS,
    LEAD_FRAMES,
    LOG_CHARS,
    PREVIEW_MAX_SIZE,
    AUDIO_MODES,
    BACKENDS,
    CAMERA_BEAM_OFF_RANGE,
    CAMERA_BEAM_RATIO_RANGE,
    CAMERA_BLOOMING_RANGE,
    CAMERA_COLD_START_RANGE,
    CAMERA_IDLE_RANGE,
    CAMERA_LAYOUTS,
    CAMERA_PROCESSING,
    CAMERA_TEMPERATURE_RANGE,
    CAMERA_TUBES,
    DEFAULT_BACKEND,
    DEFAULT_CAMERA_BEAM_RATIO,
    DEFAULT_CAMERA_BLOOMING,
    DEFAULT_CAMERA_COLD_START_C,
    DEFAULT_CAMERA_LAYOUT,
    DEFAULT_CAMERA_PROCESSING,
    DEFAULT_CAMERA_TEMPERATURE_C,
    DEFAULT_RF_RATE,
    IRIS_STOPS_RANGE,
    MAX_GENERATIONS,
    LanePoint,
    RF_RATES,
    SIGNALS,
    STANDARDS,
    BackendInfo,
    GuiError,
    Look,
    MediaInfo,
    PresetInfo,
    PreviewPlan,
    Progress,
    JobState,
    RunRequest,
    fps_of,
    frame_time,
)

BINARY_NAME = "vhsphys"
ENV_BINARY = "VHSPHYS_BIN"
REPO_DEPTH = 2  # this file is <repo>/python/vhsgui/backend.py
TOOL_TIMEOUT_S = 30.0  # the CLI and ffprobe answer these small questions at once
ROTATION_SWAP = (90, 270)  # display rotations (degrees) that exchange width and height
ERROR_PREFIX = "Error: "  # what the CLI puts in front of a failure message
MICROSECONDS = 1_000_000  # seeks are cut to this resolution
ASPECT_TOLERANCE_STEPS = 8  # even widths tried below the largest one while fitting the aspect ratio
DEFAULT_SIGNAL = "svideo"  # the deck's own Y/C: no composite stage is configured
DEFAULT_AUDIO = "process"  # the core's default, so no flag is needed
DEFAULT_CAMERA_TUBE = "off"  # no pickup tube is simulated, so no camera flag is needed
BACKEND_COMMAND = "backend"  # CLI subcommand reporting compute adapter and FP64 support
_TRUTHY_VALUES = {"yes", "true", "1"}
_FALSY_VALUES = {"no", "false", "0"}
EVEN = 2  # video encoders need even frame dimensions
ASPECT_EPSILON = 1e-9  # guards the floor of sizes that are exact in theory but not in floats
AUTOMATION_FILE = "automation.json"  # the schedule written beside the look file given to --config
AUTOMATION_TEMP_PREFIX = "vhsgui-automation-"  # the schedule's name when there is no look file
# The engine names some tracks differently from the knobs that drive them.
ENGINE_TRACK_NAMES = {"tracking_error_um": "tracking_offset_um"}
# The engine reads these as magnet positions, so a lane is an offset on the knob's current value.
MAGNET_KEYS = frozenset({"crt_magnet_z_cm", "crt_magnet_cm", "crt_magnet_angle_deg", "head_magnet_cm"})

READ_CHUNK = 65536  # bytes asked of a pipe per read
PROGRESS_WINDOW = 400  # characters of recent stderr searched for a progress update
DRAIN_GRACE_S = 2.0  # how long readers may outlive the process (a stray child can hold a pipe)
KILL_GRACE_S = 2.0  # time between SIGTERM and SIGKILL on cancel
KILL_POLL_S = 0.05  # how often the helper checks whether the process group is gone
CANCELLED_RETURNCODE = -1  # reported when a job that was cancelled exits with 0 anyway

# `\r  15 frames  12.34 fps   ` while running, `\r  899 frames in 79.1s (11.37 fps)` at the end.
_PROGRESS_RE = re.compile(r"(?<!\d)(\d+) frames\s+(?:in\s+[\d.]+s\s+\(([\d.]+) fps\)|([\d.]+) fps)")
_BARE_KEY_RE = re.compile(r"[A-Za-z0-9_-]+")
_TOML_ESCAPES = {
    '"': '\\"',
    "\\": "\\\\",
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}
_DEL = 0x7F  # TOML does not allow it unescaped in a string
_FIRST_PRINTABLE = 0x20


# ---------------------------------------------------------------- locating the tools


def find_binary(explicit: str | None = None) -> Path | None:
    """Find the `vhsphys` executable, or None when there is none."""
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise GuiError(f"vhsphys not found: {explicit}")
        return path
    env = os.environ.get(ENV_BINARY)
    if env and Path(env).is_file():
        return Path(env)
    repo = Path(__file__).resolve().parents[REPO_DEPTH]
    names = [BINARY_NAME]
    if os.name == "nt":
        names.append(BINARY_NAME + ".exe")
    for directory in bundle_dirs():
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate.resolve()
    for build in ("release", "debug"):
        for name in names:
            candidate = repo / "target" / build / name
            if candidate.is_file():
                return candidate
    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def bundle_dirs() -> list[Path]:
    """Return the executable and internal folders of a frozen application."""
    if not getattr(sys, "frozen", False):
        return []
    executable_dir = Path(sys.executable).resolve().parent
    directories = [executable_dir]
    internal = getattr(sys, "_MEIPASS", None)
    if internal is not None:
        internal_dir = Path(internal).resolve()
        if internal_dir != executable_dir:
            directories.append(internal_dir)
    return directories


def spawn_options() -> dict[str, Any]:
    """What every tool the window starts is started with. The packaged Windows app has no console,
    so Windows would give each console program it starts (vhsphys, ffmpeg, ffprobe) a console
    window of its own; closing one would kill the render. The programs' own children share the
    hidden console."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def _run_tool(args: Sequence[str]) -> str:
    """Run a short command and return its stdout; failures become a GuiError."""
    try:
        done = subprocess.run(
            [str(a) for a in args],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            encoding="utf-8",
            errors="replace",
            timeout=TOOL_TIMEOUT_S,
            **spawn_options(),
        )
    except FileNotFoundError:
        raise GuiError(f"{args[0]} not found") from None
    except subprocess.TimeoutExpired:
        raise GuiError(f"{args[0]} did not answer in {TOOL_TIMEOUT_S:.0f} s") from None
    except OSError as err:
        raise GuiError(f"cannot run {args[0]}: {err}") from None
    if done.returncode != 0:
        message = done.stderr.strip()
        if message.startswith(ERROR_PREFIX):
            message = message[len(ERROR_PREFIX) :]
        raise GuiError(message or f"{args[0]} failed with exit code {done.returncode}")
    return done.stdout


# ---------------------------------------------------------------- presets and the condition


def list_presets(binary: Path | str) -> list[PresetInfo]:
    """The presets of `vhsphys presets`, in the order the CLI lists them."""
    presets: list[PresetInfo] = []
    for line in _run_tool([str(binary), "presets"]).splitlines():
        if not line.startswith("  ") or not line.strip():
            continue
        parts = line.strip().split(None, 1)
        presets.append(PresetInfo(parts[0], parts[1].strip() if len(parts) > 1 else ""))
    return presets


def preset_condition(binary: Path | str, name: str) -> dict[str, float | bool]:
    """The `[condition]` table of a preset."""
    text = _run_tool([str(binary), "show", name, "--condition"])
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as err:
        raise GuiError(f"Unreadable condition of preset '{name}': {err}") from None
    # the tool prints the table under its `[condition]` header; older builds printed the keys bare
    table = doc.get("condition", doc)
    if not isinstance(table, dict):
        raise GuiError(f"Unreadable condition of preset '{name}': no [condition] table")
    return table


# ---------------------------------------------------------------- probing media


def _parse_rate(text: Any) -> float:
    """A frame rate such as `30000/1001`; 0.0 for zero or anything unreadable."""
    try:
        if isinstance(text, str) and "/" in text:
            num, den = text.split("/", 1)
            return float(num) / float(den) if float(den) != 0 else 0.0
        return float(text)
    except (TypeError, ValueError):
        return 0.0


def _parse_seconds(value: Any) -> float | None:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def _rotation(stream: dict[str, Any]) -> int:
    """Display rotation in degrees from the side data or the old `rotate` tag."""
    candidates: list[Any] = [side.get("rotation") for side in stream.get("side_data_list", []) if isinstance(side, dict)]
    tags = stream.get("tags")
    if isinstance(tags, dict):
        candidates.append(tags.get("rotate"))
    for value in candidates:
        try:
            return int(round(float(value))) % 360
        except (TypeError, ValueError):
            continue
    return 0


def probe(path: str | Path, ffprobe: str = "ffprobe") -> MediaInfo:
    """Size, rate and length of a media file, with rotation metadata applied."""
    if not Path(path).is_file():
        raise GuiError(f"File not found: {path}")
    entries = "stream=codec_type,width,height,avg_frame_rate,duration:stream_side_data=rotation:stream_tags=rotate:format=duration"
    try:
        out = _run_tool([ffprobe, "-v", "error", "-show_entries", entries, "-of", "json", str(path)])
    except GuiError as err:
        raise GuiError(f"Cannot read {path}: {err}") from None
    try:
        doc = json.loads(out)
    except ValueError:
        raise GuiError(f"Cannot read {path}: unreadable ffprobe output") from None
    streams = [s for s in doc.get("streams", []) if isinstance(s, dict)]
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise GuiError(f"{path} has no video stream")
    width, height = video.get("width"), video.get("height")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise GuiError(f"{path} has no usable video size")
    if _rotation(video) in ROTATION_SWAP:
        width, height = height, width
    duration = _parse_seconds((doc.get("format") or {}).get("duration"))
    if duration is None:
        duration = _parse_seconds(video.get("duration"))
    return MediaInfo(
        path=str(path),
        width=width,
        height=height,
        fps=_parse_rate(video.get("avg_frame_rate")),
        duration=duration or 0.0,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
    )


# ---------------------------------------------------------------- frame alignment


def snap_start(seconds: float, standard: str = DEFAULT_STANDARD) -> tuple[int, float]:
    """The frame at or nearest to `seconds` at the rate of `standard`, and its start time."""
    frame = max(0, round(seconds * fps_of(standard)))
    return frame, frame_time(frame, standard)


def _preview_size(info: MediaInfo, max_size: tuple[int, int]) -> tuple[int, int]:
    """Largest even size inside `max_size` and the input that keeps the input's aspect ratio."""
    max_w, max_h = max_size
    cap_h = max(EVEN, min(max_h, info.height) // EVEN * EVEN)
    widest = min(max_w, info.width, max_h * info.width / info.height)
    top = max(EVEN, int(widest + ASPECT_EPSILON) // EVEN * EVEN)
    aspect = info.width / info.height
    best: tuple[float, int, int] | None = None
    for step in range(ASPECT_TOLERANCE_STEPS):
        w = top - step * EVEN
        if w < EVEN:
            break
        h = min(cap_h, max(EVEN, round(w / aspect / EVEN) * EVEN))
        error = abs(w / h - aspect)
        if best is None or error < best[0]:
            best = (error, w, h)
    assert best is not None  # the loop always runs once: top >= EVEN
    return best[1], best[2]


def preview_plan(
    info: MediaInfo,
    at: float,
    length: float,
    max_size: tuple[int, int] = PREVIEW_MAX_SIZE,
    standard: str = DEFAULT_STANDARD,
) -> PreviewPlan:
    """Which frames to render and show for a preview of `length` seconds around `at`, at the rate of `standard`."""
    rate = fps_of(standard)
    total = info.frames_at(standard) if info.duration > 0 else None
    start_frame = max(0, round(at * rate))
    if total is not None:
        start_frame = min(start_frame, max(0, total - 1))
    frames = max(1, round(length * rate))
    if total is not None:
        frames = max(1, min(frames, total - start_frame))
    lead = min(LEAD_FRAMES, start_frame)
    return PreviewPlan(
        start_frame=start_frame,
        lead_frames=lead,
        frames=frames,
        start=frame_time(start_frame - lead, standard),
        duration=frame_time(lead + frames, standard),
        size=_preview_size(info, max_size),
    )


# ---------------------------------------------------------------- configuration text


def _toml_string(text: str) -> str:
    out = ['"']
    for ch in text:
        if ch in _TOML_ESCAPES:
            out.append(_TOML_ESCAPES[ch])
        elif ord(ch) < _FIRST_PRINTABLE or ord(ch) == _DEL:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _toml_key(key: str) -> str:
    return key if _BARE_KEY_RE.fullmatch(key) else _toml_string(key)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):  # before int: bool is an int
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)  # always has a '.', an exponent, inf or nan, so it reads back as a float
    if isinstance(value, str):
        return _toml_string(value)
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_toml_key(str(k))} = {_toml_value(v)}" for k, v in value.items()) + "}"
    raise GuiError(f"Cannot write a value of type {type(value).__name__} to the configuration")


def _emit_table(table: dict[str, Any], path: tuple[str, ...], lines: list[str]) -> None:
    """Scalars of a table first, then its sub-tables as `[a]` / `[a.b]` sections."""
    scalars = {k: v for k, v in table.items() if not isinstance(v, dict)}
    tables = {k: v for k, v in table.items() if isinstance(v, dict)}
    if path and (scalars or not tables):
        if lines:
            lines.append("")
        lines.append("[" + ".".join(_toml_key(p) for p in path) + "]")
    for key, value in scalars.items():
        lines.append(f"{_toml_key(key)} = {_toml_value(value)}")
    for key, sub in tables.items():
        _emit_table(sub, path + (key,), lines)


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> None:
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def _in_range(value: Any, span: tuple[float, float], *, positive: bool = False) -> bool:
    """True for a real number inside `span` inclusive (and > 0 when `positive`)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if positive and value <= 0:
        return False
    return span[0] <= value <= span[1]


def _iris_in_range(value: Any) -> bool:
    """True for a real number inside IRIS_STOPS_RANGE (a bool is not a number here)."""
    return _in_range(value, IRIS_STOPS_RANGE)


def _temperature_in_range(value: Any) -> bool:
    """True for a real number inside CAMERA_TEMPERATURE_RANGE (a bool is not a number here)."""
    return _in_range(value, CAMERA_TEMPERATURE_RANGE)


def _beam_ratio_in_range(value: Any) -> bool:
    """True for a positive real number inside CAMERA_BEAM_RATIO_RANGE."""
    return _in_range(value, CAMERA_BEAM_RATIO_RANGE, positive=True)


def _blooming_in_range(value: Any) -> bool:
    """True for a real number inside CAMERA_BLOOMING_RANGE."""
    return _in_range(value, CAMERA_BLOOMING_RANGE)


def _cold_start_in_range(value: Any) -> bool:
    """True for a real number inside CAMERA_COLD_START_RANGE."""
    return _in_range(value, CAMERA_COLD_START_RANGE)


def _idle_in_range(value: Any) -> bool:
    """True for a real number inside CAMERA_IDLE_RANGE."""
    return _in_range(value, CAMERA_IDLE_RANGE)


def _beam_off_in_range(value: Any) -> bool:
    """True for a real number inside CAMERA_BEAM_OFF_RANGE."""
    return _in_range(value, CAMERA_BEAM_OFF_RANGE)


def merge_config(look: Look) -> str:
    """TOML for the core: the condition controls with the advanced tables merged on top."""
    try:
        advanced = tomllib.loads(look.advanced)
    except tomllib.TOMLDecodeError as err:
        raise GuiError(f"Advanced settings: {err}") from None
    if look.signal not in SIGNALS:
        raise GuiError(f"Unknown output signal '{look.signal}'")
    if look.standard not in STANDARDS:
        raise GuiError(f"Unknown television standard '{look.standard}'")
    if look.rf_rate not in RF_RATES:
        raise GuiError(f"Unknown RF sample rate '{look.rf_rate}'")
    if look.camera_tube not in CAMERA_TUBES:
        raise GuiError(f"Unknown camera tube '{look.camera_tube}'")
    if not _iris_in_range(look.iris_stops):
        raise GuiError(f"The iris must be between {IRIS_STOPS_RANGE[0]:g} and {IRIS_STOPS_RANGE[1]:g} stops")
    if look.camera_layout not in CAMERA_LAYOUTS:
        raise GuiError(f"Unknown camera layout '{look.camera_layout}'")
    if look.camera_processing not in CAMERA_PROCESSING:
        raise GuiError(f"Unknown camera electronics '{look.camera_processing}'")
    if not _temperature_in_range(look.camera_temperature_c):
        raise GuiError(
            f"The camera temperature must be between {CAMERA_TEMPERATURE_RANGE[0]:g} and {CAMERA_TEMPERATURE_RANGE[1]:g} °C"
        )
    if not _beam_ratio_in_range(look.camera_beam_ratio):
        raise GuiError(
            f"The camera beam current must be between {CAMERA_BEAM_RATIO_RANGE[0]:g} and {CAMERA_BEAM_RATIO_RANGE[1]:g}"
        )
    if not _blooming_in_range(look.camera_blooming):
        raise GuiError(
            f"The camera blooming must be between {CAMERA_BLOOMING_RANGE[0]:g} and {CAMERA_BLOOMING_RANGE[1]:g}"
        )
    if not isinstance(look.camera_cold_start, bool):
        raise GuiError("The camera cold start switch must be true or false")
    if not _cold_start_in_range(look.camera_cold_start_c):
        raise GuiError(
            f"The camera cold-start temperature must be between {CAMERA_COLD_START_RANGE[0]:g} and {CAMERA_COLD_START_RANGE[1]:g} °C"
        )
    if not _idle_in_range(look.camera_idle_s):
        raise GuiError(
            f"The camera lens cap time must be between {CAMERA_IDLE_RANGE[0]:g} and {CAMERA_IDLE_RANGE[1]:g} s"
        )
    if not _beam_off_in_range(look.camera_beam_off_s):
        raise GuiError(
            f"The camera beam-off time must be between {CAMERA_BEAM_OFF_RANGE[0]:g} and {CAMERA_BEAM_OFF_RANGE[1]:g} s"
        )
    doc: dict[str, Any] = {"condition": dict(look.condition)} if look.condition else {}
    if look.signal != DEFAULT_SIGNAL:
        doc["composite"] = {"enabled": True, "decoder": look.signal}
    _deep_merge(doc, advanced)  # after the signal, so the advanced text wins
    lines: list[str] = []
    _emit_table(doc, (), lines)
    return "\n".join(lines) + "\n" if lines else ""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_lane(key: str, points: Sequence[LanePoint]) -> None:
    """Refuses a lane the engine cannot read. Non-finite numbers are refused here, since TOML
    would write them as `nan` or `inf` and they would not make a usable schedule."""
    if key not in AUTOMATABLE_KEYS:
        raise GuiError(f"'{key}' cannot be automated")
    if not points:
        raise GuiError(f"The lane on '{key}' has no points")
    for point in points:
        if not math.isfinite(point.frame) or not math.isfinite(point.value):
            raise GuiError(f"The lane on '{key}' has a point that is not a finite number")
        if point.interp not in LANE_INTERPOLATIONS:
            raise GuiError(f"The lane on '{key}' has an unknown curve '{point.interp}'")


def _lane_base(look: Look, key: str) -> float:
    """The value a magnet lane rides on: the knob as the look sets it."""
    if key not in look.condition:
        raise GuiError(f"The lane on '{key}' needs that knob set in the look")
    return float(look.condition[key])


def automation_schedule(look: Look) -> dict[str, Any]:
    """The JSON document `vhsphys run --automate` reads, one track per lane."""
    tracks: dict[str, Any] = {}
    for key, points in look.automation.items():
        _check_lane(key, points)
        base = _lane_base(look, key) if key in MAGNET_KEYS else 0.0
        keyframes = []
        for point in points:
            value = point.value + base if key in MAGNET_KEYS else point.value
            keyframes.append({"frame": float(point.frame), "value": float(value), "interp": point.interp})
        tracks[ENGINE_TRACK_NAMES.get(key, key)] = {"keyframes": keyframes}
    return {"tracks": tracks}


def _write_schedule(look: Look, config_path: Path | str | None) -> Path:
    """Writes the schedule beside the look file, or to a new file in the temporary folder."""
    text = json.dumps(automation_schedule(look), indent=2, allow_nan=False)
    try:
        if config_path is None:
            fd, name = tempfile.mkstemp(prefix=AUTOMATION_TEMP_PREFIX, suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            return Path(name)
        path = Path(config_path).parent / AUTOMATION_FILE
        path.write_text(text, encoding="utf-8")
        return path
    except OSError as err:
        raise GuiError(f"Cannot write the lanes: {err}") from None


def _lanes_table(look: Look) -> dict[str, Any]:
    return {
        key: [{"frame": float(p.frame), "value": float(p.value), "interp": p.interp} for p in points]
        for key, points in look.automation.items()
    }


def _load_lanes(raw: Any) -> dict[str, tuple[LanePoint, ...]]:
    if not isinstance(raw, dict):
        raise GuiError("Look file: automation must be a table of lanes")
    lanes: dict[str, tuple[LanePoint, ...]] = {}
    for key, rows in raw.items():
        if not isinstance(rows, list):
            raise GuiError(f"Look file: the lane on '{key}' must be a list of points")
        points = []
        for row in rows:
            if (
                not isinstance(row, dict)
                or not _is_number(row.get("frame"))
                or not _is_number(row.get("value"))
                or not isinstance(row.get("interp"), str)
            ):
                raise GuiError(f"Look file: a point of the lane on '{key}' needs frame, value and interp")
            points.append(LanePoint(float(row["frame"]), float(row["value"]), row["interp"]))
        _check_lane(key, points)
        lanes[key] = tuple(points)
    return lanes


def save_look(look: Look) -> str:
    """A look file: the `[look]` table of the GUI followed by the core config derived from it.

    The core ignores the unknown `[look]` table, so the file works as `--config` too."""
    config = merge_config(look)  # validates the advanced text and the signal first
    for key, points in look.automation.items():
        _check_lane(key, points)  # a file the loader would refuse is never written
    fields = {
        "preset": look.preset,
        "seed": look.seed,
        "generations": look.generations,
        "signal": look.signal,
        "audio": look.audio,
        "standard": look.standard,
        "rf_rate": look.rf_rate,
        "camera_tube": look.camera_tube,
        "iris_stops": float(look.iris_stops),  # always written with a '.', so it reads back as a float
        "camera_layout": look.camera_layout,
        "camera_processing": look.camera_processing,
        "camera_temperature_c": float(look.camera_temperature_c),
        "camera_spectral": bool(look.camera_spectral),
        "camera_geometry": bool(look.camera_geometry),
        "camera_beam_ratio": float(look.camera_beam_ratio),
        "camera_blooming": float(look.camera_blooming),
        "camera_cold_start": bool(look.camera_cold_start),
        "camera_cold_start_c": float(look.camera_cold_start_c),
        "camera_idle_s": float(look.camera_idle_s),
        "camera_beam_off_s": float(look.camera_beam_off_s),
        "advanced": look.advanced,
    }
    if look.automation:
        # An inline table keeps the lanes inside `[look]`, so the core config that follows cannot end up in them.
        fields["automation"] = _lanes_table(look)
    lines = ["[look]"] + [f"{key} = {_toml_value(value)}" for key, value in fields.items()]
    text = "\n".join(lines) + "\n"
    if config:
        text += "\n" + config
    return text


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def load_look(text: str) -> Look:
    """The inverse of `save_look`. Only `[look]` and `[condition]` are read; the rest is derived."""
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as err:
        raise GuiError(f"Not a look file: {err}") from None
    section = doc.get("look")
    if not isinstance(section, dict):
        raise GuiError("Not a look file: there is no [look] table")
    defaults = Look()
    preset = section.get("preset", defaults.preset)
    if not isinstance(preset, str) or not preset:
        raise GuiError("Look file: preset must be a non-empty string")
    seed = section.get("seed", defaults.seed)
    if not _is_int(seed) or seed < 0:
        raise GuiError("Look file: seed must be an integer of 0 or more")
    generations = section.get("generations", defaults.generations)
    if not _is_int(generations) or not 1 <= generations <= MAX_GENERATIONS:
        raise GuiError(f"Look file: generations must be an integer from 1 to {MAX_GENERATIONS}")
    output_signal = section.get("signal", defaults.signal)
    if output_signal not in SIGNALS:
        raise GuiError(f"Look file: signal must be one of {', '.join(SIGNALS)}")
    audio = section.get("audio", defaults.audio)
    if audio not in AUDIO_MODES:
        raise GuiError(f"Look file: audio must be one of {', '.join(AUDIO_MODES)}")
    standard = section.get("standard", defaults.standard)
    if standard not in STANDARDS:
        raise GuiError(f"Look file: standard must be one of {', '.join(STANDARDS)}")
    rf_rate = section.get("rf_rate", defaults.rf_rate)
    if rf_rate not in RF_RATES:
        raise GuiError(f"Look file: rf_rate must be one of {', '.join(RF_RATES)}")
    camera_tube = section.get("camera_tube", defaults.camera_tube)
    if camera_tube not in CAMERA_TUBES:
        raise GuiError(f"Look file: camera_tube must be one of {', '.join(CAMERA_TUBES)}")
    iris_stops = section.get("iris_stops", defaults.iris_stops)
    if not _iris_in_range(iris_stops):
        raise GuiError(f"Look file: iris_stops must be a number from {IRIS_STOPS_RANGE[0]:g} to {IRIS_STOPS_RANGE[1]:g}")
    camera_layout = section.get("camera_layout", defaults.camera_layout)
    if camera_layout not in CAMERA_LAYOUTS:
        raise GuiError(f"Look file: camera_layout must be one of {', '.join(CAMERA_LAYOUTS)}")
    camera_processing = section.get("camera_processing", defaults.camera_processing)
    if camera_processing not in CAMERA_PROCESSING:
        raise GuiError(f"Look file: camera_processing must be one of {', '.join(CAMERA_PROCESSING)}")
    camera_temperature_c = section.get("camera_temperature_c", defaults.camera_temperature_c)
    if not _temperature_in_range(camera_temperature_c):
        raise GuiError(
            f"Look file: camera_temperature_c must be a number from {CAMERA_TEMPERATURE_RANGE[0]:g} to {CAMERA_TEMPERATURE_RANGE[1]:g}"
        )
    camera_spectral = section.get("camera_spectral", defaults.camera_spectral)
    if not isinstance(camera_spectral, bool):
        raise GuiError("Look file: camera_spectral must be true or false")
    camera_geometry = section.get("camera_geometry", defaults.camera_geometry)
    if not isinstance(camera_geometry, bool):
        raise GuiError("Look file: camera_geometry must be true or false")
    camera_beam_ratio = section.get("camera_beam_ratio", defaults.camera_beam_ratio)
    if not _beam_ratio_in_range(camera_beam_ratio):
        raise GuiError(
            f"Look file: camera_beam_ratio must be a number from {CAMERA_BEAM_RATIO_RANGE[0]:g} to {CAMERA_BEAM_RATIO_RANGE[1]:g}"
        )
    camera_blooming = section.get("camera_blooming", defaults.camera_blooming)
    if not _blooming_in_range(camera_blooming):
        raise GuiError(
            f"Look file: camera_blooming must be a number from {CAMERA_BLOOMING_RANGE[0]:g} to {CAMERA_BLOOMING_RANGE[1]:g}"
        )
    camera_cold_start = section.get("camera_cold_start", defaults.camera_cold_start)
    if not isinstance(camera_cold_start, bool):
        raise GuiError("Look file: camera_cold_start must be true or false")
    camera_cold_start_c = section.get("camera_cold_start_c", defaults.camera_cold_start_c)
    if not _cold_start_in_range(camera_cold_start_c):
        raise GuiError(
            f"Look file: camera_cold_start_c must be a number from {CAMERA_COLD_START_RANGE[0]:g} to {CAMERA_COLD_START_RANGE[1]:g}"
        )
    camera_idle_s = section.get("camera_idle_s", defaults.camera_idle_s)
    if not _idle_in_range(camera_idle_s):
        raise GuiError(
            f"Look file: camera_idle_s must be a number from {CAMERA_IDLE_RANGE[0]:g} to {CAMERA_IDLE_RANGE[1]:g}"
        )
    camera_beam_off_s = section.get("camera_beam_off_s", defaults.camera_beam_off_s)
    if not _beam_off_in_range(camera_beam_off_s):
        raise GuiError(
            f"Look file: camera_beam_off_s must be a number from {CAMERA_BEAM_OFF_RANGE[0]:g} to {CAMERA_BEAM_OFF_RANGE[1]:g}"
        )
    advanced = section.get("advanced", defaults.advanced)
    if not isinstance(advanced, str):
        raise GuiError("Look file: advanced must be a string")
    raw = doc.get("condition", {})
    if not isinstance(raw, dict):
        raise GuiError("Look file: [condition] must be a table")
    condition: dict[str, float | bool] = {}
    for key, value in raw.items():
        if not isinstance(value, (int, float, bool, str)):
            raise GuiError(f"Look file: condition value '{key}' must be a number, a bool or a string")
        condition[key] = value
    automation = _load_lanes(section.get("automation", {}))
    return Look(
        automation=automation,
        preset=preset,
        seed=seed,
        condition=condition,
        advanced=advanced,
        generations=generations,
        signal=output_signal,
        audio=audio,
        standard=standard,
        rf_rate=rf_rate,
        camera_tube=camera_tube,
        iris_stops=float(iris_stops),
        camera_layout=camera_layout,
        camera_processing=camera_processing,
        camera_temperature_c=float(camera_temperature_c),
        camera_spectral=camera_spectral,
        camera_geometry=camera_geometry,
        camera_beam_ratio=float(camera_beam_ratio),
        camera_blooming=float(camera_blooming),
        camera_cold_start=camera_cold_start,
        camera_cold_start_c=float(camera_cold_start_c),
        camera_idle_s=float(camera_idle_s),
        camera_beam_off_s=float(camera_beam_off_s),
    )


def validate_advanced(text: str) -> str | None:
    """None when `text` is empty or valid TOML, otherwise the parser's message."""
    if not text.strip():
        return None
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as err:
        return str(err)
    return None


# ---------------------------------------------------------------- command lines


def _micros(seconds: float) -> str:
    """Seconds cut (not rounded) to whole microseconds, so a seek never skips the frame it aims at."""
    return f"{math.floor(seconds * MICROSECONDS) / MICROSECONDS:.6f}"


def run_args(binary: Path | str, req: RunRequest, config_path: Path | str | None) -> list[str]:
    """Command line of `vhsphys run` for a request."""
    if req.backend not in BACKENDS:
        raise GuiError(f"Unknown compute backend '{req.backend}'")
    args = [str(binary), "run", str(req.input), str(req.output), "--preset", req.look.preset, "--seed", str(req.look.seed)]
    if req.look.generations > 1:
        args += ["--generations", str(req.look.generations)]
    if req.look.audio != DEFAULT_AUDIO:
        args += ["--audio", req.look.audio]
    if req.look.standard != DEFAULT_STANDARD:
        args += ["--standard", req.look.standard]
    if req.look.rf_rate != DEFAULT_RF_RATE:
        args += ["--rf-rate", req.look.rf_rate]
    if req.look.camera_tube != DEFAULT_CAMERA_TUBE:
        args += ["--camera-tube", req.look.camera_tube, "--iris-stops", repr(float(req.look.iris_stops))]
        if req.look.camera_layout != DEFAULT_CAMERA_LAYOUT:
            args += ["--camera-layout", req.look.camera_layout]
        if req.look.camera_processing != DEFAULT_CAMERA_PROCESSING:
            args += ["--camera-processing", req.look.camera_processing]
        if req.look.camera_temperature_c != DEFAULT_CAMERA_TEMPERATURE_C:
            args += ["--camera-temperature", repr(float(req.look.camera_temperature_c))]
        if req.look.camera_spectral:
            args.append("--camera-spectral")
        if req.look.camera_geometry:
            args.append("--camera-geometry")
        if req.look.camera_beam_ratio != DEFAULT_CAMERA_BEAM_RATIO:
            args += ["--camera-beam-ratio", repr(float(req.look.camera_beam_ratio))]
        if req.look.camera_blooming != DEFAULT_CAMERA_BLOOMING:
            args += ["--camera-blooming", repr(float(req.look.camera_blooming))]
        if req.look.camera_cold_start:
            args += ["--camera-cold-start", repr(float(req.look.camera_cold_start_c))]
        if req.look.camera_idle_s > 0:
            args += ["--camera-idle", repr(float(req.look.camera_idle_s))]
        if req.look.camera_beam_off_s > 0:
            args += ["--camera-beam-off", repr(float(req.look.camera_beam_off_s))]
    if config_path is not None:
        args += ["--config", str(config_path)]
    if req.look.automation:
        args += ["--automate", str(_write_schedule(req.look, config_path))]
    frame, seconds = snap_start(req.start, req.look.standard)
    if frame > 0:
        args += ["--start", _micros(seconds)]
    if req.duration is not None:
        args += ["-t", repr(float(req.duration))]
    if req.size is not None:
        args += ["--size", f"{req.size[0]}x{req.size[1]}"]
    args += ["--crf", str(req.crf)]
    if req.threads is not None:
        args += ["--threads", str(req.threads)]
    if req.backend != DEFAULT_BACKEND:
        args += ["--backend", req.backend]
    return args


def backend_info_args(binary: Path | str) -> list[str]:
    """Command line asking the CLI for compute backend and precision capabilities."""
    return [str(binary), BACKEND_COMMAND]


def _parse_flag(value: str) -> bool | None:
    lowered = value.strip().lower()
    if lowered in _TRUTHY_VALUES:
        return True
    if lowered in _FALSY_VALUES:
        return False
    return None


def parse_backend_info(text: str) -> BackendInfo | None:
    """Parse stdout of `vhsphys backend` into a `BackendInfo`, or None if unrecognised."""
    fields: dict[str, str] = {}
    for raw in text.splitlines():
        key, sep, value = raw.partition(":")
        if sep:
            fields[key.strip().lower()] = value.strip()
    if "gpu_compiled" not in fields and "gpu_available" not in fields:
        return None
    gpu_compiled = bool(_parse_flag(fields.get("gpu_compiled", "")))
    gpu_available = bool(_parse_flag(fields.get("gpu_available", "")))
    shader_f64 = _parse_flag(fields["shader_f64"]) if "shader_f64" in fields else None
    default_precision = "SHADER_F64 (f64)" if shader_f64 else ("portable (f32/df32)" if gpu_available else "CPU only")
    return BackendInfo(
        gpu_compiled=gpu_compiled,
        gpu_available=gpu_available,
        adapter=fields.get("adapter", ""),
        driver_backend=fields.get("driver_backend", ""),
        device_type=fields.get("device_type", ""),
        shader_f64=shader_f64,
        precision=fields.get("precision", default_precision),
        detail=fields.get("detail", ""),
    )


def parse_progress(text: str) -> Progress | None:
    """The last progress update in the CLI's stderr, if any."""
    last: re.Match[str] | None = None
    for last in _PROGRESS_RE.finditer(text):
        pass
    if last is None:
        return None
    return Progress(int(last.group(1)), float(last.group(2) or last.group(3)))


def partial_path(output: str | Path) -> Path:
    """Where a render is written until it is complete. The extension stays: it picks the encoder."""
    path = Path(output)
    return path.with_name(f".{path.stem}.partial{path.suffix}")


def decode_args(
    ffmpeg: str,
    path: str | Path,
    size: tuple[int, int],
    start: float = 0.0,
    frames: int | None = None,
    standard: str = DEFAULT_STANDARD,
) -> list[str]:
    """An ffmpeg command writing packed RGB24 frames of `size` to stdout, from `start` on, at the rate of `standard`."""
    num, den = FRAME_RATES[standard]
    args = [ffmpeg, "-v", "error"]
    if start > 0:
        args += ["-ss", _micros(start)]
    args += ["-i", str(path), "-an", "-vf", f"fps={num}/{den},scale={size[0]}:{size[1]}:flags=bicubic"]
    if frames is not None:
        args += ["-frames:v", str(frames)]
    args += ["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    return args


# ---------------------------------------------------------------- background jobs


class Job:
    """A background process. Nothing here blocks except `wait`, so a timer can poll it."""

    def __init__(self, args: Sequence[str], *, capture_stdout: bool = False) -> None:
        self._args = [str(a) for a in args]
        self._capture = capture_stdout
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._readers: list[threading.Thread] = []
        self._log = ""
        self._progress: Progress | None = None
        self._stdout = bytearray()
        self._cancelled = False

    def start(self) -> Job:
        if self._proc is not None:
            raise GuiError("The process was already started")
        options = spawn_options()
        if os.name == "posix":
            options["start_new_session"] = True  # own process group, so cancel reaches the children
        try:
            self._proc = subprocess.Popen(
                self._args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE if self._capture else subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                **options,
            )
        except (OSError, ValueError) as err:
            raise GuiError(f"Cannot start {self._args[0] if self._args else 'the process'}: {err}") from None
        assert self._proc.stderr is not None
        self._readers.append(threading.Thread(target=self._read_stderr, args=(self._proc.stderr.fileno(),), daemon=True))
        if self._capture:
            assert self._proc.stdout is not None
            self._readers.append(threading.Thread(target=self._read_stdout, args=(self._proc.stdout.fileno(),), daemon=True))
        for reader in self._readers:
            reader.start()
        threading.Thread(target=self._watch, daemon=True).start()
        return self

    # -- worker threads

    def _read_stderr(self, fd: int) -> None:
        # Progress updates end in "\r", not "\n", so the pipe is read in chunks, not lines.
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            try:
                chunk = os.read(fd, READ_CHUNK)
            except OSError:
                break
            text = decoder.decode(chunk, final=not chunk).replace("\r", "\n")
            if text:
                with self._lock:
                    self._log = (self._log + text)[-LOG_CHARS:]
                    progress = parse_progress(self._log[-PROGRESS_WINDOW:])
                    if progress is not None:
                        self._progress = progress
            if not chunk:
                break

    def _read_stdout(self, fd: int) -> None:
        while True:
            try:
                chunk = os.read(fd, READ_CHUNK)
            except OSError:
                break
            if not chunk:
                break
            with self._lock:
                self._stdout.extend(chunk)

    def _watch(self) -> None:
        proc = self._proc
        assert proc is not None
        proc.wait()
        deadline = time.monotonic() + DRAIN_GRACE_S
        for reader in self._readers:
            reader.join(max(0.0, deadline - time.monotonic()))
        # A reader that is still blocked owns its descriptor: closing it under the read could hit a reused fd.
        if not any(reader.is_alive() for reader in self._readers):
            for pipe in (proc.stderr, proc.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        self._done.set()

    # -- public interface

    def poll(self) -> JobState:
        with self._lock:
            log, progress, cancelled = self._log, self._progress, self._cancelled
        finished = self._done.is_set()
        returncode = self._proc.returncode if finished and self._proc is not None else None
        if cancelled and returncode == 0:
            returncode = CANCELLED_RETURNCODE
        return JobState(
            running=not finished,
            returncode=returncode,
            cancelled=cancelled,
            progress=progress,
            log=log,
        )

    def wait(self, timeout: float | None = None) -> JobState:
        if self._proc is None:
            raise GuiError("The process was not started")
        if not self._done.wait(timeout):
            raise TimeoutError(f"the process did not finish within {timeout} s")
        return self.poll()

    def cancel(self) -> None:
        with self._lock:
            proc = self._proc
            if proc is None or self._cancelled or self._done.is_set():
                return
            self._cancelled = True
        if os.name == "posix":
            threading.Thread(target=self._terminate_group, args=(proc.pid,), daemon=True).start()
        else:
            try:
                proc.kill()
            except OSError:
                pass

    @staticmethod
    def _terminate_group(pgid: int) -> None:
        """SIGTERM the process group, SIGKILL whatever is still there after a grace period."""
        try:
            os.killpg(pgid, signal.SIGTERM)
        except OSError:
            return  # already gone
        deadline = time.monotonic() + KILL_GRACE_S
        while time.monotonic() < deadline:
            try:
                os.killpg(pgid, 0)
            except OSError:
                return
            time.sleep(KILL_POLL_S)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass

    @property
    def stdout(self) -> bytes:
        with self._lock:
            return bytes(self._stdout)

"""Lanes: offsets that move a knob while the clip plays, in the look, on the command line and in the window."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import fields, replace
from pathlib import Path

import pytest

from vhsgui import backend
from vhsgui.model import (
    AUTOMATABLE_KEYS,
    CONDITION_FIELDS,
    LANE_INTERPOLATIONS,
    GuiError,
    LanePoint,
    Look,
    RunRequest,
    fps_of,
)

FLOAT_KNOBS = {f.key for f in CONDITION_FIELDS if f.kind == "float"} | {f.name for f in fields(Look) if f.type in ("float", float)}


def lanes_look() -> Look:
    return Look(
        preset="pristine",
        condition={"head_magnet_cm": 12.0},
        automation={
            "tracking_error_um": (LanePoint(0.0, 0.0), LanePoint(10.0, 5.0, "hold")),
            "ground_loop_mv": (LanePoint(3.0, 50.0),),
            "head_magnet_cm": (LanePoint(0.0, -2.0), LanePoint(5.0, 3.0, "smooth")),
            "iris_stops": (LanePoint(2.0, 0.5, "cosine"), LanePoint(8.0, -1.0)),
        },
    )


# ------------------------------------------------------------------------------- the model


def test_every_automatable_key_is_a_numeric_knob():
    assert len(set(AUTOMATABLE_KEYS)) == len(AUTOMATABLE_KEYS)
    for key in AUTOMATABLE_KEYS:
        assert key in FLOAT_KNOBS, key
    assert Look().automation == {}
    assert LanePoint(1.0, 2.0).interp in LANE_INTERPOLATIONS


# ----------------------------------------------------------------- the schedule the engine reads


def test_a_look_without_lanes_passes_no_schedule(tmp_path):
    args = backend.run_args("vhsphys", RunRequest("in.mp4", "out.mp4", Look()), tmp_path / "look.toml")
    assert "--automate" not in args


def test_lanes_become_the_engine_schedule():
    doc = backend.automation_schedule(lanes_look())

    def kf(frame: float, value: float, interp: str = "linear") -> dict:
        return {"frame": frame, "value": value, "interp": interp}

    assert doc == {
        "tracks": {
            # the tracking error is the engine's tracking offset
            "tracking_offset_um": {"keyframes": [kf(0.0, 0.0), kf(10.0, 5.0, "hold")]},
            "ground_loop_mv": {"keyframes": [kf(3.0, 50.0)]},
            # the engine's magnet tracks are positions, so the lane rides on the knob
            "head_magnet_cm": {"keyframes": [kf(0.0, 10.0), kf(5.0, 15.0, "smooth")]},
            "iris_stops": {"keyframes": [kf(2.0, 0.5, "cosine"), kf(8.0, -1.0)]},
        }
    }


def test_a_lane_on_a_magnet_needs_its_knob_in_the_look():
    look = replace(lanes_look(), condition={})
    with pytest.raises(GuiError):
        backend.automation_schedule(look)


@pytest.mark.parametrize(
    "automation",
    [
        {"tape_age_years": (LanePoint(0.0, 1.0),)},
        {"ground_loop_mv": (LanePoint(0.0, 1.0, "bounce"),)},
        {"ground_loop_mv": (LanePoint(0.0, math.nan),)},
        {"ground_loop_mv": (LanePoint(math.inf, 1.0),)},
        {"ground_loop_mv": ()},
    ],
)
def test_a_lane_the_engine_cannot_read_is_refused(automation, tmp_path):
    look = Look(automation=automation)
    with pytest.raises(GuiError):
        backend.automation_schedule(look)
    with pytest.raises(GuiError):
        backend.run_args("vhsphys", RunRequest("in.mp4", "out.mp4", look), tmp_path / "look.toml")


def test_run_args_writes_the_schedule_next_to_the_config_and_passes_it(tmp_path):
    look = lanes_look()
    args = backend.run_args("vhsphys", RunRequest("in.mp4", "out.mp4", look), tmp_path / "look.toml")
    path = Path(args[args.index("--automate") + 1])
    assert path.parent == tmp_path
    assert json.loads(path.read_text()) == backend.automation_schedule(look)


def test_lanes_survive_saving_and_loading_the_look():
    look = lanes_look()
    assert backend.load_look(backend.save_look(look)) == look


# ------------------------------------------------------------------------- through the engine


def render_frames(binary: Path, clip: Path, out_dir: Path, look: Look) -> list[bytes]:
    """Three frames of the clip as PNG bytes, rendered on the host: the card does not follow the outside world's lanes,
    so a run with one plays on the host, and the run it is compared with must play there too."""
    out_dir.mkdir()
    req = RunRequest(str(clip), str(out_dir / "f_%03d.png"), look, start=0.0, duration=3 / fps_of(), backend="cpu")
    config = out_dir / "look.toml"
    config.write_text(backend.merge_config(look), encoding="utf-8")
    subprocess.run(backend.run_args(binary, req, config), check=True, capture_output=True)
    return [p.read_bytes() for p in sorted(out_dir.glob("f_*.png"))]


def test_a_constant_lane_renders_as_the_knob_moved(binary, clip, tmp_path):
    base = Look(preset="pristine", condition={"ground_loop_mv": 0.0})
    lane = replace(base, automation={"ground_loop_mv": (LanePoint(0.0, 120.0),)})
    moved = replace(base, condition={"ground_loop_mv": 120.0})
    with_lane = render_frames(binary, clip, tmp_path / "lane", lane)
    assert len(with_lane) == 3
    assert with_lane == render_frames(binary, clip, tmp_path / "moved", moved)
    assert with_lane != render_frames(binary, clip, tmp_path / "base", base)


# --------------------------------------------------------------------------------- the window


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, binary, tmp_path):
    from vhsgui.app import MainWindow

    win = MainWindow(binary=binary, workdir=tmp_path / "work")
    win.resize(1280, 900)
    win.show()
    yield win
    win.close()
    app.processEvents()


def test_lanes_are_added_only_when_asked_and_kept_across_both_modes(window):
    assert window.lane_keys() == ()
    assert window.look().automation == {}
    window.add_lane("ground_loop_mv")
    window.add_lane("iris_stops")
    assert window.lane_keys() == ("ground_loop_mv", "iris_stops")
    assert window.lane_strip.keys() == ("ground_loop_mv", "iris_stops")
    points = window.look().automation["ground_loop_mv"]
    assert len(points) == 1 and points[0].value == 0.0
    for schematic in (not window.schematic_mode, window.schematic_mode):
        window.set_schematic_mode(schematic)
        assert window.lane_keys() == ("ground_loop_mv", "iris_stops")
    window.remove_lane("ground_loop_mv")
    assert window.lane_keys() == ("iris_stops",)
    assert "ground_loop_mv" not in window.look().automation


def test_only_automatable_knobs_get_a_lane(window):
    with pytest.raises(GuiError):
        window.add_lane("tape_age_years")
    assert window.lane_keys() == ()


def test_every_automatable_knob_can_have_a_lane(window):
    for key in AUTOMATABLE_KEYS:
        window.add_lane(key)
    assert window.lane_keys() == AUTOMATABLE_KEYS
    assert set(window.look().automation) == set(AUTOMATABLE_KEYS)
    backend.automation_schedule(window.look())


def test_a_lane_on_a_magnet_pins_its_knob_in_the_look(window):
    window.add_lane("head_magnet_cm")
    assert isinstance(window.look().condition["head_magnet_cm"], float)
    backend.automation_schedule(window.look())


def test_lane_points_reach_the_look_and_come_back_with_it(window, tmp_path):
    points = (LanePoint(0.0, 0.0), LanePoint(30.0, 1.5, "smooth"))
    window.add_lane("iris_stops")
    window.set_lane_points("iris_stops", points)
    assert window.look().automation["iris_stops"] == points
    path = tmp_path / "look.toml"
    window.save_look(str(path))
    window.remove_lane("iris_stops")
    window.load_look(str(path))
    assert window.lane_keys() == ("iris_stops",)
    assert window.look().automation["iris_stops"] == points

"""Tests for compute backend selection and GPU adapter/precision reporting in the GUI."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import subprocess
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QRect  # noqa: E402
from PySide6.QtWidgets import QAbstractButton, QApplication, QComboBox, QDoubleSpinBox, QLabel, QPushButton  # noqa: E402

from vhsgui import backend  # noqa: E402
from vhsgui.model import BACKENDS, DEFAULT_BACKEND, BackendInfo, GuiError, Look, RunRequest  # noqa: E402


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, binary, ffmpeg, ffprobe, tmp_path):
    from vhsgui.app import MainWindow

    win = MainWindow(binary=binary, workdir=tmp_path / "work")
    win.show()
    yield win
    win.close()
    app.processEvents()


def wait_for(app, predicate, timeout: float = 90.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.02)
    pytest.fail("timed out waiting for condition")


def child(win, cls, name: str):
    found = win.findChild(cls, name)
    assert found is not None, f"no {cls.__name__} named {name}"
    return found


def test_run_args_backend_flag_validation_and_emission():
    assert BACKENDS == ("auto", "cpu", "gpu")
    assert DEFAULT_BACKEND == "cpu"

    auto_args = backend.run_args("/x/vhsphys", RunRequest("in.mp4", "out.mp4", Look()), None)
    assert "--backend" not in auto_args

    for chosen in ("auto", "gpu"):
        args = backend.run_args("/x/vhsphys", RunRequest("in.mp4", "out.mp4", Look(), backend=chosen), None)
        idx = args.index("--backend")
        assert args[idx + 1] == chosen

    with pytest.raises(GuiError, match="Unknown compute backend"):
        backend.run_args("/x/vhsphys", RunRequest("in.mp4", "out.mp4", Look(), backend="tpu"), None)


def test_parse_backend_info_variants():
    f64 = backend.parse_backend_info(
        "gpu_compiled: yes\n"
        "gpu_available: yes\n"
        "adapter: Test Discrete GPU\n"
        "driver_backend: Vulkan\n"
        "device_type: DiscreteGpu\n"
        "shader_f64: yes\n"
        "precision: SHADER_F64 (f64)\n"
    )
    assert isinstance(f64, BackendInfo)
    assert f64.gpu_compiled and f64.gpu_available and f64.shader_f64 is True
    assert f64.adapter == "Test Discrete GPU"
    assert "FP64 (SHADER_F64)" in f64.summary

    f32 = backend.parse_backend_info(
        "gpu_compiled: yes\n"
        "gpu_available: yes\n"
        "adapter: Portable Adapter\n"
        "driver_backend: Metal\n"
        "device_type: IntegratedGpu\n"
        "shader_f64: no\n"
        "precision: portable (f32/df32)\n"
    )
    assert f32 is not None and f32.gpu_available and f32.shader_f64 is False
    assert "portable f32/df32" in f32.summary

    cpu_only = backend.parse_backend_info(
        "gpu_compiled: no\n"
        "gpu_available: no\n"
        "precision: CPU only\n"
        "detail: built without the `gpu` feature\n"
    )
    assert cpu_only is not None and not cpu_only.gpu_compiled and not cpu_only.gpu_available
    assert "CPU only" in cpu_only.summary

    assert backend.parse_backend_info("") is None
    assert backend.parse_backend_info("unexpected text\n") is None


def test_cli_backend_subcommand_reports_capabilities(binary):
    result = subprocess.run(backend.backend_info_args(binary), capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    info = backend.parse_backend_info(result.stdout)
    assert info is not None
    if info.gpu_available:
        assert info.adapter.strip()
        assert info.shader_f64 is not None


def test_backend_selector_stays_reachable_in_both_modes(app, window):
    from vhsgui.app import WINDOW_MIN_SIZE

    combo = child(window, QComboBox, "backendCombo")
    badge = child(window, QLabel, "backendStatusLabel")
    about = child(window, QPushButton, "aboutButton")
    assert [combo.itemData(i) for i in range(combo.count())] == list(BACKENDS)
    assert combo.currentData() == DEFAULT_BACKEND

    window.resize(*WINDOW_MIN_SIZE)
    app.processEvents()
    for mode_on in (False, True):
        window.set_schematic_mode(mode_on)
        app.processEvents()
        area = window.rect()
        for widget in (about, combo, badge):
            assert widget.isVisibleTo(window), (widget.objectName(), mode_on)
            box = QRect(widget.mapTo(window, QPoint(0, 0)), widget.size())
            assert area.contains(box), (widget.objectName(), mode_on, box, area)


def test_window_probes_backend_async_and_populates_about_and_tooltips(app, window):
    from vhsgui.app import AboutDialog

    wait_for(app, lambda: not window.backend_pending and window.backend_info is not None, timeout=30.0)
    info = window.backend_info
    assert info is not None

    combo = child(window, QComboBox, "backendCombo")
    badge = child(window, QLabel, "backendStatusLabel")
    status = child(window, QLabel, "statusLabel")
    assert info.summary in status.text()
    # The CPU is the default; Auto shows what the probe found.
    combo.setCurrentIndex(combo.findData("auto"))
    app.processEvents()
    if info.gpu_available:
        expected_badge = "SHADER_F64" if info.shader_f64 else "portable f32"
        assert expected_badge in badge.text()
        assert info.adapter in badge.toolTip()
        assert info.adapter in combo.toolTip()

    base_look = window.look()
    combo.setCurrentIndex(combo.findData("cpu"))
    app.processEvents()
    assert badge.text() == "CPU"
    assert window.look() == base_look

    dlg = AboutDialog(window, backend_info=info, selected_backend="auto")
    about_text = child(dlg, QLabel, "aboutBackendLabel").text()
    if info.gpu_available:
        assert info.adapter in about_text
        assert ("SHADER_F64" if info.shader_f64 else "f32/df32") in about_text
    else:
        assert "CPU only" in about_text
    dlg.close()


def test_backend_combo_drives_render_and_disables_while_busy(app, window, clip, tmp_path):
    wait_for(app, lambda: window.backend_info is not None, timeout=30.0)
    info = window.backend_info
    assert info is not None

    window.set_schematic_mode(True)
    app.processEvents()

    combo = child(window, QComboBox, "backendCombo")
    target_backend = "gpu" if info.gpu_available else "cpu"
    combo.setCurrentIndex(combo.findData(target_backend))

    window.open_input(str(clip))
    out = tmp_path / "gpu_mode_out.mp4"
    window.set_output(str(out))
    child(window, QDoubleSpinBox, "durationSpin").setValue(0.4)
    child(window, QPushButton, "renderButton").click()

    assert window.busy
    assert not combo.isEnabled()
    wait_for(app, lambda: not window.busy)

    assert combo.isEnabled()
    assert out.is_file() and out.stat().st_size > 1000
    assert "done" in child(window, QLabel, "statusLabel").text().lower()

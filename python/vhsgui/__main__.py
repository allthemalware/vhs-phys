"""Command line entry point: python -m vhsgui [--schematic | --panels] [--page {camera,circuit,outside}] [--binary PATH] [--screenshot PNG] [input]."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

EXIT_FAILURE = 1
EXIT_MISSING_TOOL = 2
SCREENSHOT_TIMEOUT_MS = 30_000  # longest wait for the first source frame
SCREENSHOT_POLL_MS = 50
SCREENSHOT_SIZE = (1280, 900)  # screenshots use a stable canvas regardless of the desktop

MISSING_BINARY = "vhsphys not found. Build it with: cargo build --release"
MISSING_FFMPEG = "ffmpeg not found. Install it with your package manager, for example: apt install ffmpeg"
MISSING_BUNDLED_FFMPEG = MISSING_FFMPEG + ", or place it beside the app"
MISSING_FFPROBE = "ffprobe not found. It comes with ffmpeg: install it with your package manager"
WINDOWS_FFMPEG_HINT = (
    "Run the vhs-phys installer again and leave \"Download ffmpeg and ffprobe\" ticked, "
    "or put ffmpeg.exe and ffprobe.exe in the folder of vhs-phys.exe."
)
MISSING_WINDOWS_FFMPEG = "ffmpeg not found. " + WINDOWS_FFMPEG_HINT
MISSING_WINDOWS_FFPROBE = "ffprobe not found. " + WINDOWS_FFMPEG_HINT
MACOS_FFMPEG_HINT = (
    "Install it with Homebrew (brew install ffmpeg), or run the VHS-Phys installer "
    "and leave \"Download ffmpeg and ffprobe\" selected."
)
MISSING_MACOS_FFMPEG = "ffmpeg not found. " + MACOS_FFMPEG_HINT
MISSING_MACOS_FFPROBE = "ffprobe not found. " + MACOS_FFMPEG_HINT
# Homebrew's folders on Apple silicon and on Intel Macs
MACOS_TOOL_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")
# the desktop entry the Linux packages install; the desktop matches the window to it for its icon
DESKTOP_FILE_NAME = "vhs-phys"
APP_COMMAND = "vhs-phys"  # the packaged app, and the launcher the Linux packages install
LIBRARY_PATH = "LD_LIBRARY_PATH"
DIALOG_TITLE = "vhs-phys"
PLATFORM = sys.platform  # read at each call, so a test can stand in another system


HELP_DESCRIPTION = """\
Desktop front end for vhs-phys. The window opens on the phosphor schematic
(the signal-chain page); the Panels / Schematic buttons switch views at any time."""
HELP_EPILOG = """\
examples:
  python -m vhsgui clip.mp4                 open a video on the schematic
  python -m vhsgui --page camera clip.mp4   start on the camera page
  python -m vhsgui --page outside clip.mp4  start on the interference page
  python -m vhsgui --panels clip.mp4        start with the plain settings panels
  QT_QPA_PLATFORM=offscreen python -m vhsgui --screenshot out.png clip.mp4
"""


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    from vhsgui import backend

    installed = bool(backend.bundle_dirs()) or Path(sys.argv[0]).name == APP_COMMAND
    parser = argparse.ArgumentParser(
        prog=APP_COMMAND if installed else "python -m vhsgui",
        description=HELP_DESCRIPTION,
        epilog=HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", nargs="?", help="video file to open")
    parser.add_argument(
        "--binary",
        metavar="PATH",
        help="the vhsphys executable (default: $VHSPHYS_BIN, then target/release, target/debug, then the PATH)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--schematic", action="store_true", help="start with the phosphor schematic (the default)")
    mode.add_argument("--panels", action="store_true", help="start with the settings panels instead of the schematic")
    parser.add_argument(
        "--page",
        choices=("camera", "circuit", "outside"),
        help="schematic page to start on: camera, circuit (signal chain) or outside (interference); default: circuit",
    )
    parser.add_argument("--screenshot", metavar="PNG", help="save a picture of the window and exit (works with QT_QPA_PLATFORM=offscreen)")
    args = parser.parse_args(argv)
    if args.page is not None and args.panels:
        parser.error("--page cannot be used with --panels")
    args.schematic = not args.panels
    if args.page is None:
        args.page = "circuit"
    return args


def has_no_console() -> bool:
    """Whether this is the packaged Windows or macOS app, built without a console: nobody sees its stderr."""
    from vhsgui import backend

    return bool(backend.bundle_dirs()) and PLATFORM in ("win32", "darwin")


def show_dialog(message: str) -> None:
    """Show a failure in a message box and wait until it is closed."""
    from PySide6.QtWidgets import QApplication, QMessageBox

    if QApplication.instance() is None:
        _app = QApplication(sys.argv[:1])  # kept alive while the box is open
    QMessageBox.critical(None, DIALOG_TITLE, message)


def report(message: str, *, screenshot: bool = False) -> None:
    """Say why the window cannot open: on stderr and, where the app has no console, in a message box.
    A screenshot run and an offscreen display get no box, so nothing waits for a click."""
    print(message, file=sys.stderr)  # with no stderr at all, print writes nothing
    if has_no_console() and not screenshot and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
        show_dialog(message)


def add_bundle_to_path() -> None:
    """Make bundled tools available to the window and its child processes."""
    from vhsgui import backend

    directories = backend.bundle_dirs()
    if not directories:
        return
    existing = os.environ.get("PATH", "").split(os.pathsep)
    additions = [str(directory) for directory in directories if str(directory) not in existing]
    if additions:
        os.environ["PATH"] = os.pathsep.join([*additions, *existing])


def restore_library_path() -> None:
    """Take the packaged app's own folders back off LD_LIBRARY_PATH, where its launcher put them.
    Every tool the window starts would inherit them, and the system's ffmpeg would then load the
    app's copies of libraries such as libstdc++, older than its own, and fail to start. The app
    keeps finding its libraries: the loader reads the variable once, when the process starts."""
    from vhsgui import backend

    bundle = set(backend.bundle_dirs())
    parts = [part for part in os.environ.get(LIBRARY_PATH, "").split(os.pathsep) if part]
    if not bundle or not parts:
        return
    kept = [part for part in parts if Path(part).resolve() not in bundle]
    if len(kept) == len(parts):
        return
    if kept:
        os.environ[LIBRARY_PATH] = os.pathsep.join(kept)
    else:
        del os.environ[LIBRARY_PATH]


def add_macos_tool_dirs() -> None:
    """Let the packaged macOS app find a Homebrew ffmpeg. Started from the Finder it gets only the
    system folders on its PATH, never the shell's. Homebrew's folders go last, after the app's own."""
    from vhsgui import backend

    if PLATFORM != "darwin" or not backend.bundle_dirs():
        return
    existing = [part for part in os.environ.get("PATH", "").split(os.pathsep) if part]
    additions = [directory for directory in MACOS_TOOL_DIRS if directory not in existing]
    if additions:
        os.environ["PATH"] = os.pathsep.join([*existing, *additions])


def _run_window(args: argparse.Namespace, binary: str, ffmpeg: str, ffprobe: str) -> int:
    # Qt is loaded only now, so `--help` and the tool checks work without a display.
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    from vhsgui.app import MainWindow
    from vhsgui.model import GuiError

    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setDesktopFileName(DESKTOP_FILE_NAME)
    try:
        window = MainWindow(binary, ffmpeg=ffmpeg, ffprobe=ffprobe)
    except GuiError as err:
        report(str(err), screenshot=bool(args.screenshot))
        return EXIT_FAILURE
    if args.input:
        window.open_input(args.input)
    if args.schematic:
        window.set_schematic_page(args.page)
        window.set_schematic_mode(True)
    window.show()

    if not args.screenshot:
        return app.exec()

    if args.input and window.media is None:
        print(window.status_label.text(), file=sys.stderr)
        window.close()
        return EXIT_FAILURE
    loop = QEventLoop()
    ticker = QTimer()
    ticker.setInterval(SCREENSHOT_POLL_MS)
    limit = QTimer()
    limit.setSingleShot(True)
    limit.setInterval(SCREENSHOT_TIMEOUT_MS)

    def check() -> None:
        if not window.backend_pending and (window.preview.image() is not None or not window.source_pending):
            loop.quit()

    ticker.timeout.connect(check)
    limit.timeout.connect(loop.quit)
    ticker.start()
    limit.start()
    loop.exec()
    ticker.stop()
    limit.stop()
    app.processEvents()
    window.resize(*SCREENSHOT_SIZE)
    app.processEvents()
    if args.schematic:
        shown = {"camera": window.camera, "circuit": window.schematic, "outside": window.outside}[window.schematic_page]
        shown.skip_boot()
    picture = window.grab()
    saved = picture.save(args.screenshot)
    window.close()
    if not saved:
        print(f"Cannot save {args.screenshot}", file=sys.stderr)
        return EXIT_FAILURE
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    restore_library_path()
    add_bundle_to_path()
    add_macos_tool_dirs()
    args = _parse(argv)
    from vhsgui import backend
    from vhsgui.model import GuiError

    screenshot = bool(args.screenshot)
    windows = PLATFORM == "win32"
    macos_app = PLATFORM == "darwin" and bool(backend.bundle_dirs())
    try:
        binary = backend.find_binary(args.binary)
    except GuiError as err:
        report(str(err), screenshot=screenshot)
        return EXIT_MISSING_TOOL
    if binary is None:
        report(MISSING_BINARY, screenshot=screenshot)
        return EXIT_MISSING_TOOL
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        if windows:
            message = MISSING_WINDOWS_FFMPEG
        elif macos_app:
            message = MISSING_MACOS_FFMPEG
        else:
            message = MISSING_BUNDLED_FFMPEG if backend.bundle_dirs() else MISSING_FFMPEG
        report(message, screenshot=screenshot)
        return EXIT_MISSING_TOOL
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        if windows:
            message = MISSING_WINDOWS_FFPROBE
        elif macos_app:
            message = MISSING_MACOS_FFPROBE
        else:
            message = MISSING_FFPROBE
        report(message, screenshot=screenshot)
        return EXIT_MISSING_TOOL
    return _run_window(args, str(binary), ffmpeg, ffprobe)


if __name__ == "__main__":
    sys.exit(main())

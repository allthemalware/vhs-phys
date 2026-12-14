#!/usr/bin/env bash
# Install, use and remove the macOS installer the way a user would (on a Mac, with sudo):
#   scripts/smoke_macos_installer.sh PACKAGE.pkg
# The package downloads ffmpeg itself. The window then runs with the PATH an app started from the
# Finder has, so it must find the ffmpeg the installer put inside it.
# ffmpeg must be on the PATH of this script only to make the test clip.
set -euo pipefail

if [[ $# -ne 1 || ! -f "$1" ]]; then
    echo "usage: scripts/smoke_macos_installer.sh PACKAGE.pkg" >&2
    exit 2
fi
pkg="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
temp="$(mktemp -d)"
cleanup() { rm -rf "$temp"; }
trap cleanup EXIT
app="/Applications/VHS-Phys.app"
tools="$app/Contents/MacOS"

fail() {
    echo "$1" >&2
    tail -n 40 /var/log/install.log >&2 || true
    exit 1
}

sudo installer -pkg "$pkg" -target / || fail "install step failed"
for file in vhs-phys vhsphys ffmpeg ffprobe; do
    [[ -x "$tools/$file" ]] || fail "install step failed: $file missing"
done
"$tools/ffmpeg" -version > "$temp/ffmpeg-version.txt" || fail "install step failed: ffmpeg does not run"
grep -q martin-riedl "$temp/ffmpeg-version.txt" || fail "install step failed: not the pinned ffmpeg"
codesign --verify --deep "$app" || fail "install step failed: the app's seal is broken"

command -v ffmpeg >/dev/null 2>&1 || fail "clip step failed: ffmpeg not found"
(cd "$temp" && ffmpeg -v error -f lavfi -i testsrc=size=320x240:rate=30 -f lavfi -i sine=frequency=440 -t 1 -shortest -y in.mp4) \
    || fail "clip step failed"

finder_path="/usr/bin:/bin:/usr/sbin:/sbin"
(cd "$temp" && env PATH="$tools:$finder_path" "$tools/vhsphys" run in.mp4 out.mp4 --preset good --frames 3) \
    || fail "render step failed"
[[ -s "$temp/out.mp4" ]] || fail "render step failed: output missing"
(cd "$temp" && env -u VHSPHYS_BIN PATH="$finder_path" QT_QPA_PLATFORM=offscreen "$tools/vhs-phys" \
    --screenshot "$temp/shot.png" "$temp/in.mp4") || fail "window step failed (Finder PATH, with a clip)"
[[ -f "$temp/shot.png" && $(wc -c < "$temp/shot.png") -gt 10000 ]] || fail "window step failed: screenshot missing or too small"

# What the summary page tells the user to do.
sudo rm -rf "$app" || fail "remove step failed"
sudo pkgutil --forget org.vhsphys.vhs-phys >/dev/null || fail "remove step failed: no receipt"
[[ ! -e "$app" ]] || fail "remove step failed: $app left behind"
echo "installer smoke test passed: $pkg"

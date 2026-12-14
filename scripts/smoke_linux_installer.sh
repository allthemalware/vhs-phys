#!/usr/bin/env bash
# Install, use and remove the Linux installer the way a user would (Debian or Ubuntu, as root or
# with sudo):
#   scripts/smoke_linux_installer.sh PACKAGE.deb
# apt brings in what the package depends on, ffmpeg included. The render and the window then run
# from the PATH a desktop session has, outside this checkout, so they must find vhsphys and ffmpeg
# where the package put them and where it said they would be.
set -euo pipefail

if [[ $# -ne 1 || ! -f "$1" ]]; then
    echo "usage: scripts/smoke_linux_installer.sh PACKAGE.deb" >&2
    exit 2
fi
deb="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
temp="$(mktemp -d)"
cleanup() { rm -rf "$temp"; }
trap cleanup EXIT
# apt reads the package as its own user, which cannot enter a private temporary folder.
chmod 755 "$temp"

sudo=()
[[ "$(id -u)" -eq 0 ]] || sudo=(sudo)
fail() { echo "$1" >&2; exit 1; }

cp "$deb" "$temp/vhs-phys.deb"
chmod 644 "$temp/vhs-phys.deb"
"${sudo[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "$temp/vhs-phys.deb" \
    || fail "install step failed"
for file in /opt/vhs-phys/vhs-phys /opt/vhs-phys/vhsphys /usr/share/applications/vhs-phys.desktop \
        /usr/share/icons/hicolor/scalable/apps/vhs-phys.svg; do
    [[ -f "$file" ]] || fail "install step failed: $file missing"
done

system_path="/usr/local/bin:/usr/bin:/bin"
for tool in vhs-phys vhsphys ffmpeg ffprobe; do
    env PATH="$system_path" sh -c "command -v $tool" >/dev/null || fail "install step failed: $tool not on the PATH"
done
# Every library the bundled Qt and Python load must be there once the dependencies are installed,
# searched as the app's launcher searches: its own folder first. The platform theme plugins are
# left out: Qt loads one only on its own desktop (GTK's on GNOME), and carries on without it.
missing="$(find /opt/vhs-phys -type f \( -name '*.so' -o -name '*.so.*' \) -not -path '*/platformthemes/*' \
    -exec env LD_LIBRARY_PATH=/opt/vhs-phys/_internal ldd {} + 2>/dev/null | grep 'not found' | sort -u || true)"
[[ -z "$missing" ]] || fail "install step failed: libraries missing: $missing"

(cd "$temp" && ffmpeg -v error -f lavfi -i testsrc=size=320x240:rate=30 -f lavfi -i sine=frequency=440 -t 1 -shortest -y in.mp4) \
    || fail "clip step failed"
(cd "$temp" && env PATH="$system_path" vhsphys run in.mp4 out.mp4 --preset good --frames 3) \
    || fail "render step failed"
[[ -s "$temp/out.mp4" ]] || fail "render step failed: output missing"
(cd "$temp" && env -u VHSPHYS_BIN PATH="$system_path" QT_QPA_PLATFORM=offscreen vhs-phys --screenshot "$temp/shot.png" "$temp/in.mp4") \
    || fail "window step failed (with a clip)"
[[ -f "$temp/shot.png" && $(wc -c < "$temp/shot.png") -gt 10000 ]] || fail "window step failed: screenshot missing or too small"
# The offscreen platform needs none of the desktop's libraries; an X server shows that the X11
# platform plugin loads with what the package depends on.
if command -v xvfb-run >/dev/null 2>&1; then
    (cd "$temp" && env -u VHSPHYS_BIN PATH="$system_path" QT_QPA_PLATFORM=xcb xvfb-run -a vhs-phys --screenshot "$temp/x11.png" "$temp/in.mp4") \
        || fail "window step failed (X11)"
    [[ -f "$temp/x11.png" && $(wc -c < "$temp/x11.png") -gt 10000 ]] || fail "window step failed: X11 screenshot missing or too small"
fi

"${sudo[@]}" env DEBIAN_FRONTEND=noninteractive apt-get remove -y vhs-phys || fail "remove step failed"
for file in /opt/vhs-phys /usr/bin/vhs-phys /usr/bin/vhsphys /usr/share/applications/vhs-phys.desktop; do
    [[ ! -e "$file" && ! -L "$file" ]] || fail "remove step failed: $file left behind"
done
echo "installer smoke test passed: $deb"

#!/usr/bin/env bash
# Build the Linux installer, a Debian package, from the folder scripts/package.sh made:
#   scripts/linux_installer.sh [TAG]
# dpkg-deb is needed. TAG is the release tag being built, if any: a pre-release tag such as
# v0.1.0-alpha-03 gives the package the version 0.1.0~alpha03, which sorts after the alpha before
# it and before 0.1.0, so each test release installs over the last one.
#
# The package puts the app in /opt/vhs-phys, vhs-phys and vhsphys on the PATH, and the window in
# the applications menu. ffmpeg is not in it: the package depends on the distribution's, which on
# Debian and Ubuntu has the libx264 encoder vhsphys writes with. Opened from the file manager, the
# package goes to the desktop's software installer. Prints the path of the package.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ $# -gt 1 ]]; then
    echo "usage: scripts/linux_installer.sh [TAG]" >&2
    exit 2
fi
tag="${1:-}"

[[ "$(uname -s)" == Linux* ]] || { echo "the Linux installer is built on Linux" >&2; exit 1; }
command -v dpkg-deb >/dev/null 2>&1 || { echo "dpkg-deb not found (it is in the dpkg package)" >&2; exit 1; }

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
    if [[ -x .venv/bin/python ]]; then
        PYTHON="$ROOT/.venv/bin/python"
    else
        PYTHON=python3
    fi
fi
version="$("$PYTHON" -c 'import pathlib,tomllib; d=tomllib.loads(pathlib.Path("Cargo.toml").read_text()); print(d["workspace"]["package"]["version"])')"
package="dist/vhs-phys-$version-linux-x86_64"
[[ -d "$package" ]] || { echo "package folder not found: $package (run scripts/package.sh first)" >&2; exit 1; }
for file in vhs-phys vhsphys _internal LICENSE; do
    [[ -e "$package/$file" ]] || { echo "package folder incomplete: $package/$file missing" >&2; exit 1; }
done

deb_version="$version"
if [[ -n "$tag" ]]; then
    case "$tag" in
        "v$version") ;;
        "v$version-"*) suffix="${tag#"v$version-"}"; deb_version="$version~${suffix//-/}" ;;
        *) echo "tag $tag does not match the version $version in Cargo.toml" >&2; exit 1 ;;
    esac
fi

# ffmpeg 5.1 or later: the window asks ffprobe for the stream side data, which ffprobe 4 (Ubuntu
# 22.04's) does not know. Then what the bundled Qt needs from the system beyond the C library: the
# X11 (xcb) and Wayland platform plugins, EGL and OpenGL from the graphics driver, fonts, the
# keyboard maps and D-Bus. Every name here is in Debian 12 and Ubuntu 24.04 and later;
# libglib2.0-0 is provided by its renamed successor on the newer releases.
depends=(
    "ffmpeg (>= 7:5.1)"
    libdbus-1-3
    libegl1
    libfontconfig1
    libfreetype6
    libgl1
    libglib2.0-0
    libwayland-client0
    libwayland-cursor0
    libwayland-egl1
    libx11-6
    libx11-xcb1
    libxcb-cursor0
    libxcb-icccm4
    libxcb-image0
    libxcb-keysyms1
    libxcb-randr0
    libxcb-render-util0
    libxcb-shape0
    libxcb-sync1
    libxcb-xfixes0
    libxcb-xkb1
    libxcb1
    libxkbcommon-x11-0
    libxkbcommon0
)
# Qt's GTK theme plugin, which gives the window the desktop's file dialogs on GNOME and similar
# desktops. Qt loads it only there and carries on without it.
recommends=(libgtk-3-0)

stage="build/deb/vhs-phys"
rm -rf build/deb
mkdir -p "$stage/DEBIAN" "$stage/opt" "$stage/usr/bin"
cp -R "$package" "$stage/opt/vhs-phys"
ln -s /opt/vhs-phys/vhs-phys "$stage/usr/bin/vhs-phys"
ln -s /opt/vhs-phys/vhsphys "$stage/usr/bin/vhsphys"
install -Dm644 packaging/linux/vhs-phys.desktop "$stage/usr/share/applications/vhs-phys.desktop"
install -Dm644 packaging/linux/vhs-phys.svg "$stage/usr/share/icons/hicolor/scalable/apps/vhs-phys.svg"
install -Dm644 packaging/linux/io.github.allthemalware.vhs-phys.metainfo.xml \
    "$stage/usr/share/metainfo/io.github.allthemalware.vhs-phys.metainfo.xml"
mkdir -p "$stage/usr/share/doc/vhs-phys"
{
    echo "vhs-phys"
    echo "Source: https://github.com/allthemalware/vhs-phys"
    echo
    cat LICENSE
} > "$stage/usr/share/doc/vhs-phys/copyright"
# A umask of 077 on the build machine would otherwise make the app unreadable to other users.
chmod -R u+rwX,go+rX,go-w "$stage"

installed_kb="$(du -sk --exclude=DEBIAN "$stage" | cut -f1)"
depends_line="$(IFS=,; echo "${depends[*]}" | sed 's/,/, /g')"
recommends_line="$(IFS=,; echo "${recommends[*]}" | sed 's/,/, /g')"
cat > "$stage/DEBIAN/control" <<EOF
Package: vhs-phys
Version: $deb_version
Architecture: amd64
Maintainer: allthemalware <viru5@allthemalware.link>
Installed-Size: $installed_kb
Depends: $depends_line
Recommends: $recommends_line
Section: video
Priority: optional
Homepage: https://github.com/allthemalware/vhs-phys
Description: physical model of VHS recording and playback
 A VHS simulator that models the physics of the format instead of layering
 filters and noise: a video is recorded as an FM signal onto a simulated tape,
 read back through a simulated head, passed through simulated deck
 electronics and decoded the way a TV does. Tape damage, head wear, timebase
 errors and failing components follow from physical parameters.
 .
 This package holds the desktop window (vhs-phys) and the command line tool
 (vhsphys). It is free for noncommercial use under the PolyForm Noncommercial
 License 1.0.0.
EOF

name="vhs-phys-$version-linux-x86_64"
dpkg-deb --root-owner-group -Zxz --build "$stage" "dist/$name.deb" >&2
echo "dist/$name.deb"

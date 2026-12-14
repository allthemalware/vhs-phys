#!/usr/bin/env bash
# Build the macOS installer, a package that opens in Installer with a welcome, the license, a
# choice of what to install and a summary, from the folder scripts/package.sh made (on a Mac with
# Apple silicon):
#   scripts/macos_installer.sh
# pkgbuild and productbuild come with macOS. The package is not signed, so Gatekeeper asks before
# it opens. Prints the path of the package.
#
# ffmpeg is not in the package. Its "Download ffmpeg and ffprobe" choice, selected unless the user
# leaves it out, runs packaging/macos/scripts/ffmpeg/postinstall, which downloads a pinned build
# and checks its SHA-256, as the Windows installer does.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

[[ "$(uname -s)" == Darwin* ]] || { echo "the macOS installer is built on macOS" >&2; exit 1; }
case "$(uname -m)" in
    arm64|aarch64) ;;
    *) echo "the macOS installer is built for Apple silicon, on Apple silicon" >&2; exit 1 ;;
esac

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
    if [[ -x .venv/bin/python ]]; then
        PYTHON="$ROOT/.venv/bin/python"
    else
        PYTHON=python3
    fi
fi
version="$("$PYTHON" -c 'import pathlib,tomllib; d=tomllib.loads(pathlib.Path("Cargo.toml").read_text()); print(d["workspace"]["package"]["version"])')"
app="dist/vhs-phys-$version-macos-arm64/VHS-Phys.app"
[[ -d "$app" ]] || { echo "app not found: $app (run scripts/package.sh first)" >&2; exit 1; }
for file in vhs-phys vhsphys; do
    [[ -f "$app/Contents/MacOS/$file" ]] || { echo "app incomplete: Contents/MacOS/$file missing" >&2; exit 1; }
done
codesign --verify --deep "$app" || { echo "the app's seal is broken: $app" >&2; exit 1; }

work="build/macos-pkg"
rm -rf "$work"
mkdir -p "$work/root" "$work/packages" "$work/resources"
# ditto keeps the code signatures and extended attributes that cp could drop.
ditto "$app" "$work/root/VHS-Phys.app"

pkgbuild --quiet \
    --root "$work/root" \
    --component-plist packaging/macos/component.plist \
    --install-location /Applications \
    --scripts packaging/macos/scripts/app \
    --identifier org.vhsphys.vhs-phys \
    --version "$version" \
    "$work/packages/app.pkg" >&2
pkgbuild --quiet \
    --nopayload \
    --scripts packaging/macos/scripts/ffmpeg \
    --identifier org.vhsphys.vhs-phys.ffmpeg \
    --version "$version" \
    "$work/packages/ffmpeg.pkg" >&2

cp packaging/macos/resources/welcome.html packaging/macos/resources/conclusion.html "$work/resources/"
cp LICENSE "$work/resources/LICENSE.txt"
sed "s/@APP_VERSION@/$version/g" packaging/macos/distribution.xml > "$work/distribution.xml"

name="vhs-phys-$version-macos-arm64"
productbuild --quiet \
    --distribution "$work/distribution.xml" \
    --resources "$work/resources" \
    --package-path "$work/packages" \
    "dist/$name.pkg" >&2
echo "dist/$name.pkg"

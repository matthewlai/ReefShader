#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

if [ $# -ge 1 ] && [ -n "$1" ]; then
  TAG="$1"
else
  CARGO_VERSION="$(sed -n '/^\[workspace\.package\]/,/^\[/s/^version *= *"\([^"]*\)"/\1/p' Cargo.toml | head -n 1)"
  if [ -z "$CARGO_VERSION" ]; then
    echo "ERROR: Could not determine workspace version from Cargo.toml" >&2
    exit 1
  fi
  TAG="v${CARGO_VERSION}"
fi
ARCH="$(uname -m)"

if ! command -v patchelf >/dev/null 2>&1; then
  echo "ERROR: patchelf not found. Install it with your package manager (e.g. sudo apt-get install patchelf)." >&2
  exit 1
fi

echo "Building ReefShader ${TAG} for Linux (${ARCH})..."
cargo build --release --bin reefshader --bin reefshader-cli

BUNDLE_NAME="reefshader-${TAG}-linux-${ARCH}"
STAGE="dist/${BUNDLE_NAME}"
ARCHIVE="dist/${BUNDLE_NAME}.tar.gz"

rm -rf "$STAGE" "$ARCHIVE"
mkdir -p "${STAGE}/bin" "${STAGE}/lib" "${STAGE}/share/icons/hicolor/256x256/apps" "${STAGE}/share/applications"

cp target/release/reefshader "${STAGE}/bin/reefshader"
cp target/release/reefshader-cli "${STAGE}/bin/reefshader-cli"
cp data/icon.png "${STAGE}/share/icons/hicolor/256x256/apps/reefshader.png"
cp README.md LICENSE "${STAGE}/"

cat > "${STAGE}/share/applications/reefshader.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=ReefShader
Comment=Underwater diving video colour correction and stabilization
Exec=reefshader
Icon=reefshader
Categories=AudioVideo;Video;
Terminal=false
EOF

# Exclude core system, C/C++ runtime, display, audio, and GPU driver libraries
# that must come from the host distro.
EXCLUDE_RE='^(linux-vdso|ld-linux|libc\.|libm\.|libdl\.|librt\.|libpthread\.|libresolv\.|libgcc_s\.|libstdc\+\+\.|libGL|libEGL|libvulkan|libdrm|libgbm|libX11|libxcb|libXau|libXdmcp|libXext|libXcursor|libXi|libXrandr|libXfixes|libXrender|libwayland|libxkbcommon|libdbus-1|libasound|libpulse|libfontconfig|libfreetype|libexpat|libz\.|libnss|libsystemd|libudev|libcap|libgcrypt|libgpg-error|libmount|libblkid|libselinux|libpcre|libglib|libgobject|libgio|libgmodule|libgtk|libgdk|libpango|libcairo|libatk|libharfbuzz)'

copy_deps() {
  local target="$1"
  ldd "$target" | awk '/=> \// { print $3 }' | while read -r lib; do
    local base
    base="$(basename "$lib")"
    if [[ "$base" =~ $EXCLUDE_RE ]]; then
      continue
    fi
    if [ ! -f "${STAGE}/lib/${base}" ]; then
      cp -L "$lib" "${STAGE}/lib/${base}"
      chmod u+w "${STAGE}/lib/${base}"
    fi
  done
}

copy_deps "${STAGE}/bin/reefshader"
copy_deps "${STAGE}/bin/reefshader-cli"

# Iterate until transitive non-system dependencies converge.
prev_count=0
while true; do
  cur_count=$(find "${STAGE}/lib" -maxdepth 1 -type f | wc -l)
  if [ "$cur_count" -eq "$prev_count" ]; then
    break
  fi
  prev_count=$cur_count
  for so in "${STAGE}/lib"/*; do
    [ -f "$so" ] && copy_deps "$so"
  done
done

patchelf --set-rpath '$ORIGIN/../lib' "${STAGE}/bin/reefshader"
patchelf --set-rpath '$ORIGIN/../lib' "${STAGE}/bin/reefshader-cli"
for so in "${STAGE}/lib"/*; do
  [ -f "$so" ] && patchelf --set-rpath '$ORIGIN' "$so"
done

# Verify all shared libraries resolve and smoke-test CLI.
if ldd "${STAGE}/bin/reefshader" "${STAGE}/bin/reefshader-cli" | grep -q 'not found'; then
  ldd "${STAGE}/bin/reefshader" "${STAGE}/bin/reefshader-cli"
  echo "ERROR: Missing shared library in Linux bundle!" >&2
  exit 1
fi
"${STAGE}/bin/reefshader-cli" --help > /dev/null

tar -C dist -czf "$ARCHIVE" "$BUNDLE_NAME"
echo "Created ${ARCHIVE}"

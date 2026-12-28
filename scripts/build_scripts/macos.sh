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
VERSION="${TAG#v}"
ARCH="$(uname -m)"

if ! command -v dylibbundler >/dev/null 2>&1; then
  echo "ERROR: dylibbundler not found. Install it with: brew install dylibbundler" >&2
  exit 1
fi

echo "Building ReefShader ${TAG} for macOS (${ARCH})..."
cargo build --release --bin reefshader --bin reefshader-cli

BUNDLE_NAME="reefshader-${TAG}-macos-${ARCH}"
STAGE="dist/${BUNDLE_NAME}"
APP="${STAGE}/ReefShader.app"
ARCHIVE="dist/${BUNDLE_NAME}.zip"

rm -rf "$STAGE" "$ARCHIVE"
mkdir -p "${APP}/Contents/MacOS" "${APP}/Contents/Frameworks" "${APP}/Contents/Resources"

cp target/release/reefshader "${APP}/Contents/MacOS/reefshader"
cp target/release/reefshader-cli "${APP}/Contents/MacOS/reefshader-cli"
cp README.md LICENSE "${STAGE}/"

# Build macOS AppIcon.icns from data/icon.png using built-in sips + iconutil.
ICONSET="$(mktemp -d)/AppIcon.iconset"
mkdir -p "$ICONSET"
sips -s format png -z 16 16     data/icon.png --out "${ICONSET}/icon_16x16.png" >/dev/null
sips -s format png -z 32 32     data/icon.png --out "${ICONSET}/icon_16x16@2x.png" >/dev/null
sips -s format png -z 32 32     data/icon.png --out "${ICONSET}/icon_32x32.png" >/dev/null
sips -s format png -z 64 64     data/icon.png --out "${ICONSET}/icon_32x32@2x.png" >/dev/null
sips -s format png -z 128 128   data/icon.png --out "${ICONSET}/icon_128x128.png" >/dev/null
sips -s format png -z 256 256   data/icon.png --out "${ICONSET}/icon_128x128@2x.png" >/dev/null
sips -s format png -z 256 256   data/icon.png --out "${ICONSET}/icon_256x256.png" >/dev/null
iconutil -c icns "$ICONSET" -o "${APP}/Contents/Resources/AppIcon.icns"
rm -rf "$(dirname "$ICONSET")"

cat > "${APP}/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>ReefShader</string>
  <key>CFBundleDisplayName</key>
  <string>ReefShader</string>
  <key>CFBundleIdentifier</key>
  <string>ca.matthewlai.reefshader</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleExecutable</key>
  <string>reefshader</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF
plutil -lint "${APP}/Contents/Info.plist"

dylibbundler -of -b \
  -x "${APP}/Contents/MacOS/reefshader" \
  -x "${APP}/Contents/MacOS/reefshader-cli" \
  -d "${APP}/Contents/Frameworks" \
  -p "@executable_path/../Frameworks/"

# Re-sign all modified Mach-O binaries ad-hoc (required on Apple Silicon).
find "${APP}/Contents/Frameworks" -type f -name '*.dylib' -exec codesign --force --sign - {} \;
codesign --force --sign - "${APP}/Contents/MacOS/reefshader-cli"
codesign --force --sign - "${APP}/Contents/MacOS/reefshader"
codesign --force --deep --sign - "${APP}"

# Verify no Homebrew or /usr/local paths remain.
if otool -L "${APP}/Contents/MacOS/reefshader" "${APP}/Contents/MacOS/reefshader-cli" "${APP}/Contents/Frameworks/"*.dylib | grep -E '(/opt/homebrew|/usr/local)'; then
  echo "ERROR: Unbundled Homebrew/local dylib references remain!" >&2
  exit 1
fi

# Smoke-test CLI binary from bundle.
"${APP}/Contents/MacOS/reefshader-cli" --help > /dev/null

(cd dist && zip -ry "${BUNDLE_NAME}.zip" "${BUNDLE_NAME}")
echo "Created ${ARCHIVE}"

#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<EOF
Usage: $(basename "$0") <input_video> [output_video] [max_width] [crf]

Downscale a video for use as a compact test fixture while preserving
container/stream metadata, audio, and camera IMU/telemetry tracks
(e.g. DJI djmd, GoPro gpmd) using FFmpeg + GPAC MP4Box.

Arguments:
  input_video   Path to the source video file (required)
  output_video  Path to the output file (default: <input_stem>_<max_width>w.mp4)
  max_width     Maximum output width in pixels, preserving aspect ratio (default: 640)
  crf           H.264 Constant Rate Factor, lower = higher quality/larger file (default: 23)

Example:
  $(basename "$0") ~/Videos/dive.mp4 test_files/dive_small.mp4 640 23
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" || $# -lt 1 ]]; then
  usage
  exit $([[ $# -lt 1 ]] && echo 1 || echo 0)
fi

for cmd in ffmpeg ffprobe MP4Box; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Error: $cmd is not installed or not in PATH." >&2
    if [[ "$cmd" == "MP4Box" ]]; then
      echo "Install GPAC with: brew install gpac" >&2
    fi
    exit 1
  fi
done

INPUT="$1"
if [[ ! -f "$INPUT" ]]; then
  echo "Error: input file not found: $INPUT" >&2
  exit 1
fi

MAX_WIDTH="${3:-640}"
CRF="${4:-23}"

if [[ -n "${2:-}" ]]; then
  OUTPUT="$2"
else
  STEM="${INPUT%.*}"
  OUTPUT="${STEM}_${MAX_WIDTH}w.mp4"
fi

mkdir -p "$(dirname "$OUTPUT")"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
TMP_VIDEO="$TMP_DIR/downscaled_video.mp4"

# 1. Downscale the primary video stream (excluding attached cover pictures)
ffmpeg -hide_banner -y \
  -i "$INPUT" \
  -map 0:V:0 \
  -filter:v:0 "scale='min(${MAX_WIDTH},iw)':-2" \
  -c:v libx264 \
  -preset medium \
  -crf "$CRF" \
  -pix_fmt yuv420p \
  -an -sn -dn \
  "$TMP_VIDEO"

# 2. Identify original video dimensions, video track ID(s) to replace, and bloated debug tracks (e.g. DJI dbgi)
ORIG_DIMS="$(
  ffprobe -v error -select_streams V:0 \
    -show_entries stream=width,height \
    -of csv=s=x:p=0 \
    "$INPUT"
)"

REM_ARGS=()
while IFS=, read -r codec_type codec_tag track_id attached_pic; do
  [[ -z "$track_id" || "$track_id" == "N/A" ]] && continue
  dec_id=$(( track_id ))
  if [[ "$codec_type" == "video" && "$attached_pic" == "0" ]]; then
    REM_ARGS+=(-rem "$dec_id")
  elif [[ "$codec_tag" == "dbgi" ]]; then
    REM_ARGS+=(-rem "$dec_id")
  fi
done < <(
  ffprobe -v error \
    -show_entries stream=codec_type,codec_tag_string,id:stream_disposition=attached_pic \
    -of csv=p=0 \
    "$INPUT"
)

# 3. Remux with MP4Box: keep original container metadata, audio, and IMU tracks (djmd/gpmd/tmcd),
#    replacing only the video track (and dropping DJI debug track dbgi).
#    Preserve original tkhd layout dimensions so DJI djmd focal_length (stored in original sensor
#    pixels) matches calib_dimension when parsed by Gyroflow / telemetry-parser.
if [[ -z "$ORIG_DIMS" ]]; then
  echo "Error: could not determine original video dimensions for $INPUT" >&2
  exit 1
fi
ADD_SPEC="${TMP_VIDEO}#video:layout=${ORIG_DIMS}"

MP4Box \
  "${REM_ARGS[@]}" \
  -add "$ADD_SPEC" \
  "$INPUT" \
  -out "$OUTPUT"

echo "Wrote downscaled video (with metadata & IMU telemetry) to: $OUTPUT"

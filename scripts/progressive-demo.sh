#!/usr/bin/env bash
#
# NeuroAudio — progressive playback demo (Milestones 2 & 4), no training.
#
# Encodes an audio file with the lossy progressive `dummy-latent` codec and
# plays it over a simulated slow connection: the clip starts coarse and
# sharpens as enhancement layers "download".
#
# Usage:
#   scripts/progressive-demo.sh                    # Philipp Reis phrase
#   scripts/progressive-demo.sh path/to/your.wav   # or m4a/mp3/flac/ogg
#   scripts/progressive-demo.sh your.wav 96        # ... at 96 kbit/s
#
set -euo pipefail
cd "$(dirname "$0")/.."

INPUT="${1:-examples/philipp_reis_phrase.wav}"
KBPS="${2:-256}"
WORK="./demo-out"
mkdir -p "$WORK"

echo "▶ building…"
cargo build --quiet -p neuroaudio-cli
NAF="./target/debug/neuroaudio"

echo
echo "▶ encoding (dummy-latent, lossy progressive): $INPUT"
"$NAF" encode "$INPUT" "$WORK/progressive.naf" --codec dummy-latent

echo
echo "▶ info"
"$NAF" info "$WORK/progressive.naf"

echo
echo "▶ playing at $KBPS kbit/s (starts coarse, sharpens live)"
"$NAF" play "$WORK/progressive.naf" --bandwidth-kbps "$KBPS"

echo
echo "✓ done. Files are in $WORK/"

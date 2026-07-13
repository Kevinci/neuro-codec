#!/usr/bin/env bash
#
# NeuroAudio — neural codec demo (Milestone 5).
#
# Trains a shared model, encodes an audio file into a .naf that holds ONLY
# latent coefficients + a model id (no audio), then decodes and plays it —
# reconstructing the sound from the on-device model.
#
# Usage:
#   scripts/neural-demo.sh                       # uses the Philipp Reis phrase
#   scripts/neural-demo.sh path/to/your.wav      # or any wav/m4a/mp3/flac/ogg
#
set -euo pipefail

# Always run from the repository root (the folder above this script).
cd "$(dirname "$0")/.."

INPUT="${1:-examples/philipp_reis_phrase.wav}"
WORK="./demo-out"                 # where the .naf, model and wav land
export NEUROAUDIO_MODEL_STORE="$WORK/models"   # the "device" model store
mkdir -p "$WORK"

# Build once, then call the binary directly (fast on repeat runs).
echo "▶ building…"
cargo build --quiet -p neuroaudio-cli
NAF="./target/debug/neuroaudio"

echo
echo "▶ 1/5  training a shared model on: $INPUT"
TRAIN_LOG="$WORK/train.log"
"$NAF" train "$INPUT" --frame-len 512 --levels 8,16,32,64 | tee "$TRAIN_LOG"
MODEL_ID="$(awk '/model id/ {print $NF}' "$TRAIN_LOG")"

echo
echo "▶ 2/5  encoding with the neural codec (file = latents + model id)"
"$NAF" encode "$INPUT" "$WORK/neural.naf" --codec neural --model "$MODEL_ID"

echo
echo "▶ 3/5  inspecting the .naf"
"$NAF" info "$WORK/neural.naf"

echo
echo "▶ 4/5  decoding back to WAV"
"$NAF" decode "$WORK/neural.naf" "$WORK/reconstructed.wav"

echo
echo "▶ 5/5  playing it progressively over a simulated slow connection"
"$NAF" play "$WORK/neural.naf" --bandwidth-kbps 128

echo
echo "✓ done. Files are in $WORK/ (model store in $NEUROAUDIO_MODEL_STORE)"

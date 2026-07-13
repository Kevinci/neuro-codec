# Examples

Runnable code examples live inside the crate they demonstrate (Cargo
convention); this directory indexes them and holds shared audio assets.

## Official test sample

`philipp_reis_phrase.wav` (and the same phrase as `.m4a`) —
*„Das Pferd frisst keinen Gurkensalat."* (2.39 s, 48 kHz mono speech;
synthesized, macOS voice "Anna"). The first sentence ever spoken through a
telephone (Philipp Reis, 1861) is NeuroAudio's first official playback
sample; see
[docs/milestones/first-audio-reconstruction.md](../docs/milestones/first-audio-reconstruction.md).
The verification tests `tests/tests/first_voice.rs` and the CLI's
WAV/M4A decode tests depend on these files.

## Library examples

| Example | Run | Shows |
|---------|-----|-------|
| [`codec/examples/progressive.rs`](../codec/examples/progressive.rs) | `cargo run -p neuroaudio-codec --example progressive` | Encoding to progressive layers, then decoding layer by layer with quality improving after each one |
| [`codec/examples/quality.rs`](../codec/examples/quality.rs) | `cargo run -p neuroaudio-codec --example quality` | Per-layer bytes vs. RMS/PSNR table for the `dummy-latent` codec |

## Benchmarks

```console
cargo bench -p neuroaudio-tests    # encode/decode throughput per codec
```

## CLI walkthrough

Examples use the spoken phrase, not synthetic tones.

```console
# Use the official spoken phrase as input
P=examples/philipp_reis_phrase.wav

# Encode it to .naf with metadata (pcm-passthrough codec)
cargo run -p neuroaudio-cli -- encode $P phrase.naf \
    --meta title="Das Pferd frisst keinen Gurkensalat." --meta artist="NeuroAudio"

# Inspect header, layer table and metadata
cargo run -p neuroaudio-cli -- info phrase.naf

# Verify every CRC in the file
cargo run -p neuroaudio-cli -- verify phrase.naf

# Decode back to WAV — bit-identical to the input
cargo run -p neuroaudio-cli -- decode phrase.naf back.wav

# Base-layer-only file (smaller, 16-bit quality)
cargo run -p neuroaudio-cli -- encode $P phrase-base.naf --no-enhancement

# Lossy progressive encoding with the dummy-latent codec
cargo run -p neuroaudio-cli -- encode $P phrase-latent.naf --codec dummy-latent

# Non-WAV input works too (m4a/aac, mp3, flac, ogg)
cargo run -p neuroaudio-cli -- encode examples/philipp_reis_phrase.m4a phrase-m4a.naf \
    --codec dummy-latent
```

## Hear it (Milestone 4)

All listening examples use **speech**, never synthetic tones.

```console
# The official phrase, streamed over a slow simulated connection.
# Because it is short, the clip repeats while it "downloads": the first
# pass is coarse (base layer only) and each repetition sharpens until a
# full-quality pass plays, then it stops.
cargo run -p neuroaudio-cli -- \
    encode examples/philipp_reis_phrase.wav phrase.naf --codec dummy-latent
cargo run -p neuroaudio-cli -- play phrase.naf --bandwidth-kbps 256

# A longer speech clip shows the upgrade happening in place (no looping).
cargo run -p neuroaudio-cli -- \
    encode examples/audio_horse.m4a horse.naf --codec dummy-latent
cargo run -p neuroaudio-cli -- play horse.naf --bandwidth-kbps 128

# Instant full quality from local disk (plays once)
cargo run -p neuroaudio-cli -- play phrase.naf
```

## The neural codec (Milestone 5)

Train a shared model once (it lives on the device); then `.naf` files hold
only latent coefficients + the model id, and playback reconstructs from the
model.

```console
export NEUROAUDIO_MODEL_STORE=./models      # where trained models live

# 1. Train a shared basis on a small corpus → prints a model id
neuroaudio train examples/philipp_reis_phrase.wav examples/audio_horse.m4a \
    --frame-len 512 --levels 8,16,32,64

# 2. Encode using that model (the .naf contains no audio, only latents)
neuroaudio encode examples/philipp_reis_phrase.wav neural.naf \
    --codec neural --model <model-id>

# 3. Inspect — codec 3 (neural-linear), model id set, size < the WAV
neuroaudio info neural.naf

# 4. Reconstruct: the decoder loads the model from the store by id
neuroaudio decode neural.naf out.wav
neuroaudio play neural.naf --bandwidth-kbps 128
```

See [docs/milestones/first-neural-model.md](../docs/milestones/first-neural-model.md).

`player/examples/list_audio_configs.rs` prints what your output device
supports (`cargo run -p neuroaudio-player --features output --example
list_audio_configs`) — useful when diagnosing sample-rate/resampling
behavior.

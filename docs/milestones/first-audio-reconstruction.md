# Milestone 6 — First Voice Reconstruction

**Date:** 2026-07-11
**Test phrase:** *„Das Pferd frisst keinen Gurkensalat."*
**Test sample:** [`examples/philipp_reis_phrase.wav`](../../examples/philipp_reis_phrase.wav)

> This milestone proves that the NeuroAudio container and decoding
> pipeline can reconstruct playable audio.

## Why this sentence

In 1861, Philipp Reis spoke *„Das Pferd frisst keinen Gurkensalat"* through
the first telephone — a sentence chosen because it is impossible to guess
from context: if you understood it, the machine really worked. NeuroAudio
adopts it as its first official test sample for exactly the same reason.
The first sentence ever carried by analog voice transmission is now the
first sentence carried by this experimental neural-native audio format.

## What was demonstrated

The complete end-to-end pipeline, on a real speech recording:

```
philipp_reis_phrase.wav  (2.39 s, 48 kHz, mono, 16-bit speech)
        │
        ▼
neuroaudio encode …      → test.naf   (dummy-latent codec, 3 layers,
        │                              base = 1/16 of the sample stream)
        ▼
neuroaudio decode …      → reconstructed.wav  (audible speech,
        │                                      duration exactly 114 610
        ▼                                      frames = source)
neuroaudio play …        → live speaker output, progressive:
                            base layer starts playback, enhancement
                            layers upgrade quality mid-stream
```

Verified automatically by `tests/tests/first_voice.rs`
(`the_horse_does_not_eat_cucumber_salad`): the container is structurally
valid (all CRCs), decoding succeeds for **both** registered codecs, the
output contains sustained audio (peak/RMS thresholds, not silence), and
the reconstruction's duration, sample rate and channel count match the
source exactly.

## Architecture state at this milestone

* **Container:** `.naf` format v1 — streaming-first layout, progressive
  layers, CRC-32 integrity, forward-compatible by rule
  ([`spec/naf-v1.md`](../../spec/naf-v1.md)).
* **Codecs:** `pcm-passthrough` (id 1, lossless reference) and
  `dummy-latent` (id 2, lossy progressive placeholder: decimated
  "latent" base + residual enhancement layers).
* **Model layer:** backend-independent autoencoder interface with
  progressive prefix-tolerant decoding, latent wire format v1, and
  content-hash model identity — **defined but not yet trained** (that is
  deliberate; see the roadmap).
* **Playback:** real-time `PlaybackSession` ("play what we have",
  crossfaded quality switches), bandwidth-simulating sources, cpal
  speaker output with automatic resampling.

## Limitations (honest list)

* The internal representation is still a **placeholder** — decimation
  arithmetic, not a neural latent. No compression advantage is claimed
  or measured against real codecs yet.
* The test sample is synthesized speech (macOS TTS, voice "Anna"), not a
  historical recording — Reis left us no audio.
* Layers are monolithic per quality level: no seeking, no time-sliced
  streaming (format v2 topic).
* Full-quality reconstruction of the dummy codec carries ~i16
  quantization noise; bit-exactness is the passthrough codec's job.

## What replaces the placeholder next (Milestone 5)

The `dummy-latent` payloads will be replaced by real neural latents
behind the already-frozen interfaces: a trained autoencoder implementing
`NeuralEncoder`/`NeuralDecoder`, latents serialized in the existing wire
format, the model referenced by its content-derived `model_id`, and a
codec that bridges layers ↔ latent levels one-to-one. Nothing about the
container, the CLI, the playback path, or this test needs to change —
which is precisely what this milestone was designed to prove.

## Reproduce it

```console
cargo run -p neuroaudio-cli --bin neuroaudio -- \
    encode examples/philipp_reis_phrase.wav test.naf --codec dummy-latent

cargo run -p neuroaudio-cli --bin neuroaudio -- \
    decode test.naf reconstructed.wav        # open in any audio player

cargo run -p neuroaudio-cli --bin neuroaudio -- \
    play test.naf --bandwidth-kbps 128       # hear it improve live

cargo test -p neuroaudio-tests --test first_voice
```

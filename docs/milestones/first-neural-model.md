# Milestone 5 (Part 1) — First Learned Model, End to End

**Date:** 2026-07-12
**Codec:** `neural-linear` (id 3) · **Model:** `linear-pca` v1

> This milestone proves the NeuroAudio vision in miniature: a shared model
> lives on the device, a `.naf` file carries only a compact neural
> representation plus a model id, and playback *reconstructs* the original
> audio — it does not invent it.

## What this is (and isn't)

The first model is a **learned linear autoencoder**, trained by PCA. It is
a genuine learned representation — the encoder projects audio onto a basis
learned from a corpus, the decoder reconstructs from those coefficients —
but it is the *simplest* member of the autoencoder family, not yet a deep
network. It reconstructs faithfully but somewhat dulled, and it is not yet
competitive with MP3/Opus on size. That is expected and honest: the point
here is to make the whole vision *work end to end* through the frozen
interfaces, and to be the baseline the nonlinear successors must beat.

Deeper models (Candle/ONNX/Burn) will implement the very same
`NeuralEncoder`/`NeuralDecoder` traits in their own adapter crates —
nothing else in the stack changes.

## The architecture, realized

```
 train (PCA over a corpus)
    └─→ shared basis  ───────────────►  device model store
                                        (~/.neuroaudio/models/<id>.nafmodel)
 PCM ─ model.encode ─→ latent coefficients per progressive level
    └─ neural codec ─→ .naf  =  latents + model_id   (NO audio samples)

 .naf + device model ─ model.decode ─→ reconstructed PCM ─→ speakers
```

* **The device holds the model** (the "foundation model", here a PCA
  basis), once, shared by every file that references it.
* **The file holds only latents + a `model_id`.** It is meaningless
  without its model — by design.
* **Progressive for free:** PCA orders components by captured variance, so
  the base layer already carries the dominant structure and each
  enhancement layer adds finer detail.

## Measured on the Philipp Reis phrase

Trained a basis (frame 512, 50 % overlap, levels 8/16/32/64 → 120
components) on a two-file corpus, then encoded the 2.39 s phrase:

| Artifact | Size | Note |
|----------|------|------|
| `philipp_reis_phrase.wav` (raw PCM) | 233 316 B | the source |
| `neural.naf` (latents + model_id)   | 107 882 B | ~2.2× smaller than raw |
| — base layer alone                  | ~7 208 B  | instant, coarse playback |
| model file (on device, **shared**)  | 247 860 B | amortized over all files |

The shared-model economics are the point: the model is paid for once; the
100th song adds only its ~100 KB of latents. Decoding reconstructed audible
speech of the exact source duration, and `play` upgraded quality
progressively across the four layers.

## Verification

`tests/tests/neural_pipeline.rs` (`first_learned_codec_end_to_end`) runs the
whole path — train → encode → `.naf` bytes → CRC-verified read → decode via
the model store — and checks: the file is smaller than raw PCM, it carries
a non-zero `model_id`, reconstruction spans the exact duration and is
audible, and quality improves from base to full. Plus unit tests across
`neuroaudio-model-linear` (framing/WOLA identity, PCA orthonormality,
monotonic reconstruction, serialization/identity) and the `neural-linear`
codec (encode→store→decode, clean failure when the model is absent).

## Limitations (honest list)

* **Linear model:** captures the dominant subspace, not nonlinear
  structure; speech is intelligible but dulled.
* **Latent quantization:** i16 block-scaled on the wire halves size but can
  make the finest enhancement layer noise-limited (its tiny coefficients
  approach the quantization step) — so the last layer may stop improving.
  Tighter entropy coding is the next lever.
* **Not yet competitive** with MP3/Opus on rate/quality — the benchmark is
  Part 2, after a nonlinear model.

## Reproduce it

```console
export NEUROAUDIO_MODEL_STORE=./models

# Train a shared basis (the on-device model)
neuroaudio train examples/philipp_reis_phrase.wav examples/audio_horse.m4a \
    --frame-len 512 --levels 8,16,32,64
# → prints the model id, e.g. 2c505a1e…

neuroaudio encode examples/philipp_reis_phrase.wav neural.naf \
    --codec neural --model <model-id>
neuroaudio info neural.naf          # codec 3 (neural-linear), model id set
neuroaudio decode neural.naf out.wav
neuroaudio play neural.naf --bandwidth-kbps 128
```

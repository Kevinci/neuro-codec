# NeuroAudio Latent Wire Format — Version 1

Status: **experimental / research**, same policy as `naf-v1.md`.

This document specifies the canonical byte encoding for embedding a latent
tensor in a `.naf` layer payload. It is defined once, at the model layer,
so every neural codec serializes latents identically. The reference
implementation is `neuroaudio-model` ([`model/src/wire.rs`](../model/src/wire.rs)).

## Relationship to the container

A `.naf` layer payload is codec-defined bytes (see `naf-v1.md` §6). Neural
codecs are expected to store **one latent per layer** in this format —
level 0 (base) in the base layer, level *n* in enhancement layer *n*. The
container's layer chunk already CRCs the payload, so this format carries
**no checksum**: the container owns integrity, this format owns meaning.

## Layout

All multi-byte values are little-endian.

| Offset | Size     | Type  | Field          | Notes                             |
|--------|----------|-------|----------------|-----------------------------------|
| 0      | 1        | u8    | `version`      | this document: `1`                |
| 1      | 1        | u8    | `quantization` | see below                         |
| 2      | 1        | u8    | `ndim`         | number of axes, ≤ 8               |
| 3      | 1        | u8    | reserved       | must be `0`                       |
| 4      | 4 × ndim | u32   | `dims`         | axis lengths, outermost first     |
| …      | *        | bytes | `data`         | per quantization                  |

The element count `n` is the product of all `dims` (an empty shape means
`n = 1`, a scalar). Readers must reject payloads whose element count
exceeds **2²⁸** or whose `ndim` exceeds **8** *before* allocating.

## Quantization modes

| Value | Name              | `data` layout                       | Properties                  |
|-------|-------------------|-------------------------------------|-----------------------------|
| 0     | `f32`             | `f32 LE × n`                        | lossless, 4 B/element       |
| 1     | `i16 block-scaled`| `scale: f32 LE`, then `i16 LE × n`  | ~90 dB SNR, 2 B/element     |
| 2–255 | —                 | reserved                            | reject as unknown           |

For `i16 block-scaled`: `value = q / 32767 × scale`, where writers set
`scale = max |value|` (or `1.0` for an all-zero tensor). `scale` must be
finite and positive; readers reject anything else.

Trailing bytes after the declared data are an error.

## Axis semantics

The wire format does not assign meaning to axes — that is the model's
business, bound by its `model_id`. The reference `decimation-autoencoder`
uses `[latent_frames, channels]`.

## Versioning

Unknown `version` values must be rejected (the layer that carried the
latent is then treated like any undecodable layer: skipped if it is an
enhancement, fatal only if it is the base). New quantization modes may be
added without a version bump; layout changes require one.

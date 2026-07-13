# NeuroAudio Format (NAF) — Binary Specification, Version 1

Status: **experimental / research**. Version 1 may still change until the
first tagged release; after that, changes require a version bump.

The reference implementation is `neuroaudio-core`
([`core/src/format.rs`](../core/src/format.rs)); the golden tests in
[`core/tests/container.rs`](../core/tests/container.rs) pin this layout.
If spec and code ever disagree, that is a bug — file an issue.

## 1. Design goals

1. **Streaming-first.** Everything needed to start playback (header, layer
   table, base layer) sits at the front of the file, in that order.
2. **Progressive.** A file is a sequence of *layers*. Layer 0 alone is
   playable; each further layer improves quality. Decoders must tolerate
   missing enhancement layers.
3. **Codec- and model-agnostic.** The container gives layers identity and
   integrity; their payload bytes are entirely codec-defined. Neural models
   are referenced by a 16-byte `model_id`, never embedded semantics.
4. **Forward-compatible.** Unknown layer kinds and unknown metadata keys are
   skipped, never fatal. Every variable-size structure is length-prefixed.
5. **Corruption-evident.** The header, every layer payload, and the metadata
   block carry CRC-32 checksums.

## 2. Conventions

* All multi-byte integers are **little-endian**, unsigned unless noted.
* `u16`/`u32`/`u64` denote 2/4/8-byte unsigned integers.
* CRC-32 is the IEEE/ISO-HDLC variant (reflected, polynomial `0xEDB88320`,
  init and final XOR `0xFFFFFFFF`) — identical to PNG, gzip and zlib.
  Check value: `crc32("123456789") = 0xCBF43926`.
* Offsets are absolute byte positions from the start of the file.

## 3. File layout

```
┌────────────────────────────┐  offset 0
│ Fixed header      64 bytes │
├────────────────────────────┤  offset 64
│ Layer table  24 × N bytes  │
├────────────────────────────┤
│ Layer chunk 0 (base)       │   ← minimum data for playback
│ Layer chunk 1 (enhance)    │   ← optional, improves quality
│ …                          │
│ Layer chunk N−1            │
├────────────────────────────┤
│ META block (optional)      │
└────────────────────────────┘
```

Layers are stored in playback order: exactly one **base** layer first, then
enhancement layers in increasing quality order. A sequential reader that
consumes header → table → chunks in file order needs no seeking; metadata is
deliberately last because it is not needed for playback.

## 4. Fixed header (64 bytes)

| Offset | Size | Type    | Field             | Notes                                          |
|--------|------|---------|-------------------|------------------------------------------------|
| 0      | 8    | bytes   | `magic`           | `89 4E 41 46 0D 0A 1A 0A` (`\x89NAF\r\n\x1a\n`) |
| 8      | 2    | u16     | `format_version`  | this document: `1`                             |
| 10     | 2    | u16     | `flags`           | reserved, must be `0` in v1                    |
| 12     | 4    | u32     | `sample_rate`     | Hz, must be non-zero                           |
| 16     | 2    | u16     | `channels`        | interleaved channel count, non-zero            |
| 18     | 1    | u8      | `sample_format`   | decoded output: `0` = i16, `1` = f32           |
| 19     | 1    | u8      | reserved          | must be `0`                                    |
| 20     | 8    | u64     | `duration_frames` | total frames (1 frame = 1 sample × channels)   |
| 28     | 4    | u32     | `codec_id`        | see §8; `0` is invalid                         |
| 32     | 2    | u16     | `codec_version`   | codec-defined layer-encoding version           |
| 34     | 2    | u16     | `layer_count`     | number of layer-table entries                  |
| 36     | 16   | bytes   | `model_id`        | neural model reference; all-zero = none        |
| 52     | 8    | u64     | `metadata_offset` | absolute offset of META block; `0` = none      |
| 60     | 4    | u32     | `header_crc32`    | CRC-32 of bytes 0–59                           |

**Stability guarantee:** bytes 0–11 (magic, version, flags) keep this exact
meaning in *every* future version. Everything else may change behind a
version bump. Readers must check magic, then version, then CRC.

Why a PNG-style magic: the leading `0x89` byte, the embedded CRLF and the
`0x1A` catch 7-bit transports, newline translation and DOS-style
end-of-file truncation before any field is parsed.

## 5. Layer table (24 bytes × `layer_count`, at offset 64)

| Offset | Size | Type | Field    | Notes                                           |
|--------|------|------|----------|-------------------------------------------------|
| 0      | 2    | u16  | `id`     | unique per file; base layer is `0` by convention |
| 2      | 1    | u8   | `kind`   | `0` = base, `1` = enhancement, `2–255` reserved |
| 3      | 1    | u8   | `flags`  | codec-defined                                   |
| 4      | 8    | u64  | `offset` | absolute offset of the layer chunk (`LAYR`)     |
| 12     | 8    | u64  | `size`   | total chunk size incl. header and CRC trailer   |
| 20     | 4    | u32  | `crc32`  | CRC-32 of the layer payload                     |

The table exists for **random access** (fetch only the layers you want, e.g.
via HTTP range requests). It is redundant with the in-stream chunk headers
(§6) — that redundancy is deliberate: sequential readers use the chunks,
seeking readers use the table, and disagreement between the two is proof of
corruption.

Rules:

* Exactly one entry with `kind = 0` (base), and it is the first entry.
* Entries appear in storage order; chunks appear in the same order.
* Readers must skip entries whose `kind` they do not understand.

## 6. Layer chunk

Each layer is stored as one self-describing chunk:

| Offset | Size | Type  | Field         | Notes                            |
|--------|------|-------|---------------|----------------------------------|
| 0      | 4    | bytes | chunk magic   | `"LAYR"` (`4C 41 59 52`)         |
| 4      | 2    | u16   | `id`          | must equal the table entry's id  |
| 6      | 1    | u8    | `kind`        | must equal the table entry's kind|
| 7      | 1    | u8    | `flags`       | must equal the table entry's flags|
| 8      | 8    | u64   | `payload_len` | payload bytes, ≤ 1 GiB           |
| 16     | *n*  | bytes | payload       | codec-defined                    |
| 16+*n* | 4    | u32   | `crc32`       | CRC-32 of the payload            |

`table.size = 16 + payload_len + 4` must hold; any mismatch between chunk
header and table entry is corruption and must be reported.

## 7. META block

Present iff `metadata_offset ≠ 0`, normally the last structure in the file:

| Offset | Size | Type  | Field         | Notes                       |
|--------|------|-------|---------------|-----------------------------|
| 0      | 4    | bytes | block magic   | `"META"` (`4D 45 54 41`)    |
| 4      | 8    | u64   | `payload_len` | ≤ 64 MiB                    |
| 12     | *n*  | bytes | payload       | see below                   |
| 12+*n* | 4    | u32   | `crc32`       | CRC-32 of the payload       |

Payload:

```
entry_count: u32
repeat entry_count times:
    key_len:   u16    key:   UTF-8 bytes   (no NUL, unique per file)
    value_len: u32    value: raw bytes
```

Entries are sorted by key (byte order) so serialization is deterministic.
Well-known keys: `title`, `artist`, `album`, `comment`, `encoder` (UTF-8
values). Application-specific keys use reverse-DNS (`com.example.key`).
Unknown keys must be preserved when rewriting a file.

## 8. Codec registry

| `codec_id` | Name              | Status                                  |
|------------|-------------------|-----------------------------------------|
| 0          | —                 | invalid, never assigned                 |
| 1          | `pcm-passthrough` | reference codec, Milestone 1            |
| 2          | `dummy-latent`    | progressive placeholder, Milestone 2    |
| 3          | `neural-linear`   | first learned codec, Milestone 5 (§8.3) |
| 4          | `neural-mlp`      | first deep codec, Milestone 5 (§8.4)    |
| 5+         | —                 | unassigned; claimed via spec PR         |

### 8.1 Codec 1: `pcm-passthrough` (version 1)

Reference codec — no compression, exercises the container and the
progressive API. `sample_format` is always `1` (f32).

* Layer 0 (base): interleaved **i16 LE** PCM, exactly
  `duration_frames × channels × 2` bytes. i16↔f32 conversion uses the
  symmetric `/ 32768` convention with round-half-away and saturation.
* Layer 1 (enhancement, optional): interleaved **f32 LE** PCM (full
  precision *replacement*, not a residual), exactly
  `duration_frames × channels × 4` bytes.

Base-only reconstruction has ≤ `1/32768` per-sample error; with the
enhancement layer, reconstruction is bit-exact. A replacement rather than a
residual is used because IEEE-754 residual coding is not guaranteed
bit-exact, and the reference codec must be exactly reproducible everywhere.

### 8.2 Codec 2: `dummy-latent` (version 1)

Lossy progressive placeholder codec: a quantization-aware multiresolution
pyramid standing in for a neural latent representation. `sample_format` is
always `1` (f32).

**Layer scheme.** Each layer stores a *delta signal* on a coarse time grid.
The layer's decimation factor (`1..=255`) is carried in the layer's `flags`
byte, so no out-of-band configuration exists. The default encoder writes
factors 16 (base), 4, 1.

**Payload** (all layers):

```
scale: f32 LE                      (must be finite and > 0)
data:  i16 LE × (ceil(duration_frames / factor) × channels)
```

Each `i16` value dequantizes to `value / 32767 × scale`. The dequantized
grid is a channel-interleaved signal on the decimated time axis, where
grid point `j` represents the mean of source frames
`[j·factor, min((j+1)·factor, duration_frames))`.

**Reconstruction.** Start from silence. For every base or enhancement
layer, dequantize the payload, linearly interpolate it to full length
(grid point `j` sits at frame `j·factor + (factor−1)/2`; edges extrapolate
as constants; `factor = 1` is the identity), and *add* it to the running
signal. Layers are independent additive corrections, so any subset that
includes the base layer produces valid audio.

**Encoder requirement.** Each layer's delta must be computed against the
*dequantized* reconstruction of all previous layers (encoder mirrors
decoder), so quantization error does not accumulate across layers.

### 8.3 Codec 3: `neural-linear` (version 1)

The first *learned* codec. It stores, per progressive level, the latent
coefficients of a trained model — **not** the audio. `sample_format` is
`1` (f32) and the header's `model_id` (§4) identifies the model required
for reconstruction; it must not be all-zero.

**Layer payload.** Each layer carries exactly one latent tensor for its
level, serialized in the latent wire format (`spec/latent-wire-v1.md`),
quantized `i16 block-scaled`. Layer *n* (storage order) holds level *n*;
the base layer is level 0. A decoder given a prefix of the layers
reconstructs at the corresponding quality.

**Model resolution.** The layers are meaningless without the referenced
model. A decoder resolves `model_id` to a model held on the device (the
reference implementation uses an on-device *model store* directory, see
`neuroaudio-model-linear`). A file whose model is not available cannot be
decoded — by design: the model is shared across files and lives on the
device, which is what keeps the file small.

**Model identity.** `model_id` is derived from the model's content (name,
version and weights) via the FNV-1a-128 policy in §4/identity; changing the
weights changes the id, so a file can never decode against the wrong model.

The specific model (the `linear-pca` autoencoder) is documented in the
`neuroaudio-model-linear` crate; the container treats its latents as opaque
wire-format payloads.

### 8.4 Codec 4: `neural-mlp` (version 1)

Identical container behavior to §8.3 (`neural-linear`): one latent tensor
per progressive level, `i16 block-scaled` on the wire, model resolved from
the device store by `model_id`. The only difference is the model kind —
a deep nonlinear MLP autoencoder (`mlp-ae`, documented in
`neuroaudio-model-mlp`) instead of the linear PCA one. The container and
wire format are unchanged; only the model that interprets the latents
differs. This is the pattern every future model family follows: a new
model kind + (optionally) a new codec id, with the container untouched.

## 9. Reader conformance

A conforming reader:

1. rejects files whose magic differs (`BadMagic`);
2. rejects versions it does not implement (`UnsupportedVersion`);
3. verifies the header CRC before trusting any field;
4. treats CRC or framing mismatches as corruption of that structure only —
   a corrupt enhancement layer must not prevent base-layer playback;
5. ignores layer kinds and metadata keys it does not understand;
6. enforces the payload caps (1 GiB/layer, 64 MiB metadata) *before*
   allocating;
7. produces valid full-duration audio from the base layer alone.

## 10. Explicitly deferred to future versions

* **Time-sliced/chunked layers** (seek + live streaming) — v2 candidate;
  will likely generalize `LAYR` into a timed-chunk sequence.
* **Embedded model manifests** (negotiating model downloads).
* **Encryption / signing.**
* **Multiple streams per file** (e.g. stems).

These were deferred, not rejected: each one is additive via new chunk
kinds/flags, which is exactly what the forward-compatibility rules are for.

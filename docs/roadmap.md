# NeuroAudio — Roadmap

## Milestone 1 — Container & tooling ✅ (this state)

* [x] Cargo workspace with the long-term crate structure
* [x] `.naf` binary specification v1 (`spec/naf-v1.md`)
* [x] Container reader/writer with CRC integrity + forward compatibility
* [x] Codec trait surface (`NafEncoder` / push-based `NafDecoder`)
* [x] Reference codec `pcm-passthrough` (base i16 + f32 enhancement)
* [x] Progressive streaming skeleton (`LayerSource`, `ProgressiveDecoder`)
* [x] Player skeleton (`PcmSink`, `ReferencePlayer`)
* [x] Backend-independent model traits (`Latent`, `NeuralEncoder/Decoder`)
* [x] `naf` CLI: `info`, `encode`, `decode`, `verify`, `gen-tone`
* [x] Unit + integration + golden + corruption tests (37 tests)

No AI. The point was to freeze the surfaces everything else will grow on.

## Milestone 2 — Dummy latent pipeline ✅

PCM → latent placeholder → PCM with dummy implementations.

* [x] `dummy-latent` codec (codec id 2): 16×-decimated, i16-quantized
  "latent" as base layer; residual corrections at 4× and 1× as enhancement
  layers; quantization-aware (encoder mirrors decoder). Spec §8.2.
* [x] First genuinely lossy, genuinely progressive codec: base layer is
  ~1/15 of the i16 stream and instantly playable (~29 dB PSNR on the test
  signal); +enhancement 1 → ~49 dB; full → ~127 dB (quantization floor).
* [x] Benchmark harness (criterion, `cargo bench -p neuroaudio-tests`):
  encode/decode throughput baselines for all codecs (hundreds× realtime).
* [x] Per-layer quality/size report:
  `cargo run -p neuroaudio-codec --example quality`.
* [x] CLI: `naf encode --codec dummy-latent`.

Learned for M3: the PCM↔latent mapping needs the target frame count, the
sample rate, and a per-level latent — the M3 autoencoder interface must
carry stream parameters, not just tensors.

## Milestone 3 — Autoencoder interface ✅

Architecture only, no training.

* [x] Trait redesign in `neuroaudio-model`, shaped by the M2 lessons:
  `NeuralEncoder` (one `Latent` per progressive level, base first) and
  `NeuralDecoder` (**any non-empty prefix** of levels + `StreamInfo` →
  full-duration PCM), split over a shared `ModelIdentity` supertrait so
  players ship decoder-only; `Autoencoder` as blanket combination.
* [x] Latent wire format v1 (`spec/latent-wire-v1.md`): version byte +
  quantization enum (f32 / i16 block-scaled) + shape + data; allocation
  caps; no checksum (the container owns integrity).
* [x] Model identity policy: `derive_model_id` — FNV-1a-128 content hash
  over name, version and weights; golden-pinned; opaque 16 bytes, so a
  later switch to a cryptographic hash needs no format change.
* [x] `DecimationAutoencoder` reference implementation proving the
  interface expresses a progressive scheme (prefix decode tested, exact
  reconstruction at factor 1, quantized wire roundtrip tested).

## Milestone 4 — Streaming & playback ✅

* [x] Real-time playback state machine (`player::PlaybackSession`):
  non-blocking `apply_layer`/`render`, underrun policy "play what we
  have" (silence until the base layer, then never rewind), ~43 ms linear
  crossfade on quality switches. Deterministic tests, no real time.
* [x] Streaming sources without committing to an async executor (D8/D13):
  `ChannelLayerSource` (layers pushed from any producer thread — the seam
  a network client plugs into) and `BandwidthLimitedSource` (simulates a
  slow connection, making progressive quality *audible*).
* [x] Real speaker output (`player::output`, cpal behind the
  off-by-default `output` feature), including linear resampling when the
  device does not support the stream rate (Bluetooth boxes are often
  44.1 kHz-only) and minimal channel mapping.
* [x] `naf play file.naf [--bandwidth-kbps N]` — hear playback start on
  the base layer and improve mid-song. Verified end to end on real
  hardware (48 kHz stream → 44.1 kHz Bluetooth device).
* [x] Looping demo mode for simulated streaming: a short clip (whose large
  enhancement layers would otherwise arrive after it ends) repeats while
  "downloading" and stops after one clean full-quality pass, so the
  progressive sharpening is actually audible on a 2-second sample.
* [x] Multi-format `encode` input (CLI only, decision D14): WAV, M4A/AAC/
  ALAC, MP3, FLAC, OGG via `symphonia` — pure Rust, native rate/channels.

Deferred with rationale: real HTTP fetching needs either a TLS-capable
client dependency or a hand-rolled HTTP/1.1 — both belong next to the
model-registry work in Milestone 5. True *adaptive* layer selection
(skipping layers by bandwidth estimate) needs time-sliced layers, a format
v2 topic; today's mechanism (arrival-driven upgrades) is its foundation.

## Milestone 5 — Experimental neural model

### Part 1 — first learned model, end to end ✅

The vision, working in miniature: a shared learned basis on the device, a
`.naf` that holds only latents + a `model_id`, faithful reconstruction on
playback. Write-up:
[`docs/milestones/first-neural-model.md`](milestones/first-neural-model.md).

* [x] `neuroaudio-model-linear`: a learned **linear (PCA) autoencoder**
  (decision D15) — dependency-free, deterministic, verifiable. Trains a
  mean frame + top principal components; progressive levels fall out of the
  variance ordering for free; reconstruction is faithful (never invented)
  and improves monotonically with more components.
* [x] On-device **model store** (`ModelStore`, `$NEUROAUDIO_MODEL_STORE`):
  models addressed by content-hash `model_id`; the file references the
  model, the device holds it.
* [x] **Neural codec** `neural-linear` (id 3, spec §8.3): bridges model
  latents ↔ `.naf` layers via the latent wire format; decoder loads the
  model from the store by id.
* [x] CLI: `neuroaudio train …` (fit + store a model), `encode --codec
  neural --model <id>`; `decode`/`play` reconstruct through the store.
* [x] Verified end to end on the Philipp Reis phrase: trained a basis,
  encoded to a `.naf` ~2.2× smaller than the WAV (base layer ~1/32 of it),
  reconstructed audible speech, played progressively through the speakers.

### Part 2 — first deep (nonlinear) model ✅

* [x] `neuroaudio-model-mlp`: a real multilayer autoencoder (dense + tanh)
  trained by **hand-written backprop + Adam** (decision D16), dependency-
  free and deterministic. Progressive layers via ordered dropout.
* [x] Generic byte-level `ModelStore` in `neuroaudio-model` (kind-agnostic).
* [x] Neural codec `neural-mlp` (id 4, spec §8.4); CLI `train --kind mlp`
  and `encode --codec neural-mlp`.
* [x] Verified end to end (train → encode → decode → play) on the phrase.
* [x] **Honest finding:** at CPU-trainable scale on one short clip the MLP
  (~20.6 dB) does *not* beat the linear PCA baseline (~21.9 dB) at equal
  latent size. PCA is the optimal linear autoencoder; a small under-trained
  net loses. The quality leap needs scale — see Part 3.

### Part 3 — the quality leap (next)

* Backend adapter crate (Candle → ONNX → Burn) for a **convolutional /
  transformer** codec — the architecture class that actually beats MP3 at
  low bitrate — behind the same `NeuralEncoder`/`NeuralDecoder` traits.
* Train on a real corpus (not a single clip); publish weights + id.
* Tighter latent entropy coding (i16 wire quantization is today's ceiling).
* Head-to-head benchmark vs. Opus/MP3 at matched bitrates, in `docs/`.
* Consolidate the two model stores into the generic byte store.

## Milestone 6 — First voice reconstruction ✅

The symbolic milestone: the first sentence ever spoken through a telephone
(Philipp Reis, 1861) becomes the first sentence reconstructed from a
NeuroAudio file. Full write-up:
[`docs/milestones/first-audio-reconstruction.md`](milestones/first-audio-reconstruction.md).

* [x] Official test sample `examples/philipp_reis_phrase.wav`
  („Das Pferd frisst keinen Gurkensalat.", 2.39 s, 48 kHz mono speech).
* [x] `neuroaudio` binary alias (`neuroaudio encode|decode|play …`).
* [x] End-to-end proven: encode → `.naf` → decode → **audible speech**,
  played through real speakers, progressively.
* [x] Automated verification (`tests/tests/first_voice.rs`): valid file,
  decoder succeeds for every registered codec, output contains audio,
  duration matches the source exactly.

Note on ordering: M6 was executed before M5 on purpose — it needed no
neural model, and it pins the acceptance test any future neural codec
must keep passing unchanged.

## Standing research topics

Latent token compression · shared foundation models + song-specific token
streams · semantic reconstruction · adaptive bitrate · live streaming (v2
chunked container) · P2P distribution · GPU + CPU-only decoding · embedded /
`no_std` core · WebAssembly · game-engine integration.

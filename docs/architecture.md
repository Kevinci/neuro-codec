# NeuroAudio — Architecture

## The pipeline

```
        Audio (PCM)
            │
        Encoder            neuroaudio-codec   (traits::NafEncoder)
            │
     Neural Latent Space   neuroaudio-model   (Latent, NeuralEncoder/Decoder)
            │
     Progressive Layers    neuroaudio-codec   (EncodedAudio: base + enhancements)
            │
      NeuroAudio File      neuroaudio-core    (.naf container, spec/naf-v1.md)
            │
        Streaming          neuroaudio-stream  (LayerSource, ProgressiveDecoder)
            │
       Rust Decoder        neuroaudio-codec   (traits::NafDecoder, push-based)
            │
    Neural Reconstruction  neuroaudio-model   (backend-independent inference)
            │
        PCM playback       neuroaudio-player  (PcmSink, ReferencePlayer)
```

## Crate map and dependency direction

```
                 ┌──────────────┐
                 │  cli (naf)   │   third-party deps allowed (clap, hound)
                 └──┬────────┬──┘
        ┌───────────┘        │
┌───────▼──────┐      ┌──────▼───────┐      ┌──────────────┐
│    player    │─────▶│    stream    │      │    model     │
└──────────────┘      └──────┬───────┘      └──────┬───────┘
                      ┌──────▼───────┐             │
                      │    codec     │◀────(Milestone 5: neural codecs)
                      └──────┬───────┘
                      ┌──────▼───────┐
                      │     core     │   zero dependencies, owns the format
                      └──────────────┘
```

Arrows point at dependencies. `core` depends on nothing; nothing depends on
`cli`. `model` is intentionally *not* a dependency of `codec` yet — the
first neural codec will add it, and keeping it decoupled until then proves
the abstraction carries no accidental coupling.

## Separation of concerns

| Concern            | Crate   | Knows about                        | Must never know about        |
|--------------------|---------|------------------------------------|------------------------------|
| Byte layout        | core    | headers, layers-as-bytes, CRCs     | codecs, models, playback     |
| Layer semantics    | codec   | PCM ↔ layers, progressive decode   | file offsets, ML frameworks  |
| Neural abstraction | model   | PCM ↔ latents, model identity      | containers, specific backends|
| Delivery           | stream  | layer ordering/arrival             | payload contents             |
| Consumption        | player  | renditions → sinks                 | codecs, byte layout          |

## Key design decisions

**D1 — Layered container with opaque payloads.**
The container gives layers *identity, order, integrity*; codecs give them
*meaning*. This is what lets the format, the codec, and the model evolve
independently — the project's core requirement. Alternative considered: a
codec-aware container (like WAV's fmt-chunk coupling); rejected because
every codec change would become a format change.

**D2 — Library crates are dependency-free.**
Only the CLI uses third-party crates. Rationale: a format that should be
implementable "in ten years" on WASM, embedded and game engines cannot
gamble on today's dependency tree; also keeps compile times and audit
surface trivial. CRC-32 is ~30 lines implemented locally; errors are
hand-written enums instead of `thiserror`. Cost: some boilerplate. Accepted.

**D3 — Push-based progressive decoder API.**
`begin(header) → push_layer(…)* → reconstruct()` instead of one-shot
`decode(&[layers])`. Progressive playback is the format's defining feature,
and a one-shot API can be layered on top of a push API (see
`codec::decode_all`) but not vice versa. The streaming crate feeds layers as
they arrive; `reconstruct()` always answers "best audio right now".

**D4 — Redundant framing: front table + in-stream chunk headers.**
Seeking readers (local files, HTTP ranges) use the table; sequential readers
(sockets) use the self-describing `LAYR` chunks; disagreement is corruption
evidence. Costs 24 bytes/layer of redundancy — negligible next to payloads.

**D5 — Forward compatibility as a hard trait contract.**
Decoders must *ignore* unknown layer kinds; readers must *preserve* unknown
metadata keys. Enforced by tests (`file_with_future_layer_kind_still_plays`).
This is how a 2026 decoder keeps playing 2036 files at base quality.

**D6 — `f32` interleaved as the canonical PCM interchange.**
Native input for every candidate ML backend (Burn, Candle, ONNX Runtime)
and for DSP; interleaved matches hardware and WAV. Conversions live at the
edges (CLI, codec payloads).

**D7 — `Latent` is a plain tensor, not a framework type.**
`shape: Vec<usize> + data: Vec<f32>` costs one copy at the backend boundary
and buys total ML-framework independence. Backends adapt to `Latent`, never
the other way around.

**D8 — Synchronous streaming API in Milestone 1.**
Committing to an async executor now would be premature. `LayerSource` is a
pull API that wraps cleanly into async later; the trait, not the execution
model, is the stable surface.

**D9 — Writer requires `Seek`; declared layer count.**
The header and layer table must sit at the file's front for streaming
*readers*, so the writer reserves the table and backpatches on `finish`.
Alternative (table at end, like MP4 `moov`) would break progressive network
playback. Live *capture* (unknown layer count) is a future writer variant.

**D10 — Reference codec is uncompressed and bit-exact.**
`pcm-passthrough` exists to make container/API bugs impossible to hide and
to serve as the "infinite bitrate" benchmark baseline. Its enhancement layer
is a full-precision replacement, not an IEEE-rounding-sensitive residual,
so every platform reproduces files byte-for-byte.

**D11 — `dummy-latent` is a quantization-aware pyramid, kept inside `codec`.**
The Milestone 2 latent placeholder is temporal decimation + i16 block
quantization, with each layer storing an additive delta computed against the
*dequantized* reconstruction so far (encoder mirrors decoder — quantization
error cannot accumulate across layers). Each layer's decimation factor
travels in its `flags` byte, making files self-describing. It deliberately
does *not* go through `neuroaudio-model` traits yet: designing that
interface is Milestone 3, and this codec is the experiment that revealed
what the interface must carry (target length, sample rate, per-level
latents). Alternatives considered: f32 residuals (nothing lossy to study,
2× bytes), frequency-domain layering (more DSP surface without advancing
the container/codec mechanics under test).

**D12 — The autoencoder interface mirrors the container's layer contract.**
`NeuralEncoder::encode` returns one latent per progressive level (base
first); `NeuralDecoder::decode` accepts any non-empty *prefix* of them plus
an explicit `StreamInfo` — so a neural codec maps level *n* to layer *n*
one-to-one, and a stream cut off mid-download decodes exactly as far as its
layers reach. Stream facts travel beside the latents, not inside them
(latents stay pure tensors; the container header stays the single source of
truth). Encoder and decoder are separate traits over a shared
`ModelIdentity` supertrait because players ship decoder-only models.
Latents get one wire format (`spec/latent-wire-v1.md`) and models get
content-derived ids (FNV-1a-128 over name/version/weights — an identifier,
not a security boundary; the 16 bytes are opaque so the hash can be
upgraded without a format change). All of this was shaped by the Milestone
2 friction log: a bare tensor cannot reconstruct audio without target
length, rate and channel count.

**D13 — Playback is a non-blocking state machine; blocking stays outside.**
`PlaybackSession` exposes exactly two operations — `apply_layer` (a layer
arrived; upgrade the reconstruction, crossfaded once playback started) and
`render` (fill the next chunk with the best quality available *now*).
Everything that can block (disk, channel, throttled link) lives in the
`LayerSource` pump outside the session, so an audio callback shares the
session behind a plain `Mutex` without ever waiting on I/O — and tests
drive playback deterministically by interleaving the two calls instead of
racing wall-clock time. Underrun policy is "play what we have": silence
until the base layer, never rewind after. Still no async executor (extends
D8): threads + channels model layer arrival today; an async adapter can
wrap the same trait when a real network stack lands (Milestone 5). Device
output (cpal) is the one feature-gated exception to D2 — off by default,
opted into by the CLI — and resamples linearly when the device cannot run
at the stream rate, because real-world devices (Bluetooth: 44.1 kHz-only)
made "exact rate or error" untenable on day one.

*Looping addendum.* With monolithic v1 layers, a short clip's large
enhancement layers can finish streaming only after the clip has already
played out — so the progressive upgrade is never heard. The session
therefore has an optional looping mode (enabled by the CLI in simulated-
streaming mode): the clip repeats while layers arrive, each pass at the
best quality then available, and playback stops after one clean pass that
*began* with every layer applied. It is a demo affordance for short
samples and also models a real client replaying a track while it buffers;
long-form audio upgrades in place and does not use it. Time-sliced layers
(format v2) will remove the underlying constraint, at which point looping
becomes unnecessary rather than wrong.

**D14 — Multi-format decode input lives only in the CLI.**
`encode` accepts WAV (via `hound`) plus M4A/AAC/ALAC, MP3, FLAC and OGG
(via `symphonia`) — pure-Rust decoders, no system codecs. This sits
entirely in the CLI, so decision D2 holds: the library crates gain no
audio-format dependencies, and the container/codec/model layers still see
only the canonical `f32` `AudioBuffer`. Input is decoded at its native
sample rate and channel count; the pipeline never resamples on encode
(a deliberate non-goal — resampling belongs to whoever prepares the
source, not to a research container).

**D15 — The first learned model is a dependency-free linear (PCA)
autoencoder; the device holds the model, the file holds only latents.**
A linear autoencoder's optimal weights *are* PCA (a classical result), so
"training" is computing a mean frame and the top principal components of a
corpus — deterministic, verifiable, and needing no ML framework. This lets
Milestone 5 deliver a *real learned model* that always builds and can be
checked here, while deeper nonlinear models (Candle, ONNX, Burn) implement
the identical `NeuralEncoder`/`NeuralDecoder` traits in their own adapter
crates later. PCA also gives progressive layers for free (components are
ordered by variance). Crucially, the architecture separates the shared
*model* (the basis, stored once on the device in a `ModelStore` resolved
from `$NEUROAUDIO_MODEL_STORE`) from the per-song `.naf` (latent
coefficients + a `model_id`): this is the "foundation model on device"
vision in miniature, and it is why a `.naf` can be smaller than the raw
audio even though the codec is not yet competitive with MP3/Opus.
Honesty note: the linear model reconstructs *faithfully but dulled*, and
i16 latent quantization can make the finest enhancement layer
noise-limited (its tiny PCA coefficients approach the quantization step) —
both expected for a first learned model and the baseline the nonlinear
successors must beat.

**D16 — The first *deep* model is a hand-written MLP autoencoder trained by
backprop; convolutional/framework models come later behind the same
traits.** `neuroaudio-model-mlp` is a genuine nonlinear neural network
(stacked dense layers, `tanh`, an encoder/decoder split) trained by
gradient descent — forward, backprop and Adam are written by hand
(~250 lines, deterministic LCG init), so the whole thing is verifiable
here with no ML-framework dependency. Progressive layers are kept via
*ordered dropout* (the latent is randomly truncated during training so the
first dims matter most). It is wired in as codec id 4 (`neural-mlp`), and
models are resolved through a generic byte-level `ModelStore` added to
`neuroaudio-model` (kind-agnostic: each codec parses the bytes with its own
model's `from_bytes`; the older typed store in `model-linear` still exists
and consolidating the two is tracked debt).
*Honest finding:* at CPU-trainable scale on a single short clip, this small
MLP does **not** beat the linear PCA model (≈20.6 dB vs 21.9 dB waveform
SNR at equal latent size) — PCA is the optimal *linear* autoencoder and a
strong baseline, and a small under-trained net has to learn even the linear
part. This is the expected, instructive result: the neural quality leap
needs scale (much more data, convolutional/transformer architectures, and
real training compute), which is exactly what a future Candle/ONNX adapter
crate — implementing these same traits — is for. What this milestone proves
is that a real trained neural network runs end to end through the format.

## Testing strategy

* **Unit tests** in each crate (byte-level roundtrips, CRC vectors,
  conversion exactness, validation).
* **Golden tests** pin the on-disk layout against the spec
  (`core/tests/container.rs::golden_byte_layout`, plus determinism checks).
* **Corruption tests**: truncation at arbitrary points, bit flips, wrong
  magic — must fail cleanly and locally (a corrupt layer must not take down
  the file).
* **Cross-crate integration** in `tests/`: PCM → encode → bytes → stream →
  player → PCM, forward-compat with future layer kinds, unknown codec ids.
* **CLI verification**: `gen-tone → encode → verify → decode` roundtrips
  bit-identically at the WAV level.

* **Benchmarks** (criterion, `cargo bench -p neuroaudio-tests`):
  encode/decode throughput per codec. Quality-vs-bytes reporting lives in
  `codec/examples/quality.rs`.

# NeuroAudio

An experimental, open, **AI-native audio format** — research into whether a
neural codec can store *knowledge* about audio instead of compressed
waveforms, written from scratch in Rust.

> **Status:** research project — the vision runs end to end. A shared
> **learned model** lives on the device; a `.naf` carries only a compact
> neural representation plus a model id; playback *reconstructs* the audio.
> Two learned models exist: a linear (PCA) autoencoder and a deep MLP
> trained by hand-written backprop (Milestone 5). Honestly, neither beats
> MP3 yet — the quality leap needs a convolutional model at scale, next.
> See [docs/roadmap.md](docs/roadmap.md) and
> [docs/milestones/first-neural-model.md](docs/milestones/first-neural-model.md).

## The idea

Traditional codecs compress signals. NeuroAudio's long-term bet is that a
model which has learned common musical structure needs dramatically fewer
per-song bits, reconstructed at playback time:

* extremely small files,
* **progressive reconstruction** — playback starts immediately from a tiny
  base layer and improves live as enhancement layers arrive (progressive
  JPEG, but for audio),
* streaming-first, open specification, backend-independent inference.

## What exists today

* **`.naf` container spec v1** — [spec/naf-v1.md](spec/naf-v1.md):
  streaming-first layout, progressive layers, CRC-32 everywhere,
  forward-compatible by rule.
* **Reference implementation** — dependency-free `neuroaudio-core`, a
  push-based progressive codec API, progressive streaming + player
  skeletons, backend-independent model traits.
* **Two codecs** — `pcm-passthrough` (lossless reference) and
  `dummy-latent` (Milestone 2): a quantized multiresolution "latent
  placeholder" whose base layer is ~1/15 of the raw i16 stream and
  instantly playable, refined by two residual enhancement layers
  (≈29 → 49 → 127 dB PSNR on the test signal).
* **The autoencoder interface** (Milestone 3) — progressive-level
  `NeuralEncoder`/`NeuralDecoder` traits with prefix-tolerant decoding, a
  latent wire format ([spec/latent-wire-v1.md](spec/latent-wire-v1.md)),
  content-hash model identity, and a `DecimationAutoencoder` reference
  implementation.
* **Learned models + neural codecs** (Milestone 5) — the shared model
  lives on the device, the `.naf` holds only latent coefficients + a model
  id, playback *reconstructs* the audio:
  * **linear** (`neuroaudio-model-linear`, codec id 3): a PCA autoencoder,
    closed-form and fast.
  * **deep** (`neuroaudio-model-mlp`, codec id 4): a genuine nonlinear MLP
    trained by hand-written backprop + Adam (no ML framework), progressive
    via ordered dropout.

  ```console
  neuroaudio train song.wav --kind mlp --hidden 128 --levels 8,8,16  # → model id
  neuroaudio encode song.wav song.naf --codec neural-mlp --model <id>
  neuroaudio play song.naf                                           # reconstructs
  ```

  Honest status: on CPU-trainable scale the deep MLP does **not** yet beat
  the linear PCA baseline (let alone MP3) — PCA is a strong optimum and the
  small net is under-trained. The point is that a real trained neural
  network now runs end to end; the quality leap needs a convolutional/
  transformer model at scale (a future Candle/ONNX adapter, same traits).
* **Real-time progressive playback** (Milestone 4) — `PlaybackSession`
  state machine ("play what we have": silence until the base layer, live
  crossfaded quality upgrades after), streaming sources including a
  bandwidth simulator, and speaker output via cpal (feature-gated) with
  automatic resampling for devices that can't run at the stream rate.
  Simulated streaming loops a short clip while it "downloads" so the
  progressive sharpening is audible even on a 2-second sample.

  ```console
  cargo run -p neuroaudio-cli -- play song.naf --bandwidth-kbps 384
  ```

* **Multi-format input** — `encode` accepts WAV, M4A/AAC/ALAC, MP3, FLAC
  and OGG (WAV via `hound`, the rest via `symphonia`; pure Rust, no system
  codecs); native sample rate and channels are preserved.
* **`neuroaudio` / `naf` CLI** —
  encode/decode/inspect/verify/**play**/**train**, `--codec` selectable
  (both binary names run the same tool).
* **95 tests** including golden byte-layout pins, corruption/truncation
  handling, files-from-the-future compatibility, the first-voice
  reconstruction, WAV/M4A decode, hand-written backprop convergence, and
  the full neural train→encode→decode pipeline — plus criterion benchmarks
  (`cargo bench -p neuroaudio-tests`) and a per-layer quality/size report
  (`cargo run -p neuroaudio-codec --example quality`).

## Workspace

| Crate    | Path      | Role                                              |
|----------|-----------|---------------------------------------------------|
| `neuroaudio-core`   | `core/`   | binary format, reader/writer, PCM types (zero deps) |
| `neuroaudio-codec`  | `codec/`  | encoder/decoder traits, registry, reference codec |
| `neuroaudio-model`  | `model/`  | neural abstraction + device model store (Burn/Candle/ONNX-independent) |
| `neuroaudio-model-linear` | `model-linear/` | learned linear (PCA) autoencoder |
| `neuroaudio-model-mlp` | `model-mlp/` | deep MLP autoencoder (hand-written backprop) |
| `neuroaudio-stream` | `stream/` | progressive layer delivery                        |
| `neuroaudio-player` | `player/` | playback API (`PcmSink`, reference player)        |
| `neuroaudio-cli`    | `cli/`    | the `naf` / `neuroaudio` command-line tool        |
| `neuroaudio-tests`  | `tests/`  | cross-crate integration tests                     |

Architecture and design decisions (with the *why* for each):
[docs/architecture.md](docs/architecture.md).

## Quickstart

```console
$ cargo test --workspace                 # everything green?

# The official test sample is a spoken phrase (examples/philipp_reis_phrase.wav).
$ P=examples/philipp_reis_phrase.wav
$ cargo run -p neuroaudio-cli -- encode $P phrase.naf --meta title="Das Pferd…"
$ cargo run -p neuroaudio-cli -- info phrase.naf
NeuroAudio file: phrase.naf
  format version : 1
  codec          : 1 (pcm-passthrough) v1
  ...
  layers         : 2
    #0 id=0 kind=Base ...
    #1 id=1 kind=Enhancement ...
$ cargo run -p neuroaudio-cli -- verify phrase.naf
$ cargo run -p neuroaudio-cli -- decode phrase.naf back.wav   # bit-identical
```

Progressive decoding from a library:
[codec/examples/progressive.rs](codec/examples/progressive.rs)
(`cargo run -p neuroaudio-codec --example progressive`).

## Development rules

Architecture first, implementation second. Every design decision documents
its *why*. Correctness over optimization. No `unsafe` (enforced
workspace-wide). Public APIs are documented and treated as ten-year
surfaces — the binary format most of all.

## License

MIT OR Apache-2.0 (research project; specification intended to remain open).

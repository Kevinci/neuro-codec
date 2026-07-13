//! # neuroaudio-model
//!
//! Backend-independent abstraction over the neural half of a NeuroAudio
//! codec: mapping PCM into progressive latent representations and back.
//!
//! ## Purpose
//!
//! This crate defines the **autoencoder interface** (Milestone 3): the
//! traits a neural model must implement to power a NeuroAudio codec, the
//! wire format for embedding latents in `.naf` layers, and the policy for
//! identifying models. There is deliberately no training and no real
//! inference here — the architecture is frozen before any ML lands, so
//! the codec, streaming, and player crates never grow a dependency on one
//! inference framework.
//!
//! ## Design (shaped by the Milestone 2 lessons)
//!
//! Building the `dummy-latent` codec taught us what this interface must
//! carry; each lesson became a decision:
//!
//! * **Progressive levels are first-class.** [`NeuralEncoder::encode`]
//!   returns one [`Latent`] per quality level (base first), and
//!   [`NeuralDecoder::decode`] accepts **any non-empty prefix** of them —
//!   the exact mirror of the container's layer contract, so a codec can
//!   map level *n* to layer *n* one-to-one.
//! * **Stream facts travel beside the latent, not inside it.**
//!   [`NeuralDecoder::decode`] takes a [`StreamInfo`] (frames, sample
//!   rate, channels). Alternative — embedding them in every latent — was
//!   rejected: latents stay pure tensors, and the container header remains
//!   the single source of truth for stream parameters.
//! * **Encoder and decoder are separate traits** sharing a
//!   [`ModelIdentity`] supertrait, with [`Autoencoder`] as the blanket
//!   combination. Players ship decoder-only; studio tools ship both. A
//!   single combined trait was rejected for exactly that deployment split.
//! * **Latents have one wire form** ([`wire`]): version byte,
//!   quantization enum, shape, data. Codecs embed these bytes in layer
//!   payloads without inventing per-codec conventions.
//! * **Models are identified by content** ([`derive_model_id`]): a
//!   16-byte FNV-1a hash over name, version and weights, stored in the
//!   `.naf` header's `model_id` field.
//!
//! [`DecimationAutoencoder`](reference::DecimationAutoencoder) (in the
//! [`mod@reference`] module) implements the whole interface with the
//! Milestone 2 decimation math — the proof that the traits can express a
//! real progressive scheme, and the template for real backends.
//!
//! ## Future research ideas (Milestones 4–5)
//!
//! * Backend adapter crates (`-candle`, `-burn`, `-onnx`) implementing
//!   these traits over real inference.
//! * A model registry resolving `model_id` → decoder at file-open time.
//! * Chunked/streaming inference (encode/decode windows, not whole songs).
//! * Learned entropy coding of quantized latents.
//!
//! ## Limitations
//!
//! * No learned model exists yet — [`mod@reference`] is DSP pretending to
//!   be a neural network (that is the milestone).
//! * Latent data is `f32`-only in memory; the wire format already carries
//!   a quantization enum so denser encodings need no breaking change.
//! * Whole-signal encode/decode; windowed inference is a Milestone 4/5
//!   topic.

pub mod error;
pub mod identity;
pub mod latent;
pub mod reference;
pub mod store;
pub mod traits;
pub mod wire;

pub use error::ModelError;
pub use identity::{ModelDescriptor, derive_model_id};
pub use latent::{Latent, StreamInfo};
pub use store::ModelStore;
pub use traits::{Autoencoder, InferenceBackend, ModelIdentity, NeuralDecoder, NeuralEncoder};
pub use wire::Quantization;

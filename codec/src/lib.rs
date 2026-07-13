//! # neuroaudio-codec
//!
//! Codec abstraction for the NeuroAudio Format: the encoder/decoder traits,
//! the codec registry, container convenience functions, and the reference
//! `pcm-passthrough` codec.
//!
//! ## Purpose
//!
//! `neuroaudio-core` treats layers as opaque bytes; this crate gives them
//! meaning. A *codec* is anything that can turn PCM into an ordered set of
//! progressive layers and reconstruct PCM from a prefix of those layers.
//! Today that is a trivial signal-processing codec; from Milestone 5 onward
//! it will be neural models — the traits are designed so both fit.
//!
//! ## Design
//!
//! The decoder API is **push-based and incremental**:
//!
//! ```text
//! begin(header) → push_layer(base) → reconstruct()   // playable now
//!               → push_layer(enh.) → reconstruct()   // better now
//! ```
//!
//! This shape was chosen over a one-shot `decode(&[layers]) -> Pcm` because
//! progressive playback is the format's defining feature: the streaming
//! layer (Milestone 4) feeds layers as they arrive and can ask for the best
//! available reconstruction at any point. A one-shot API can always be built
//! on top of a push API (see [`container::decode_all`]); the reverse is not
//! true.
//!
//! Trait contract highlights (see [`traits`]):
//!
//! * layers arrive in storage order (base first),
//! * decoders **must ignore** layer kinds they do not understand
//!   (forward compatibility),
//! * `reconstruct` may be called after every push and must return the best
//!   reconstruction so far.
//!
//! ## Future research ideas
//!
//! * Chunked/time-sliced layers for seeking and live streams.
//! * A capability API (`supports_seek`, `latency_frames`, …).
//! * Runtime codec registration (plugins) instead of the static registry.
//! * Latent-token entropy coding as a layer post-processor.
//!
//! ## Limitations
//!
//! * Three codecs: `pcm-passthrough` (Milestone 1, lossless reference),
//!   `dummy-latent` (Milestone 2, lossy DSP placeholder), and
//!   `neural-linear` (Milestone 5, the first *learned* codec — bridges a
//!   trained model's latents to layers, see [`neural`]).
//! * Whole-signal encoding; no streaming *encode* path yet.

pub mod container;
pub mod dummy_latent;
pub mod error;
pub mod neural;
pub mod neural_mlp;
pub mod passthrough;
pub mod registry;
pub mod traits;

pub use container::{decode_all, write_naf};
pub use error::CodecError;
pub use traits::{EncodedAudio, EncodedLayer, NafDecoder, NafEncoder};

//! The autoencoder interface: the traits every neural (or
//! neural-pretending) model implements.
//!
//! **Shape of the API** (each choice is a Milestone 2 lesson, see the
//! crate docs):
//!
//! * encode: PCM → one latent per progressive level, base first;
//! * decode: any non-empty *prefix* of those latents + [`StreamInfo`] →
//!   PCM of the full duration;
//! * encoder and decoder are separate traits over a shared
//!   [`ModelIdentity`], so players can ship decoder-only models.
//!
//! All methods take `&self`: implementations manage device state and
//! interior mutability themselves, so one model instance can serve many
//! streams concurrently.

use neuroaudio_core::AudioBuffer;

use crate::error::ModelError;
use crate::identity::ModelDescriptor;
use crate::latent::{Latent, StreamInfo};

/// Anything that knows which model it is.
///
/// Shared supertrait of [`NeuralEncoder`] and [`NeuralDecoder`] so a type
/// implementing both has exactly one `descriptor` method.
pub trait ModelIdentity {
    /// The model's identity (name, version, 16-byte content-derived id).
    fn descriptor(&self) -> &ModelDescriptor;
}

/// Maps PCM into progressive latent representations.
///
/// # Contract
///
/// * [`encode`](NeuralEncoder::encode) returns exactly
///   [`levels`](NeuralEncoder::levels) latents, ordered base-first: latent
///   `0` alone must suffice for a valid (coarse) reconstruction.
/// * Every returned latent satisfies [`Latent::validate`].
pub trait NeuralEncoder: ModelIdentity {
    /// Number of progressive levels this model emits.
    fn levels(&self) -> usize;

    /// Encode audio into one latent per level, base first.
    fn encode(&self, audio: &AudioBuffer) -> Result<Vec<Latent>, ModelError>;
}

/// Reconstructs PCM from progressive latent representations.
///
/// # Contract
///
/// * [`decode`](NeuralDecoder::decode) accepts **any non-empty prefix** of
///   the latents produced by the matching encoder — this mirrors the
///   container's layer contract, where enhancement layers may be missing.
/// * The result always spans the full `stream.frames`, regardless of how
///   many levels were provided; fewer levels mean lower quality, never
///   shorter audio.
pub trait NeuralDecoder: ModelIdentity {
    /// Reconstruct audio from the first `latents.len()` levels.
    fn decode(&self, latents: &[Latent], stream: &StreamInfo) -> Result<AudioBuffer, ModelError>;
}

/// A complete autoencoder: both halves on one type.
///
/// Blanket-implemented — implement [`NeuralEncoder`] and
/// [`NeuralDecoder`] and this comes for free.
pub trait Autoencoder: NeuralEncoder + NeuralDecoder {}

impl<T: NeuralEncoder + NeuralDecoder + ?Sized> Autoencoder for T {}

/// A place where inference can run (CPU, GPU, WebAssembly, …).
///
/// Deliberately minimal; device selection, memory limits and batching
/// land here when the first real backend is integrated (Milestone 5).
pub trait InferenceBackend {
    /// Backend name for diagnostics (e.g. `"candle-metal"`).
    fn name(&self) -> &'static str;

    /// Whether the backend can run in the current environment.
    fn is_available(&self) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traits_are_object_safe() {
        // Codecs will hold models as trait objects; this must always
        // compile.
        fn _takes_dyn(
            _e: &dyn NeuralEncoder,
            _d: &dyn NeuralDecoder,
            _a: &dyn Autoencoder,
            _b: &dyn InferenceBackend,
        ) {
        }
    }
}

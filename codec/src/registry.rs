//! The codec registry: maps the header's `codec_id` to a decoder.
//!
//! **Design:** a static `match` for now. A dynamic registration API (for
//! plugins and out-of-tree codecs) is planned, but a static registry keeps
//! Milestone 1 free of global mutable state and makes the set of supported
//! codecs auditable at a glance.
//!
//! **Codec id assignments** (also documented in `spec/naf-v1.md`):
//!
//! | id | name               | status                    |
//! |----|--------------------|---------------------------|
//! | 0  | —                  | invalid, never assigned   |
//! | 1  | `pcm-passthrough`  | implemented (Milestone 1) |
//! | 2  | `dummy-latent`     | implemented (Milestone 2) |
//! | 3  | `neural-linear`    | implemented (Milestone 5) |
//! | 4  | `neural-mlp`       | implemented (Milestone 5) |
//! | 5+ | —                  | unassigned                |

use crate::dummy_latent::{self, DummyLatentDecoder};
use crate::neural::{self, NeuralCodecDecoder};
use crate::neural_mlp::{self, NeuralMlpDecoder};
use crate::passthrough::{self, PassthroughDecoder};
use crate::traits::NafDecoder;

/// Create a decoder for the given codec id, or `None` if the id is unknown.
///
/// Decoders are `Send` so playback pipelines can apply layers from a
/// network thread while an audio callback renders on another. The neural
/// decoder resolves its model from the default on-device model store.
pub fn create_decoder(codec_id: u32) -> Option<Box<dyn NafDecoder + Send>> {
    match codec_id {
        passthrough::CODEC_ID => Some(Box::new(PassthroughDecoder::new())),
        dummy_latent::CODEC_ID => Some(Box::new(DummyLatentDecoder::new())),
        neural::CODEC_ID => Some(Box::new(NeuralCodecDecoder::new())),
        neural_mlp::CODEC_ID => Some(Box::new(NeuralMlpDecoder::new())),
        _ => None,
    }
}

/// Human-readable name of a codec id, if known.
pub fn codec_name(codec_id: u32) -> Option<&'static str> {
    match codec_id {
        passthrough::CODEC_ID => Some(passthrough::NAME),
        dummy_latent::CODEC_ID => Some(dummy_latent::NAME),
        neural::CODEC_ID => Some(neural::NAME),
        neural_mlp::CODEC_ID => Some(neural_mlp::NAME),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_and_unknown_ids() {
        assert!(create_decoder(passthrough::CODEC_ID).is_some());
        assert!(create_decoder(dummy_latent::CODEC_ID).is_some());
        assert!(create_decoder(neural::CODEC_ID).is_some());
        assert!(create_decoder(neural_mlp::CODEC_ID).is_some());
        assert!(create_decoder(0).is_none());
        assert!(create_decoder(9999).is_none());
        assert_eq!(codec_name(1), Some("pcm-passthrough"));
        assert_eq!(codec_name(2), Some("dummy-latent"));
        assert_eq!(codec_name(3), Some("neural-linear"));
        assert_eq!(codec_name(4), Some("neural-mlp"));
        assert_eq!(codec_name(9999), None);
    }
}

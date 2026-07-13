//! The encoder/decoder traits — the API every NeuroAudio codec implements.
//!
//! These traits are the workspace's most stability-critical surface after
//! the binary format itself: neural codecs (Milestone 5), the dummy latent
//! codec (Milestone 2), and the passthrough codec all implement the same
//! two traits, and the streaming and player crates program against them.

use neuroaudio_core::format::{LayerDesc, NafHeader, SampleFormat};
use neuroaudio_core::AudioBuffer;

use crate::error::CodecError;

/// One encoded layer: its identity plus its payload bytes.
#[derive(Debug, Clone)]
pub struct EncodedLayer {
    /// Identity of the layer (id, kind, codec flags).
    pub desc: LayerDesc,
    /// Codec-defined payload bytes.
    pub payload: Vec<u8>,
}

/// The complete output of an encoder: everything needed to build a `.naf`
/// file except metadata.
#[derive(Debug, Clone)]
pub struct EncodedAudio {
    /// Identifier of the codec that produced the layers.
    pub codec_id: u32,
    /// Version of that codec's layer encoding.
    pub codec_version: u16,
    /// Sample rate of the decoded output in Hz.
    pub sample_rate: u32,
    /// Number of interleaved channels.
    pub channels: u16,
    /// Sample format of the decoded output.
    pub sample_format: SampleFormat,
    /// Duration in sample frames.
    pub duration_frames: u64,
    /// Identifier of the neural model required for reconstruction, or
    /// [`neuroaudio_core::format::NO_MODEL`].
    pub model_id: [u8; 16],
    /// Layers in storage order: base first, then enhancements by
    /// increasing quality.
    pub layers: Vec<EncodedLayer>,
}

impl EncodedAudio {
    /// Build the container header describing this encoded stream.
    ///
    /// `layer_count` and `metadata_offset` are left at zero — the container
    /// writer manages them.
    pub fn to_header(&self) -> NafHeader {
        let mut header = NafHeader::new(
            self.sample_rate,
            self.channels,
            self.sample_format,
            self.duration_frames,
            self.codec_id,
            self.codec_version,
        );
        header.model_id = self.model_id;
        header
    }
}

/// Turns PCM into an ordered set of progressive layers.
///
/// # Contract
///
/// * The output's `layers` must start with exactly one
///   [`neuroaudio_core::format::LayerKind::Base`] layer.
/// * Decoding the base layer alone must yield valid audio of the full
///   duration — that is what makes immediate playback possible.
/// * Encoders are stateful objects so implementations can carry
///   configuration and (later) model handles; one encoder may be reused
///   for multiple `encode` calls.
pub trait NafEncoder {
    /// Encode a complete PCM signal into progressive layers.
    fn encode(&mut self, audio: &AudioBuffer) -> Result<EncodedAudio, CodecError>;
}

/// Reconstructs PCM from a growing prefix of layers.
///
/// # Contract
///
/// * [`begin`](NafDecoder::begin) is called exactly once, before any other
///   method, with the file header.
/// * Layers are pushed in storage order (base first). A decoder may reject
///   codec-defined ordering violations, but it **must silently ignore**
///   layer kinds it does not understand — files from the future have to
///   keep playing on old decoders.
/// * [`reconstruct`](NafDecoder::reconstruct) may be called after any push
///   and returns the best reconstruction available so far; calling it twice
///   without an intervening push returns the same audio.
pub trait NafDecoder {
    /// Prepare for a new stream described by `header`.
    fn begin(&mut self, header: &NafHeader) -> Result<(), CodecError>;

    /// Feed one layer payload to the decoder.
    fn push_layer(&mut self, desc: LayerDesc, payload: &[u8]) -> Result<(), CodecError>;

    /// Return the best reconstruction from the layers pushed so far.
    fn reconstruct(&mut self) -> Result<AudioBuffer, CodecError>;
}

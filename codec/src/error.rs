//! Error type for encoding and decoding.

use std::fmt;

use neuroaudio_core::NafError;

/// Errors produced by codecs and the container convenience functions.
#[derive(Debug)]
#[non_exhaustive]
pub enum CodecError {
    /// The underlying container failed (I/O, corruption, truncation, …).
    Container(NafError),
    /// No codec is registered for the given codec id.
    UnsupportedCodec(u32),
    /// The file was produced by a newer version of this codec.
    UnsupportedCodecVersion {
        /// Codec id of the decoder that rejected the file.
        codec_id: u32,
        /// Codec version declared by the file.
        found: u16,
    },
    /// `push_layer` or `reconstruct` was called before `begin`.
    NotStarted,
    /// `reconstruct` was called before a base layer was pushed.
    MissingBaseLayer,
    /// A layer payload is malformed for this codec.
    InvalidPayload(String),
    /// A neural model failed to load or run (neural codec only).
    Model(String),
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CodecError::Container(e) => write!(f, "container error: {e}"),
            CodecError::UnsupportedCodec(id) => write!(f, "no codec registered for id {id}"),
            CodecError::UnsupportedCodecVersion { codec_id, found } => write!(
                f,
                "codec {codec_id} cannot decode files of codec version {found}"
            ),
            CodecError::NotStarted => write!(f, "decoder used before begin() was called"),
            CodecError::MissingBaseLayer => {
                write!(f, "cannot reconstruct: no base layer has been pushed")
            }
            CodecError::InvalidPayload(msg) => write!(f, "invalid layer payload: {msg}"),
            CodecError::Model(msg) => write!(f, "neural model error: {msg}"),
        }
    }
}

impl std::error::Error for CodecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CodecError::Container(e) => Some(e),
            _ => None,
        }
    }
}

impl From<NafError> for CodecError {
    fn from(e: NafError) -> Self {
        CodecError::Container(e)
    }
}

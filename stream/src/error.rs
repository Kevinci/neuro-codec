//! Error type for the streaming layer.

use std::fmt;

use neuroaudio_codec::CodecError;
use neuroaudio_core::NafError;

/// Errors produced while streaming and progressively decoding.
#[derive(Debug)]
#[non_exhaustive]
pub enum StreamError {
    /// The container layer failed (I/O, corruption, truncation, …).
    Container(NafError),
    /// The codec failed while decoding a layer.
    Codec(CodecError),
    /// No codec is registered for the stream's codec id.
    UnsupportedCodec(u32),
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StreamError::Container(e) => write!(f, "container error: {e}"),
            StreamError::Codec(e) => write!(f, "codec error: {e}"),
            StreamError::UnsupportedCodec(id) => {
                write!(f, "no codec registered for id {id}")
            }
        }
    }
}

impl std::error::Error for StreamError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            StreamError::Container(e) => Some(e),
            StreamError::Codec(e) => Some(e),
            StreamError::UnsupportedCodec(_) => None,
        }
    }
}

impl From<NafError> for StreamError {
    fn from(e: NafError) -> Self {
        StreamError::Container(e)
    }
}

impl From<CodecError> for StreamError {
    fn from(e: CodecError) -> Self {
        StreamError::Codec(e)
    }
}

//! Error type for neural encoders, decoders, backends and the latent wire
//! format.

use std::fmt;

/// Errors produced by the model layer.
#[derive(Debug)]
#[non_exhaustive]
pub enum ModelError {
    /// A latent's declared shape does not match its data length.
    ShapeMismatch {
        /// The declared shape.
        shape: Vec<usize>,
        /// The actual number of data elements.
        data_len: usize,
    },
    /// A latent has a different shape than the model expects at this level.
    UnexpectedShape {
        /// Shape the model expected.
        expected: Vec<usize>,
        /// Shape it received.
        actual: Vec<usize>,
    },
    /// The latent wire format is malformed (bad version, framing,
    /// quantization tag, or size limits).
    Wire(String),
    /// A model was constructed or invoked with invalid configuration.
    InvalidConfig(String),
    /// The inference backend failed.
    Backend(String),
    /// The operation is not supported by this model or backend.
    Unsupported(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::ShapeMismatch { shape, data_len } => write!(
                f,
                "latent shape {shape:?} does not match data length {data_len}"
            ),
            ModelError::UnexpectedShape { expected, actual } => write!(
                f,
                "expected latent shape {expected:?}, got {actual:?}"
            ),
            ModelError::Wire(msg) => write!(f, "invalid latent wire data: {msg}"),
            ModelError::InvalidConfig(msg) => write!(f, "invalid model configuration: {msg}"),
            ModelError::Backend(msg) => write!(f, "backend error: {msg}"),
            ModelError::Unsupported(msg) => write!(f, "unsupported operation: {msg}"),
        }
    }
}

impl std::error::Error for ModelError {}

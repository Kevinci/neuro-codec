//! Error types for container reading and writing.
//!
//! **Design:** one exhaustive-enough error enum for the whole container
//! layer, hand-implemented (no `thiserror`) to keep the crate
//! dependency-free (decision D2). Errors are diagnostic, not recoverable
//! states: a corrupt file is corrupt.

use std::fmt;

/// Convenience alias used throughout `neuroaudio-core`.
pub type Result<T> = std::result::Result<T, NafError>;

/// Errors produced while reading or writing `.naf` containers.
#[derive(Debug)]
#[non_exhaustive]
pub enum NafError {
    /// An underlying I/O operation failed.
    Io(std::io::Error),
    /// The file does not start with the NAF magic number.
    BadMagic,
    /// The container declares a format version this library cannot read.
    UnsupportedVersion(u16),
    /// The fixed header failed its CRC-32 integrity check.
    HeaderCrcMismatch,
    /// A layer payload failed its CRC-32 integrity check.
    LayerCrcMismatch {
        /// Index of the layer in the layer table.
        index: usize,
    },
    /// The metadata block failed its CRC-32 integrity check.
    MetadataCrcMismatch,
    /// The file ended before a complete structure could be read.
    Truncated,
    /// A structurally invalid value was encountered (with a human-readable
    /// description of what was wrong).
    Invalid(String),
    /// More layers were written than were declared when the writer was
    /// created.
    TooManyLayers {
        /// Number of layers declared at [`crate::NafWriter::new`] time.
        declared: u16,
    },
    /// [`crate::NafWriter::finish`] was called before all declared layers
    /// were written.
    LayerCountMismatch {
        /// Number of layers declared at writer creation time.
        declared: u16,
        /// Number of layers actually written.
        written: usize,
    },
}

impl fmt::Display for NafError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NafError::Io(e) => write!(f, "i/o error: {e}"),
            NafError::BadMagic => write!(f, "not a NeuroAudio file (bad magic number)"),
            NafError::UnsupportedVersion(v) => {
                write!(f, "unsupported NAF format version {v}")
            }
            NafError::HeaderCrcMismatch => write!(f, "header CRC-32 mismatch (corrupt header)"),
            NafError::LayerCrcMismatch { index } => {
                write!(f, "layer {index} CRC-32 mismatch (corrupt payload)")
            }
            NafError::MetadataCrcMismatch => {
                write!(f, "metadata CRC-32 mismatch (corrupt metadata)")
            }
            NafError::Truncated => write!(f, "file is truncated"),
            NafError::Invalid(msg) => write!(f, "invalid NAF structure: {msg}"),
            NafError::TooManyLayers { declared } => {
                write!(f, "attempted to write more than the declared {declared} layers")
            }
            NafError::LayerCountMismatch { declared, written } => {
                write!(f, "declared {declared} layers but wrote {written}")
            }
        }
    }
}

impl std::error::Error for NafError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            NafError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for NafError {
    fn from(e: std::io::Error) -> Self {
        NafError::Io(e)
    }
}
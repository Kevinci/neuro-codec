//! # neuroaudio-stream
//!
//! Progressive streaming: feeding layers to a decoder one at a time and
//! asking for the best available reconstruction after each step.
//!
//! ## Purpose
//!
//! This crate is where the format's defining behavior lives:
//!
//! ```text
//! load header → load base layer → playable audio
//!             → apply enhancement layers as they arrive → full quality
//! ```
//!
//! It owns no codec logic (that is `neuroaudio-codec`) and no byte layout
//! (that is `neuroaudio-core`); it orchestrates the two.
//!
//! ## Design
//!
//! * [`LayerSource`] abstracts *where layers come from*. Milestone 1 ships
//!   [`FileLayerSource`] (a local `.naf` file); a network source over HTTP
//!   range requests or a live socket implements the same trait later — the
//!   [`ProgressiveDecoder`] will not change.
//! * The API is synchronous pull (`advance()` fetches one layer). Async is
//!   an explicit Milestone 4 topic; committing to an executor now would be
//!   premature, and a sync pull API wraps cleanly into an async one.
//!
//! ## Future research ideas
//!
//! * Async sources (HTTP, WebTransport, peer-to-peer swarms).
//! * Adaptive bitrate: choosing *which* enhancement layers to fetch based
//!   on bandwidth measurements.
//! * Time-sliced layers so playback can start before the base layer is
//!   even complete (requires container chunking — a v2 format topic).
//!
//! ## Limitations
//!
//! * Whole layers only: reconstruction improves per layer, not per packet.
//! * Synchronous; a slow source blocks the caller.

pub mod error;
pub mod source;

pub use error::StreamError;
pub use source::{BandwidthLimitedSource, ChannelLayerSource, FileLayerSource, LayerSource};

use neuroaudio_codec::registry::create_decoder;
use neuroaudio_codec::traits::NafDecoder;
use neuroaudio_core::format::NafHeader;
use neuroaudio_core::AudioBuffer;

/// Drives a codec decoder from a [`LayerSource`], layer by layer.
///
/// Typical loop:
///
/// ```text
/// let mut pd = ProgressiveDecoder::new(source)?;
/// while pd.advance()? {
///     let best_so_far = pd.reconstruct()?;   // playable after layer 0
/// }
/// ```
pub struct ProgressiveDecoder<S: LayerSource> {
    source: S,
    decoder: Box<dyn NafDecoder + Send>,
    layers_applied: usize,
}

impl<S: LayerSource> ProgressiveDecoder<S> {
    /// Create a decoder for the source's stream.
    ///
    /// # Errors
    ///
    /// [`StreamError::UnsupportedCodec`] if no codec is registered for the
    /// stream's codec id.
    pub fn new(source: S) -> Result<Self, StreamError> {
        let header = source.header().clone();
        let mut decoder = create_decoder(header.codec_id)
            .ok_or(StreamError::UnsupportedCodec(header.codec_id))?;
        decoder.begin(&header)?;
        Ok(ProgressiveDecoder {
            source,
            decoder,
            layers_applied: 0,
        })
    }

    /// Header of the stream being decoded.
    pub fn header(&self) -> &NafHeader {
        self.source.header()
    }

    /// Number of layers fetched and applied so far.
    pub fn layers_applied(&self) -> usize {
        self.layers_applied
    }

    /// Fetch and apply the next layer.
    ///
    /// Returns `false` when the source is exhausted (full quality reached).
    pub fn advance(&mut self) -> Result<bool, StreamError> {
        match self.source.next_layer()? {
            Some((desc, payload)) => {
                self.decoder.push_layer(desc, &payload)?;
                self.layers_applied += 1;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Best reconstruction from the layers applied so far.
    ///
    /// Valid as soon as the base layer has been applied.
    pub fn reconstruct(&mut self) -> Result<AudioBuffer, StreamError> {
        Ok(self.decoder.reconstruct()?)
    }
}

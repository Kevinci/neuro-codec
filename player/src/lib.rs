//! # neuroaudio-player
//!
//! Reference playback API: connects a progressive decoder to a PCM sink.
//!
//! ## Purpose
//!
//! Define the *shape* of playback early so the streaming and codec layers
//! are built against a real consumer. Milestone 1 has no audio-device
//! output; the "player" renders successive quality refinements into any
//! [`PcmSink`].
//!
//! ## Design
//!
//! Two playback paths share the codec and streaming layers:
//!
//! * **Offline** ([`ReferencePlayer`] + [`PcmSink`]): emits one full
//!   [`AudioBuffer`] per applied layer — refinement-by-refinement. Used by
//!   tests and analysis tools.
//! * **Real-time** ([`session::PlaybackSession`], Milestone 4): a
//!   non-blocking state machine — `apply_layer` upgrades the
//!   reconstruction (crossfaded once playback started), `render` fills
//!   audio chunks with the best quality available *now*, silence while the
//!   base layer is still in flight ("play what we have"). Layer fetching
//!   stays outside, so a network thread and an audio callback can share
//!   the session behind a `Mutex` (decision D13).
//! * **Device output** ([`output`], `output` feature): drives a session
//!   from cpal. Feature-gated so the library core stays dependency-free.
//!
//! ## Future research ideas
//!
//! * Resampling when the device does not support the stream's rate.
//! * Perceptually tuned (equal-power, transient-aware) quality crossfades.
//! * Latency and adaptive-bitrate instrumentation for benchmarks.
//!
//! ## Limitations
//!
//! * No seeking (format v1 layers are monolithic).
//! * The session holds the whole reconstruction in memory — fine for
//!   research-scale files; hour-long streams need v2 chunked layers.

pub mod session;

#[cfg(feature = "output")]
pub mod output;

pub use session::{PlaybackSession, RenderInfo};

use neuroaudio_codec::CodecError;
use neuroaudio_core::AudioBuffer;
use neuroaudio_stream::{LayerSource, ProgressiveDecoder, StreamError};
use std::fmt;

/// Errors produced during playback.
#[derive(Debug)]
#[non_exhaustive]
pub enum PlayerError {
    /// The streaming/decoding pipeline failed.
    Stream(StreamError),
    /// The codec rejected a header or layer.
    Codec(CodecError),
    /// The sink rejected audio.
    Sink(String),
    /// The audio output device failed.
    Output(String),
}

impl fmt::Display for PlayerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlayerError::Stream(e) => write!(f, "stream error: {e}"),
            PlayerError::Codec(e) => write!(f, "codec error: {e}"),
            PlayerError::Sink(msg) => write!(f, "sink error: {msg}"),
            PlayerError::Output(msg) => write!(f, "audio output error: {msg}"),
        }
    }
}

impl std::error::Error for PlayerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            PlayerError::Stream(e) => Some(e),
            PlayerError::Codec(e) => Some(e),
            PlayerError::Sink(_) | PlayerError::Output(_) => None,
        }
    }
}

impl From<StreamError> for PlayerError {
    fn from(e: StreamError) -> Self {
        PlayerError::Stream(e)
    }
}

impl From<CodecError> for PlayerError {
    fn from(e: CodecError) -> Self {
        PlayerError::Codec(e)
    }
}

/// Anything that can consume PCM audio: an audio device, a file, a test
/// buffer.
pub trait PcmSink {
    /// Consume one buffer of PCM audio.
    fn write_pcm(&mut self, audio: &AudioBuffer) -> Result<(), PlayerError>;
}

/// A [`PcmSink`] that collects every rendition it receives — useful for
/// tests and for inspecting progressive quality offline.
#[derive(Debug, Default)]
pub struct CollectSink {
    /// All renditions received, in arrival order (each one better than or
    /// equal to the previous).
    pub renditions: Vec<AudioBuffer>,
}

impl PcmSink for CollectSink {
    fn write_pcm(&mut self, audio: &AudioBuffer) -> Result<(), PlayerError> {
        self.renditions.push(audio.clone());
        Ok(())
    }
}

/// The reference player: drains a progressive decoder into a sink.
pub struct ReferencePlayer<S: LayerSource> {
    decoder: ProgressiveDecoder<S>,
}

impl<S: LayerSource> ReferencePlayer<S> {
    /// Wrap a progressive decoder.
    pub fn new(decoder: ProgressiveDecoder<S>) -> Self {
        ReferencePlayer { decoder }
    }

    /// Apply every available layer, writing the reconstruction after each
    /// one to `sink`.
    ///
    /// The sink receives at least one buffer (after the base layer) and at
    /// most one per layer; the last buffer is the full-quality result.
    pub fn play(&mut self, sink: &mut dyn PcmSink) -> Result<(), PlayerError> {
        while self.decoder.advance()? {
            sink.write_pcm(&self.decoder.reconstruct()?)?;
        }
        Ok(())
    }
}

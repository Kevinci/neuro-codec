//! Layer sources: where progressive layers come from.
//!
//! **Design:** [`LayerSource`] is intentionally tiny — a header accessor
//! and a *blocking pull* method. Everything a network implementation needs
//! (ordering, self-describing chunks, per-layer checksums) is already
//! guaranteed by the container format, so the trait does not have to
//! re-express it.
//!
//! Milestone 4 adds two sources without committing to an async executor
//! (decision D8/D13): [`ChannelLayerSource`] receives layers from any
//! producer thread (a future network client plugs in here), and
//! [`BandwidthLimitedSource`] throttles an inner source to simulate a slow
//! connection — which is what makes progressive quality *audible*.

use std::io::{Read, Seek};
use std::sync::mpsc;
use std::time::Duration;

use neuroaudio_core::format::{LayerDesc, NafHeader};
use neuroaudio_core::NafReader;

use crate::error::StreamError;

/// A sequential provider of layers for one audio stream.
///
/// Implementations must yield layers in storage order (base layer first)
/// and return `None` once all layers have been delivered.
pub trait LayerSource {
    /// Header of the stream this source delivers.
    fn header(&self) -> &NafHeader;

    /// Fetch the next layer, or `None` if the stream is exhausted.
    fn next_layer(&mut self) -> Result<Option<(LayerDesc, Vec<u8>)>, StreamError>;
}

/// A [`LayerSource`] reading from a local `.naf` container.
///
/// Simulates streaming by handing out one (CRC-verified) layer per call.
#[derive(Debug)]
pub struct FileLayerSource<R: Read + Seek> {
    reader: NafReader<R>,
    next_index: usize,
}

impl<R: Read + Seek> FileLayerSource<R> {
    /// Wrap an opened container reader.
    pub fn new(reader: NafReader<R>) -> Self {
        FileLayerSource {
            reader,
            next_index: 0,
        }
    }
}

impl<R: Read + Seek> LayerSource for FileLayerSource<R> {
    fn header(&self) -> &NafHeader {
        self.reader.header()
    }

    fn next_layer(&mut self) -> Result<Option<(LayerDesc, Vec<u8>)>, StreamError> {
        if self.next_index >= self.reader.layer_count() {
            return Ok(None);
        }
        let desc = self.reader.layers()[self.next_index].desc;
        let payload = self.reader.read_layer(self.next_index)?;
        self.next_index += 1;
        Ok(Some((desc, payload)))
    }
}

/// A [`LayerSource`] receiving layers from another thread.
///
/// This is the seam where any push-style producer plugs into the playback
/// pipeline: a network client, a live encoder, or a test feeding layers on
/// its own schedule. The channel closing (all senders dropped) marks the
/// end of the stream.
#[derive(Debug)]
pub struct ChannelLayerSource {
    header: NafHeader,
    receiver: mpsc::Receiver<(LayerDesc, Vec<u8>)>,
}

impl ChannelLayerSource {
    /// Create a source for the stream described by `header`, returning the
    /// sender half that producers feed layers into (in storage order).
    pub fn new(header: NafHeader) -> (Self, mpsc::Sender<(LayerDesc, Vec<u8>)>) {
        let (sender, receiver) = mpsc::channel();
        (ChannelLayerSource { header, receiver }, sender)
    }
}

impl LayerSource for ChannelLayerSource {
    fn header(&self) -> &NafHeader {
        &self.header
    }

    fn next_layer(&mut self) -> Result<Option<(LayerDesc, Vec<u8>)>, StreamError> {
        // Blocks until a layer arrives; a closed channel is a clean end of
        // stream, mirroring how a finished download looks to a player.
        Ok(self.receiver.recv().ok())
    }
}

/// Wraps a [`LayerSource`] and delivers each layer only after the time a
/// connection of the given bandwidth would need to transfer it.
///
/// Purely a research tool: it turns "progressive" from a test assertion
/// into something you can hear — start a song over a simulated slow link
/// and listen to the quality improve as enhancement layers arrive.
#[derive(Debug)]
pub struct BandwidthLimitedSource<S: LayerSource> {
    inner: S,
    bytes_per_sec: u64,
}

impl<S: LayerSource> BandwidthLimitedSource<S> {
    /// Throttle `inner` to `bytes_per_sec` (clamped to at least 1).
    pub fn new(inner: S, bytes_per_sec: u64) -> Self {
        BandwidthLimitedSource {
            inner,
            bytes_per_sec: bytes_per_sec.max(1),
        }
    }
}

impl<S: LayerSource> LayerSource for BandwidthLimitedSource<S> {
    fn header(&self) -> &NafHeader {
        self.inner.header()
    }

    fn next_layer(&mut self) -> Result<Option<(LayerDesc, Vec<u8>)>, StreamError> {
        let layer = self.inner.next_layer()?;
        if let Some((_, payload)) = &layer {
            let seconds = payload.len() as f64 / self.bytes_per_sec as f64;
            std::thread::sleep(Duration::from_secs_f64(seconds));
        }
        Ok(layer)
    }
}

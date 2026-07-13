//! Writing `.naf` containers.
//!
//! **Design:** the writer needs `Write + Seek` because the format is
//! streaming-first for *readers*: the header and layer table must sit at the
//! front of the file, but their final contents (offsets, checksums, metadata
//! position) are only known after the layers are written. The writer
//! therefore reserves space up front and backpatches on [`NafWriter::finish`].
//! Layer *data* is still written strictly sequentially, base layer first.
//!
//! Why declare the layer count up front instead of an append-only design:
//! it keeps the layer table contiguous at a fixed position (offset 64),
//! which is what allows a streaming reader to fetch header + table in one
//! small initial read. The alternative — a table at the end of file, like
//! MP4's `moov` — would break progressive network playback.
//!
//! **Usage:**
//!
//! ```no_run
//! use std::fs::File;
//! use neuroaudio_core::{Metadata, NafHeader, NafWriter, SampleFormat};
//! use neuroaudio_core::format::{LayerDesc, LayerKind};
//!
//! # fn main() -> Result<(), neuroaudio_core::NafError> {
//! let file = File::create("out.naf")?;
//! let header = NafHeader::new(48_000, 2, SampleFormat::F32, 96_000, 1, 1);
//! let mut writer = NafWriter::new(file, header, 1)?;
//! writer.write_layer(
//!     LayerDesc { id: 0, kind: LayerKind::Base, flags: 0 },
//!     b"payload bytes",
//! )?;
//! writer.finish(&Metadata::new())?;
//! # Ok(())
//! # }
//! ```
//!
//! **Future research ideas:** a pure-`Write` streaming writer that emits the
//! table as a trailing update chunk (for live capture); chunked/time-sliced
//! layer writing for live streaming (Milestone 4).
//!
//! **Limitations:** layers are written monolithically from a byte slice; no
//! incremental payload writing yet.

use std::io::{Seek, SeekFrom, Write};

use crate::crc32::crc32;
use crate::error::{NafError, Result};
use crate::format::{
    HEADER_SIZE, LAYER_CHUNK_HEADER_SIZE, LAYER_CHUNK_TRAILER_SIZE, LAYER_ENTRY_SIZE, LAYER_MAGIC,
    LayerDesc, LayerEntry, MAX_LAYER_PAYLOAD, METADATA_MAGIC, NafHeader,
};
use crate::metadata::Metadata;

/// Writes a `.naf` container to any `Write + Seek` destination.
///
/// Lifecycle: [`NafWriter::new`] → [`NafWriter::write_layer`] (exactly the
/// declared number of times, base layer first) → [`NafWriter::finish`].
#[derive(Debug)]
pub struct NafWriter<W: Write + Seek> {
    inner: W,
    header: NafHeader,
    entries: Vec<LayerEntry>,
}

impl<W: Write + Seek> NafWriter<W> {
    /// Start a new container.
    ///
    /// `layer_count` declares how many layers will be written; the header's
    /// `layer_count`, `metadata_offset` and `format_version` fields are
    /// managed by the writer and any values in `header` are overwritten.
    ///
    /// Space for the header and layer table is reserved immediately.
    pub fn new(mut inner: W, mut header: NafHeader, layer_count: u16) -> Result<Self> {
        header.format_version = crate::format::FORMAT_VERSION;
        header.layer_count = layer_count;
        header.metadata_offset = 0;

        inner.seek(SeekFrom::Start(0))?;
        inner.write_all(&header.to_bytes())?;
        // Reserve the layer table; entries are backpatched in `finish`.
        inner.write_all(&vec![0u8; layer_count as usize * LAYER_ENTRY_SIZE])?;

        Ok(NafWriter {
            inner,
            header,
            entries: Vec::with_capacity(layer_count as usize),
        })
    }

    /// Append one layer chunk.
    ///
    /// Layers must be written in playback order: the base layer first, then
    /// enhancement layers in increasing quality order.
    ///
    /// # Errors
    ///
    /// [`NafError::TooManyLayers`] if more than the declared number of
    /// layers is written; [`NafError::Invalid`] if the payload exceeds
    /// [`MAX_LAYER_PAYLOAD`].
    pub fn write_layer(&mut self, desc: LayerDesc, payload: &[u8]) -> Result<()> {
        if self.entries.len() >= self.header.layer_count as usize {
            return Err(NafError::TooManyLayers {
                declared: self.header.layer_count,
            });
        }
        if payload.len() as u64 > MAX_LAYER_PAYLOAD {
            return Err(NafError::Invalid(format!(
                "layer payload of {} bytes exceeds the {} byte limit",
                payload.len(),
                MAX_LAYER_PAYLOAD
            )));
        }

        let offset = self.inner.stream_position()?;

        let mut chunk_header = [0u8; LAYER_CHUNK_HEADER_SIZE];
        chunk_header[0..4].copy_from_slice(&LAYER_MAGIC);
        chunk_header[4..6].copy_from_slice(&desc.id.to_le_bytes());
        chunk_header[6] = desc.kind.to_u8();
        chunk_header[7] = desc.flags;
        chunk_header[8..16].copy_from_slice(&(payload.len() as u64).to_le_bytes());

        let payload_crc = crc32(payload);
        self.inner.write_all(&chunk_header)?;
        self.inner.write_all(payload)?;
        self.inner.write_all(&payload_crc.to_le_bytes())?;

        self.entries.push(LayerEntry {
            desc,
            offset,
            size: (LAYER_CHUNK_HEADER_SIZE + payload.len() + LAYER_CHUNK_TRAILER_SIZE) as u64,
            crc32: payload_crc,
        });
        Ok(())
    }

    /// Write the metadata block, backpatch the layer table and header, and
    /// return the underlying writer.
    ///
    /// # Errors
    ///
    /// [`NafError::LayerCountMismatch`] if fewer layers were written than
    /// declared.
    pub fn finish(mut self, metadata: &Metadata) -> Result<W> {
        if self.entries.len() != self.header.layer_count as usize {
            return Err(NafError::LayerCountMismatch {
                declared: self.header.layer_count,
                written: self.entries.len(),
            });
        }

        if !metadata.is_empty() {
            let metadata_offset = self.inner.stream_position()?;
            let payload = metadata.to_payload();
            self.inner.write_all(&METADATA_MAGIC)?;
            self.inner.write_all(&(payload.len() as u64).to_le_bytes())?;
            self.inner.write_all(&payload)?;
            self.inner.write_all(&crc32(&payload).to_le_bytes())?;
            self.header.metadata_offset = metadata_offset;
        }

        // Backpatch the layer table…
        self.inner.seek(SeekFrom::Start(HEADER_SIZE as u64))?;
        for entry in &self.entries {
            self.inner.write_all(&entry.to_bytes())?;
        }
        // …and the header (its CRC depends on the final metadata offset).
        self.inner.seek(SeekFrom::Start(0))?;
        self.inner.write_all(&self.header.to_bytes())?;
        self.inner.flush()?;
        Ok(self.inner)
    }
}

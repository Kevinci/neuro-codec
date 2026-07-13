//! Reading `.naf` containers.
//!
//! **Design:** [`NafReader::open`] reads and validates only the front of the
//! file — header, layer table, and (if present) the metadata block. Layer
//! payloads are fetched on demand via [`NafReader::read_layer`], each
//! CRC-verified against both its in-stream trailer and its table entry. This
//! keeps the open path cheap (progressive playback wants the base layer
//! *now*) and lets callers skip layers they will never use.
//!
//! Every length that comes off the wire is bounds-checked before allocation,
//! so a corrupt or hostile file cannot force pathological allocations.
//!
//! **Future research ideas:** a pure-sequential reader over `Read` (no
//! `Seek`) for network streams — the in-stream chunk headers already carry
//! everything it needs; memory-mapped zero-copy payload access.
//!
//! **Limitations:** synchronous, and metadata is read eagerly on open (it
//! lives at the end of the file, which costs one seek — acceptable for
//! files, wrong for network streams; the streaming reader will defer it).

use std::io::{Read, Seek, SeekFrom};

use crate::crc32::crc32;
use crate::error::{NafError, Result};
use crate::format::{
    HEADER_SIZE, LAYER_CHUNK_HEADER_SIZE, LAYER_CHUNK_TRAILER_SIZE, LAYER_ENTRY_SIZE, LAYER_MAGIC,
    LayerEntry, MAX_LAYER_PAYLOAD, MAX_METADATA_PAYLOAD, METADATA_MAGIC, NafHeader,
};
use crate::metadata::Metadata;

/// Map `UnexpectedEof` to the more precise [`NafError::Truncated`].
fn read_exact(reader: &mut impl Read, buf: &mut [u8]) -> Result<()> {
    reader.read_exact(buf).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            NafError::Truncated
        } else {
            NafError::Io(e)
        }
    })
}

/// Reads a `.naf` container from any `Read + Seek` source.
#[derive(Debug)]
pub struct NafReader<R: Read + Seek> {
    inner: R,
    header: NafHeader,
    layers: Vec<LayerEntry>,
    metadata: Metadata,
}

impl<R: Read + Seek> NafReader<R> {
    /// Open a container: parse and validate header, layer table, and
    /// metadata block.
    ///
    /// # Errors
    ///
    /// Any structural problem surfaces here as the matching [`NafError`]
    /// variant: bad magic, unsupported version, CRC mismatches, truncation.
    pub fn open(mut inner: R) -> Result<Self> {
        inner.seek(SeekFrom::Start(0))?;

        let mut header_bytes = [0u8; HEADER_SIZE];
        read_exact(&mut inner, &mut header_bytes)?;
        let header = NafHeader::from_bytes(&header_bytes)?;

        let mut layers = Vec::with_capacity(header.layer_count as usize);
        let mut entry_bytes = [0u8; LAYER_ENTRY_SIZE];
        for index in 0..header.layer_count as usize {
            read_exact(&mut inner, &mut entry_bytes)?;
            let entry = LayerEntry::from_bytes(&entry_bytes);
            let min_size = (LAYER_CHUNK_HEADER_SIZE + LAYER_CHUNK_TRAILER_SIZE) as u64;
            if entry.size < min_size || entry.size - min_size > MAX_LAYER_PAYLOAD {
                return Err(NafError::Invalid(format!(
                    "layer {index} declares implausible size {}",
                    entry.size
                )));
            }
            layers.push(entry);
        }

        let metadata = if header.metadata_offset != 0 {
            Self::read_metadata(&mut inner, header.metadata_offset)?
        } else {
            Metadata::new()
        };

        Ok(NafReader {
            inner,
            header,
            layers,
            metadata,
        })
    }

    fn read_metadata(inner: &mut R, offset: u64) -> Result<Metadata> {
        inner.seek(SeekFrom::Start(offset))?;

        let mut magic = [0u8; 4];
        read_exact(inner, &mut magic)?;
        if magic != METADATA_MAGIC {
            return Err(NafError::Invalid(
                "metadata offset does not point at a META block".into(),
            ));
        }

        let mut len_bytes = [0u8; 8];
        read_exact(inner, &mut len_bytes)?;
        let payload_len = u64::from_le_bytes(len_bytes);
        if payload_len > MAX_METADATA_PAYLOAD {
            return Err(NafError::Invalid(format!(
                "metadata payload of {payload_len} bytes exceeds the {MAX_METADATA_PAYLOAD} byte limit"
            )));
        }

        let mut payload = vec![0u8; payload_len as usize];
        read_exact(inner, &mut payload)?;

        let mut crc_bytes = [0u8; 4];
        read_exact(inner, &mut crc_bytes)?;
        if crc32(&payload) != u32::from_le_bytes(crc_bytes) {
            return Err(NafError::MetadataCrcMismatch);
        }

        Metadata::from_payload(&payload)
    }

    /// The validated file header.
    pub fn header(&self) -> &NafHeader {
        &self.header
    }

    /// The parsed metadata block (empty if the file has none).
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// All layer table entries, in storage (= playback) order.
    pub fn layers(&self) -> &[LayerEntry] {
        &self.layers
    }

    /// Number of layers in the file.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Read and CRC-verify the payload of layer `index`.
    ///
    /// The in-stream chunk header is cross-checked against the table entry;
    /// any disagreement means corruption.
    ///
    /// # Errors
    ///
    /// [`NafError::Invalid`] for an out-of-range index or inconsistent chunk
    /// framing; [`NafError::LayerCrcMismatch`] for payload corruption.
    pub fn read_layer(&mut self, index: usize) -> Result<Vec<u8>> {
        let entry = *self
            .layers
            .get(index)
            .ok_or_else(|| NafError::Invalid(format!("layer index {index} out of range")))?;

        self.inner.seek(SeekFrom::Start(entry.offset))?;

        let mut chunk_header = [0u8; LAYER_CHUNK_HEADER_SIZE];
        read_exact(&mut self.inner, &mut chunk_header)?;
        if chunk_header[0..4] != LAYER_MAGIC {
            return Err(NafError::Invalid(format!(
                "layer {index}: table offset does not point at a LAYR chunk"
            )));
        }
        let chunk_id = u16::from_le_bytes([chunk_header[4], chunk_header[5]]);
        let payload_len =
            u64::from_le_bytes(chunk_header[8..16].try_into().expect("slice length is 8"));

        let expected_size =
            LAYER_CHUNK_HEADER_SIZE as u64 + payload_len + LAYER_CHUNK_TRAILER_SIZE as u64;
        if chunk_id != entry.desc.id || expected_size != entry.size {
            return Err(NafError::Invalid(format!(
                "layer {index}: chunk header disagrees with layer table"
            )));
        }

        let mut payload = vec![0u8; payload_len as usize];
        read_exact(&mut self.inner, &mut payload)?;

        let mut crc_bytes = [0u8; 4];
        read_exact(&mut self.inner, &mut crc_bytes)?;
        let stored_crc = u32::from_le_bytes(crc_bytes);
        if crc32(&payload) != stored_crc || stored_crc != entry.crc32 {
            return Err(NafError::LayerCrcMismatch { index });
        }

        Ok(payload)
    }

    /// Consume the reader, returning the underlying source.
    pub fn into_inner(self) -> R {
        self.inner
    }
}

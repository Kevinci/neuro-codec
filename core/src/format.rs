//! On-disk structures of the NeuroAudio container: fixed header, layer table
//! entries, and the constants that define the byte layout.
//!
//! **Purpose:** this module *is* the binary specification in code form. The
//! prose version lives in `spec/naf-v1.md`; the two must always agree, and
//! the golden tests in `core/tests/container.rs` pin the byte layout.
//!
//! **Design decisions:**
//!
//! * **Little-endian everywhere** — native on every target we care about
//!   (x86-64, AArch64, WebAssembly); zero-cost and unambiguous.
//! * **Fixed 64-byte header** — parseable with a single read, no allocation,
//!   easy to hex-dump by eye. Extensibility comes from flags, the version
//!   field, and future chunk types — not from a variable header.
//! * **PNG-style magic** (`0x89 "NAF" \r\n 0x1A \n`) — detects the classic
//!   transfer corruptions (bit-7 stripping, CRLF mangling, EOF-on-^Z) before
//!   a single field is parsed.
//! * **Layer table up front, chunk headers in-stream** — the table gives
//!   random access to layers; the redundant per-layer chunk headers give
//!   sequential/streaming readers self-synchronizing framing. The redundancy
//!   is a deliberate streaming-first trade-off (a few bytes per layer).
//!
//! **Limitations (v1):** header fields cannot be extended without a version
//! bump; only the first 12 bytes (magic + version + flags) are frozen across
//! all future versions.

use crate::crc32::crc32;
use crate::error::NafError;

/// File magic: `0x89 'N' 'A' 'F' '\r' '\n' 0x1A '\n'`.
///
/// Modeled on PNG's magic so that common transfer corruptions (7-bit
/// channels, newline translation, DOS EOF) are detected immediately.
pub const MAGIC: [u8; 8] = [0x89, b'N', b'A', b'F', 0x0D, 0x0A, 0x1A, 0x0A];

/// Container format version written by this library.
pub const FORMAT_VERSION: u16 = 1;

/// Size of the fixed header in bytes.
pub const HEADER_SIZE: usize = 64;

/// Size of one layer-table entry in bytes.
pub const LAYER_ENTRY_SIZE: usize = 24;

/// Size of the in-stream chunk header preceding every layer payload.
pub const LAYER_CHUNK_HEADER_SIZE: usize = 16;

/// Size of the CRC-32 trailer following every layer payload.
pub const LAYER_CHUNK_TRAILER_SIZE: usize = 4;

/// Magic of an in-stream layer chunk.
pub const LAYER_MAGIC: [u8; 4] = *b"LAYR";

/// Magic of the metadata block.
pub const METADATA_MAGIC: [u8; 4] = *b"META";

/// Model identifier meaning "no neural model referenced" (all zeros).
pub const NO_MODEL: [u8; 16] = [0; 16];

/// Hard upper bound on a single layer payload (1 GiB).
///
/// Guards readers against allocation bombs from corrupt or hostile files;
/// real layers are expected to be orders of magnitude smaller.
pub const MAX_LAYER_PAYLOAD: u64 = 1 << 30;

/// Hard upper bound on the metadata payload (64 MiB).
pub const MAX_METADATA_PAYLOAD: u64 = 64 << 20;

/// Sample format of the *decoded* PCM output.
///
/// This describes what the codec reconstructs, not how layers are stored —
/// layer payload encoding is entirely codec-defined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SampleFormat {
    /// Signed 16-bit integer PCM.
    I16,
    /// 32-bit IEEE-754 float PCM in `[-1.0, 1.0]`.
    F32,
}

impl SampleFormat {
    /// Wire encoding of this format.
    pub fn to_u8(self) -> u8 {
        match self {
            SampleFormat::I16 => 0,
            SampleFormat::F32 => 1,
        }
    }

    /// Decode from the wire representation; `None` for unknown values.
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(SampleFormat::I16),
            1 => Some(SampleFormat::F32),
            _ => None,
        }
    }

    /// Bytes per single (mono) sample in this format.
    pub fn bytes_per_sample(self) -> usize {
        match self {
            SampleFormat::I16 => 2,
            SampleFormat::F32 => 4,
        }
    }
}

/// Role of a layer in progressive reconstruction.
///
/// Kinds `0` and `1` are defined by the spec; all other values are reserved
/// for future use. Decoders **must ignore** layers with kinds they do not
/// understand — this is the format's primary forward-compatibility rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerKind {
    /// Minimum data required for immediate playback (exactly one per file,
    /// always the first layer).
    Base,
    /// Improves the quality of the reconstruction when applied on top of
    /// the layers before it.
    Enhancement,
    /// A kind this library version does not know about (values `2..=255`).
    /// Preserved verbatim so files survive rewriting by old tools.
    Other(u8),
}

impl LayerKind {
    /// Wire encoding of this kind.
    pub fn to_u8(self) -> u8 {
        match self {
            LayerKind::Base => 0,
            LayerKind::Enhancement => 1,
            LayerKind::Other(v) => v,
        }
    }

    /// Decode from the wire representation (total — unknown values become
    /// [`LayerKind::Other`]).
    pub fn from_u8(value: u8) -> Self {
        match value {
            0 => LayerKind::Base,
            1 => LayerKind::Enhancement,
            v => LayerKind::Other(v),
        }
    }
}

/// Identity of a layer as seen by codecs: id, kind, and codec-defined flags.
///
/// This is the codec-facing subset of [`LayerEntry`] — codecs never see file
/// offsets or checksums.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerDesc {
    /// Layer identifier, unique within the file. By convention the base
    /// layer is id 0 and enhancement ids increase with quality.
    pub id: u16,
    /// Role of the layer in progressive reconstruction.
    pub kind: LayerKind,
    /// Codec-defined flags; `0` if unused.
    pub flags: u8,
}

/// One entry of the layer table: a [`LayerDesc`] plus location and checksum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerEntry {
    /// Codec-facing identity of the layer.
    pub desc: LayerDesc,
    /// Absolute file offset of the layer chunk (points at its `LAYR` magic).
    pub offset: u64,
    /// Total size of the layer chunk in bytes, including the 16-byte chunk
    /// header and the 4-byte CRC trailer.
    pub size: u64,
    /// CRC-32 of the layer payload (identical to the chunk's trailer CRC).
    pub crc32: u32,
}

impl LayerEntry {
    /// Serialize this entry into its 24-byte wire form.
    pub fn to_bytes(&self) -> [u8; LAYER_ENTRY_SIZE] {
        let mut b = [0u8; LAYER_ENTRY_SIZE];
        b[0..2].copy_from_slice(&self.desc.id.to_le_bytes());
        b[2] = self.desc.kind.to_u8();
        b[3] = self.desc.flags;
        b[4..12].copy_from_slice(&self.offset.to_le_bytes());
        b[12..20].copy_from_slice(&self.size.to_le_bytes());
        b[20..24].copy_from_slice(&self.crc32.to_le_bytes());
        b
    }

    /// Parse an entry from its 24-byte wire form.
    pub fn from_bytes(b: &[u8; LAYER_ENTRY_SIZE]) -> Self {
        LayerEntry {
            desc: LayerDesc {
                id: u16::from_le_bytes([b[0], b[1]]),
                kind: LayerKind::from_u8(b[2]),
                flags: b[3],
            },
            offset: u64::from_le_bytes(b[4..12].try_into().expect("slice length is 8")),
            size: u64::from_le_bytes(b[12..20].try_into().expect("slice length is 8")),
            crc32: u32::from_le_bytes(b[20..24].try_into().expect("slice length is 4")),
        }
    }
}

/// The fixed 64-byte file header.
///
/// | Offset | Size | Field             |
/// |--------|------|-------------------|
/// | 0      | 8    | magic             |
/// | 8      | 2    | format_version    |
/// | 10     | 2    | flags             |
/// | 12     | 4    | sample_rate       |
/// | 16     | 2    | channels          |
/// | 18     | 1    | sample_format     |
/// | 19     | 1    | reserved (0)      |
/// | 20     | 8    | duration_frames   |
/// | 28     | 4    | codec_id          |
/// | 32     | 2    | codec_version     |
/// | 34     | 2    | layer_count       |
/// | 36     | 16   | model_id          |
/// | 52     | 8    | metadata_offset   |
/// | 60     | 4    | header CRC-32     |
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NafHeader {
    /// Container format version (see [`FORMAT_VERSION`]).
    pub format_version: u16,
    /// Container-level flags; all bits reserved and zero in v1.
    pub flags: u16,
    /// Sample rate of the decoded audio in Hz. Must be non-zero.
    pub sample_rate: u32,
    /// Number of interleaved channels. Must be non-zero.
    pub channels: u16,
    /// Sample format of the decoded PCM output.
    pub sample_format: SampleFormat,
    /// Total duration in sample frames (one frame = one sample per channel).
    pub duration_frames: u64,
    /// Identifier of the codec that produced the layers. `0` is invalid;
    /// the registry of assigned ids lives in `neuroaudio-codec`.
    pub codec_id: u32,
    /// Version of that codec's layer encoding.
    pub codec_version: u16,
    /// Number of entries in the layer table. Managed by [`crate::NafWriter`].
    pub layer_count: u16,
    /// Identifier of the neural model required for reconstruction, or
    /// [`NO_MODEL`] for purely signal-processing codecs.
    pub model_id: [u8; 16],
    /// Absolute file offset of the metadata block, or `0` if there is none.
    /// Managed by [`crate::NafWriter`].
    pub metadata_offset: u64,
}

impl NafHeader {
    /// Create a header with the given stream parameters.
    ///
    /// `layer_count` and `metadata_offset` start at zero; the writer fills
    /// them in. `format_version` is always the version this library writes.
    pub fn new(
        sample_rate: u32,
        channels: u16,
        sample_format: SampleFormat,
        duration_frames: u64,
        codec_id: u32,
        codec_version: u16,
    ) -> Self {
        NafHeader {
            format_version: FORMAT_VERSION,
            flags: 0,
            sample_rate,
            channels,
            sample_format,
            duration_frames,
            codec_id,
            codec_version,
            layer_count: 0,
            model_id: NO_MODEL,
            metadata_offset: 0,
        }
    }

    /// Duration of the stream in seconds.
    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.duration_frames as f64 / self.sample_rate as f64
    }

    /// Serialize into the 64-byte wire form, computing the header CRC.
    pub fn to_bytes(&self) -> [u8; HEADER_SIZE] {
        let mut b = [0u8; HEADER_SIZE];
        b[0..8].copy_from_slice(&MAGIC);
        b[8..10].copy_from_slice(&self.format_version.to_le_bytes());
        b[10..12].copy_from_slice(&self.flags.to_le_bytes());
        b[12..16].copy_from_slice(&self.sample_rate.to_le_bytes());
        b[16..18].copy_from_slice(&self.channels.to_le_bytes());
        b[18] = self.sample_format.to_u8();
        b[19] = 0; // reserved
        b[20..28].copy_from_slice(&self.duration_frames.to_le_bytes());
        b[28..32].copy_from_slice(&self.codec_id.to_le_bytes());
        b[32..34].copy_from_slice(&self.codec_version.to_le_bytes());
        b[34..36].copy_from_slice(&self.layer_count.to_le_bytes());
        b[36..52].copy_from_slice(&self.model_id);
        b[52..60].copy_from_slice(&self.metadata_offset.to_le_bytes());
        let crc = crc32(&b[0..60]);
        b[60..64].copy_from_slice(&crc.to_le_bytes());
        b
    }

    /// Parse and validate the 64-byte wire form.
    ///
    /// Checks, in order: magic, format version, header CRC, field validity.
    /// Version is checked before the CRC because future versions are allowed
    /// to change everything except the first 12 bytes.
    pub fn from_bytes(b: &[u8; HEADER_SIZE]) -> Result<Self, NafError> {
        if b[0..8] != MAGIC {
            return Err(NafError::BadMagic);
        }
        let format_version = u16::from_le_bytes([b[8], b[9]]);
        if format_version != FORMAT_VERSION {
            return Err(NafError::UnsupportedVersion(format_version));
        }
        let stored_crc = u32::from_le_bytes(b[60..64].try_into().expect("slice length is 4"));
        if crc32(&b[0..60]) != stored_crc {
            return Err(NafError::HeaderCrcMismatch);
        }

        let sample_rate = u32::from_le_bytes(b[12..16].try_into().expect("slice length is 4"));
        let channels = u16::from_le_bytes([b[16], b[17]]);
        let sample_format = SampleFormat::from_u8(b[18])
            .ok_or_else(|| NafError::Invalid(format!("unknown sample format {}", b[18])))?;
        if sample_rate == 0 {
            return Err(NafError::Invalid("sample rate must be non-zero".into()));
        }
        if channels == 0 {
            return Err(NafError::Invalid("channel count must be non-zero".into()));
        }
        let codec_id = u32::from_le_bytes(b[28..32].try_into().expect("slice length is 4"));
        if codec_id == 0 {
            return Err(NafError::Invalid("codec id 0 is reserved/invalid".into()));
        }

        Ok(NafHeader {
            format_version,
            flags: u16::from_le_bytes([b[10], b[11]]),
            sample_rate,
            channels,
            sample_format,
            duration_frames: u64::from_le_bytes(b[20..28].try_into().expect("slice length is 8")),
            codec_id,
            codec_version: u16::from_le_bytes([b[32], b[33]]),
            layer_count: u16::from_le_bytes([b[34], b[35]]),
            model_id: b[36..52].try_into().expect("slice length is 16"),
            metadata_offset: u64::from_le_bytes(b[52..60].try_into().expect("slice length is 8")),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_header() -> NafHeader {
        let mut h = NafHeader::new(48_000, 2, SampleFormat::F32, 96_000, 1, 1);
        h.layer_count = 2;
        h.metadata_offset = 4096;
        h.model_id = [7; 16];
        h
    }

    #[test]
    fn header_roundtrip() {
        let h = sample_header();
        let parsed = NafHeader::from_bytes(&h.to_bytes()).expect("roundtrip parses");
        assert_eq!(parsed, h);
    }

    #[test]
    fn header_rejects_bad_magic() {
        let mut b = sample_header().to_bytes();
        b[0] = b'X';
        assert!(matches!(NafHeader::from_bytes(&b), Err(NafError::BadMagic)));
    }

    #[test]
    fn header_rejects_future_version() {
        let mut b = sample_header().to_bytes();
        b[8..10].copy_from_slice(&99u16.to_le_bytes());
        assert!(matches!(
            NafHeader::from_bytes(&b),
            Err(NafError::UnsupportedVersion(99))
        ));
    }

    #[test]
    fn header_rejects_corruption() {
        let mut b = sample_header().to_bytes();
        b[13] ^= 0xFF; // flip bits inside sample_rate
        assert!(matches!(
            NafHeader::from_bytes(&b),
            Err(NafError::HeaderCrcMismatch)
        ));
    }

    #[test]
    fn layer_entry_roundtrip() {
        let entry = LayerEntry {
            desc: LayerDesc {
                id: 3,
                kind: LayerKind::Other(42),
                flags: 0x80,
            },
            offset: 1234,
            size: 5678,
            crc32: 0xDEAD_BEEF,
        };
        assert_eq!(LayerEntry::from_bytes(&entry.to_bytes()), entry);
    }

    #[test]
    fn layer_kind_wire_mapping_is_stable() {
        assert_eq!(LayerKind::Base.to_u8(), 0);
        assert_eq!(LayerKind::Enhancement.to_u8(), 1);
        assert_eq!(LayerKind::from_u8(200), LayerKind::Other(200));
        for v in 0..=255u8 {
            assert_eq!(LayerKind::from_u8(v).to_u8(), v);
        }
    }
}
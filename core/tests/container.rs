//! Container-level integration tests: write → read roundtrips, corruption
//! detection, forward compatibility, and golden byte-layout pins.

use std::io::Cursor;

use neuroaudio_core::format::{
    FORMAT_VERSION, HEADER_SIZE, LAYER_ENTRY_SIZE, LAYER_MAGIC, LayerDesc, LayerKind, MAGIC,
};
use neuroaudio_core::{Metadata, NafError, NafHeader, NafReader, NafWriter, SampleFormat};

fn test_header() -> NafHeader {
    NafHeader::new(48_000, 2, SampleFormat::F32, 1024, 1, 1)
}

fn desc(id: u16, kind: LayerKind) -> LayerDesc {
    LayerDesc { id, kind, flags: 0 }
}

/// Write a three-layer file (base + enhancement + unknown kind) with
/// metadata and return its bytes.
fn write_test_file() -> Vec<u8> {
    let mut meta = Metadata::new();
    meta.set("title", "container test");

    let mut writer =
        NafWriter::new(Cursor::new(Vec::new()), test_header(), 3).expect("writer opens");
    writer
        .write_layer(desc(0, LayerKind::Base), b"base payload")
        .expect("base layer writes");
    writer
        .write_layer(desc(1, LayerKind::Enhancement), b"enhancement payload")
        .expect("enhancement layer writes");
    writer
        .write_layer(desc(2, LayerKind::Other(200)), b"from the future")
        .expect("unknown-kind layer writes");
    writer.finish(&meta).expect("finish succeeds").into_inner()
}

#[test]
fn full_roundtrip() {
    let bytes = write_test_file();
    let mut reader = NafReader::open(Cursor::new(bytes)).expect("file opens");

    let header = reader.header();
    assert_eq!(header.format_version, FORMAT_VERSION);
    assert_eq!(header.sample_rate, 48_000);
    assert_eq!(header.channels, 2);
    assert_eq!(header.layer_count, 3);
    assert_eq!(reader.metadata().get_str("title"), Some("container test"));

    assert_eq!(reader.layers()[0].desc.kind, LayerKind::Base);
    assert_eq!(reader.layers()[1].desc.kind, LayerKind::Enhancement);
    // Unknown kinds are preserved verbatim, not rejected.
    assert_eq!(reader.layers()[2].desc.kind, LayerKind::Other(200));

    assert_eq!(reader.read_layer(0).expect("layer 0 reads"), b"base payload");
    assert_eq!(
        reader.read_layer(1).expect("layer 1 reads"),
        b"enhancement payload"
    );
    assert_eq!(
        reader.read_layer(2).expect("layer 2 reads"),
        b"from the future"
    );
}

#[test]
fn layers_are_readable_out_of_order() {
    let bytes = write_test_file();
    let mut reader = NafReader::open(Cursor::new(bytes)).expect("file opens");
    assert_eq!(
        reader.read_layer(2).expect("layer 2 reads"),
        b"from the future"
    );
    assert_eq!(reader.read_layer(0).expect("layer 0 reads"), b"base payload");
}

#[test]
fn writing_is_deterministic() {
    assert_eq!(write_test_file(), write_test_file());
}

#[test]
fn golden_byte_layout() {
    // Pins the byte layout promised by spec/naf-v1.md. If this test breaks,
    // either the spec changed intentionally (bump FORMAT_VERSION!) or the
    // implementation drifted from the spec.
    let bytes = write_test_file();

    assert_eq!(&bytes[0..8], &MAGIC);
    assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), FORMAT_VERSION);
    // Layer table starts right after the 64-byte header.
    let first_entry = &bytes[HEADER_SIZE..HEADER_SIZE + LAYER_ENTRY_SIZE];
    assert_eq!(u16::from_le_bytes([first_entry[0], first_entry[1]]), 0); // id
    assert_eq!(first_entry[2], 0); // kind = base
    // First layer chunk starts right after the 3-entry table.
    let first_chunk = HEADER_SIZE + 3 * LAYER_ENTRY_SIZE;
    assert_eq!(&bytes[first_chunk..first_chunk + 4], &LAYER_MAGIC);
    assert_eq!(
        u64::from_le_bytes(
            bytes[first_chunk + 8..first_chunk + 16]
                .try_into()
                .expect("slice length is 8")
        ),
        b"base payload".len() as u64
    );
}

#[test]
fn empty_metadata_writes_no_block() {
    let mut writer =
        NafWriter::new(Cursor::new(Vec::new()), test_header(), 1).expect("writer opens");
    writer
        .write_layer(desc(0, LayerKind::Base), b"x")
        .expect("layer writes");
    let bytes = writer
        .finish(&Metadata::new())
        .expect("finish succeeds")
        .into_inner();

    let reader = NafReader::open(Cursor::new(bytes)).expect("file opens");
    assert_eq!(reader.header().metadata_offset, 0);
    assert!(reader.metadata().is_empty());
}

#[test]
fn detects_payload_corruption() {
    let mut bytes = write_test_file();
    // Flip one bit inside the first layer's payload.
    let payload_start = HEADER_SIZE + 3 * LAYER_ENTRY_SIZE + 16;
    bytes[payload_start] ^= 0x01;

    let mut reader = NafReader::open(Cursor::new(bytes)).expect("open still succeeds");
    assert!(matches!(
        reader.read_layer(0),
        Err(NafError::LayerCrcMismatch { index: 0 })
    ));
    // Other layers stay readable — corruption is contained per layer.
    assert!(reader.read_layer(1).is_ok());
}

#[test]
fn detects_truncation() {
    let bytes = write_test_file();
    // Truncating anywhere before the metadata block must fail cleanly
    // somewhere: either at open (header/table/metadata) or at layer read.
    for cut in [10, HEADER_SIZE - 1, HEADER_SIZE + 20, bytes.len() - 3] {
        let truncated = bytes[..cut].to_vec();
        let result = NafReader::open(Cursor::new(truncated))
            .and_then(|mut r| (0..r.layer_count()).try_for_each(|i| r.read_layer(i).map(|_| ())));
        assert!(result.is_err(), "cut at {cut} bytes must be detected");
    }
}

#[test]
fn rejects_wrong_magic() {
    let mut bytes = write_test_file();
    bytes[1] = b'X';
    assert!(matches!(
        NafReader::open(Cursor::new(bytes)),
        Err(NafError::BadMagic)
    ));
}

#[test]
fn writer_enforces_declared_layer_count() {
    let mut writer =
        NafWriter::new(Cursor::new(Vec::new()), test_header(), 1).expect("writer opens");
    writer
        .write_layer(desc(0, LayerKind::Base), b"x")
        .expect("declared layer writes");
    assert!(matches!(
        writer.write_layer(desc(1, LayerKind::Enhancement), b"y"),
        Err(NafError::TooManyLayers { declared: 1 })
    ));

    let writer = NafWriter::new(Cursor::new(Vec::new()), test_header(), 2).expect("writer opens");
    assert!(matches!(
        writer.finish(&Metadata::new()),
        Err(NafError::LayerCountMismatch {
            declared: 2,
            written: 0
        })
    ));
}

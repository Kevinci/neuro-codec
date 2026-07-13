//! End-to-end codec ↔ container roundtrip through real file bytes.

use std::io::Cursor;

use neuroaudio_codec::passthrough::PassthroughEncoder;
use neuroaudio_codec::{decode_all, write_naf, NafEncoder};
use neuroaudio_core::metadata::keys;
use neuroaudio_core::{AudioBuffer, Metadata, NafReader};

fn stereo_sweep() -> AudioBuffer {
    let frames = 4800;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f32 / 4800.0;
        samples.push((t * 220.0 * std::f32::consts::TAU).sin() * 0.7);
        samples.push((t * 330.0 * std::f32::consts::TAU).sin() * 0.5);
    }
    AudioBuffer::new(48_000, 2, samples).expect("valid buffer")
}

#[test]
fn encode_write_read_decode_is_bit_exact() {
    let audio = stereo_sweep();
    let encoded = PassthroughEncoder::new().encode(&audio).expect("encodes");

    let mut meta = Metadata::new();
    meta.set(keys::TITLE, "roundtrip");

    let file = write_naf(Cursor::new(Vec::new()), &encoded, &meta)
        .expect("writes")
        .into_inner();

    let mut reader = NafReader::open(Cursor::new(file)).expect("opens");
    assert_eq!(reader.header().duration_frames, audio.frames());
    assert_eq!(reader.metadata().get_str(keys::TITLE), Some("roundtrip"));

    let decoded = decode_all(&mut reader).expect("decodes");
    assert_eq!(decoded, audio);
}

#[test]
fn base_only_file_decodes_at_reduced_quality() {
    let audio = stereo_sweep();
    let encoded = PassthroughEncoder::new()
        .with_enhancement(false)
        .encode(&audio)
        .expect("encodes");

    let file = write_naf(Cursor::new(Vec::new()), &encoded, &Metadata::new())
        .expect("writes")
        .into_inner();

    let mut reader = NafReader::open(Cursor::new(file)).expect("opens");
    assert_eq!(reader.layer_count(), 1);

    let decoded = decode_all(&mut reader).expect("decodes");
    let max_err = decoded
        .samples()
        .iter()
        .zip(audio.samples())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err <= 1.0 / 32768.0, "base error {max_err} too large");
}

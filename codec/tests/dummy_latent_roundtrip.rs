//! `dummy-latent` through the real container: file roundtrip, progressive
//! improvement through actual `.naf` bytes, and size sanity.

use std::io::Cursor;

use neuroaudio_codec::dummy_latent::DummyLatentEncoder;
use neuroaudio_codec::registry::create_decoder;
use neuroaudio_codec::{decode_all, write_naf, NafEncoder};
use neuroaudio_core::{AudioBuffer, Metadata, NafReader};

fn music_like() -> AudioBuffer {
    let frames = 16_384;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f32 / 44_100.0;
        let env = 0.5 + 0.5 * (t * 2.0 * std::f32::consts::TAU).sin();
        let tone = (t * 196.0 * std::f32::consts::TAU).sin() * 0.5
            + (t * 494.0 * std::f32::consts::TAU).sin() * 0.25
            + (t * 988.0 * std::f32::consts::TAU).sin() * 0.12;
        samples.push(tone * env);
        samples.push(tone * env * 0.9);
    }
    AudioBuffer::new(44_100, 2, samples).expect("valid buffer")
}

fn rms_error(a: &AudioBuffer, b: &AudioBuffer) -> f64 {
    let sum: f64 = a
        .samples()
        .iter()
        .zip(b.samples())
        .map(|(x, y)| f64::from(x - y).powi(2))
        .sum();
    (sum / a.samples().len() as f64).sqrt()
}

#[test]
fn file_roundtrip_is_near_lossless() {
    let audio = music_like();
    let encoded = DummyLatentEncoder::new().encode(&audio).expect("encodes");
    let file = write_naf(Cursor::new(Vec::new()), &encoded, &Metadata::new())
        .expect("writes")
        .into_inner();

    // The container is smaller than raw f32 even in this dummy codec…
    assert!(file.len() < audio.samples().len() * 4);

    let mut reader = NafReader::open(Cursor::new(file)).expect("opens");
    assert_eq!(reader.header().codec_id, 2);
    let decoded = decode_all(&mut reader).expect("decodes");

    assert_eq!(decoded.frames(), audio.frames());
    let rms = rms_error(&decoded, &audio);
    assert!(rms < 1e-4, "rms {rms} too large for full reconstruction");
}

#[test]
fn progressive_decode_through_container_improves_each_layer() {
    let audio = music_like();
    let encoded = DummyLatentEncoder::new().encode(&audio).expect("encodes");
    let file = write_naf(Cursor::new(Vec::new()), &encoded, &Metadata::new())
        .expect("writes")
        .into_inner();

    let mut reader = NafReader::open(Cursor::new(file)).expect("opens");
    let header = reader.header().clone();
    let mut decoder = create_decoder(header.codec_id).expect("codec registered");
    decoder.begin(&header).expect("begin succeeds");

    let mut previous = f64::INFINITY;
    for index in 0..reader.layer_count() {
        let desc = reader.layers()[index].desc;
        let payload = reader.read_layer(index).expect("layer reads");
        decoder.push_layer(desc, &payload).expect("layer pushes");
        let rms = rms_error(&decoder.reconstruct().expect("reconstructs"), &audio);
        assert!(rms < previous, "layer {index}: {rms} !< {previous}");
        previous = rms;
    }
}

#[test]
fn base_layer_is_a_small_fraction_of_the_file() {
    let audio = music_like();
    let encoded = DummyLatentEncoder::new().encode(&audio).expect("encodes");
    let total: usize = encoded.layers.iter().map(|l| l.payload.len()).sum();
    let base = encoded.layers[0].payload.len();
    // Base ≈ 1/16 of the i16 stream; must be well under a tenth of the
    // total payload bytes — that is what makes instant playback cheap.
    assert!(base * 10 < total, "base {base} of {total} is too large");
}

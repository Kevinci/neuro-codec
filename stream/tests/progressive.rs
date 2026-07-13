//! Progressive playback semantics: quality must improve layer by layer,
//! and a stream cut off after the base layer must still be playable.

use std::io::Cursor;

use neuroaudio_codec::passthrough::PassthroughEncoder;
use neuroaudio_codec::{write_naf, NafEncoder};
use neuroaudio_core::{AudioBuffer, Metadata, NafReader};
use neuroaudio_stream::{FileLayerSource, ProgressiveDecoder};

fn tone() -> AudioBuffer {
    let samples: Vec<f32> = (0..4096).map(|i| (i as f32 / 32.0).sin() * 0.6).collect();
    AudioBuffer::new(44_100, 1, samples).expect("valid buffer")
}

fn max_error(a: &AudioBuffer, b: &AudioBuffer) -> f32 {
    a.samples()
        .iter()
        .zip(b.samples())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn encode_to_file(audio: &AudioBuffer) -> Vec<u8> {
    let encoded = PassthroughEncoder::new().encode(audio).expect("encodes");
    write_naf(Cursor::new(Vec::new()), &encoded, &Metadata::new())
        .expect("writes")
        .into_inner()
}

#[test]
fn quality_improves_with_each_layer() {
    let audio = tone();
    let file = encode_to_file(&audio);

    let reader = NafReader::open(Cursor::new(file)).expect("opens");
    let mut pd = ProgressiveDecoder::new(FileLayerSource::new(reader)).expect("decoder starts");

    // Base layer: playable immediately, small quantization error.
    assert!(pd.advance().expect("base layer arrives"));
    let coarse = pd.reconstruct().expect("playable after base layer");
    let coarse_err = max_error(&coarse, &audio);
    assert!(coarse_err > 0.0 && coarse_err <= 1.0 / 32768.0);

    // Enhancement layer: bit-exact.
    assert!(pd.advance().expect("enhancement layer arrives"));
    let full = pd.reconstruct().expect("reconstructs at full quality");
    assert_eq!(full, audio);
    assert!(max_error(&full, &audio) < coarse_err);

    // Source exhausted.
    assert!(!pd.advance().expect("source reports exhaustion"));
    assert_eq!(pd.layers_applied(), 2);
}

#[test]
fn interrupted_stream_still_plays() {
    // A listener whose connection dies after the base layer must still
    // get valid audio — the format's core promise.
    let audio = tone();
    let file = encode_to_file(&audio);

    let reader = NafReader::open(Cursor::new(file)).expect("opens");
    let mut pd = ProgressiveDecoder::new(FileLayerSource::new(reader)).expect("decoder starts");
    assert!(pd.advance().expect("base layer arrives"));
    // …connection dies here…
    let coarse = pd.reconstruct().expect("still playable");
    assert_eq!(coarse.frames(), audio.frames());
    assert_eq!(coarse.sample_rate(), audio.sample_rate());
}

//! Milestone 6 — first voice reconstruction.
//!
//! Runs the official NeuroAudio test sample ("Das Pferd frisst keinen
//! Gurkensalat.", the first sentence ever spoken through Philipp Reis's
//! telephone in 1861) through the complete pipeline:
//!
//! ```text
//! WAV → encoder → .naf container → decoder → PCM
//! ```
//!
//! and verifies: the file is valid, the decoder succeeds, the output
//! contains audio (not silence), and the playback duration matches the
//! source exactly.

use std::io::Cursor;
use std::path::PathBuf;

use neuroaudio_codec::dummy_latent::DummyLatentEncoder;
use neuroaudio_codec::passthrough::PassthroughEncoder;
use neuroaudio_codec::traits::NafEncoder;
use neuroaudio_codec::{decode_all, write_naf};
use neuroaudio_core::{AudioBuffer, Metadata, NafReader};

/// Load the official test sample from `examples/`.
fn philipp_reis_phrase() -> AudioBuffer {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../examples/philipp_reis_phrase.wav");
    let mut reader = hound::WavReader::open(&path)
        .unwrap_or_else(|e| panic!("official test sample missing at {path:?}: {e}"));
    let spec = reader.spec();
    assert_eq!(spec.sample_format, hound::SampleFormat::Int);
    assert_eq!(spec.bits_per_sample, 16);

    let samples: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| f32::from(s.expect("valid sample")) / 32768.0)
        .collect();
    AudioBuffer::new(spec.sample_rate, spec.channels, samples).expect("valid buffer")
}

/// The sample must actually contain speech-like signal, not silence.
fn assert_contains_audio(audio: &AudioBuffer) {
    let peak = audio.samples().iter().fold(0.0f32, |m, s| m.max(s.abs()));
    let rms = (audio
        .samples()
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum::<f64>()
        / audio.samples().len() as f64)
        .sqrt();
    assert!(peak > 0.05, "output is (near) silence: peak {peak}");
    assert!(rms > 0.005, "output has no sustained signal: rms {rms}");
}

/// Encode → container bytes → verify → decode → assert audible speech of
/// the exact source duration.
fn roundtrip_and_verify(
    name: &str,
    encoded: neuroaudio_codec::traits::EncodedAudio,
    source: &AudioBuffer,
) {
    assert!(
        encoded.layers.len() >= 2,
        "{name}: progressive structure requires at least base + enhancement"
    );

    let mut meta = Metadata::new();
    meta.set("title", "Das Pferd frisst keinen Gurkensalat.");
    meta.set("comment", "First official NeuroAudio playback milestone");

    let file = write_naf(Cursor::new(Vec::new()), &encoded, &meta)
        .expect("container writes")
        .into_inner();

    // File is valid: header, layer table, every CRC.
    let mut reader = NafReader::open(Cursor::new(file)).expect("container opens");
    for index in 0..reader.layer_count() {
        reader.read_layer(index).expect("layer verifies");
    }

    // Decoder succeeds and the reconstruction is audible speech.
    let reconstructed = decode_all(&mut reader).expect("decodes");
    assert_contains_audio(&reconstructed);

    // Playback duration matches the source exactly.
    assert_eq!(
        reconstructed.frames(),
        source.frames(),
        "{name}: duration mismatch"
    );
    assert_eq!(reconstructed.sample_rate(), source.sample_rate());
    assert_eq!(reconstructed.channels(), source.channels());
}

#[test]
fn the_horse_does_not_eat_cucumber_salad() {
    let source = philipp_reis_phrase();
    assert!(
        source.duration_secs() > 1.0,
        "the phrase should be a real sentence, not a blip"
    );
    assert_contains_audio(&source);

    let passthrough = PassthroughEncoder::new()
        .encode(&source)
        .expect("passthrough encodes");
    roundtrip_and_verify("pcm-passthrough", passthrough, &source);

    let latent = DummyLatentEncoder::new()
        .encode(&source)
        .expect("dummy-latent encodes");
    roundtrip_and_verify("dummy-latent", latent, &source);
}

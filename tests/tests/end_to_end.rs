//! Full-pipeline tests: PCM → encoder → container bytes → progressive
//! streaming → player → PCM, plus cross-crate forward-compatibility checks.

use std::io::Cursor;

use neuroaudio_codec::dummy_latent::DummyLatentEncoder;
use neuroaudio_codec::passthrough::{self, PassthroughEncoder};
use neuroaudio_codec::{write_naf, NafEncoder};
use neuroaudio_core::format::{LayerDesc, LayerKind, NafHeader, SampleFormat};
use neuroaudio_core::{AudioBuffer, Metadata, NafReader, NafWriter};
use neuroaudio_player::{CollectSink, PcmSink, ReferencePlayer};
use neuroaudio_stream::{FileLayerSource, ProgressiveDecoder, StreamError};

fn music_like() -> AudioBuffer {
    // A few harmonics with an envelope — closer to music than a bare sine.
    let frames = 8192;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f32 / 44_100.0;
        let env = (-t * 3.0).exp();
        let tone = (t * 220.0 * std::f32::consts::TAU).sin() * 0.5
            + (t * 440.0 * std::f32::consts::TAU).sin() * 0.25
            + (t * 660.0 * std::f32::consts::TAU).sin() * 0.125;
        samples.push(tone * env);
        samples.push(tone * env * 0.8);
    }
    AudioBuffer::new(44_100, 2, samples).expect("valid buffer")
}

#[test]
fn pipeline_pcm_to_file_to_player() {
    let audio = music_like();
    let encoded = PassthroughEncoder::new().encode(&audio).expect("encodes");

    let mut meta = Metadata::new();
    meta.set("title", "end to end");
    let file = write_naf(Cursor::new(Vec::new()), &encoded, &meta)
        .expect("writes")
        .into_inner();

    let reader = NafReader::open(Cursor::new(file)).expect("opens");
    let decoder = ProgressiveDecoder::new(FileLayerSource::new(reader)).expect("decoder starts");
    let mut sink = CollectSink::default();
    ReferencePlayer::new(decoder)
        .play(&mut sink)
        .expect("plays to completion");

    // One rendition per layer; the last one is bit-exact.
    assert_eq!(sink.renditions.len(), 2);
    assert_eq!(sink.renditions[1], audio);
    // The first rendition is full-length, immediately playable audio.
    assert_eq!(sink.renditions[0].frames(), audio.frames());
}

#[test]
fn dummy_latent_pipeline_improves_through_the_player() {
    let audio = music_like();
    let encoded = DummyLatentEncoder::new().encode(&audio).expect("encodes");
    let file = write_naf(Cursor::new(Vec::new()), &encoded, &Metadata::new())
        .expect("writes")
        .into_inner();

    let reader = NafReader::open(Cursor::new(file)).expect("opens");
    let decoder = ProgressiveDecoder::new(FileLayerSource::new(reader)).expect("decoder starts");
    let mut sink = CollectSink::default();
    ReferencePlayer::new(decoder)
        .play(&mut sink)
        .expect("plays to completion");

    assert_eq!(sink.renditions.len(), 3);
    let rms = |r: &AudioBuffer| -> f64 {
        let sum: f64 = r
            .samples()
            .iter()
            .zip(audio.samples())
            .map(|(x, y)| f64::from(x - y).powi(2))
            .sum();
        (sum / audio.samples().len() as f64).sqrt()
    };
    let errors: Vec<f64> = sink.renditions.iter().map(rms).collect();
    assert!(errors[0] > errors[1] && errors[1] > errors[2], "{errors:?}");
    assert!(errors[2] < 1e-4, "final rms {} too large", errors[2]);
}

#[test]
fn file_with_future_layer_kind_still_plays() {
    // Simulate a file written by a future encoder that appends a layer
    // kind this version has never heard of. Old players must keep working.
    let audio = music_like();
    let encoded = PassthroughEncoder::new().encode(&audio).expect("encodes");

    let header = encoded.to_header();
    let mut writer = NafWriter::new(Cursor::new(Vec::new()), header, 3).expect("writer opens");
    for layer in &encoded.layers {
        writer.write_layer(layer.desc, &layer.payload).expect("layer writes");
    }
    writer
        .write_layer(
            LayerDesc {
                id: 2,
                kind: LayerKind::Other(42),
                flags: 0,
            },
            b"semantic-reconstruction hints from the year 2036",
        )
        .expect("future layer writes");
    let file = writer
        .finish(&Metadata::new())
        .expect("finish succeeds")
        .into_inner();

    let reader = NafReader::open(Cursor::new(file)).expect("opens");
    let decoder = ProgressiveDecoder::new(FileLayerSource::new(reader)).expect("decoder starts");
    let mut sink = CollectSink::default();
    ReferencePlayer::new(decoder)
        .play(&mut sink)
        .expect("future layers are skipped, not fatal");

    assert_eq!(sink.renditions.len(), 3);
    assert_eq!(sink.renditions[2], audio, "known layers still decode exactly");
}

#[test]
fn unknown_codec_id_fails_cleanly() {
    let header = NafHeader::new(48_000, 1, SampleFormat::F32, 16, 9999, 1);
    let mut writer = NafWriter::new(Cursor::new(Vec::new()), header, 1).expect("writer opens");
    writer
        .write_layer(
            LayerDesc {
                id: 0,
                kind: LayerKind::Base,
                flags: 0,
            },
            &[0u8; 64],
        )
        .expect("layer writes");
    let file = writer
        .finish(&Metadata::new())
        .expect("finish succeeds")
        .into_inner();

    let reader = NafReader::open(Cursor::new(file)).expect("container itself is valid");
    let error = ProgressiveDecoder::new(FileLayerSource::new(reader))
        .err()
        .expect("unknown codec must be rejected");
    assert!(matches!(error, StreamError::UnsupportedCodec(9999)));
}

#[test]
fn sink_errors_propagate() {
    struct FailingSink;
    impl PcmSink for FailingSink {
        fn write_pcm(&mut self, _: &AudioBuffer) -> Result<(), neuroaudio_player::PlayerError> {
            Err(neuroaudio_player::PlayerError::Sink("device gone".into()))
        }
    }

    let audio = music_like();
    let encoded = PassthroughEncoder::new().encode(&audio).expect("encodes");
    assert_eq!(encoded.codec_id, passthrough::CODEC_ID);
    let file = write_naf(Cursor::new(Vec::new()), &encoded, &Metadata::new())
        .expect("writes")
        .into_inner();

    let reader = NafReader::open(Cursor::new(file)).expect("opens");
    let decoder = ProgressiveDecoder::new(FileLayerSource::new(reader)).expect("decoder starts");
    assert!(ReferencePlayer::new(decoder).play(&mut FailingSink).is_err());
}

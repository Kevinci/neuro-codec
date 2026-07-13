//! Encode/decode throughput benchmarks for every registered codec.
//!
//! Run with: `cargo bench -p neuroaudio-tests`
//!
//! The signal is one second of 48 kHz stereo, so a result of e.g. 5 ms
//! means 200× realtime. Continuous benchmarking is a project rule —
//! numbers here are the baseline every future codec (and every neural
//! backend) is compared against.

// criterion_main!/criterion_group! expand to undocumented public items.
#![allow(missing_docs)]

use std::io::Cursor;

use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;

use neuroaudio_codec::dummy_latent::DummyLatentEncoder;
use neuroaudio_codec::passthrough::PassthroughEncoder;
use neuroaudio_codec::traits::NafEncoder;
use neuroaudio_codec::{decode_all, write_naf};
use neuroaudio_core::{AudioBuffer, Metadata, NafReader};

/// One second of 48 kHz stereo "music".
fn test_signal() -> AudioBuffer {
    let frames = 48_000;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f32 / 48_000.0;
        let tone = (t * 220.0 * std::f32::consts::TAU).sin() * 0.5
            + (t * 440.0 * std::f32::consts::TAU).sin() * 0.25
            + (t * 880.0 * std::f32::consts::TAU).sin() * 0.12;
        samples.push(tone);
        samples.push(tone * 0.9);
    }
    AudioBuffer::new(48_000, 2, samples).expect("valid buffer")
}

fn encode_to_file(encoder: &mut dyn NafEncoder, audio: &AudioBuffer) -> Vec<u8> {
    let encoded = encoder.encode(audio).expect("encodes");
    write_naf(Cursor::new(Vec::new()), &encoded, &Metadata::new())
        .expect("writes")
        .into_inner()
}

fn bench_encode(c: &mut Criterion) {
    let audio = test_signal();
    let mut group = c.benchmark_group("encode_1s_stereo_48k");
    group.sample_size(30);

    group.bench_function("pcm-passthrough", |b| {
        let mut encoder = PassthroughEncoder::new();
        b.iter(|| black_box(encoder.encode(black_box(&audio)).expect("encodes")));
    });
    group.bench_function("dummy-latent", |b| {
        let mut encoder = DummyLatentEncoder::new();
        b.iter(|| black_box(encoder.encode(black_box(&audio)).expect("encodes")));
    });
    group.finish();
}

fn bench_decode(c: &mut Criterion) {
    let audio = test_signal();
    let passthrough_file = encode_to_file(&mut PassthroughEncoder::new(), &audio);
    let dummy_file = encode_to_file(&mut DummyLatentEncoder::new(), &audio);

    let mut group = c.benchmark_group("decode_1s_stereo_48k");
    group.sample_size(30);

    group.bench_function("pcm-passthrough", |b| {
        b.iter(|| {
            let mut reader =
                NafReader::open(Cursor::new(passthrough_file.clone())).expect("opens");
            black_box(decode_all(&mut reader).expect("decodes"))
        });
    });
    group.bench_function("dummy-latent", |b| {
        b.iter(|| {
            let mut reader = NafReader::open(Cursor::new(dummy_file.clone())).expect("opens");
            black_box(decode_all(&mut reader).expect("decodes"))
        });
    });
    group.finish();
}

criterion_group!(benches, bench_encode, bench_decode);
criterion_main!(benches);

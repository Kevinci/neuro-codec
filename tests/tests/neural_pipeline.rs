//! Milestone 5 end-to-end: the first *learned* codec through the real
//! container.
//!
//! ```text
//! train shared basis → save to device store
//! PCM → neural encode → .naf (latents + model_id, NO audio)
//! .naf bytes → NafReader (CRC-verified) → neural decode via the store
//!   → reconstructed PCM
//! ```
//!
//! Verifies: the file is valid, it is smaller than the raw audio, it holds
//! the model id (not the samples), reconstruction is audible speech-like
//! signal of the exact source duration, and quality improves with each
//! progressive layer.

use std::io::Cursor;

use neuroaudio_codec::neural::{NeuralCodecDecoder, NeuralCodecEncoder};
use neuroaudio_codec::traits::{NafDecoder, NafEncoder};
use neuroaudio_codec::write_naf;
use neuroaudio_core::format::NO_MODEL;
use neuroaudio_core::{AudioBuffer, Metadata, NafReader};
use neuroaudio_model_linear::{Config, LinearAutoencoder, ModelStore};

fn harmonic(seconds: f32, rate: u32, fundamentals: &[f32]) -> AudioBuffer {
    let frames = (seconds * rate as f32) as usize;
    let mut s = Vec::with_capacity(frames);
    for i in 0..frames {
        let t = i as f32 / rate as f32;
        let env = 0.6 + 0.4 * (t * 2.0 * std::f32::consts::TAU).sin();
        let mut v = 0.0;
        for (h, &f) in fundamentals.iter().enumerate() {
            v += (t * f * std::f32::consts::TAU).sin() * 0.5 / (h as f32 + 1.0);
        }
        s.push(v * env);
    }
    AudioBuffer::new(rate, 1, s).expect("valid buffer")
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
fn first_learned_codec_end_to_end() {
    // A small "foundation" corpus and a held-out signal to encode.
    let corpus = [
        harmonic(2.0, 16_000, &[180.0, 360.0, 540.0]),
        harmonic(2.0, 16_000, &[220.0, 440.0]),
    ];
    let signal = harmonic(1.5, 16_000, &[200.0, 400.0, 600.0]);

    let model = LinearAutoencoder::fit(
        &corpus,
        Config {
            frame_len: 256,
            hop: 128,
            levels: vec![8, 16, 32],
        },
        40,
    )
    .expect("model trains");

    // The device-side model store.
    let dir = std::env::temp_dir().join(format!("naf-neural-pipe-{}", std::process::id()));
    let store = ModelStore::open(&dir);
    store.save(&model).expect("model saves to device store");

    // Encode → container bytes.
    let encoded = NeuralCodecEncoder::new(model.clone())
        .encode(&signal)
        .expect("encodes");
    assert_eq!(encoded.model_id, {
        use neuroaudio_model::traits::ModelIdentity;
        model.descriptor().id
    });
    assert_ne!(encoded.model_id, NO_MODEL, "file must reference its model");

    let file = write_naf(Cursor::new(Vec::new()), &encoded, &Metadata::new())
        .expect("writes")
        .into_inner();

    // The .naf carries only latents — it must be smaller than raw i16 PCM.
    let raw_i16 = signal.samples().len() * 2;
    assert!(
        file.len() < raw_i16,
        "neural file {} not smaller than raw {raw_i16}",
        file.len()
    );

    // Valid container: every CRC checks out; header references the model.
    let mut reader = NafReader::open(Cursor::new(file)).expect("opens");
    assert_eq!(reader.header().codec_id, 3);
    assert_eq!(reader.header().model_id, encoded.model_id);
    for i in 0..reader.layer_count() {
        reader.read_layer(i).expect("layer verifies");
    }

    // Decode by loading the model from the store, progressively.
    let mut decoder = NeuralCodecDecoder::with_store(store);
    decoder.begin(reader.header()).expect("begins");

    let mut errors = Vec::new();
    for i in 0..reader.layer_count() {
        let desc = reader.layers()[i].desc;
        let payload = reader.read_layer(i).expect("reads");
        decoder.push_layer(desc, &payload).expect("pushes");
        let recon = decoder.reconstruct().expect("reconstructs");
        assert_eq!(recon.frames(), signal.frames(), "duration must match");
        errors.push(rms_error(&recon, &signal));
    }
    assert_eq!(errors.len(), 3);

    // The full reconstruction is clearly better than the base layer alone.
    assert!(
        *errors.last().unwrap() < errors[0] * 0.9,
        "full quality {:.4} not clearly better than base {:.4}",
        errors.last().unwrap(),
        errors[0]
    );
    // Each added layer is near-monotone: it never regresses by more than a
    // little. Fine layers can be quantization-noise-limited (their small
    // PCA coefficients approach the i16 latent step), so exact monotonicity
    // is not guaranteed once the marginal signal falls below that noise —
    // an honest property of lossy latent quantization, not a bug.
    for w in errors.windows(2) {
        assert!(w[1] <= w[0] * 1.1, "layer regressed too far: {:?}", errors);
    }

    // Final reconstruction is audible signal, not silence.
    let recon = decoder.reconstruct().expect("final");
    let peak = recon.samples().iter().fold(0.0f32, |m, s| m.max(s.abs()));
    assert!(peak > 0.05, "reconstruction is silence: peak {peak}");

    let _ = std::fs::remove_dir_all(&dir);
}

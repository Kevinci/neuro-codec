//! Per-layer quality/size report for the `dummy-latent` codec: how many
//! bytes buy how much fidelity, layer by layer.
//!
//! Run with: `cargo run -p neuroaudio-codec --example quality`

use neuroaudio_codec::dummy_latent::DummyLatentEncoder;
use neuroaudio_codec::registry::create_decoder;
use neuroaudio_codec::NafEncoder;
use neuroaudio_core::AudioBuffer;

fn music_like(seconds: f32, sample_rate: u32) -> AudioBuffer {
    let frames = (seconds * sample_rate as f32) as usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f32 / sample_rate as f32;
        let vibrato = 1.0 + 0.002 * (t * 5.0 * std::f32::consts::TAU).sin();
        let env = 0.6 + 0.4 * (t * 1.5 * std::f32::consts::TAU).sin();
        let tone = (t * 220.0 * vibrato * std::f32::consts::TAU).sin() * 0.5
            + (t * 440.0 * std::f32::consts::TAU).sin() * 0.25
            + (t * 880.0 * std::f32::consts::TAU).sin() * 0.12
            + (t * 1760.0 * std::f32::consts::TAU).sin() * 0.06;
        samples.push(tone * env);
        samples.push(tone * env * 0.85);
    }
    AudioBuffer::new(sample_rate, 2, samples).expect("valid buffer")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let audio = music_like(3.0, 48_000);
    let raw_f32 = audio.samples().len() * 4;
    let raw_i16 = audio.samples().len() * 2;

    let encoded = DummyLatentEncoder::new().encode(&audio)?;
    let mut header = encoded.to_header();
    header.layer_count = encoded.layers.len() as u16;

    let mut decoder = create_decoder(encoded.codec_id).expect("codec registered");
    decoder.begin(&header)?;

    println!(
        "signal: {:.1}s stereo @ {} Hz — raw f32 {} KiB, raw i16 {} KiB\n",
        audio.duration_secs(),
        audio.sample_rate(),
        raw_f32 / 1024,
        raw_i16 / 1024
    );
    println!("layer  factor      bytes  cum bytes  % of i16    RMS error   PSNR (dB)");

    let mut cumulative = 0usize;
    for layer in &encoded.layers {
        decoder.push_layer(layer.desc, &layer.payload)?;
        cumulative += layer.payload.len();

        let recon = decoder.reconstruct()?;
        let mse: f64 = recon
            .samples()
            .iter()
            .zip(audio.samples())
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / audio.samples().len() as f64;
        let rms = mse.sqrt();
        let psnr = -10.0 * mse.log10(); // reference amplitude 1.0

        println!(
            "  #{}     {:>3}×  {:>9}  {:>9}     {:>5.1}%  {:>10.3e}      {:>6.2}",
            layer.desc.id,
            layer.desc.flags,
            layer.payload.len(),
            cumulative,
            100.0 * cumulative as f64 / raw_i16 as f64,
            rms,
            psnr
        );
    }

    println!("\nbase layer alone: instant playback at 1/{} of the i16 stream", raw_i16 / encoded.layers[0].payload.len());
    Ok(())
}

//! Progressive decoding demo: encode a tone, then decode it layer by layer,
//! printing how reconstruction quality improves as each layer "arrives".
//!
//! Run with: `cargo run -p neuroaudio-codec --example progressive`

use std::io::Cursor;

use neuroaudio_codec::passthrough::PassthroughEncoder;
use neuroaudio_codec::registry::create_decoder;
use neuroaudio_codec::{NafEncoder, write_naf};
use neuroaudio_core::{AudioBuffer, Metadata, NafReader};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Some "music".
    let samples: Vec<f32> = (0..48_000)
        .map(|i| {
            let t = i as f32 / 48_000.0;
            (t * 440.0 * std::f32::consts::TAU).sin() * 0.6
        })
        .collect();
    let original = AudioBuffer::new(48_000, 1, samples)?;

    // 2. Encode to progressive layers and write a .naf container in memory.
    let encoded = PassthroughEncoder::new().encode(&original)?;
    let file = write_naf(Cursor::new(Vec::new()), &encoded, &Metadata::new())?.into_inner();
    println!("container: {} bytes, {} layers\n", file.len(), encoded.layers.len());

    // 3. Decode progressively, as a streaming client would.
    let mut reader = NafReader::open(Cursor::new(file))?;
    let header = reader.header().clone();
    let mut decoder = create_decoder(header.codec_id).expect("codec is registered");
    decoder.begin(&header)?;

    for index in 0..reader.layer_count() {
        let desc = reader.layers()[index].desc;
        let payload = reader.read_layer(index)?;
        decoder.push_layer(desc, &payload)?;

        let reconstruction = decoder.reconstruct()?;
        let max_err = reconstruction
            .samples()
            .iter()
            .zip(original.samples())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "after layer {index} ({:?}, {} bytes): playable={}, max error={max_err:.9}",
            desc.kind,
            payload.len(),
            reconstruction.frames() == original.frames(),
        );
    }

    Ok(())
}

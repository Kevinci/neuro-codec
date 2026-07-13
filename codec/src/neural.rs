//! `neural-linear` — the first neural codec (id 3): it bridges a learned
//! model's progressive latents to `.naf` layers.
//!
//! **Purpose:** this is where the vision becomes a real file. The encoder
//! runs a [`LinearAutoencoder`] to turn PCM into one latent per progressive
//! level and serializes each latent into a layer payload (via the shared
//! latent wire format). The resulting `.naf` holds **only** latent
//! coefficients and the model's `model_id` — not the audio. The decoder
//! resolves the model from the on-device [`ModelStore`] by that id and
//! reconstructs.
//!
//! ```text
//!   PCM ─ model.encode ─→ [Latent₀ (base), Latent₁, …]
//!            └ each Latent ─ wire-serialize ─→ one .naf layer
//!   .naf (latents + model_id)  +  device model store ─ model.decode ─→ PCM
//! ```
//!
//! **Design notes:**
//!
//! * The codec is model-agnostic in spirit but currently wired to the
//!   linear model (the only one that exists). When Candle/ONNX models
//!   arrive, this dispatches on the model kind behind the same flow.
//! * Layer *n* carries level *n*'s latent; storage order = level order, so
//!   a decoder that receives a prefix of layers reconstructs at the
//!   corresponding quality — the progressive contract, end to end.
//! * Latents are quantized to `i16` block-scaled on the wire (half the size
//!   of `f32`); tighter latent entropy coding is a later compression lever.
//!
//! **Limitations:** the decoder needs the model present in the device store
//! (a file that says "decode me with model X" cannot play without model X —
//! by design). Encoding requires an explicitly supplied trained model.

use neuroaudio_core::format::{LayerDesc, LayerKind, NafHeader, SampleFormat};
use neuroaudio_core::AudioBuffer;
use neuroaudio_model::latent::{Latent, StreamInfo};
use neuroaudio_model::traits::{ModelIdentity, NeuralDecoder, NeuralEncoder};
use neuroaudio_model::wire::Quantization;
use neuroaudio_model::ModelError;
use neuroaudio_model_linear::{LinearAutoencoder, ModelStore};

use crate::error::CodecError;
use crate::traits::{EncodedAudio, EncodedLayer, NafDecoder, NafEncoder};

/// Registered codec id of `neural-linear`.
pub const CODEC_ID: u32 = 3;

/// Layer-encoding version written by this implementation.
pub const CODEC_VERSION: u16 = 1;

/// Human-readable codec name.
pub const NAME: &str = "neural-linear";

/// On-wire latent quantization (half the size of raw `f32`).
const QUANTIZATION: Quantization = Quantization::I16BlockScaled;

fn model_err(e: ModelError) -> CodecError {
    CodecError::Model(e.to_string())
}

/// Encoder that turns PCM into neural latent layers using a trained model.
pub struct NeuralCodecEncoder {
    model: LinearAutoencoder,
}

impl NeuralCodecEncoder {
    /// Create an encoder driven by `model`.
    pub fn new(model: LinearAutoencoder) -> Self {
        NeuralCodecEncoder { model }
    }

    /// The model this encoder uses (e.g. to store it or read its id).
    pub fn model(&self) -> &LinearAutoencoder {
        &self.model
    }
}

impl NafEncoder for NeuralCodecEncoder {
    fn encode(&mut self, audio: &AudioBuffer) -> Result<EncodedAudio, CodecError> {
        let latents = self.model.encode(audio).map_err(model_err)?;
        let mut layers = Vec::with_capacity(latents.len());
        for (index, latent) in latents.iter().enumerate() {
            let payload = latent.to_bytes(QUANTIZATION).map_err(model_err)?;
            layers.push(EncodedLayer {
                desc: LayerDesc {
                    id: index as u16,
                    kind: if index == 0 {
                        LayerKind::Base
                    } else {
                        LayerKind::Enhancement
                    },
                    flags: 0,
                },
                payload,
            });
        }

        Ok(EncodedAudio {
            codec_id: CODEC_ID,
            codec_version: CODEC_VERSION,
            sample_rate: audio.sample_rate(),
            channels: audio.channels(),
            sample_format: SampleFormat::F32,
            duration_frames: audio.frames(),
            model_id: self.model.descriptor().id,
            layers,
        })
    }
}

/// Progressive decoder for the `neural-linear` codec.
///
/// Loads the model referenced by the file header from the on-device model
/// store, then reconstructs from the latent layers as they arrive.
pub struct NeuralCodecDecoder {
    store: ModelStore,
    model: Option<LinearAutoencoder>,
    stream: Option<StreamInfo>,
    latents: Vec<Latent>,
}

impl NeuralCodecDecoder {
    /// Create a decoder that resolves models from the default on-device
    /// store (see [`ModelStore::default_location`]).
    pub fn new() -> Self {
        Self::with_store(ModelStore::default_location())
    }

    /// Create a decoder that resolves models from an explicit store.
    pub fn with_store(store: ModelStore) -> Self {
        NeuralCodecDecoder {
            store,
            model: None,
            stream: None,
            latents: Vec::new(),
        }
    }
}

impl Default for NeuralCodecDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl NafDecoder for NeuralCodecDecoder {
    fn begin(&mut self, header: &NafHeader) -> Result<(), CodecError> {
        if header.codec_id != CODEC_ID {
            return Err(CodecError::UnsupportedCodec(header.codec_id));
        }
        if header.codec_version > CODEC_VERSION {
            return Err(CodecError::UnsupportedCodecVersion {
                codec_id: CODEC_ID,
                found: header.codec_version,
            });
        }
        let model = self.store.load(&header.model_id).map_err(model_err)?;
        self.stream = Some(StreamInfo {
            sample_rate: header.sample_rate,
            channels: header.channels,
            frames: header.duration_frames,
        });
        self.model = Some(model);
        self.latents.clear();
        Ok(())
    }

    fn push_layer(&mut self, desc: LayerDesc, payload: &[u8]) -> Result<(), CodecError> {
        if self.model.is_none() {
            return Err(CodecError::NotStarted);
        }
        match desc.kind {
            LayerKind::Base | LayerKind::Enhancement => {
                let latent = Latent::from_bytes(payload).map_err(model_err)?;
                self.latents.push(latent);
            }
            // Forward compatibility: unknown kinds are ignored.
            LayerKind::Other(_) => {}
        }
        Ok(())
    }

    fn reconstruct(&mut self) -> Result<AudioBuffer, CodecError> {
        let model = self.model.as_ref().ok_or(CodecError::NotStarted)?;
        let stream = self.stream.ok_or(CodecError::NotStarted)?;
        if self.latents.is_empty() {
            return Err(CodecError::MissingBaseLayer);
        }
        model.decode(&self.latents, &stream).map_err(model_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaudio_model_linear::Config;

    fn phrase_like() -> AudioBuffer {
        let mut s = Vec::with_capacity(4000);
        for i in 0..4000 {
            let t = i as f32 / 16_000.0;
            s.push((t * 180.0 * std::f32::consts::TAU).sin() * 0.5
                + (t * 470.0 * std::f32::consts::TAU).sin() * 0.25);
        }
        AudioBuffer::new(16_000, 1, s).expect("valid buffer")
    }

    fn trained_model() -> LinearAutoencoder {
        LinearAutoencoder::fit(
            &[phrase_like()],
            Config {
                frame_len: 128,
                hop: 64,
                levels: vec![4, 8, 16],
            },
            40,
        )
        .expect("trains")
    }

    #[test]
    fn encode_then_decode_via_store_reconstructs() {
        let model = trained_model();
        let audio = phrase_like();

        // Encode with an explicit model.
        let encoded = NeuralCodecEncoder::new(model.clone())
            .encode(&audio)
            .expect("encodes");
        assert_eq!(encoded.codec_id, CODEC_ID);
        assert_eq!(encoded.model_id, model.descriptor().id);
        assert_eq!(encoded.layers.len(), 3);

        // Put the model in a temp store the decoder will read from.
        let dir = std::env::temp_dir().join(format!("naf-neural-test-{}", std::process::id()));
        let store = ModelStore::open(&dir);
        store.save(&model).expect("saves");

        let mut header = encoded.to_header();
        header.layer_count = encoded.layers.len() as u16;

        let mut decoder = NeuralCodecDecoder::with_store(store);
        decoder.begin(&header).expect("begins");
        for layer in &encoded.layers {
            decoder.push_layer(layer.desc, &layer.payload).expect("pushes");
        }
        let recon = decoder.reconstruct().expect("reconstructs");
        assert_eq!(recon.frames(), audio.frames());
        let peak = recon.samples().iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!(peak > 0.05, "reconstruction is silence: peak {peak}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_model_fails_cleanly() {
        let model = trained_model();
        let audio = phrase_like();
        let encoded = NeuralCodecEncoder::new(model).encode(&audio).expect("encodes");
        let mut header = encoded.to_header();
        header.layer_count = encoded.layers.len() as u16;

        // Empty store → begin must fail with a model error, not a panic.
        let store = ModelStore::open(std::env::temp_dir().join("naf-neural-empty"));
        let mut decoder = NeuralCodecDecoder::with_store(store);
        assert!(matches!(decoder.begin(&header), Err(CodecError::Model(_))));
    }
}

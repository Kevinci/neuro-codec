//! `neural-mlp` — the deep neural codec (id 4): bridges a trained
//! [`MlpAutoencoder`]'s progressive latents to `.naf` layers.
//!
//! Structurally identical to [`crate::neural`] (the linear neural codec)
//! but driven by the nonlinear MLP model. It resolves the model from the
//! generic on-device byte store ([`neuroaudio_model::ModelStore`]) by the
//! file's `model_id`. See `docs/architecture.md` decision D16.

use neuroaudio_core::format::{LayerDesc, LayerKind, NafHeader, SampleFormat};
use neuroaudio_core::AudioBuffer;
use neuroaudio_model::latent::{Latent, StreamInfo};
use neuroaudio_model::traits::{ModelIdentity, NeuralDecoder, NeuralEncoder};
use neuroaudio_model::wire::Quantization;
use neuroaudio_model::{ModelError, ModelStore};
use neuroaudio_model_mlp::MlpAutoencoder;

use crate::error::CodecError;
use crate::traits::{EncodedAudio, EncodedLayer, NafDecoder, NafEncoder};

/// Registered codec id of `neural-mlp`.
pub const CODEC_ID: u32 = 4;
/// Layer-encoding version.
pub const CODEC_VERSION: u16 = 1;
/// Human-readable codec name.
pub const NAME: &str = "neural-mlp";

const QUANTIZATION: Quantization = Quantization::I16BlockScaled;

fn model_err(e: ModelError) -> CodecError {
    CodecError::Model(e.to_string())
}

/// Encoder driven by a trained MLP model.
pub struct NeuralMlpEncoder {
    model: MlpAutoencoder,
}

impl NeuralMlpEncoder {
    /// Create an encoder using `model`.
    pub fn new(model: MlpAutoencoder) -> Self {
        NeuralMlpEncoder { model }
    }

    /// The model this encoder uses.
    pub fn model(&self) -> &MlpAutoencoder {
        &self.model
    }
}

impl NafEncoder for NeuralMlpEncoder {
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

/// Progressive decoder for the `neural-mlp` codec.
pub struct NeuralMlpDecoder {
    store: ModelStore,
    model: Option<MlpAutoencoder>,
    stream: Option<StreamInfo>,
    latents: Vec<Latent>,
}

impl NeuralMlpDecoder {
    /// Resolve models from the default on-device store.
    pub fn new() -> Self {
        Self::with_store(ModelStore::default_location())
    }

    /// Resolve models from an explicit store.
    pub fn with_store(store: ModelStore) -> Self {
        NeuralMlpDecoder {
            store,
            model: None,
            stream: None,
            latents: Vec::new(),
        }
    }
}

impl Default for NeuralMlpDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl NafDecoder for NeuralMlpDecoder {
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
        let bytes = self
            .store
            .load(&header.model_id)
            .map_err(|e| CodecError::Model(format!("cannot load model: {e}")))?;
        let model = MlpAutoencoder::from_bytes(&bytes).map_err(model_err)?;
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
    use neuroaudio_model_mlp::Config;

    fn phrase_like() -> AudioBuffer {
        let s: Vec<f32> = (0..4000)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                (t * 160.0 * std::f32::consts::TAU).sin() * 0.4
                    + (t * 420.0 * std::f32::consts::TAU).sin() * 0.2
            })
            .collect();
        AudioBuffer::new(16_000, 1, s).expect("valid buffer")
    }

    #[test]
    fn encode_store_decode_reconstructs() {
        let audio = phrase_like();
        let model = MlpAutoencoder::fit(
            std::slice::from_ref(&audio),
            Config { frame_len: 128, hop: 64, hidden: vec![64], levels: vec![4, 8, 16] },
            200,
            0.01,
            1,
        )
        .expect("trains");

        let encoded = NeuralMlpEncoder::new(model.clone()).encode(&audio).expect("encodes");
        assert_eq!(encoded.codec_id, CODEC_ID);
        assert_eq!(encoded.model_id, model.descriptor().id);

        let dir = std::env::temp_dir().join(format!("naf-mlp-codec-{}", std::process::id()));
        let store = ModelStore::open(&dir);
        store.save(&model.descriptor().id, &model.to_bytes()).expect("saves");

        let mut header = encoded.to_header();
        header.layer_count = encoded.layers.len() as u16;

        let mut dec = NeuralMlpDecoder::with_store(store);
        dec.begin(&header).expect("begins");
        for layer in &encoded.layers {
            dec.push_layer(layer.desc, &layer.payload).expect("pushes");
        }
        let recon = dec.reconstruct().expect("reconstructs");
        assert_eq!(recon.frames(), audio.frames());
        let peak = recon.samples().iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!(peak > 0.02, "silence: peak {peak}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

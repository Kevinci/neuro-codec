//! [`DecimationAutoencoder`] — the reference implementation of the
//! autoencoder interface. DSP pretending to be a neural network.
//!
//! **Purpose:** prove that [`NeuralEncoder`]/[`NeuralDecoder`] can express
//! a real progressive scheme end to end (Milestone 3 is "architecture
//! only"), serve as the template every real backend adapter copies, and
//! give tests a fast, deterministic model.
//!
//! **Scheme:** level *n* is the signal mean-pooled by that level's
//! decimation factor — the same "latent" the Milestone 2 codec used.
//! Levels are *independent resolutions*, not additive residuals: decoding
//! simply interpolates the finest level provided. That is intentionally
//! simpler than `dummy-latent`'s pyramid — how levels combine is a
//! model-internal choice, and the interface must not force one (a learned
//! model will combine levels inside the network anyway).
//!
//! **Limitations:** nothing is learned; latents are as big as decimated
//! audio. Both are the point — this is scaffolding with the exact shape
//! of the real thing.

use neuroaudio_core::AudioBuffer;

use crate::error::ModelError;
use crate::identity::{ModelDescriptor, derive_model_id};
use crate::latent::{Latent, StreamInfo};
use crate::traits::{ModelIdentity, NeuralDecoder, NeuralEncoder};

/// Name of the reference model.
pub const NAME: &str = "decimation-autoencoder";

/// Version of the reference model.
pub const VERSION: u32 = 1;

/// The reference autoencoder: mean-pool per level on encode, linear
/// interpolation of the finest provided level on decode.
#[derive(Debug, Clone)]
pub struct DecimationAutoencoder {
    descriptor: ModelDescriptor,
    levels: Vec<u8>,
}

impl DecimationAutoencoder {
    /// Create a model with the given per-level decimation factors
    /// (strictly decreasing, each in `1..=255`; e.g. `[16, 4, 1]`).
    ///
    /// The level configuration *is* this model's "weights", so it is
    /// hashed into the model id: two instances with different levels are
    /// different models.
    pub fn new(levels: &[u8]) -> Result<Self, ModelError> {
        if levels.is_empty() {
            return Err(ModelError::InvalidConfig(
                "level scheme must not be empty".into(),
            ));
        }
        if levels.contains(&0) {
            return Err(ModelError::InvalidConfig(
                "decimation factors must be at least 1".into(),
            ));
        }
        if levels.windows(2).any(|w| w[1] >= w[0]) {
            return Err(ModelError::InvalidConfig(
                "decimation factors must be strictly decreasing".into(),
            ));
        }
        Ok(DecimationAutoencoder {
            descriptor: ModelDescriptor {
                id: derive_model_id(NAME, VERSION, levels),
                name: NAME.to_owned(),
                version: VERSION,
            },
            levels: levels.to_vec(),
        })
    }

    /// The latent shape this model produces at `level` for a stream:
    /// `[ceil(frames / factor), channels]`.
    pub fn latent_shape(&self, level: usize, stream: &StreamInfo) -> Option<Vec<usize>> {
        let factor = *self.levels.get(level)? as u64;
        Some(vec![
            usize::try_from(stream.frames.div_ceil(factor)).ok()?,
            stream.channels as usize,
        ])
    }
}

/// Mean-pool interleaved samples down to a coarser time grid.
fn decimate(samples: &[f32], channels: usize, factor: usize) -> Vec<f32> {
    let frames = samples.len() / channels;
    let latent_frames = frames.div_ceil(factor);
    let mut out = vec![0.0f32; latent_frames * channels];
    for j in 0..latent_frames {
        let start = j * factor;
        let end = ((j + 1) * factor).min(frames);
        let block_len = (end - start) as f32;
        for c in 0..channels {
            let mut sum = 0.0f32;
            for i in start..end {
                sum += samples[i * channels + c];
            }
            out[j * channels + c] = sum / block_len;
        }
    }
    out
}

/// Linearly interpolate a coarse grid back to `out_frames` frames (grid
/// point `j` sits at the center of its pooled block; edges extrapolate as
/// constants; factor 1 is the identity).
fn upsample(latent: &[f32], channels: usize, factor: usize, out_frames: usize) -> Vec<f32> {
    let latent_frames = latent.len() / channels;
    let mut out = vec![0.0f32; out_frames * channels];
    if latent_frames == 0 {
        return out;
    }
    let center0 = (factor - 1) as f32 / 2.0;
    for i in 0..out_frames {
        let rel = (i as f32 - center0) / factor as f32;
        let (j0, weight) = if rel <= 0.0 {
            (0, 0.0)
        } else {
            let j = rel.floor() as usize;
            if j >= latent_frames - 1 {
                (latent_frames - 1, 0.0)
            } else {
                (j, rel - j as f32)
            }
        };
        let j1 = (j0 + 1).min(latent_frames - 1);
        for c in 0..channels {
            let a = latent[j0 * channels + c];
            let b = latent[j1 * channels + c];
            out[i * channels + c] = a + (b - a) * weight;
        }
    }
    out
}

impl ModelIdentity for DecimationAutoencoder {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

impl NeuralEncoder for DecimationAutoencoder {
    fn levels(&self) -> usize {
        self.levels.len()
    }

    fn encode(&self, audio: &AudioBuffer) -> Result<Vec<Latent>, ModelError> {
        let channels = audio.channels() as usize;
        self.levels
            .iter()
            .map(|&factor| {
                let data = decimate(audio.samples(), channels, factor as usize);
                let latent_frames = data.len() / channels;
                Latent::new(vec![latent_frames, channels], data)
            })
            .collect()
    }
}

impl NeuralDecoder for DecimationAutoencoder {
    fn decode(&self, latents: &[Latent], stream: &StreamInfo) -> Result<AudioBuffer, ModelError> {
        if latents.is_empty() {
            return Err(ModelError::Unsupported(
                "decode requires at least the base latent".into(),
            ));
        }
        if latents.len() > self.levels.len() {
            return Err(ModelError::Unsupported(format!(
                "got {} latents but this model has only {} levels",
                latents.len(),
                self.levels.len()
            )));
        }
        for (level, latent) in latents.iter().enumerate() {
            latent.validate()?;
            let expected = self
                .latent_shape(level, stream)
                .ok_or_else(|| ModelError::InvalidConfig("stream too large".into()))?;
            if latent.shape != expected {
                return Err(ModelError::UnexpectedShape {
                    expected,
                    actual: latent.shape.clone(),
                });
            }
        }

        let finest_level = latents.len() - 1;
        let factor = self.levels[finest_level] as usize;
        let frames = usize::try_from(stream.frames)
            .map_err(|_| ModelError::InvalidConfig("stream too large".into()))?;
        let samples = upsample(
            &latents[finest_level].data,
            stream.channels as usize,
            factor,
            frames,
        );
        AudioBuffer::new(stream.sample_rate, stream.channels, samples)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::Quantization;

    fn music_like(frames: usize, channels: u16) -> AudioBuffer {
        let mut samples = Vec::with_capacity(frames * channels as usize);
        for i in 0..frames {
            let t = i as f32 / 44_100.0;
            let tone = (t * 220.0 * std::f32::consts::TAU).sin() * 0.5
                + (t * 553.0 * std::f32::consts::TAU).sin() * 0.3;
            for c in 0..channels {
                samples.push(tone * (1.0 - 0.1 * f32::from(c)));
            }
        }
        AudioBuffer::new(44_100, channels, samples).expect("valid buffer")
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
    fn config_is_validated_and_hashed_into_identity() {
        assert!(DecimationAutoencoder::new(&[]).is_err());
        assert!(DecimationAutoencoder::new(&[4, 16]).is_err());
        assert!(DecimationAutoencoder::new(&[16, 0]).is_err());

        let a = DecimationAutoencoder::new(&[16, 4, 1]).expect("valid config");
        let b = DecimationAutoencoder::new(&[8, 2]).expect("valid config");
        assert_ne!(a.descriptor().id, b.descriptor().id);
        assert_ne!(a.descriptor().id, [0u8; 16]);
    }

    #[test]
    fn any_prefix_decodes_and_quality_improves() {
        let audio = music_like(8192, 2);
        let model = DecimationAutoencoder::new(&[16, 4, 1]).expect("valid config");
        let stream = StreamInfo::of(&audio);

        let latents = model.encode(&audio).expect("encodes");
        assert_eq!(latents.len(), model.levels());

        let mut previous = f64::INFINITY;
        for prefix in 1..=latents.len() {
            let decoded = model
                .decode(&latents[..prefix], &stream)
                .expect("every non-empty prefix decodes");
            assert_eq!(decoded.frames(), audio.frames());
            let rms = rms_error(&decoded, &audio);
            assert!(rms < previous, "prefix {prefix}: {rms} !< {previous}");
            previous = rms;
        }
        // The finest level has factor 1 (identity): exact reconstruction.
        assert!(previous < 1e-9, "final rms {previous}");
    }

    #[test]
    fn decode_rejects_bad_inputs() {
        let audio = music_like(1024, 1);
        let model = DecimationAutoencoder::new(&[16, 4]).expect("valid config");
        let stream = StreamInfo::of(&audio);
        let latents = model.encode(&audio).expect("encodes");

        assert!(matches!(
            model.decode(&[], &stream),
            Err(ModelError::Unsupported(_))
        ));

        // Wrong-level latent (enhancement passed as base).
        assert!(matches!(
            model.decode(&latents[1..2], &stream),
            Err(ModelError::UnexpectedShape { .. })
        ));

        // More latents than the model has levels.
        let too_many = [latents.clone(), latents.clone()].concat();
        assert!(matches!(
            model.decode(&too_many, &stream),
            Err(ModelError::Unsupported(_))
        ));
    }

    #[test]
    fn survives_the_wire_format() {
        // encode → serialize (quantized) → parse → decode: the round trip
        // a real .naf pipeline will take.
        let audio = music_like(4096, 2);
        let model = DecimationAutoencoder::new(&[16, 4, 1]).expect("valid config");
        let stream = StreamInfo::of(&audio);

        let latents = model.encode(&audio).expect("encodes");
        let revived: Vec<Latent> = latents
            .iter()
            .map(|l| {
                let bytes = l
                    .to_bytes(Quantization::I16BlockScaled)
                    .expect("serializes");
                Latent::from_bytes(&bytes).expect("parses")
            })
            .collect();

        let decoded = model.decode(&revived, &stream).expect("decodes");
        let rms = rms_error(&decoded, &audio);
        assert!(rms < 1e-3, "rms {rms} after quantized wire roundtrip");
    }
}

//! The linear autoencoder: a learned, progressive, faithful reconstruction
//! model behind the standard [`NeuralEncoder`]/[`NeuralDecoder`] traits.

use neuroaudio_core::AudioBuffer;
use neuroaudio_model::identity::{derive_model_id, ModelDescriptor};
use neuroaudio_model::latent::{Latent, StreamInfo};
use neuroaudio_model::traits::{ModelIdentity, NeuralDecoder, NeuralEncoder};
use neuroaudio_model::ModelError;

use crate::frames::{analyze, frame_count, hann, synthesize};
use crate::pca;

/// Serialization magic for a stored model.
pub const MODEL_MAGIC: [u8; 8] = *b"NAFMDL01";

/// Default model name.
pub const NAME: &str = "linear-pca";

/// Default model version.
pub const VERSION: u32 = 1;

/// Configuration of a [`LinearAutoencoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// Analysis/synthesis frame length in samples.
    pub frame_len: usize,
    /// Hop between frames in samples (`frame_len / 2` gives 50 % overlap).
    pub hop: usize,
    /// Component counts per progressive level, base first. Their sum is the
    /// total latent dimensionality `k`.
    pub levels: Vec<usize>,
}

impl Config {
    /// A sensible default: 512-sample frames, 50 % overlap, four
    /// progressive levels totalling 120 components.
    pub fn default_speech() -> Self {
        Config {
            frame_len: 512,
            hop: 256,
            levels: vec![8, 16, 32, 64],
        }
    }

    /// Total latent dimensionality (sum of level sizes).
    pub fn total_components(&self) -> usize {
        self.levels.iter().sum()
    }

    fn validate(&self) -> Result<(), ModelError> {
        if self.frame_len == 0 || self.hop == 0 {
            return Err(ModelError::InvalidConfig(
                "frame_len and hop must be non-zero".into(),
            ));
        }
        if self.hop > self.frame_len {
            return Err(ModelError::InvalidConfig(
                "hop must not exceed frame_len".into(),
            ));
        }
        if self.levels.is_empty() || self.levels.contains(&0) {
            return Err(ModelError::InvalidConfig(
                "levels must be non-empty and all positive".into(),
            ));
        }
        if self.total_components() > self.frame_len {
            return Err(ModelError::InvalidConfig(
                "total components cannot exceed frame_len".into(),
            ));
        }
        Ok(())
    }
}

/// A learned linear (PCA) autoencoder.
///
/// The "weights" are a mean frame and an ordered set of principal
/// components — the shared basis that lives on the device. Encoding a
/// signal yields, per progressive level, the projection coefficients onto
/// a slice of that basis; decoding reconstructs by linear combination and
/// weighted overlap-add. Because the basis is ordered by captured
/// variance, a prefix of the levels already reconstructs the dominant
/// structure of the audio — progressive by construction.
#[derive(Debug, Clone)]
pub struct LinearAutoencoder {
    descriptor: ModelDescriptor,
    config: Config,
    /// Mean windowed frame, length `frame_len`.
    mean: Vec<f32>,
    /// Components, row-major `[k, frame_len]`.
    components: Vec<f32>,
    window: Vec<f32>,
}

impl LinearAutoencoder {
    /// Train a model on a corpus of audio (the "foundation" basis).
    ///
    /// All channels of all buffers contribute windowed frames to one shared
    /// basis. `power_iters` controls PCA accuracy (30 is ample).
    pub fn fit(
        corpus: &[AudioBuffer],
        config: Config,
        power_iters: usize,
    ) -> Result<Self, ModelError> {
        config.validate()?;
        let window = hann(config.frame_len);

        let mut frames: Vec<f32> = Vec::new();
        for audio in corpus {
            for ch in 0..audio.channels() as usize {
                let signal = deinterleave(audio, ch);
                frames.extend(analyze(&signal, config.frame_len, config.hop, &window));
            }
        }
        if frames.is_empty() {
            return Err(ModelError::InvalidConfig(
                "training corpus produced no frames".into(),
            ));
        }

        let k = config.total_components();
        let basis = pca::fit(&frames, config.frame_len, k, power_iters);
        Self::from_parts(config, basis.mean, basis.components, window)
    }

    fn from_parts(
        config: Config,
        mean: Vec<f32>,
        components: Vec<f32>,
        window: Vec<f32>,
    ) -> Result<Self, ModelError> {
        config.validate()?;
        let k = config.total_components();
        if mean.len() != config.frame_len || components.len() != k * config.frame_len {
            return Err(ModelError::InvalidConfig(
                "weight dimensions do not match the configuration".into(),
            ));
        }
        let id = derive_model_id(NAME, VERSION, &canonical_weight_bytes(&config, &mean, &components));
        Ok(LinearAutoencoder {
            descriptor: ModelDescriptor {
                id,
                name: NAME.to_owned(),
                version: VERSION,
            },
            config,
            mean,
            components,
            window,
        })
    }

    /// The model's configuration.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Project one channel signal onto every component: returns
    /// `(num_frames, coeffs[num_frames * k])`.
    fn project(&self, signal: &[f32]) -> (usize, Vec<f32>) {
        let n = self.config.frame_len;
        let k = self.config.total_components();
        let framed = analyze(signal, n, self.config.hop, &self.window);
        let nf = framed.len() / n;
        let mut coeffs = vec![0.0f32; nf * k];
        for f in 0..nf {
            let frame = &framed[f * n..(f + 1) * n];
            for c in 0..k {
                let comp = &self.components[c * n..(c + 1) * n];
                let mut acc = 0.0f32;
                for i in 0..n {
                    acc += (frame[i] - self.mean[i]) * comp[i];
                }
                coeffs[f * k + c] = acc;
            }
        }
        (nf, coeffs)
    }

    /// Serialize the whole model (magic + config + weights).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&MODEL_MAGIC);
        out.extend_from_slice(&(self.descriptor.name.len() as u16).to_le_bytes());
        out.extend_from_slice(self.descriptor.name.as_bytes());
        out.extend_from_slice(&self.descriptor.version.to_le_bytes());
        out.extend_from_slice(&canonical_weight_bytes(
            &self.config,
            &self.mean,
            &self.components,
        ));
        out
    }

    /// Parse a model serialized by [`to_bytes`](Self::to_bytes).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ModelError> {
        let mut pos = 0usize;
        let take = |pos: &mut usize, n: usize| -> Result<&[u8], ModelError> {
            let end = pos
                .checked_add(n)
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| ModelError::InvalidConfig("model file is truncated".into()))?;
            let s = &bytes[*pos..end];
            *pos = end;
            Ok(s)
        };
        let u16le = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
        let u32le = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);

        if take(&mut pos, 8)? != MODEL_MAGIC {
            return Err(ModelError::InvalidConfig("not a NeuroAudio model file".into()));
        }
        let name_len = u16le(take(&mut pos, 2)?) as usize;
        let name = std::str::from_utf8(take(&mut pos, name_len)?)
            .map_err(|_| ModelError::InvalidConfig("model name is not UTF-8".into()))?
            .to_owned();
        let version = u32le(take(&mut pos, 4)?);

        let frame_len = u32le(take(&mut pos, 4)?) as usize;
        let hop = u32le(take(&mut pos, 4)?) as usize;
        let num_levels = u32le(take(&mut pos, 4)?) as usize;
        let mut levels = Vec::with_capacity(num_levels);
        for _ in 0..num_levels {
            levels.push(u32le(take(&mut pos, 4)?) as usize);
        }
        let config = Config {
            frame_len,
            hop,
            levels,
        };
        config.validate()?;
        let k = config.total_components();

        let mut mean = vec![0.0f32; frame_len];
        for m in &mut mean {
            *m = f32::from_le_bytes(take(&mut pos, 4)?.try_into().expect("len 4"));
        }
        let mut components = vec![0.0f32; k * frame_len];
        for c in &mut components {
            *c = f32::from_le_bytes(take(&mut pos, 4)?.try_into().expect("len 4"));
        }

        let window = hann(frame_len);
        let mut model = Self::from_parts(config, mean, components, window)?;
        // Preserve the file's declared name/version for the identity.
        model.descriptor.name = name;
        model.descriptor.version = version;
        model.descriptor.id = derive_model_id(
            &model.descriptor.name,
            model.descriptor.version,
            &canonical_weight_bytes(&model.config, &model.mean, &model.components),
        );
        Ok(model)
    }
}

fn canonical_weight_bytes(config: &Config, mean: &[f32], components: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(config.frame_len as u32).to_le_bytes());
    out.extend_from_slice(&(config.hop as u32).to_le_bytes());
    out.extend_from_slice(&(config.levels.len() as u32).to_le_bytes());
    for &l in &config.levels {
        out.extend_from_slice(&(l as u32).to_le_bytes());
    }
    for &m in mean {
        out.extend_from_slice(&m.to_le_bytes());
    }
    for &c in components {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out
}

fn deinterleave(audio: &AudioBuffer, channel: usize) -> Vec<f32> {
    let c = audio.channels() as usize;
    audio.samples().iter().skip(channel).step_by(c).copied().collect()
}

impl ModelIdentity for LinearAutoencoder {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

impl NeuralEncoder for LinearAutoencoder {
    fn levels(&self) -> usize {
        self.config.levels.len()
    }

    fn encode(&self, audio: &AudioBuffer) -> Result<Vec<Latent>, ModelError> {
        let channels = audio.channels() as usize;
        let k = self.config.total_components();

        // Project every channel once, then slice the coefficient spectrum
        // into progressive levels.
        let mut per_channel = Vec::with_capacity(channels);
        let mut num_frames = 0;
        for ch in 0..channels {
            let (nf, coeffs) = self.project(&deinterleave(audio, ch));
            num_frames = nf;
            per_channel.push(coeffs);
        }

        let mut latents = Vec::with_capacity(self.config.levels.len());
        let mut offset = 0usize;
        for &level_k in &self.config.levels {
            let mut data = Vec::with_capacity(channels * num_frames * level_k);
            for coeffs in &per_channel {
                for f in 0..num_frames {
                    let base = f * k + offset;
                    data.extend_from_slice(&coeffs[base..base + level_k]);
                }
            }
            latents.push(Latent::new(vec![channels, num_frames, level_k], data)?);
            offset += level_k;
        }
        Ok(latents)
    }
}

impl NeuralDecoder for LinearAutoencoder {
    fn decode(&self, latents: &[Latent], stream: &StreamInfo) -> Result<AudioBuffer, ModelError> {
        if latents.is_empty() {
            return Err(ModelError::Unsupported(
                "decode requires at least the base level".into(),
            ));
        }
        if latents.len() > self.config.levels.len() {
            return Err(ModelError::Unsupported(format!(
                "got {} levels but the model has {}",
                latents.len(),
                self.config.levels.len()
            )));
        }

        let n = self.config.frame_len;
        let channels = stream.channels as usize;
        let frames_len = usize::try_from(stream.frames)
            .map_err(|_| ModelError::InvalidConfig("stream too large".into()))?;
        let num_frames = frame_count(frames_len, self.config.hop);

        // Validate every provided level's shape against expectations.
        for (li, latent) in latents.iter().enumerate() {
            let expected = vec![channels, num_frames, self.config.levels[li]];
            if latent.shape != expected {
                return Err(ModelError::UnexpectedShape {
                    expected,
                    actual: latent.shape.clone(),
                });
            }
        }

        let mut interleaved = vec![0.0f32; frames_len * channels];
        for ch in 0..channels {
            // Reconstructed windowed frames, seeded with the mean frame.
            let mut recon = vec![0.0f32; num_frames * n];
            for f in 0..num_frames {
                recon[f * n..(f + 1) * n].copy_from_slice(&self.mean);
            }
            // Add each provided level's component contributions.
            let mut global = 0usize;
            for (li, latent) in latents.iter().enumerate() {
                let level_k = self.config.levels[li];
                for f in 0..num_frames {
                    let coeff_base = (ch * num_frames + f) * level_k;
                    for c in 0..level_k {
                        let coeff = latent.data[coeff_base + c];
                        if coeff == 0.0 {
                            continue;
                        }
                        let comp = &self.components[(global + c) * n..(global + c + 1) * n];
                        let frame = &mut recon[f * n..(f + 1) * n];
                        for i in 0..n {
                            frame[i] += coeff * comp[i];
                        }
                    }
                }
                global += level_k;
            }
            let signal = synthesize(&recon, n, self.config.hop, &self.window, frames_len);
            for (f, s) in signal.into_iter().enumerate() {
                interleaved[f * channels + ch] = s;
            }
        }

        AudioBuffer::new(stream.sample_rate, stream.channels, interleaved)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(frames: usize, channels: u16) -> AudioBuffer {
        let mut s = Vec::with_capacity(frames * channels as usize);
        for i in 0..frames {
            let t = i as f32 / 16_000.0;
            let v = (t * 200.0 * std::f32::consts::TAU).sin() * 0.5
                + (t * 500.0 * std::f32::consts::TAU).sin() * 0.3;
            for c in 0..channels {
                s.push(v * (1.0 - 0.1 * f32::from(c)));
            }
        }
        AudioBuffer::new(16_000, channels, s).expect("valid buffer")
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
    fn train_encode_decode_reconstructs_and_improves_per_level() {
        let audio = tone(4000, 1);
        let config = Config {
            frame_len: 128,
            hop: 64,
            levels: vec![4, 8, 16],
        };
        let model = LinearAutoencoder::fit(std::slice::from_ref(&audio), config, 40).expect("trains");
        let stream = StreamInfo::of(&audio);

        let latents = model.encode(&audio).expect("encodes");
        assert_eq!(latents.len(), 3);

        let mut previous = f64::INFINITY;
        for prefix in 1..=latents.len() {
            let recon = model.decode(&latents[..prefix], &stream).expect("decodes");
            assert_eq!(recon.frames(), audio.frames());
            let err = rms_error(&recon, &audio);
            assert!(err < previous, "prefix {prefix}: {err} !< {previous}");
            previous = err;
        }
        // A tonal signal lives in a low-dimensional subspace, so 28
        // components reconstruct it well.
        assert!(previous < 0.05, "final rms {previous} too high");
    }

    #[test]
    fn stereo_roundtrips() {
        let audio = tone(3000, 2);
        let config = Config {
            frame_len: 128,
            hop: 64,
            levels: vec![8, 16],
        };
        let model = LinearAutoencoder::fit(std::slice::from_ref(&audio), config, 40).expect("trains");
        let latents = model.encode(&audio).expect("encodes");
        let recon = model
            .decode(&latents, &StreamInfo::of(&audio))
            .expect("decodes");
        assert_eq!(recon.channels(), 2);
        assert_eq!(recon.frames(), audio.frames());
    }

    #[test]
    fn serialization_roundtrips_and_preserves_identity() {
        let audio = tone(2000, 1);
        let config = Config {
            frame_len: 64,
            hop: 32,
            levels: vec![4, 8],
        };
        let model = LinearAutoencoder::fit(&[audio], config, 30).expect("trains");
        let restored = LinearAutoencoder::from_bytes(&model.to_bytes()).expect("parses");
        assert_eq!(restored.descriptor().id, model.descriptor().id);
        assert_eq!(restored.config(), model.config());
    }

    #[test]
    fn decode_rejects_empty_and_overlong_input() {
        let audio = tone(1000, 1);
        let config = Config {
            frame_len: 64,
            hop: 32,
            levels: vec![4, 8],
        };
        let model = LinearAutoencoder::fit(std::slice::from_ref(&audio), config, 20).expect("trains");
        let stream = StreamInfo::of(&audio);
        let latents = model.encode(&audio).expect("encodes");
        assert!(model.decode(&[], &stream).is_err());
        let too_many = [latents.clone(), latents].concat();
        assert!(model.decode(&too_many, &stream).is_err());
    }
}

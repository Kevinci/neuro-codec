//! [`MlpAutoencoder`] — a deep (nonlinear) autoencoder behind the standard
//! [`NeuralEncoder`]/[`NeuralDecoder`] traits, trained by backpropagation.

use neuroaudio_core::AudioBuffer;
use neuroaudio_model::identity::{derive_model_id, ModelDescriptor};
use neuroaudio_model::latent::{Latent, StreamInfo};
use neuroaudio_model::traits::{ModelIdentity, NeuralDecoder, NeuralEncoder};
use neuroaudio_model::ModelError;
use neuroaudio_model_linear::frames::{analyze, frame_count, hann, synthesize};

use crate::net::AutoencoderNet;

/// Serialization magic.
pub const MODEL_MAGIC: [u8; 8] = *b"NAFMLP01";
/// Model name.
pub const NAME: &str = "mlp-ae";
/// Model version.
pub const VERSION: u32 = 1;

/// Cap on training frames (keeps CPU training time bounded).
const MAX_TRAIN_FRAMES: usize = 5000;

/// Configuration of an [`MlpAutoencoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// Frame length in samples.
    pub frame_len: usize,
    /// Hop between frames.
    pub hop: usize,
    /// Hidden layer widths (encoder; the decoder mirrors them).
    pub hidden: Vec<usize>,
    /// Latent dims per progressive level, base first (sum = latent dim).
    pub levels: Vec<usize>,
}

impl Config {
    /// A sensible default for speech-scale experiments.
    pub fn default_speech() -> Self {
        Config {
            frame_len: 256,
            hop: 128,
            hidden: vec![128],
            levels: vec![8, 8, 16],
        }
    }

    /// Total latent dimensionality.
    pub fn latent_dim(&self) -> usize {
        self.levels.iter().sum()
    }

    fn validate(&self) -> Result<(), ModelError> {
        if self.frame_len == 0 || self.hop == 0 || self.hop > self.frame_len {
            return Err(ModelError::InvalidConfig("bad frame_len/hop".into()));
        }
        if self.hidden.is_empty() || self.hidden.contains(&0) {
            return Err(ModelError::InvalidConfig(
                "hidden layers must be non-empty and positive".into(),
            ));
        }
        if self.levels.is_empty() || self.levels.contains(&0) {
            return Err(ModelError::InvalidConfig(
                "levels must be non-empty and positive".into(),
            ));
        }
        Ok(())
    }

    /// Ordered-dropout cut points: cumulative level sizes, with the full
    /// latent repeated so full-quality reconstruction dominates training.
    fn cuts(&self) -> Vec<usize> {
        let mut cuts = Vec::new();
        let mut acc = 0;
        for &l in &self.levels {
            acc += l;
            cuts.push(acc);
        }
        let full = self.latent_dim();
        cuts.push(full);
        cuts.push(full);
        cuts
    }
}

/// A deep nonlinear autoencoder.
#[derive(Debug, Clone)]
pub struct MlpAutoencoder {
    descriptor: ModelDescriptor,
    config: Config,
    mean: Vec<f32>,
    net: AutoencoderNet,
    window: Vec<f32>,
}

impl MlpAutoencoder {
    /// Train a model on a corpus. `epochs` full-batch passes, learning
    /// rate `lr`, deterministic `seed` for weight init.
    pub fn fit(
        corpus: &[AudioBuffer],
        config: Config,
        epochs: usize,
        lr: f32,
        seed: u64,
    ) -> Result<Self, ModelError> {
        config.validate()?;
        let window = hann(config.frame_len);
        let n = config.frame_len;

        // Collect windowed frames from every channel of every buffer.
        let mut frames: Vec<Vec<f32>> = Vec::new();
        for audio in corpus {
            let ch = audio.channels() as usize;
            for c in 0..ch {
                let signal: Vec<f32> = audio.samples().iter().skip(c).step_by(ch).copied().collect();
                let flat = analyze(&signal, n, config.hop, &window);
                for f in 0..flat.len() / n {
                    frames.push(flat[f * n..(f + 1) * n].to_vec());
                }
            }
        }
        if frames.is_empty() {
            return Err(ModelError::InvalidConfig("corpus produced no frames".into()));
        }

        // Mean frame, then center.
        let mut mean = vec![0.0f32; n];
        for fr in &frames {
            for i in 0..n {
                mean[i] += fr[i];
            }
        }
        for m in &mut mean {
            *m /= frames.len() as f32;
        }
        for fr in &mut frames {
            for i in 0..n {
                fr[i] -= mean[i];
            }
        }

        // Bound training set size for CPU time.
        if frames.len() > MAX_TRAIN_FRAMES {
            let stride = frames.len().div_ceil(MAX_TRAIN_FRAMES);
            frames = frames.into_iter().step_by(stride).collect();
        }

        let mut net = AutoencoderNet::new(n, &config.hidden, config.latent_dim(), seed);
        let cuts = config.cuts();
        for e in 0..epochs {
            net.train_epoch(&frames, &cuts, e, lr, (e + 1) as i32);
        }

        Self::from_parts(config, mean, net, window)
    }

    fn from_parts(
        config: Config,
        mean: Vec<f32>,
        net: AutoencoderNet,
        window: Vec<f32>,
    ) -> Result<Self, ModelError> {
        config.validate()?;
        if mean.len() != config.frame_len {
            return Err(ModelError::InvalidConfig("mean length mismatch".into()));
        }
        let id = derive_model_id(NAME, VERSION, &canonical_bytes(&config, &mean, &net));
        Ok(MlpAutoencoder {
            descriptor: ModelDescriptor {
                id,
                name: NAME.to_owned(),
                version: VERSION,
            },
            config,
            mean,
            net,
            window,
        })
    }

    /// The model's configuration.
    pub fn config(&self) -> &Config {
        &self.config
    }

    fn centered_frames(&self, signal: &[f32]) -> (usize, Vec<Vec<f32>>) {
        let n = self.config.frame_len;
        let flat = analyze(signal, n, self.config.hop, &self.window);
        let nf = flat.len() / n;
        let mut out = Vec::with_capacity(nf);
        for f in 0..nf {
            let mut fr = flat[f * n..(f + 1) * n].to_vec();
            for (v, m) in fr.iter_mut().zip(&self.mean) {
                *v -= *m;
            }
            out.push(fr);
        }
        (nf, out)
    }

    /// Serialize the whole model.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&MODEL_MAGIC);
        out.extend_from_slice(&(self.descriptor.name.len() as u16).to_le_bytes());
        out.extend_from_slice(self.descriptor.name.as_bytes());
        out.extend_from_slice(&self.descriptor.version.to_le_bytes());
        out.extend_from_slice(&canonical_bytes(&self.config, &self.mean, &self.net));
        out
    }

    /// Parse a model serialized by [`to_bytes`](Self::to_bytes).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ModelError> {
        let mut pos = 0usize;
        let take = |pos: &mut usize, n: usize| -> Result<&[u8], ModelError> {
            let end = pos
                .checked_add(n)
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| ModelError::InvalidConfig("mlp model truncated".into()))?;
            let s = &bytes[*pos..end];
            *pos = end;
            Ok(s)
        };
        let u16le = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
        let u32le = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);

        if take(&mut pos, 8)? != MODEL_MAGIC {
            return Err(ModelError::InvalidConfig("not an MLP model file".into()));
        }
        let name_len = u16le(take(&mut pos, 2)?) as usize;
        let name = std::str::from_utf8(take(&mut pos, name_len)?)
            .map_err(|_| ModelError::InvalidConfig("name not UTF-8".into()))?
            .to_owned();
        let version = u32le(take(&mut pos, 4)?);

        let frame_len = u32le(take(&mut pos, 4)?) as usize;
        let hop = u32le(take(&mut pos, 4)?) as usize;
        let nhidden = u32le(take(&mut pos, 4)?) as usize;
        let mut hidden = Vec::with_capacity(nhidden);
        for _ in 0..nhidden {
            hidden.push(u32le(take(&mut pos, 4)?) as usize);
        }
        let nlevels = u32le(take(&mut pos, 4)?) as usize;
        let mut levels = Vec::with_capacity(nlevels);
        for _ in 0..nlevels {
            levels.push(u32le(take(&mut pos, 4)?) as usize);
        }
        let config = Config {
            frame_len,
            hop,
            hidden,
            levels,
        };
        config.validate()?;

        let mut mean = vec![0.0f32; frame_len];
        for m in &mut mean {
            *m = f32::from_le_bytes(take(&mut pos, 4)?.try_into().expect("len 4"));
        }
        let net = AutoencoderNet::from_weights_bytes(
            frame_len,
            &config.hidden,
            config.latent_dim(),
            &bytes[pos..],
        )
        .ok_or_else(|| ModelError::InvalidConfig("mlp weight bytes malformed".into()))?;

        let window = hann(frame_len);
        let mut model = Self::from_parts(config, mean, net, window)?;
        model.descriptor.name = name;
        model.descriptor.version = version;
        model.descriptor.id =
            derive_model_id(&model.descriptor.name, model.descriptor.version, &canonical_bytes(&model.config, &model.mean, &model.net));
        Ok(model)
    }
}

fn canonical_bytes(config: &Config, mean: &[f32], net: &AutoencoderNet) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(config.frame_len as u32).to_le_bytes());
    out.extend_from_slice(&(config.hop as u32).to_le_bytes());
    out.extend_from_slice(&(config.hidden.len() as u32).to_le_bytes());
    for &h in &config.hidden {
        out.extend_from_slice(&(h as u32).to_le_bytes());
    }
    out.extend_from_slice(&(config.levels.len() as u32).to_le_bytes());
    for &l in &config.levels {
        out.extend_from_slice(&(l as u32).to_le_bytes());
    }
    for &m in mean {
        out.extend_from_slice(&m.to_le_bytes());
    }
    out.extend_from_slice(&net.weights_bytes());
    out
}

impl ModelIdentity for MlpAutoencoder {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

impl NeuralEncoder for MlpAutoencoder {
    fn levels(&self) -> usize {
        self.config.levels.len()
    }

    fn encode(&self, audio: &AudioBuffer) -> Result<Vec<Latent>, ModelError> {
        let channels = audio.channels() as usize;
        let ld = self.config.latent_dim();

        let mut per_channel: Vec<Vec<f32>> = Vec::with_capacity(channels);
        let mut num_frames = 0;
        for c in 0..channels {
            let signal: Vec<f32> = audio.samples().iter().skip(c).step_by(channels).copied().collect();
            let (nf, frames) = self.centered_frames(&signal);
            num_frames = nf;
            let mut coeffs = vec![0.0f32; nf * ld];
            for (f, fr) in frames.iter().enumerate() {
                let latent = self.net.encode(fr);
                coeffs[f * ld..(f + 1) * ld].copy_from_slice(&latent);
            }
            per_channel.push(coeffs);
        }

        let mut latents = Vec::with_capacity(self.config.levels.len());
        let mut offset = 0usize;
        for &lk in &self.config.levels {
            let mut data = Vec::with_capacity(channels * num_frames * lk);
            for coeffs in &per_channel {
                for f in 0..num_frames {
                    let base = f * ld + offset;
                    data.extend_from_slice(&coeffs[base..base + lk]);
                }
            }
            latents.push(Latent::new(vec![channels, num_frames, lk], data)?);
            offset += lk;
        }
        Ok(latents)
    }
}

impl NeuralDecoder for MlpAutoencoder {
    fn decode(&self, latents: &[Latent], stream: &StreamInfo) -> Result<AudioBuffer, ModelError> {
        if latents.is_empty() {
            return Err(ModelError::Unsupported("decode needs the base level".into()));
        }
        if latents.len() > self.config.levels.len() {
            return Err(ModelError::Unsupported("too many levels".into()));
        }
        let n = self.config.frame_len;
        let ld = self.config.latent_dim();
        let channels = stream.channels as usize;
        let frames_len = usize::try_from(stream.frames)
            .map_err(|_| ModelError::InvalidConfig("stream too large".into()))?;
        let num_frames = frame_count(frames_len, self.config.hop);

        for (li, latent) in latents.iter().enumerate() {
            let expected = vec![channels, num_frames, self.config.levels[li]];
            if latent.shape != expected {
                return Err(ModelError::UnexpectedShape {
                    expected,
                    actual: latent.shape.clone(),
                });
            }
        }
        let kavail: usize = self.config.levels[..latents.len()].iter().sum();

        let mut interleaved = vec![0.0f32; frames_len * channels];
        for ch in 0..channels {
            let mut recon = vec![0.0f32; num_frames * n];
            for f in 0..num_frames {
                // Assemble the latent: provided dims, zero for the rest.
                let mut latent = vec![0.0f32; ld];
                let mut off = 0usize;
                for (li, lat) in latents.iter().enumerate() {
                    let lk = self.config.levels[li];
                    let base = (ch * num_frames + f) * lk;
                    latent[off..off + lk].copy_from_slice(&lat.data[base..base + lk]);
                    off += lk;
                }
                debug_assert_eq!(off, kavail);
                let out = self.net.decode(&latent);
                let frame = &mut recon[f * n..(f + 1) * n];
                for i in 0..n {
                    frame[i] = out[i] + self.mean[i];
                }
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

    fn tone(frames: usize) -> AudioBuffer {
        let s: Vec<f32> = (0..frames)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                (t * 200.0 * std::f32::consts::TAU).sin() * 0.4
                    + (t * 450.0 * std::f32::consts::TAU).sin() * 0.2
            })
            .collect();
        AudioBuffer::new(16_000, 1, s).expect("valid buffer")
    }

    fn rms(a: &AudioBuffer, b: &AudioBuffer) -> f64 {
        let s: f64 = a.samples().iter().zip(b.samples()).map(|(x, y)| f64::from(x - y).powi(2)).sum();
        (s / a.samples().len() as f64).sqrt()
    }

    #[test]
    fn trains_encodes_decodes_and_improves_with_levels() {
        let audio = tone(4000);
        let cfg = Config {
            frame_len: 128,
            hop: 64,
            hidden: vec![64],
            levels: vec![4, 8, 16],
        };
        let model = MlpAutoencoder::fit(std::slice::from_ref(&audio), cfg, 300, 0.01, 1).expect("trains");
        let stream = StreamInfo::of(&audio);
        let latents = model.encode(&audio).expect("encodes");
        assert_eq!(latents.len(), 3);

        let base = rms(&model.decode(&latents[..1], &stream).expect("d1"), &audio);
        let full = rms(&model.decode(&latents, &stream).expect("d3"), &audio);
        assert!(full < base, "more levels must help: base {base}, full {full}");
        assert!(full < 0.15, "final rms {full} unreasonably high");
    }

    #[test]
    fn serialization_roundtrips_identity() {
        let audio = tone(2000);
        let cfg = Config { frame_len: 64, hop: 32, hidden: vec![32], levels: vec![4, 8] };
        let model = MlpAutoencoder::fit(std::slice::from_ref(&audio), cfg, 50, 0.01, 3).expect("trains");
        let restored = MlpAutoencoder::from_bytes(&model.to_bytes()).expect("parses");
        assert_eq!(restored.descriptor().id, model.descriptor().id);
        assert_eq!(restored.config(), model.config());
    }
}

//! `dummy-latent` — the Milestone 2 codec (id 2): PCM → latent placeholder
//! → PCM, with genuinely progressive, lossy layers.
//!
//! ## Purpose
//!
//! Stand in for a neural codec with pure DSP, so that every downstream
//! mechanism a real neural codec will need — a small base representation,
//! residual enhancement layers, quantization, progressive quality — exists
//! and is tested *before* any ML lands. It is also the first codec where
//! the base layer is dramatically smaller than the signal (1/32 of raw f32
//! with the default settings), i.e. the first one that behaves like a
//! codec at all.
//!
//! ## Design
//!
//! A quantization-aware multiresolution pyramid over time:
//!
//! * The **latent placeholder** is the signal mean-pooled by a decimation
//!   factor (default 16×) — a crude stand-in for a learned latent.
//! * Each **enhancement layer** stores the residual between the signal
//!   (decimated to that level's grid, default 4× then 1×) and the current
//!   reconstruction, quantized to `i16` with one `f32` scale per layer.
//! * The **encoder mirrors the decoder**: each residual is computed against
//!   the *dequantized* reconstruction so far, so quantization error never
//!   accumulates across layers — each layer corrects the previous layers'
//!   quantization noise along with their resolution loss.
//! * Reconstruction is a plain sum: every layer dequantizes to a delta
//!   signal that is linearly interpolated to full length and added. Layers
//!   are independent additions, which makes the decoder trivially tolerant
//!   of missing enhancement layers.
//! * Each layer's decimation factor travels in its [`LayerDesc::flags`]
//!   byte, so a decoder needs no out-of-band configuration and arbitrary
//!   level schemes remain decodable forever.
//!
//! Alternatives considered: storing full-precision f32 residuals (rejected:
//! nothing lossy to study, 2× the bytes); frequency-domain layering à la
//! progressive JPEG (rejected for M2: more DSP surface area without
//! advancing the milestone's goal — the *container/codec mechanics* of
//! progressiveness); routing through `neuroaudio-model` traits now
//! (rejected: designing those traits is Milestone 3, and this codec is the
//! experiment that tells us what they must carry).
//!
//! ## Future research ideas
//!
//! * Proper anti-aliasing filters instead of mean-pooling.
//! * Entropy coding of the quantized residuals (they are very peaky).
//! * Perceptual bit allocation across layers.
//! * Replacing decimate/interpolate with a learned autoencoder — the
//!   Milestone 5 move, behind the Milestone 3 interface.
//!
//! ## Limitations
//!
//! * Lossy by design; the final layer leaves ~`scale/32767` quantization
//!   noise. Not a quality baseline — that is `pcm-passthrough`'s job.
//! * Mean-pooling aliases; audible artifacts on base-only playback are
//!   expected and fine for a placeholder.
//! * Decimation factors are limited to 1–255 (they live in a `u8` flag).

use neuroaudio_core::format::{LayerDesc, LayerKind, NO_MODEL, NafHeader, SampleFormat};
use neuroaudio_core::AudioBuffer;

use crate::error::CodecError;
use crate::traits::{EncodedAudio, EncodedLayer, NafDecoder, NafEncoder};

/// Registered codec id of `dummy-latent`.
pub const CODEC_ID: u32 = 2;

/// Layer-encoding version written by this implementation.
pub const CODEC_VERSION: u16 = 1;

/// Human-readable codec name.
pub const NAME: &str = "dummy-latent";

/// Default level scheme: 16× latent base, then residuals at 4× and full
/// resolution.
pub const DEFAULT_LEVELS: [u8; 3] = [16, 4, 1];

/// Mean-pool interleaved samples down to a coarser time grid.
///
/// Output has `ceil(frames / factor)` frames; a trailing partial block is
/// averaged over the samples it actually covers.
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

/// Linearly interpolate a coarse grid back to `out_frames` frames.
///
/// Latent point `j` sits at the center of the block it was pooled from;
/// the edges extrapolate as constants. `factor == 1` is the identity.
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

/// Quantize a delta signal to the layer payload format:
/// `[scale: f32 LE][i16 LE × N]` with `scale = max |value|`.
fn quantize(values: &[f32]) -> Vec<u8> {
    let max = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = if max > 0.0 && max.is_finite() { max } else { 1.0 };
    let mut out = Vec::with_capacity(4 + values.len() * 2);
    out.extend_from_slice(&scale.to_le_bytes());
    for &v in values {
        let q = (v / scale * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

/// Inverse of [`quantize`]; validates framing and the scale factor.
fn dequantize(payload: &[u8]) -> Result<Vec<f32>, CodecError> {
    if payload.len() < 4 || !(payload.len() - 4).is_multiple_of(2) {
        return Err(CodecError::InvalidPayload(
            "dummy-latent payload framing is invalid".into(),
        ));
    }
    let scale = f32::from_le_bytes(payload[0..4].try_into().expect("slice length is 4"));
    if !scale.is_finite() || scale <= 0.0 {
        return Err(CodecError::InvalidPayload(format!(
            "dummy-latent scale factor {scale} is invalid"
        )));
    }
    Ok(payload[4..]
        .chunks_exact(2)
        .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32767.0 * scale)
        .collect())
}

/// Encoder for the `dummy-latent` codec.
#[derive(Debug, Clone)]
pub struct DummyLatentEncoder {
    levels: Vec<u8>,
}

impl DummyLatentEncoder {
    /// Create an encoder with the default level scheme
    /// ([`DEFAULT_LEVELS`]).
    pub fn new() -> Self {
        DummyLatentEncoder {
            levels: DEFAULT_LEVELS.to_vec(),
        }
    }

    /// Use a custom level scheme: decimation factors, strictly decreasing,
    /// each in `1..=255`. The first level becomes the base layer.
    ///
    /// A final level of `1` (full-resolution residual) gives near-lossless
    /// output; omitting it trades quality for size.
    pub fn with_levels(levels: &[u8]) -> Result<Self, CodecError> {
        if levels.is_empty() {
            return Err(CodecError::InvalidPayload(
                "level scheme must not be empty".into(),
            ));
        }
        if levels.contains(&0) {
            return Err(CodecError::InvalidPayload(
                "decimation factors must be at least 1".into(),
            ));
        }
        if levels.windows(2).any(|w| w[1] >= w[0]) {
            return Err(CodecError::InvalidPayload(
                "decimation factors must be strictly decreasing".into(),
            ));
        }
        Ok(DummyLatentEncoder {
            levels: levels.to_vec(),
        })
    }
}

impl Default for DummyLatentEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl NafEncoder for DummyLatentEncoder {
    fn encode(&mut self, audio: &AudioBuffer) -> Result<EncodedAudio, CodecError> {
        let channels = audio.channels() as usize;
        let frames = audio.frames() as usize;
        let signal = audio.samples();

        // Running reconstruction, always built from *dequantized* layers so
        // the encoder sees exactly what the decoder will see.
        let mut recon = vec![0.0f32; signal.len()];
        let mut layers = Vec::with_capacity(self.levels.len());

        for (index, &factor) in self.levels.iter().enumerate() {
            let f = factor as usize;
            let target = decimate(signal, channels, f);
            let current = decimate(&recon, channels, f);
            let delta: Vec<f32> = target
                .iter()
                .zip(&current)
                .map(|(t, c)| t - c)
                .collect();

            let payload = quantize(&delta);
            let delta_q = dequantize(&payload)?;
            let correction = upsample(&delta_q, channels, f, frames);
            for (r, u) in recon.iter_mut().zip(&correction) {
                *r += u;
            }

            layers.push(EncodedLayer {
                desc: LayerDesc {
                    id: index as u16,
                    kind: if index == 0 {
                        LayerKind::Base
                    } else {
                        LayerKind::Enhancement
                    },
                    // The decimation factor travels in the flags byte, so
                    // the decoder needs no out-of-band configuration.
                    flags: factor,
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
            model_id: NO_MODEL,
            layers,
        })
    }
}

/// Stream parameters captured at `begin` time.
#[derive(Debug, Clone, Copy)]
struct StreamParams {
    sample_rate: u32,
    channels: u16,
    frames: usize,
}

/// Progressive decoder for the `dummy-latent` codec.
#[derive(Debug, Default)]
pub struct DummyLatentDecoder {
    params: Option<StreamParams>,
    recon: Option<Vec<f32>>,
    base_seen: bool,
}

impl DummyLatentDecoder {
    /// Create a decoder; call [`NafDecoder::begin`] before use.
    pub fn new() -> Self {
        Self::default()
    }
}

impl NafDecoder for DummyLatentDecoder {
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
        let frames = usize::try_from(header.duration_frames)
            .ok()
            .filter(|f| f.checked_mul(header.channels as usize).is_some())
            .ok_or_else(|| CodecError::InvalidPayload("duration does not fit memory".into()))?;
        self.params = Some(StreamParams {
            sample_rate: header.sample_rate,
            channels: header.channels,
            frames,
        });
        self.recon = None;
        self.base_seen = false;
        Ok(())
    }

    fn push_layer(&mut self, desc: LayerDesc, payload: &[u8]) -> Result<(), CodecError> {
        let params = self.params.ok_or(CodecError::NotStarted)?;
        match desc.kind {
            LayerKind::Base | LayerKind::Enhancement => {
                let factor = desc.flags as usize;
                if factor == 0 {
                    return Err(CodecError::InvalidPayload(
                        "decimation factor flag must be non-zero".into(),
                    ));
                }
                let channels = params.channels as usize;
                let latent_frames = params.frames.div_ceil(factor);
                let expected = 4 + latent_frames * channels * 2;
                if payload.len() != expected {
                    return Err(CodecError::InvalidPayload(format!(
                        "layer at factor {factor} has {} bytes, expected {expected}",
                        payload.len()
                    )));
                }

                let delta = dequantize(payload)?;
                let correction = upsample(&delta, channels, factor, params.frames);
                let recon = self
                    .recon
                    .get_or_insert_with(|| vec![0.0f32; params.frames * channels]);
                for (r, u) in recon.iter_mut().zip(&correction) {
                    *r += u;
                }
                if desc.kind == LayerKind::Base {
                    self.base_seen = true;
                }
            }
            // Forward compatibility: unknown kinds are ignored, never fatal.
            LayerKind::Other(_) => {}
        }
        Ok(())
    }

    fn reconstruct(&mut self) -> Result<AudioBuffer, CodecError> {
        let params = self.params.ok_or(CodecError::NotStarted)?;
        if !self.base_seen {
            return Err(CodecError::MissingBaseLayer);
        }
        let samples = self.recon.clone().unwrap_or_default();
        AudioBuffer::new(params.sample_rate, params.channels, samples)
            .map_err(CodecError::Container)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn music_like(frames: usize, channels: u16) -> AudioBuffer {
        let mut samples = Vec::with_capacity(frames * channels as usize);
        for i in 0..frames {
            let t = i as f32 / 44_100.0;
            let tone = (t * 220.0 * std::f32::consts::TAU).sin() * 0.5
                + (t * 553.0 * std::f32::consts::TAU).sin() * 0.3
                + (t * 1319.0 * std::f32::consts::TAU).sin() * 0.15;
            for c in 0..channels {
                samples.push(tone * (1.0 - 0.1 * c as f32));
            }
        }
        AudioBuffer::new(44_100, channels, samples).expect("valid buffer")
    }

    fn rms_error(a: &AudioBuffer, b: &AudioBuffer) -> f64 {
        let sum: f64 = a
            .samples()
            .iter()
            .zip(b.samples())
            .map(|(x, y)| (f64::from(x - y)).powi(2))
            .sum();
        (sum / a.samples().len() as f64).sqrt()
    }

    #[test]
    fn upsample_factor_one_is_identity() {
        let latent = vec![0.1f32, -0.2, 0.3, 0.4, -0.5, 0.6];
        assert_eq!(upsample(&latent, 2, 1, 3), latent);
    }

    #[test]
    fn decimate_handles_partial_trailing_block() {
        // 5 mono frames at factor 4: block [0..4] and partial block [4..5].
        let samples = vec![1.0f32, 1.0, 1.0, 1.0, 3.0];
        assert_eq!(decimate(&samples, 1, 4), vec![1.0, 3.0]);
    }

    #[test]
    fn quantize_roundtrip_is_tight() {
        let values: Vec<f32> = (0..1000).map(|i| ((i as f32) / 37.0).sin() * 0.8).collect();
        let recovered = dequantize(&quantize(&values)).expect("valid payload");
        let max_err = values
            .iter()
            .zip(&recovered)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 0.8 / 32767.0 * 1.01, "max error {max_err}");
    }

    #[test]
    fn dequantize_rejects_bad_payloads() {
        assert!(dequantize(&[0u8; 3]).is_err()); // too short
        assert!(dequantize(&[0u8; 7]).is_err()); // odd data length
        let mut nan_scale = f32::NAN.to_le_bytes().to_vec();
        nan_scale.extend_from_slice(&[0, 0]);
        assert!(dequantize(&nan_scale).is_err());
    }

    #[test]
    fn quality_improves_monotonically_per_layer() {
        let audio = music_like(8192, 2);
        let encoded = DummyLatentEncoder::new().encode(&audio).expect("encodes");
        assert_eq!(encoded.layers.len(), 3);

        // Layers must shrink the file: base is much smaller than the signal.
        let raw_f32_bytes = audio.samples().len() * 4;
        assert!(encoded.layers[0].payload.len() * 30 < raw_f32_bytes);

        let mut header = encoded.to_header();
        header.layer_count = encoded.layers.len() as u16;
        let mut decoder = DummyLatentDecoder::new();
        decoder.begin(&header).expect("begin succeeds");

        let mut previous_rms = f64::INFINITY;
        for layer in &encoded.layers {
            decoder
                .push_layer(layer.desc, &layer.payload)
                .expect("layer pushes");
            let rms = rms_error(&decoder.reconstruct().expect("reconstructs"), &audio);
            assert!(
                rms < previous_rms,
                "layer {} did not improve quality ({rms} vs {previous_rms})",
                layer.desc.id
            );
            previous_rms = rms;
        }
        // Final layer is a full-resolution residual: only quantization
        // noise remains.
        assert!(previous_rms < 1e-4, "final rms {previous_rms} too large");
    }

    #[test]
    fn base_layer_alone_is_playable() {
        let audio = music_like(4096, 1);
        let encoded = DummyLatentEncoder::new().encode(&audio).expect("encodes");
        let mut header = encoded.to_header();
        header.layer_count = encoded.layers.len() as u16;

        let mut decoder = DummyLatentDecoder::new();
        decoder.begin(&header).expect("begin succeeds");
        decoder
            .push_layer(encoded.layers[0].desc, &encoded.layers[0].payload)
            .expect("base pushes");
        let coarse = decoder.reconstruct().expect("playable from base alone");
        assert_eq!(coarse.frames(), audio.frames());
        assert_eq!(coarse.sample_rate(), audio.sample_rate());
    }

    #[test]
    fn level_scheme_validation() {
        assert!(DummyLatentEncoder::with_levels(&[]).is_err());
        assert!(DummyLatentEncoder::with_levels(&[16, 16]).is_err());
        assert!(DummyLatentEncoder::with_levels(&[4, 16]).is_err());
        assert!(DummyLatentEncoder::with_levels(&[16, 0]).is_err());
        assert!(DummyLatentEncoder::with_levels(&[32, 8, 2]).is_ok());
    }

    #[test]
    fn custom_levels_roundtrip() {
        let audio = music_like(2000, 2);
        let encoded = DummyLatentEncoder::with_levels(&[8])
            .expect("valid scheme")
            .encode(&audio)
            .expect("encodes");
        assert_eq!(encoded.layers.len(), 1);

        let mut header = encoded.to_header();
        header.layer_count = 1;
        let mut decoder = DummyLatentDecoder::new();
        decoder.begin(&header).expect("begin succeeds");
        decoder
            .push_layer(encoded.layers[0].desc, &encoded.layers[0].payload)
            .expect("base pushes");
        assert!(decoder.reconstruct().is_ok());
    }

    #[test]
    fn rejects_wrong_payload_size() {
        let audio = music_like(1024, 1);
        let encoded = DummyLatentEncoder::new().encode(&audio).expect("encodes");
        let mut header = encoded.to_header();
        header.layer_count = encoded.layers.len() as u16;

        let mut decoder = DummyLatentDecoder::new();
        decoder.begin(&header).expect("begin succeeds");
        assert!(matches!(
            decoder.push_layer(encoded.layers[0].desc, &encoded.layers[0].payload[1..]),
            Err(CodecError::InvalidPayload(_))
        ));
    }

    #[test]
    fn missing_base_layer_is_an_error() {
        let audio = music_like(1024, 1);
        let encoded = DummyLatentEncoder::new().encode(&audio).expect("encodes");
        let mut header = encoded.to_header();
        header.layer_count = encoded.layers.len() as u16;

        let mut decoder = DummyLatentDecoder::new();
        decoder.begin(&header).expect("begin succeeds");
        decoder
            .push_layer(encoded.layers[1].desc, &encoded.layers[1].payload)
            .expect("enhancement pushes");
        assert!(matches!(
            decoder.reconstruct(),
            Err(CodecError::MissingBaseLayer)
        ));
    }
}

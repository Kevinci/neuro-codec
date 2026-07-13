//! `pcm-passthrough` — the reference codec (id 1).
//!
//! **Purpose:** exercise every part of the container and the progressive
//! decoder API with zero DSP or ML cleverness, so that format bugs and API
//! bugs cannot hide behind codec complexity. It is also the baseline every
//! future codec is benchmarked against (it is "infinite bitrate, perfect
//! quality").
//!
//! **Layer scheme:**
//!
//! | Layer | Kind        | Payload                                    |
//! |-------|-------------|--------------------------------------------|
//! | 0     | Base        | interleaved `i16` little-endian PCM        |
//! | 1     | Enhancement | interleaved `f32` little-endian PCM (full) |
//!
//! Base-only reconstruction is 16-bit quality (max error `1/32768` per
//! sample); applying the enhancement layer is bit-exact. The enhancement is
//! a full-precision *replacement*, not a residual: floating-point residual
//! coding (`base + (orig - base)`) is not guaranteed bit-exact under IEEE
//! rounding, and a reference codec must be exactly reproducible. Residual
//! and perceptual layering are codec research topics, not container ones.
//!
//! **Limitations:** files are larger than the source WAV (base + enhancement
//! ≈ 1.5× raw f32). That is fine — this codec measures the container, not
//! compression.

use neuroaudio_core::audio::{f32_to_i16, i16_to_f32};
use neuroaudio_core::format::{LayerDesc, LayerKind, NO_MODEL, NafHeader, SampleFormat};
use neuroaudio_core::AudioBuffer;

use crate::error::CodecError;
use crate::traits::{EncodedAudio, EncodedLayer, NafDecoder, NafEncoder};

/// Registered codec id of `pcm-passthrough`.
pub const CODEC_ID: u32 = 1;

/// Layer-encoding version written by this implementation.
pub const CODEC_VERSION: u16 = 1;

/// Human-readable codec name.
pub const NAME: &str = "pcm-passthrough";

/// Encoder for the `pcm-passthrough` codec.
#[derive(Debug, Clone)]
pub struct PassthroughEncoder {
    enhancement: bool,
}

impl PassthroughEncoder {
    /// Create an encoder that writes base + enhancement layers.
    pub fn new() -> Self {
        PassthroughEncoder { enhancement: true }
    }

    /// Toggle the full-precision enhancement layer (on by default).
    /// Base-only files are smaller and decode at 16-bit quality.
    pub fn with_enhancement(mut self, enhancement: bool) -> Self {
        self.enhancement = enhancement;
        self
    }
}

impl Default for PassthroughEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl NafEncoder for PassthroughEncoder {
    fn encode(&mut self, audio: &AudioBuffer) -> Result<EncodedAudio, CodecError> {
        let samples = audio.samples();

        let mut base = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            base.extend_from_slice(&f32_to_i16(s).to_le_bytes());
        }
        let mut layers = vec![EncodedLayer {
            desc: LayerDesc {
                id: 0,
                kind: LayerKind::Base,
                flags: 0,
            },
            payload: base,
        }];

        if self.enhancement {
            let mut full = Vec::with_capacity(samples.len() * 4);
            for &s in samples {
                full.extend_from_slice(&s.to_le_bytes());
            }
            layers.push(EncodedLayer {
                desc: LayerDesc {
                    id: 1,
                    kind: LayerKind::Enhancement,
                    flags: 0,
                },
                payload: full,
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
    expected_samples: usize,
}

/// Progressive decoder for the `pcm-passthrough` codec.
#[derive(Debug, Default)]
pub struct PassthroughDecoder {
    params: Option<StreamParams>,
    base: Option<Vec<f32>>,
    enhancement: Option<Vec<f32>>,
}

impl PassthroughDecoder {
    /// Create a decoder; call [`NafDecoder::begin`] before use.
    pub fn new() -> Self {
        Self::default()
    }

    fn params(&self) -> Result<StreamParams, CodecError> {
        self.params.ok_or(CodecError::NotStarted)
    }
}

impl NafDecoder for PassthroughDecoder {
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
        let expected_samples = header
            .duration_frames
            .checked_mul(u64::from(header.channels))
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| {
                CodecError::InvalidPayload("duration × channels overflows".into())
            })?;
        self.params = Some(StreamParams {
            sample_rate: header.sample_rate,
            channels: header.channels,
            expected_samples,
        });
        self.base = None;
        self.enhancement = None;
        Ok(())
    }

    fn push_layer(&mut self, desc: LayerDesc, payload: &[u8]) -> Result<(), CodecError> {
        let params = self.params()?;
        match desc.kind {
            LayerKind::Base => {
                if payload.len() != params.expected_samples * 2 {
                    return Err(CodecError::InvalidPayload(format!(
                        "base layer has {} bytes, expected {}",
                        payload.len(),
                        params.expected_samples * 2
                    )));
                }
                let samples = payload
                    .chunks_exact(2)
                    .map(|c| i16_to_f32(i16::from_le_bytes([c[0], c[1]])))
                    .collect();
                self.base = Some(samples);
            }
            LayerKind::Enhancement => {
                if payload.len() != params.expected_samples * 4 {
                    return Err(CodecError::InvalidPayload(format!(
                        "enhancement layer has {} bytes, expected {}",
                        payload.len(),
                        params.expected_samples * 4
                    )));
                }
                let samples = payload
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                self.enhancement = Some(samples);
            }
            // Forward compatibility: layers from future codec versions are
            // ignored, never an error.
            LayerKind::Other(_) => {}
        }
        Ok(())
    }

    fn reconstruct(&mut self) -> Result<AudioBuffer, CodecError> {
        let params = self.params()?;
        let samples = self
            .enhancement
            .as_ref()
            .or(self.base.as_ref())
            .ok_or(CodecError::MissingBaseLayer)?
            .clone();
        AudioBuffer::new(params.sample_rate, params.channels, samples)
            .map_err(CodecError::Container)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone() -> AudioBuffer {
        let samples: Vec<f32> = (0..2048)
            .map(|i| (i as f32 / 64.0).sin() * 0.8)
            .collect();
        AudioBuffer::new(48_000, 2, samples).expect("valid buffer")
    }

    #[test]
    fn progressive_reconstruction_improves_to_exact() {
        let audio = tone();
        let encoded = PassthroughEncoder::new().encode(&audio).expect("encodes");
        assert_eq!(encoded.layers.len(), 2);
        assert_eq!(encoded.layers[0].desc.kind, LayerKind::Base);

        let mut header = encoded.to_header();
        header.layer_count = encoded.layers.len() as u16;

        let mut decoder = PassthroughDecoder::new();
        decoder.begin(&header).expect("begin succeeds");

        // Base only: 16-bit quality.
        decoder
            .push_layer(encoded.layers[0].desc, &encoded.layers[0].payload)
            .expect("base pushes");
        let coarse = decoder.reconstruct().expect("base reconstructs");
        let max_err = coarse
            .samples()
            .iter()
            .zip(audio.samples())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err > 0.0, "16-bit base cannot be bit-exact");
        assert!(max_err <= 1.0 / 32768.0, "base error {max_err} too large");

        // With enhancement: bit-exact.
        decoder
            .push_layer(encoded.layers[1].desc, &encoded.layers[1].payload)
            .expect("enhancement pushes");
        assert_eq!(
            decoder.reconstruct().expect("full reconstructs"),
            audio
        );
    }

    #[test]
    fn ignores_unknown_layer_kinds() {
        let audio = tone();
        let encoded = PassthroughEncoder::new()
            .with_enhancement(false)
            .encode(&audio)
            .expect("encodes");
        let mut header = encoded.to_header();
        header.layer_count = 1;

        let mut decoder = PassthroughDecoder::new();
        decoder.begin(&header).expect("begin succeeds");
        decoder
            .push_layer(encoded.layers[0].desc, &encoded.layers[0].payload)
            .expect("base pushes");
        decoder
            .push_layer(
                LayerDesc {
                    id: 9,
                    kind: LayerKind::Other(77),
                    flags: 0,
                },
                b"data from the future",
            )
            .expect("unknown kinds are ignored, not rejected");
        assert!(decoder.reconstruct().is_ok());
    }

    #[test]
    fn rejects_use_before_begin() {
        let mut decoder = PassthroughDecoder::new();
        assert!(matches!(
            decoder.reconstruct(),
            Err(CodecError::NotStarted)
        ));
    }

    #[test]
    fn rejects_wrong_payload_size() {
        let audio = tone();
        let encoded = PassthroughEncoder::new().encode(&audio).expect("encodes");
        let mut header = encoded.to_header();
        header.layer_count = 2;

        let mut decoder = PassthroughDecoder::new();
        decoder.begin(&header).expect("begin succeeds");
        assert!(matches!(
            decoder.push_layer(encoded.layers[0].desc, b"too short"),
            Err(CodecError::InvalidPayload(_))
        ));
    }
}

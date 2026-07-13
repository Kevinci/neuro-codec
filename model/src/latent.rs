//! The latent tensor type and the stream context it is decoded within.

use neuroaudio_core::AudioBuffer;

use crate::error::ModelError;

/// A latent representation of audio: an owned tensor with explicit shape.
///
/// The meaning of the axes is model-defined (e.g. `[time, features]`);
/// [`Latent::validate`] only checks internal consistency. Latents are
/// deliberately plain `f32` buffers, **not** framework tensor types —
/// copying at the backend boundary buys total ML-framework independence
/// (decision D7 in `docs/architecture.md`).
#[derive(Debug, Clone, PartialEq)]
pub struct Latent {
    /// Size of each axis, outermost first.
    pub shape: Vec<usize>,
    /// Row-major tensor data; `data.len()` must equal the product of
    /// `shape`.
    pub data: Vec<f32>,
}

impl Latent {
    /// Create a latent, checking that `data` matches `shape`.
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self, ModelError> {
        let latent = Latent { shape, data };
        latent.validate()?;
        Ok(latent)
    }

    /// Verify that the data length equals the product of the shape.
    pub fn validate(&self) -> Result<(), ModelError> {
        let expected = self
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d));
        if expected != Some(self.data.len()) {
            return Err(ModelError::ShapeMismatch {
                shape: self.shape.clone(),
                data_len: self.data.len(),
            });
        }
        Ok(())
    }
}

/// The stream parameters a latent is decoded within.
///
/// Decoders receive this *beside* the latents rather than finding it
/// inside them: latents stay pure tensors, and in a `.naf` pipeline these
/// values come from the container header — the single source of truth.
/// (This is the direct product of the Milestone 2 lesson that the
/// PCM↔latent mapping cannot be reconstructed from a bare tensor.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamInfo {
    /// Sample rate of the decoded audio in Hz.
    pub sample_rate: u32,
    /// Number of interleaved channels.
    pub channels: u16,
    /// Total duration in sample frames.
    pub frames: u64,
}

impl StreamInfo {
    /// Describe an existing PCM buffer.
    pub fn of(audio: &AudioBuffer) -> Self {
        StreamInfo {
            sample_rate: audio.sample_rate(),
            channels: audio.channels(),
            frames: audio.frames(),
        }
    }

    /// Total interleaved sample count (`frames × channels`), checked
    /// against address-space overflow.
    pub fn samples(&self) -> Result<usize, ModelError> {
        self.frames
            .checked_mul(u64::from(self.channels))
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| {
                ModelError::InvalidConfig("stream size overflows memory limits".into())
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latent_validates_shape() {
        assert!(Latent::new(vec![2, 3], vec![0.0; 6]).is_ok());
        assert!(matches!(
            Latent::new(vec![2, 3], vec![0.0; 5]),
            Err(ModelError::ShapeMismatch { .. })
        ));
        // Overflowing shape products must not panic.
        assert!(Latent::new(vec![usize::MAX, 2], vec![]).is_err());
    }

    #[test]
    fn stream_info_of_buffer() {
        let audio = AudioBuffer::new(48_000, 2, vec![0.0; 200]).expect("valid buffer");
        let info = StreamInfo::of(&audio);
        assert_eq!(info.frames, 100);
        assert_eq!(info.samples().expect("fits"), 200);
    }
}

//! In-memory PCM representation shared by every crate in the workspace.
//!
//! **Design:** one canonical interchange type, [`AudioBuffer`], holding
//! interleaved `f32` samples in `[-1.0, 1.0]`.
//!
//! Why `f32` and why interleaved:
//!
//! * `f32` is the lingua franca of both DSP and neural inference — every
//!   candidate ML backend (Burn, Candle, ONNX Runtime) consumes it natively,
//!   and integer formats convert to and from it losslessly enough for
//!   research purposes.
//! * Interleaved matches what audio hardware, WAV files, and most playback
//!   APIs expect, so the common path needs no re-layout.
//!
//! **Future research ideas:** planar views for per-channel model input;
//! zero-copy slices over memory-mapped files; sample-rate newtypes to
//! prevent unit mix-ups.
//!
//! **Limitations:** the buffer owns its samples (`Vec<f32>`); streaming
//! decoders that want to reuse allocations should hold their own scratch
//! buffers and construct `AudioBuffer`s at the boundary.

use crate::error::NafError;

/// Interleaved 32-bit float PCM audio.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBuffer {
    sample_rate: u32,
    channels: u16,
    samples: Vec<f32>,
}

impl AudioBuffer {
    /// Create a buffer from interleaved samples.
    ///
    /// # Errors
    ///
    /// Returns [`NafError::Invalid`] if `sample_rate` or `channels` is zero,
    /// or if `samples.len()` is not a multiple of `channels`.
    pub fn new(sample_rate: u32, channels: u16, samples: Vec<f32>) -> Result<Self, NafError> {
        if sample_rate == 0 {
            return Err(NafError::Invalid("sample rate must be non-zero".into()));
        }
        if channels == 0 {
            return Err(NafError::Invalid("channel count must be non-zero".into()));
        }
        if !samples.len().is_multiple_of(channels as usize) {
            return Err(NafError::Invalid(format!(
                "sample count {} is not a multiple of channel count {}",
                samples.len(),
                channels
            )));
        }
        Ok(AudioBuffer {
            sample_rate,
            channels,
            samples,
        })
    }

    /// Sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Number of interleaved channels.
    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// Interleaved samples in `[-1.0, 1.0]`.
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Consume the buffer, returning the interleaved samples.
    pub fn into_samples(self) -> Vec<f32> {
        self.samples
    }

    /// Number of sample frames (samples per channel).
    pub fn frames(&self) -> u64 {
        (self.samples.len() / self.channels as usize) as u64
    }

    /// Duration in seconds.
    pub fn duration_secs(&self) -> f64 {
        self.frames() as f64 / self.sample_rate as f64
    }
}

/// Convert a signed 16-bit sample to float in `[-1.0, 1.0)`.
///
/// Uses the symmetric `/ 32768` convention; the exact inverse of
/// [`f32_to_i16`] for all `i16` inputs.
pub fn i16_to_f32(sample: i16) -> f32 {
    f32::from(sample) / 32768.0
}

/// Convert a float sample to signed 16-bit with rounding and clamping.
///
/// `NaN` maps to `0`; out-of-range values saturate.
pub fn f32_to_i16(sample: f32) -> i16 {
    let scaled = (sample * 32768.0).round();
    if scaled.is_nan() {
        return 0;
    }
    scaled.clamp(-32768.0, 32767.0) as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i16_conversion_roundtrips_exactly() {
        for s in [i16::MIN, -12345, -1, 0, 1, 12345, i16::MAX] {
            assert_eq!(f32_to_i16(i16_to_f32(s)), s);
        }
    }

    #[test]
    fn f32_to_i16_saturates_and_handles_nan() {
        assert_eq!(f32_to_i16(2.0), i16::MAX);
        assert_eq!(f32_to_i16(-2.0), i16::MIN);
        assert_eq!(f32_to_i16(f32::NAN), 0);
    }

    #[test]
    fn buffer_validates_shape() {
        assert!(AudioBuffer::new(48_000, 2, vec![0.0; 3]).is_err());
        assert!(AudioBuffer::new(0, 2, vec![]).is_err());
        assert!(AudioBuffer::new(48_000, 0, vec![]).is_err());
        let buf = AudioBuffer::new(48_000, 2, vec![0.0; 96_000]).expect("valid buffer");
        assert_eq!(buf.frames(), 48_000);
        assert!((buf.duration_secs() - 1.0).abs() < 1e-9);
    }
}

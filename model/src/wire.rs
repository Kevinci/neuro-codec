//! The latent wire format: one canonical byte encoding for embedding a
//! [`Latent`] in a `.naf` layer payload.
//!
//! Defined here (not per-codec) so every neural codec serializes latents
//! the same way; the prose spec lives in `spec/latent-wire-v1.md`.
//!
//! **Layout** (little-endian):
//!
//! ```text
//! version:      u8            (currently 1)
//! quantization: u8            (0 = f32, 1 = i16 block-scaled)
//! ndim:         u8            (≤ 8)
//! reserved:     u8            (0)
//! dims:         u32 × ndim
//! data:
//!   f32:              f32 LE × n
//!   i16 block-scaled: scale f32 LE, then i16 LE × n
//! ```
//!
//! No checksum: `.naf` layer chunks already CRC their payloads — the
//! container owns integrity, this format owns meaning.
//!
//! **Limits:** at most [`MAX_DIMS`] axes and [`MAX_ELEMENTS`] elements, so
//! corrupt or hostile payloads cannot force pathological allocations.

use crate::error::ModelError;
use crate::latent::Latent;

/// Wire-format version written by this library.
pub const WIRE_VERSION: u8 = 1;

/// Maximum number of tensor axes.
pub const MAX_DIMS: usize = 8;

/// Maximum number of tensor elements (2²⁸ ≈ 268 M ⇒ ≤ 1 GiB as f32).
pub const MAX_ELEMENTS: usize = 1 << 28;

/// How latent data is packed on the wire.
///
/// In memory latents are always `f32`; quantization is purely a wire-side
/// size/precision trade — the same trade the `dummy-latent` codec
/// validated in Milestone 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Quantization {
    /// Raw `f32` little-endian values — lossless, 4 bytes per element.
    F32,
    /// `i16` values with one shared `f32` scale (`value = q / 32767 ×
    /// scale`, `scale = max |value|`) — half the size, ~90 dB SNR.
    I16BlockScaled,
}

impl Quantization {
    /// Wire encoding of this quantization.
    pub fn to_u8(self) -> u8 {
        match self {
            Quantization::F32 => 0,
            Quantization::I16BlockScaled => 1,
        }
    }

    /// Decode from the wire representation; `None` for unknown values.
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Quantization::F32),
            1 => Some(Quantization::I16BlockScaled),
            _ => None,
        }
    }
}

impl Latent {
    /// Serialize to the wire format documented at module level.
    ///
    /// # Errors
    ///
    /// [`ModelError::Wire`] if the shape exceeds the wire limits;
    /// [`ModelError::ShapeMismatch`] if the latent is internally
    /// inconsistent.
    pub fn to_bytes(&self, quantization: Quantization) -> Result<Vec<u8>, ModelError> {
        self.validate()?;
        if self.shape.len() > MAX_DIMS {
            return Err(ModelError::Wire(format!(
                "{} axes exceed the wire limit of {MAX_DIMS}",
                self.shape.len()
            )));
        }
        if self.data.len() > MAX_ELEMENTS {
            return Err(ModelError::Wire(format!(
                "{} elements exceed the wire limit of {MAX_ELEMENTS}",
                self.data.len()
            )));
        }
        if self.shape.iter().any(|&d| d > u32::MAX as usize) {
            return Err(ModelError::Wire("axis length exceeds u32".into()));
        }

        let mut out = Vec::with_capacity(4 + self.shape.len() * 4 + self.data.len() * 4);
        out.push(WIRE_VERSION);
        out.push(quantization.to_u8());
        out.push(self.shape.len() as u8);
        out.push(0); // reserved
        for &dim in &self.shape {
            out.extend_from_slice(&(dim as u32).to_le_bytes());
        }
        match quantization {
            Quantization::F32 => {
                for &v in &self.data {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Quantization::I16BlockScaled => {
                let max = self.data.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let scale = if max > 0.0 && max.is_finite() { max } else { 1.0 };
                out.extend_from_slice(&scale.to_le_bytes());
                for &v in &self.data {
                    let q = (v / scale * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
                    out.extend_from_slice(&q.to_le_bytes());
                }
            }
        }
        Ok(out)
    }

    /// Parse the wire format documented at module level.
    ///
    /// # Errors
    ///
    /// [`ModelError::Wire`] on framing, version, quantization or limit
    /// violations.
    pub fn from_bytes(bytes: &[u8]) -> Result<Latent, ModelError> {
        if bytes.len() < 4 {
            return Err(ModelError::Wire("shorter than the 4-byte header".into()));
        }
        if bytes[0] != WIRE_VERSION {
            return Err(ModelError::Wire(format!(
                "unsupported wire version {}",
                bytes[0]
            )));
        }
        let quantization = Quantization::from_u8(bytes[1])
            .ok_or_else(|| ModelError::Wire(format!("unknown quantization {}", bytes[1])))?;
        let ndim = bytes[2] as usize;
        if ndim > MAX_DIMS {
            return Err(ModelError::Wire(format!(
                "{ndim} axes exceed the wire limit of {MAX_DIMS}"
            )));
        }

        let dims_end = 4 + ndim * 4;
        if bytes.len() < dims_end {
            return Err(ModelError::Wire("truncated shape".into()));
        }
        let mut shape = Vec::with_capacity(ndim);
        let mut elements = 1usize;
        for i in 0..ndim {
            let dim = u32::from_le_bytes(
                bytes[4 + i * 4..8 + i * 4]
                    .try_into()
                    .expect("slice length is 4"),
            ) as usize;
            elements = elements
                .checked_mul(dim)
                .filter(|&n| n <= MAX_ELEMENTS)
                .ok_or_else(|| {
                    ModelError::Wire(format!("element count exceeds the limit of {MAX_ELEMENTS}"))
                })?;
            shape.push(dim);
        }

        let body = &bytes[dims_end..];
        let data = match quantization {
            Quantization::F32 => {
                if body.len() != elements * 4 {
                    return Err(ModelError::Wire(format!(
                        "f32 body has {} bytes, expected {}",
                        body.len(),
                        elements * 4
                    )));
                }
                body.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            }
            Quantization::I16BlockScaled => {
                if body.len() != 4 + elements * 2 {
                    return Err(ModelError::Wire(format!(
                        "i16 body has {} bytes, expected {}",
                        body.len(),
                        4 + elements * 2
                    )));
                }
                let scale =
                    f32::from_le_bytes(body[0..4].try_into().expect("slice length is 4"));
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(ModelError::Wire(format!("invalid scale factor {scale}")));
                }
                body[4..]
                    .chunks_exact(2)
                    .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32767.0 * scale)
                    .collect()
            }
        };

        Latent::new(shape, data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_latent() -> Latent {
        let data: Vec<f32> = (0..600).map(|i| ((i as f32) / 41.0).sin() * 0.7).collect();
        Latent::new(vec![300, 2], data).expect("valid latent")
    }

    #[test]
    fn f32_roundtrip_is_exact() {
        let latent = sample_latent();
        let bytes = latent.to_bytes(Quantization::F32).expect("serializes");
        assert_eq!(Latent::from_bytes(&bytes).expect("parses"), latent);
    }

    #[test]
    fn i16_roundtrip_is_tight_and_half_size() {
        let latent = sample_latent();
        let f32_bytes = latent.to_bytes(Quantization::F32).expect("serializes");
        let i16_bytes = latent
            .to_bytes(Quantization::I16BlockScaled)
            .expect("serializes");
        assert!(i16_bytes.len() < f32_bytes.len() * 6 / 10);

        let parsed = Latent::from_bytes(&i16_bytes).expect("parses");
        assert_eq!(parsed.shape, latent.shape);
        let max_err = parsed
            .data
            .iter()
            .zip(&latent.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 0.7 / 32767.0 * 1.01, "max error {max_err}");
    }

    #[test]
    fn zero_dimensional_and_empty_latents_roundtrip() {
        let scalarish = Latent::new(vec![], vec![0.5]).expect("valid latent");
        let bytes = scalarish.to_bytes(Quantization::F32).expect("serializes");
        assert_eq!(Latent::from_bytes(&bytes).expect("parses"), scalarish);

        let empty = Latent::new(vec![0, 4], vec![]).expect("valid latent");
        let bytes = empty.to_bytes(Quantization::F32).expect("serializes");
        assert_eq!(Latent::from_bytes(&bytes).expect("parses"), empty);
    }

    #[test]
    fn rejects_malformed_wire_data() {
        let good = sample_latent()
            .to_bytes(Quantization::F32)
            .expect("serializes");

        assert!(Latent::from_bytes(&good[..3]).is_err()); // header cut
        assert!(Latent::from_bytes(&good[..good.len() - 1]).is_err()); // body cut

        let mut bad_version = good.clone();
        bad_version[0] = 99;
        assert!(Latent::from_bytes(&bad_version).is_err());

        let mut bad_quant = good.clone();
        bad_quant[1] = 99;
        assert!(Latent::from_bytes(&bad_quant).is_err());

        let mut trailing = good.clone();
        trailing.push(0);
        assert!(Latent::from_bytes(&trailing).is_err());

        // Allocation bomb: huge dims must be rejected before allocating.
        let mut bomb = vec![WIRE_VERSION, 0, 2, 0];
        bomb.extend_from_slice(&u32::MAX.to_le_bytes());
        bomb.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(Latent::from_bytes(&bomb).is_err());
    }
}

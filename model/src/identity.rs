//! Model identity: descriptors and the content-derived 16-byte `model_id`
//! stored in `.naf` headers.
//!
//! **Policy:** a model's identity is derived from its *content* (name,
//! version, weight bytes) via [`derive_model_id`], so two builds of the
//! same weights agree on the id and any weight change produces a new id —
//! a file can never silently decode against the wrong model.
//!
//! **Why FNV-1a-128 and not SHA-256:** the id is an identifier, not a
//! security boundary; FNV-1a is ~10 lines, dependency-free (decision D2),
//! deterministic across platforms, and 128 bits is ample collision
//! resistance for a model registry. The id is an opaque 16-byte value in
//! the format, so switching to a cryptographic hash later requires no
//! format change. Do **not** rely on it to defend against adversarially
//! crafted collisions.

/// Identity of a neural model, as referenced by `.naf` files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDescriptor {
    /// 16-byte model identifier stored in the file header's `model_id`
    /// field; derive it with [`derive_model_id`].
    pub id: [u8; 16],
    /// Human-readable model name.
    pub name: String,
    /// Model version. Files record only `id`, so an output-incompatible
    /// new version automatically gets a new id via [`derive_model_id`].
    pub version: u32,
}

/// Derive a 16-byte model id from the model's name, version and weight
/// bytes (FNV-1a, 128-bit).
///
/// The all-zero id means "no model" in the container format; in the
/// astronomically unlikely event the hash lands there, it is nudged to a
/// non-zero value.
pub fn derive_model_id(name: &str, version: u32, weights: &[u8]) -> [u8; 16] {
    const FNV_OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    const FNV_PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013B;

    let mut hash = FNV_OFFSET;
    let mut eat = |bytes: &[u8]| {
        for &byte in bytes {
            hash ^= u128::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    };
    eat(name.as_bytes());
    eat(&[0]); // separator: ("ab", 1) must differ from ("a", …)
    eat(&version.to_le_bytes());
    eat(&[0]);
    eat(weights);

    let mut id = hash.to_le_bytes();
    if id == [0u8; 16] {
        id[0] = 1; // never collide with the container's NO_MODEL sentinel
    }
    id
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_deterministic_and_content_sensitive() {
        let a = derive_model_id("net", 1, &[1, 2, 3]);
        assert_eq!(a, derive_model_id("net", 1, &[1, 2, 3]));
        assert_ne!(a, derive_model_id("net", 2, &[1, 2, 3])); // version
        assert_ne!(a, derive_model_id("ne", 1, &[1, 2, 3])); // name
        assert_ne!(a, derive_model_id("net", 1, &[1, 2, 4])); // weights
        assert_ne!(a, [0u8; 16]);
    }

    #[test]
    fn id_is_pinned_across_refactors() {
        // Golden value: if this changes, every published model id changes.
        // Never "fix" this test by updating the constant without bumping
        // the surrounding policy documentation.
        assert_eq!(
            derive_model_id("decimation-autoencoder", 1, &[16, 4, 1]),
            [
                0xd0, 0xfe, 0x36, 0xdd, 0x48, 0x11, 0x0c, 0x52, 0xbd, 0x56, 0x85, 0xb2, 0xfd,
                0x41, 0x06, 0x01
            ]
        );
    }
}

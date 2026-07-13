//! Container metadata: an ordered set of string-keyed binary values.
//!
//! **Design:** keys are UTF-8 strings, values are opaque bytes, storage is a
//! `BTreeMap` so serialization is deterministic (same metadata → same bytes,
//! which keeps files reproducible and golden tests stable). Values are bytes
//! rather than strings so future extensions (cover art, model manifests,
//! loudness data) need no format change.
//!
//! Well-known textual keys live in [`keys`]; application-specific keys
//! should use reverse-DNS names (`com.example.mykey`) to avoid collisions.
//!
//! **Wire form** (inside the `META` block, see `spec/naf-v1.md`):
//!
//! ```text
//! entry_count: u32
//! repeat entry_count times:
//!     key_len:   u16   key:   UTF-8 bytes
//!     value_len: u32   value: raw bytes
//! ```
//!
//! **Limitations:** the whole block is loaded into memory (capped at
//! 64 MiB); no incremental access. Fine for research-scale metadata.

use std::collections::BTreeMap;

use crate::error::NafError;

/// Well-known metadata keys.
///
/// Readers must treat unknown keys as opaque and preserve them when
/// rewriting a file.
pub mod keys {
    /// Track title (UTF-8).
    pub const TITLE: &str = "title";
    /// Artist name (UTF-8).
    pub const ARTIST: &str = "artist";
    /// Album name (UTF-8).
    pub const ALBUM: &str = "album";
    /// Free-form comment (UTF-8).
    pub const COMMENT: &str = "comment";
    /// Name and version of the encoding software (UTF-8).
    pub const ENCODER: &str = "encoder";
}

/// An ordered, string-keyed collection of binary metadata values.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Metadata {
    entries: BTreeMap<String, Vec<u8>>,
}

impl Metadata {
    /// Create an empty metadata set.
    pub fn new() -> Self {
        Self::default()
    }

    /// `true` if there are no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Insert or replace an entry.
    pub fn set(&mut self, key: impl Into<String>, value: impl Into<Vec<u8>>) {
        self.entries.insert(key.into(), value.into());
    }

    /// Raw bytes of an entry, if present.
    pub fn get(&self, key: &str) -> Option<&[u8]> {
        self.entries.get(key).map(Vec::as_slice)
    }

    /// Entry value as UTF-8, if present and valid UTF-8.
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(|v| std::str::from_utf8(v).ok())
    }

    /// Iterate over all entries in deterministic (sorted-key) order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &[u8])> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v.as_slice()))
    }

    /// Serialize to the wire form documented at module level.
    pub fn to_payload(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for (key, value) in &self.entries {
            out.extend_from_slice(&(key.len() as u16).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&(value.len() as u32).to_le_bytes());
            out.extend_from_slice(value);
        }
        out
    }

    /// Parse the wire form documented at module level.
    ///
    /// # Errors
    ///
    /// Returns [`NafError::Invalid`] on truncated entries or non-UTF-8 keys.
    pub fn from_payload(payload: &[u8]) -> Result<Self, NafError> {
        let mut entries = BTreeMap::new();
        let mut pos = 0usize;

        let take = |pos: &mut usize, n: usize| -> Result<&[u8], NafError> {
            let end = pos
                .checked_add(n)
                .filter(|&end| end <= payload.len())
                .ok_or_else(|| NafError::Invalid("metadata payload truncated".into()))?;
            let slice = &payload[*pos..end];
            *pos = end;
            Ok(slice)
        };

        let count_bytes = take(&mut pos, 4)?;
        let count = u32::from_le_bytes(count_bytes.try_into().expect("slice length is 4"));

        for _ in 0..count {
            let key_len = u16::from_le_bytes(take(&mut pos, 2)?.try_into().expect("len 2"));
            let key = std::str::from_utf8(take(&mut pos, key_len as usize)?)
                .map_err(|_| NafError::Invalid("metadata key is not UTF-8".into()))?
                .to_owned();
            let value_len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().expect("len 4"));
            let value = take(&mut pos, value_len as usize)?.to_vec();
            entries.insert(key, value);
        }

        if pos != payload.len() {
            return Err(NafError::Invalid(
                "metadata payload has trailing garbage".into(),
            ));
        }
        Ok(Metadata { entries })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payload_roundtrip() {
        let mut meta = Metadata::new();
        meta.set(keys::TITLE, "Test Tone");
        meta.set(keys::ARTIST, "NeuroAudio");
        meta.set("com.example.binary", vec![0u8, 255, 128]);

        let parsed = Metadata::from_payload(&meta.to_payload()).expect("roundtrip parses");
        assert_eq!(parsed, meta);
        assert_eq!(parsed.get_str(keys::TITLE), Some("Test Tone"));
        assert_eq!(parsed.get("com.example.binary"), Some(&[0u8, 255, 128][..]));
    }

    #[test]
    fn serialization_is_deterministic() {
        let mut a = Metadata::new();
        a.set("b", "2");
        a.set("a", "1");
        let mut b = Metadata::new();
        b.set("a", "1");
        b.set("b", "2");
        assert_eq!(a.to_payload(), b.to_payload());
    }

    #[test]
    fn rejects_truncated_payload() {
        let mut meta = Metadata::new();
        meta.set(keys::TITLE, "Test");
        let payload = meta.to_payload();
        assert!(Metadata::from_payload(&payload[..payload.len() - 1]).is_err());
    }

    #[test]
    fn rejects_trailing_garbage() {
        let mut payload = Metadata::new().to_payload();
        payload.push(0);
        assert!(Metadata::from_payload(&payload).is_err());
    }
}

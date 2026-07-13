//! Generic on-device model store: raw model bytes addressed by 16-byte
//! `model_id`.
//!
//! **Design (decision D15/D16):** the store is deliberately *model-kind
//! agnostic* — it stores and returns opaque bytes keyed by id. Each codec
//! knows which model kind it uses and parses the bytes with that model's
//! own `from_bytes`. This lets several model families (linear, MLP, future
//! Candle/ONNX) share one device directory without the store depending on
//! any of them. The container references a model by id; the device holds
//! the bytes.
//!
//! Default location: `$NEUROAUDIO_MODEL_STORE`, else
//! `$HOME/.neuroaudio/models`, else `./neuroaudio-models`.

use std::path::{Path, PathBuf};

/// Lowercase hex of a 16-byte model id (its file-name stem).
pub fn hex(id: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in id {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// A directory of stored model files (`<hex-id>.nafmodel`).
#[derive(Debug, Clone)]
pub struct ModelStore {
    root: PathBuf,
}

impl ModelStore {
    /// Use `root` as the store directory (created on first save).
    pub fn open(root: impl Into<PathBuf>) -> Self {
        ModelStore { root: root.into() }
    }

    /// The default on-device store location (see module docs).
    pub fn default_location() -> Self {
        if let Ok(explicit) = std::env::var("NEUROAUDIO_MODEL_STORE") {
            return ModelStore::open(explicit);
        }
        if let Ok(home) = std::env::var("HOME") {
            return ModelStore::open(Path::new(&home).join(".neuroaudio").join("models"));
        }
        ModelStore::open("neuroaudio-models")
    }

    /// The store's root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// File path a model with the given id is (or would be) stored at.
    pub fn path_for(&self, model_id: &[u8; 16]) -> PathBuf {
        self.root.join(format!("{}.nafmodel", hex(model_id)))
    }

    /// Write raw model bytes into the store, creating the directory if
    /// needed. Returns the file path.
    pub fn save(&self, model_id: &[u8; 16], bytes: &[u8]) -> std::io::Result<PathBuf> {
        std::fs::create_dir_all(&self.root)?;
        let path = self.path_for(model_id);
        std::fs::write(&path, bytes)?;
        Ok(path)
    }

    /// Read the raw model bytes for the given id.
    pub fn load(&self, model_id: &[u8; 16]) -> std::io::Result<Vec<u8>> {
        std::fs::read(self.path_for(model_id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_and_load_roundtrip() {
        let dir = std::env::temp_dir().join(format!("naf-model-store-{}", std::process::id()));
        let store = ModelStore::open(&dir);
        let id = [0xABu8; 16];
        store.save(&id, b"model bytes").expect("saves");
        assert_eq!(store.load(&id).expect("loads"), b"model bytes");
        assert!(store.load(&[0u8; 16]).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hex_is_32_chars() {
        assert_eq!(hex(&[0u8; 16]).len(), 32);
        assert_eq!(hex(&[255u8; 16]), "ffffffffffffffffffffffffffffffff");
    }
}

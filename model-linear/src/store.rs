//! On-device model store: a directory of trained models addressed by their
//! 16-byte `model_id`.
//!
//! **Design (decision D15):** the store realizes the "foundation model on
//! the device" idea in miniature. A `.naf` file records only latents and a
//! `model_id`; the model itself lives here, once, and is shared by every
//! file that references it. The neural codec's decoder resolves the model
//! from the default store when it opens a file, so the container stays tiny
//! and framework-agnostic.
//!
//! The default location is `$NEUROAUDIO_MODEL_STORE`, else
//! `$HOME/.neuroaudio/models`, else `./neuroaudio-models`. This is a
//! resource directory, not global mutable state — the resolution is a pure
//! function of the environment.

use std::path::{Path, PathBuf};

use neuroaudio_model::ModelError;

use crate::model::LinearAutoencoder;

/// A directory of stored models.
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

    /// Write `model` into the store, creating the directory if needed.
    /// Returns the file path.
    pub fn save(&self, model: &LinearAutoencoder) -> Result<PathBuf, ModelError> {
        std::fs::create_dir_all(&self.root).map_err(|e| {
            ModelError::Backend(format!("cannot create model store {}: {e}", self.root.display()))
        })?;
        let path = self.path_for(&model.descriptor().id);
        std::fs::write(&path, model.to_bytes())
            .map_err(|e| ModelError::Backend(format!("cannot write {}: {e}", path.display())))?;
        Ok(path)
    }

    /// Load the model with the given id, verifying the file's content
    /// actually hashes to that id.
    pub fn load(&self, model_id: &[u8; 16]) -> Result<LinearAutoencoder, ModelError> {
        let path = self.path_for(model_id);
        let bytes = std::fs::read(&path).map_err(|e| {
            ModelError::Backend(format!(
                "model {} not found in store {}: {e}",
                hex(model_id),
                self.root.display()
            ))
        })?;
        let model = LinearAutoencoder::from_bytes(&bytes)?;
        if &model.descriptor().id != model_id {
            return Err(ModelError::Backend(format!(
                "model file {} does not match its id",
                path.display()
            )));
        }
        Ok(model)
    }
}

use neuroaudio_model::traits::ModelIdentity;

/// Lowercase hex of a model id.
pub fn hex(id: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in id {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Config;
    use neuroaudio_core::AudioBuffer;

    fn tiny_model() -> LinearAutoencoder {
        let samples: Vec<f32> = (0..2000).map(|i| (i as f32 / 9.0).sin() * 0.5).collect();
        let audio = AudioBuffer::new(16_000, 1, samples).expect("valid buffer");
        LinearAutoencoder::fit(
            &[audio],
            Config {
                frame_len: 64,
                hop: 32,
                levels: vec![4, 8],
            },
            20,
        )
        .expect("trains")
    }

    #[test]
    fn save_then_load_by_id() {
        let dir = std::env::temp_dir().join(format!("naf-store-test-{}", std::process::id()));
        let store = ModelStore::open(&dir);
        let model = tiny_model();
        let id = model.descriptor().id;

        store.save(&model).expect("saves");
        let loaded = store.load(&id).expect("loads");
        assert_eq!(loaded.descriptor().id, id);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_model_is_an_error() {
        let store = ModelStore::open(std::env::temp_dir().join("naf-store-does-not-exist"));
        assert!(store.load(&[0xAB; 16]).is_err());
    }
}

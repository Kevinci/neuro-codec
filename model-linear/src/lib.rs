//! # neuroaudio-model-linear
//!
//! The **first learned NeuroAudio model** (Milestone 5, part 1): a linear
//! autoencoder trained by PCA, plus the on-device model store.
//!
//! ## Purpose
//!
//! This is the crate that turns the frozen Milestone 3 interfaces into a
//! model that actually *learns* and *reconstructs*. It proves the whole
//! vision loop end to end, in miniature:
//!
//! ```text
//! train a shared basis (the "foundation model")  ─┐
//!   → store it once on the device                  │  ModelStore
//! encode audio → tiny latent coefficients ─────────┤
//!   → a .naf file that holds only latents + model_id
//! decode: load the basis by id, reconstruct ───────┘  faithful, not invented
//! ```
//!
//! ## Design
//!
//! * **A linear autoencoder's optimal weights *are* PCA** — a classical
//!   result — so "training" is: compute the mean frame and the top
//!   principal components of a corpus of windowed frames ([`pca`]). No
//!   gradient descent, no ML framework, fully deterministic and verifiable.
//! * **Progressive for free.** PCA orders components by captured variance,
//!   so slicing the coefficient spectrum into levels gives a base layer
//!   that already carries the dominant structure and enhancement layers
//!   that add detail — exactly the container's layer model.
//! * **Faithful, not generative.** The decoder reconstructs the projection
//!   of the original onto the learned basis; it never invents content.
//!   Reconstruction error falls monotonically as levels are added and
//!   approaches zero as the basis approaches full rank.
//! * **Dependency-free (decision D15).** The first model deliberately uses
//!   no ML framework, so it always builds and can be verified here. Deeper,
//!   nonlinear models (Candle, ONNX, Burn) implement the very same
//!   [`neuroaudio_model`] traits in their own adapter crates later.
//!
//! ## Limitations
//!
//! * Linear: it captures a signal's dominant subspace, not the nonlinear
//!   structure a deep codec would. Speech reconstructs intelligibly but
//!   somewhat dulled — honest for a first model, and the baseline the
//!   nonlinear successors must beat.
//! * The basis is global (one per model), not adapted per song beyond the
//!   per-song coefficients.
//! * Latent quantization (to shrink files further) is left to the codec /
//!   wire layer; the model itself deals in `f32` coefficients.

pub mod frames;
pub mod model;
pub mod pca;
pub mod store;

pub use model::{Config, LinearAutoencoder, NAME, VERSION};
pub use store::ModelStore;

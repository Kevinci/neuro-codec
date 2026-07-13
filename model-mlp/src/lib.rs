//! # neuroaudio-model-mlp
//!
//! The **deep model** (Milestone 5, part 2): a nonlinear multilayer
//! autoencoder trained by backpropagation, behind the same
//! [`neuroaudio_model`] traits as every other NeuroAudio model.
//!
//! ## What is new versus the linear model
//!
//! The linear (PCA) model finds the best *linear* subspace in closed form.
//! This one is a genuine trained neural network: stacked dense layers with
//! `tanh` nonlinearities, learned by gradient descent (hand-written
//! backprop + Adam, [`net`]). Nonlinearity lets it capture structure a
//! linear map cannot — the direction real neural codecs take.
//!
//! Progressive layers are preserved via **ordered dropout**: during
//! training the latent is randomly truncated to a prefix, so the earliest
//! latent dimensions carry the most information and a base layer alone
//! already reconstructs usable audio.
//!
//! ## Honest scope (decision D16)
//!
//! * Hand-written, dependency-free training — verifiable here, but small
//!   and CPU-only. A briefly-trained MLP will **not** beat MP3/AAC yet;
//!   the value is a real learned nonlinear model in the pipeline.
//! * Dense (fully-connected) over frames, not convolutional. Convolutional
//!   / transformer codecs (the quality leap) belong in a future Candle or
//!   ONNX adapter behind these same traits.
//! * Reuses the linear crate's `frames` module for windowing/overlap-add.

pub mod model;
pub mod net;

pub use model::{Config, MlpAutoencoder, NAME, VERSION};

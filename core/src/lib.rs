//! # neuroaudio-core
//!
//! Core data structures and binary container I/O for the **NeuroAudio Format**
//! (`.naf`) — an experimental, AI-native, progressive audio container.
//!
//! ## Purpose
//!
//! This crate owns everything that must remain stable for a decade:
//!
//! * the on-disk binary layout ([`mod@format`]),
//! * container reading and writing ([`reader`], [`writer`]),
//! * the in-memory PCM representation shared by all other crates ([`audio`]),
//! * container metadata ([`metadata`]).
//!
//! It deliberately knows **nothing** about codecs or neural networks. A `.naf`
//! file is, from this crate's point of view, an ordered sequence of opaque
//! *layers* plus a header describing how to interpret them. Codec semantics
//! live in `neuroaudio-codec`; model semantics live in `neuroaudio-model`.
//!
//! ## Design
//!
//! * **Streaming-first.** The header and the layer table sit at the front of
//!   the file, and every layer additionally carries a self-describing chunk
//!   header, so a sequential reader (e.g. a network stream) can decode
//!   progressively without ever seeking.
//! * **Progressive by construction.** Layers are stored base-first. A decoder
//!   that stops after layer 0 produces valid (low-quality) audio.
//! * **Forward-compatible.** Unknown layer kinds and unknown metadata keys
//!   must be skipped, never rejected. Every variable-size structure is
//!   length-prefixed so readers can skip what they do not understand.
//! * **Integrity-checked.** The header, every layer payload, and the metadata
//!   block each carry a CRC-32.
//! * **Dependency-free.** Only `std` is used, so the format can eventually be
//!   read on WebAssembly, embedded targets, and inside game engines without
//!   dragging a dependency tree along.
//!
//! The authoritative byte-level description of the format lives in
//! `spec/naf-v1.md`; this crate is the reference implementation of it.
//!
//! ## Future research ideas
//!
//! * `no_std` + `alloc` support for embedded decoders.
//! * Async reader/writer variants for network streaming (Milestone 4).
//! * Chunked layers (time-sliced payloads) for live streaming and seeking.
//! * Optional per-layer compression of payload bytes.
//!
//! ## Limitations (v1)
//!
//! * Layers are monolithic: one payload per quality level, no time slicing,
//!   so seeking within a layer is codec-defined.
//! * The reader is synchronous and requires `Read + Seek`; a pure sequential
//!   reader exists conceptually but is not yet implemented.
//! * Maximum 65 535 layers and 1 GiB per layer payload.

pub mod audio;
pub mod crc32;
pub mod error;
pub mod format;
pub mod metadata;
pub mod reader;
pub mod writer;

pub use audio::AudioBuffer;
pub use error::NafError;
pub use format::{LayerDesc, LayerEntry, LayerKind, NafHeader, SampleFormat};
pub use metadata::Metadata;
pub use reader::NafReader;
pub use writer::NafWriter;
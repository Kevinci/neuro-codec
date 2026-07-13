//! Convenience functions bridging codecs and the container: write an
//! [`EncodedAudio`] to a `.naf` destination, or decode a whole file at once.
//!
//! These are the one-shot, non-progressive entry points used by the CLI and
//! by tests. Progressive, layer-at-a-time decoding lives in
//! `neuroaudio-stream`, built on the same [`crate::traits::NafDecoder`]
//! push API.

use std::io::{Read, Seek, Write};

use neuroaudio_core::{Metadata, NafReader, NafWriter};

use crate::error::CodecError;
use crate::registry::create_decoder;
use crate::traits::EncodedAudio;
use neuroaudio_core::AudioBuffer;

/// Write an encoded stream and its metadata as a complete `.naf` container.
///
/// Returns the underlying writer (positioned at the start of the file).
pub fn write_naf<W: Write + Seek>(
    destination: W,
    encoded: &EncodedAudio,
    metadata: &Metadata,
) -> Result<W, CodecError> {
    let header = encoded.to_header();
    let mut writer = NafWriter::new(destination, header, encoded.layers.len() as u16)?;
    for layer in &encoded.layers {
        writer.write_layer(layer.desc, &layer.payload)?;
    }
    Ok(writer.finish(metadata)?)
}

/// Decode a complete `.naf` container: look up the codec, feed it every
/// layer in storage order, and return the final reconstruction.
///
/// # Errors
///
/// [`CodecError::UnsupportedCodec`] if the file's codec id is not in the
/// registry, plus any container or codec error encountered along the way.
pub fn decode_all<R: Read + Seek>(reader: &mut NafReader<R>) -> Result<AudioBuffer, CodecError> {
    let header = reader.header().clone();
    let mut decoder =
        create_decoder(header.codec_id).ok_or(CodecError::UnsupportedCodec(header.codec_id))?;
    decoder.begin(&header)?;
    for index in 0..reader.layer_count() {
        let desc = reader.layers()[index].desc;
        let payload = reader.read_layer(index)?;
        decoder.push_layer(desc, &payload)?;
    }
    decoder.reconstruct()
}

//! Command-line tools for the NeuroAudio Format, shipped as two
//! identically behaving binaries: `naf` (short) and `neuroaudio` (full
//! name, per the Milestone 6 spec).
//!
//! Subcommands:
//!
//! * `info`     — inspect a `.naf` file (header, layers, metadata)
//! * `encode`   — WAV/M4A/MP3/FLAC/OGG → `.naf` (`--codec` selectable)
//! * `decode`   — `.naf` → WAV
//! * `verify`   — CRC-check every structure in a `.naf` file
//! * `play`     — progressive playback through the speakers
//! * `train`    — fit a neural (linear) model and store it on the device
//! * `gen-tone` — generate a test-tone WAV for experiments
//!
//! This crate is the only place in the workspace where third-party
//! dependencies (clap, hound, anyhow) are unconditionally allowed; the
//! libraries stay dependency-free. It is a library only so the same tool
//! can ship under two names without duplicated build targets.

use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;

use anyhow::{Context, bail};
use clap::{Parser, Subcommand, ValueEnum};

use neuroaudio_codec::dummy_latent::DummyLatentEncoder;
use neuroaudio_codec::neural::NeuralCodecEncoder;
use neuroaudio_codec::neural_mlp::NeuralMlpEncoder;
use neuroaudio_codec::passthrough::PassthroughEncoder;
use neuroaudio_codec::registry::codec_name;
use neuroaudio_codec::traits::EncodedAudio;
use neuroaudio_codec::{NafEncoder, decode_all, write_naf};
use neuroaudio_core::audio::f32_to_i16;
use neuroaudio_core::format::NO_MODEL;
use neuroaudio_core::{AudioBuffer, Metadata, NafReader};
use neuroaudio_model::ModelStore as ByteStore;
use neuroaudio_model::traits::ModelIdentity;
use neuroaudio_model_linear::{Config, LinearAutoencoder, ModelStore};
use neuroaudio_model_mlp::{Config as MlpConfig, MlpAutoencoder};

#[derive(Parser)]
#[command(name = "naf", version, about = "NeuroAudio Format reference tools")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect a .naf file: header, layer table, metadata.
    Info {
        /// The .naf file to inspect.
        file: PathBuf,
    },
    /// Encode an audio file to .naf.
    ///
    /// Input may be WAV, M4A/AAC/ALAC, MP3, FLAC or OGG; the native
    /// sample rate and channel count are preserved.
    Encode {
        /// Input audio file (wav, m4a, mp3, flac, ogg).
        input: PathBuf,
        /// Output .naf file.
        output: PathBuf,
        /// Codec to encode with.
        #[arg(long, value_enum, default_value_t = CodecChoice::Passthrough)]
        codec: CodecChoice,
        /// pcm-passthrough only: skip the full-precision enhancement layer
        /// (smaller file, 16-bit quality).
        #[arg(long)]
        no_enhancement: bool,
        /// neural codec only: hex model id (from `train`) to encode with.
        /// The model must be in the on-device store so `decode`/`play` can
        /// find it.
        #[arg(long)]
        model: Option<String>,
        /// Metadata entries as key=value (repeatable).
        #[arg(long = "meta", value_parser = parse_meta)]
        meta: Vec<(String, String)>,
    },
    /// Decode a .naf file to WAV (16-bit PCM).
    Decode {
        /// Input .naf file.
        input: PathBuf,
        /// Output WAV file.
        output: PathBuf,
    },
    /// Verify every checksum in a .naf file.
    Verify {
        /// The .naf file to verify.
        file: PathBuf,
    },
    /// Play a .naf file through the speakers, progressively.
    ///
    /// With --bandwidth-kbps the layers arrive as if streamed over a slow
    /// connection: playback starts on the base layer and you can hear the
    /// quality improve as enhancement layers arrive.
    Play {
        /// The .naf file to play.
        file: PathBuf,
        /// Simulate a connection with this bandwidth (kilobits/second).
        #[arg(long)]
        bandwidth_kbps: Option<u32>,
    },
    /// Train a neural (linear/PCA) model on a corpus and store it on the
    /// device.
    ///
    /// The trained model becomes the shared basis referenced by `.naf`
    /// files encoded with `--codec neural`. Its id is printed on success.
    Train {
        /// Input audio files forming the training corpus.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Model family to train.
        #[arg(long, value_enum, default_value_t = ModelKind::Linear)]
        kind: ModelKind,
        /// Analysis frame length in samples.
        #[arg(long, default_value_t = 512)]
        frame_len: usize,
        /// Hop between frames (frame_len/2 = 50% overlap).
        #[arg(long)]
        hop: Option<usize>,
        /// Progressive level sizes, comma-separated (components for linear,
        /// latent dims for mlp).
        #[arg(long, default_value = "8,16,32,64")]
        levels: String,
        /// linear only: PCA power-iteration steps per component.
        #[arg(long, default_value_t = 40)]
        power_iters: usize,
        /// mlp only: hidden layer widths, comma-separated.
        #[arg(long, default_value = "128")]
        hidden: String,
        /// mlp only: training epochs.
        #[arg(long, default_value_t = 200)]
        epochs: usize,
        /// mlp only: learning rate.
        #[arg(long, default_value_t = 0.01)]
        lr: f32,
    },
    /// Generate a sine test-tone WAV for experiments.
    GenTone {
        /// Output WAV file.
        output: PathBuf,
        /// Tone frequency in Hz.
        #[arg(long, default_value_t = 440.0)]
        freq: f32,
        /// Duration in seconds.
        #[arg(long, default_value_t = 2.0)]
        seconds: f32,
        /// Sample rate in Hz.
        #[arg(long, default_value_t = 48_000)]
        sample_rate: u32,
        /// Number of channels.
        #[arg(long, default_value_t = 2)]
        channels: u16,
    },
}

/// Codec selection for `naf encode`.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum CodecChoice {
    /// Lossless reference codec (i16 base + bit-exact f32 enhancement).
    Passthrough,
    /// Lossy progressive placeholder codec (decimated latent + residuals).
    DummyLatent,
    /// Learned linear neural codec: latent coefficients of a trained
    /// linear (PCA) model (requires `--model <id>`; see `train`).
    Neural,
    /// Deep neural codec: latents of a trained nonlinear MLP model
    /// (requires `--model <id>` from `train --kind mlp`).
    NeuralMlp,
}

/// Model family for `train`.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum ModelKind {
    /// Linear (PCA) autoencoder — fast, closed-form.
    Linear,
    /// Deep nonlinear MLP autoencoder — trained by backpropagation.
    Mlp,
}

fn parse_meta(s: &str) -> Result<(String, String), String> {
    s.split_once('=')
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .ok_or_else(|| format!("expected key=value, got `{s}`"))
}

fn parse_levels(s: &str) -> Result<Vec<usize>, String> {
    s.split(',')
        .map(|p| p.trim().parse::<usize>().map_err(|e| format!("bad level `{p}`: {e}")))
        .collect()
}

/// Parse a 32-character hex model id into 16 bytes.
fn parse_model_id(s: &str) -> anyhow::Result<[u8; 16]> {
    let s = s.trim();
    if s.len() != 32 {
        bail!("model id must be 32 hex characters, got {}", s.len());
    }
    let mut id = [0u8; 16];
    for (i, byte) in id.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16)
            .map_err(|e| anyhow::anyhow!("invalid hex in model id: {e}"))?;
    }
    Ok(id)
}

/// Lowercase hex of a model id.
fn hex_id(id: &[u8; 16]) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}

/// Parse the command line and run the selected subcommand.
pub fn run() -> anyhow::Result<()> {
    match Cli::parse().command {
        Command::Info { file } => info(&file),
        Command::Encode {
            input,
            output,
            codec,
            no_enhancement,
            model,
            meta,
        } => encode(&input, &output, codec, no_enhancement, model, meta),
        Command::Decode { input, output } => decode(&input, &output),
        Command::Verify { file } => verify(&file),
        Command::Play {
            file,
            bandwidth_kbps,
        } => play(&file, bandwidth_kbps),
        Command::Train {
            inputs,
            kind,
            frame_len,
            hop,
            levels,
            power_iters,
            hidden,
            epochs,
            lr,
        } => train(
            &inputs, kind, frame_len, hop, &levels, power_iters, &hidden, epochs, lr,
        ),
        Command::GenTone {
            output,
            freq,
            seconds,
            sample_rate,
            channels,
        } => gen_tone(&output, freq, seconds, sample_rate, channels),
    }
}

fn open_reader(path: &PathBuf) -> anyhow::Result<NafReader<File>> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    NafReader::open(file).with_context(|| format!("cannot parse {}", path.display()))
}

fn info(path: &PathBuf) -> anyhow::Result<()> {
    let reader = open_reader(path)?;
    let h = reader.header();

    println!("NeuroAudio file: {}", path.display());
    println!("  format version : {}", h.format_version);
    println!(
        "  codec          : {} ({}) v{}",
        h.codec_id,
        codec_name(h.codec_id).unwrap_or("unknown"),
        h.codec_version
    );
    println!("  sample rate    : {} Hz", h.sample_rate);
    println!("  channels       : {}", h.channels);
    println!("  sample format  : {:?}", h.sample_format);
    println!(
        "  duration       : {} frames ({:.3} s)",
        h.duration_frames,
        h.duration_secs()
    );
    println!(
        "  model id       : {}",
        if h.model_id == NO_MODEL {
            "(none)".to_owned()
        } else {
            h.model_id.iter().map(|b| format!("{b:02x}")).collect()
        }
    );

    println!("  layers         : {}", reader.layer_count());
    for (i, layer) in reader.layers().iter().enumerate() {
        println!(
            "    #{i} id={} kind={:?} flags={:#04x} offset={} size={} crc32={:08x}",
            layer.desc.id, layer.desc.kind, layer.desc.flags, layer.offset, layer.size, layer.crc32
        );
    }

    if reader.metadata().is_empty() {
        println!("  metadata       : (none)");
    } else {
        println!("  metadata       : {} entries", reader.metadata().len());
        for (key, value) in reader.metadata().iter() {
            match std::str::from_utf8(value) {
                Ok(text) => println!("    {key} = {text}"),
                Err(_) => println!("    {key} = <{} binary bytes>", value.len()),
            }
        }
    }
    Ok(())
}

fn encode(
    input: &PathBuf,
    output: &PathBuf,
    codec: CodecChoice,
    no_enhancement: bool,
    model: Option<String>,
    meta: Vec<(String, String)>,
) -> anyhow::Result<()> {
    let audio = read_audio(input)?;

    let mut metadata = Metadata::new();
    metadata.set(
        neuroaudio_core::metadata::keys::ENCODER,
        format!("naf {}", env!("CARGO_PKG_VERSION")),
    );
    for (key, value) in meta {
        metadata.set(key, value);
    }

    if no_enhancement && !matches!(codec, CodecChoice::Passthrough) {
        bail!("--no-enhancement only applies to the passthrough codec");
    }
    let is_neural = matches!(codec, CodecChoice::Neural | CodecChoice::NeuralMlp);
    if model.is_some() && !is_neural {
        bail!("--model only applies to the neural codecs");
    }

    let encoded: EncodedAudio = match codec {
        CodecChoice::Passthrough => PassthroughEncoder::new()
            .with_enhancement(!no_enhancement)
            .encode(&audio)?,
        CodecChoice::DummyLatent => DummyLatentEncoder::new().encode(&audio)?,
        CodecChoice::Neural => {
            let model_hex =
                model.ok_or_else(|| anyhow::anyhow!("the neural codec requires --model <id>"))?;
            let id = parse_model_id(&model_hex)?;
            let m = ModelStore::default_location()
                .load(&id)
                .map_err(|e| anyhow::anyhow!("cannot load linear model {model_hex}: {e}"))?;
            NeuralCodecEncoder::new(m).encode(&audio)?
        }
        CodecChoice::NeuralMlp => {
            let model_hex = model
                .ok_or_else(|| anyhow::anyhow!("the neural-mlp codec requires --model <id>"))?;
            let id = parse_model_id(&model_hex)?;
            let bytes = ByteStore::default_location()
                .load(&id)
                .map_err(|e| anyhow::anyhow!("cannot load mlp model {model_hex}: {e}"))?;
            let m = MlpAutoencoder::from_bytes(&bytes)
                .map_err(|e| anyhow::anyhow!("cannot parse mlp model: {e}"))?;
            NeuralMlpEncoder::new(m).encode(&audio)?
        }
    };

    let file = File::create(output).with_context(|| format!("cannot create {}", output.display()))?;
    write_naf(file, &encoded, &metadata)?;

    let naf_bytes = std::fs::metadata(output)?.len();
    println!(
        "encoded {} -> {} ({} frames, {} layers, {} bytes)",
        input.display(),
        output.display(),
        audio.frames(),
        encoded.layers.len(),
        naf_bytes
    );
    Ok(())
}

fn decode(input: &PathBuf, output: &PathBuf) -> anyhow::Result<()> {
    let mut reader = open_reader(input)?;
    let audio = decode_all(&mut reader)?;
    write_wav(output, &audio)?;
    println!(
        "decoded {} -> {} ({} frames @ {} Hz)",
        input.display(),
        output.display(),
        audio.frames(),
        audio.sample_rate()
    );
    Ok(())
}

fn verify(path: &PathBuf) -> anyhow::Result<()> {
    // Opening validates magic, version, header CRC and metadata CRC;
    // reading each layer validates chunk framing and payload CRCs.
    let mut reader = open_reader(path)?;
    for index in 0..reader.layer_count() {
        reader
            .read_layer(index)
            .with_context(|| format!("layer {index} failed verification"))?;
    }
    println!(
        "{}: OK (header, {} layers, metadata all verified)",
        path.display(),
        reader.layer_count()
    );
    Ok(())
}

fn play(path: &PathBuf, bandwidth_kbps: Option<u32>) -> anyhow::Result<()> {
    use neuroaudio_player::output::play_blocking;
    use neuroaudio_stream::{BandwidthLimitedSource, FileLayerSource};

    let reader = open_reader(path)?;
    let header = reader.header();
    println!(
        "playing {} — {:.1}s, {} Hz, {} ch, codec {} ({}), {} layers",
        path.display(),
        header.duration_secs(),
        header.sample_rate,
        header.channels,
        header.codec_id,
        codec_name(header.codec_id).unwrap_or("unknown"),
        header.layer_count
    );

    let total_layers = header.layer_count;
    let source = FileLayerSource::new(reader);
    let report = move |session: &neuroaudio_player::PlaybackSession| {
        let quality = if session.layers_applied() as u16 >= total_layers {
            "full quality"
        } else if session.layers_applied() == 1 {
            "base quality — playback starts"
        } else {
            "quality improved"
        };
        // In looping mode the clip repeats while layers stream in, so report
        // the repetition rather than a play position that keeps resetting.
        let pass = session.loops_completed() + 1;
        println!(
            "  layer {}/{total_layers} applied during pass {pass} ({quality})",
            session.layers_applied()
        );
    };

    match bandwidth_kbps {
        Some(kbps) => {
            // Simulated streaming loops the clip so the progressive upgrade
            // is audible even when it arrives after the (short) clip ends.
            println!(
                "  (simulating a {kbps} kbit/s connection — the clip repeats \
                 while it \"downloads\" and sharpens each pass)"
            );
            play_blocking(
                BandwidthLimitedSource::new(source, u64::from(kbps) * 1000 / 8),
                true,
                report,
            )?;
        }
        // Local playback: everything is available at once, play once.
        None => play_blocking(source, false, report)?,
    }
    println!("done.");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn train(
    inputs: &[PathBuf],
    kind: ModelKind,
    frame_len: usize,
    hop: Option<usize>,
    levels: &str,
    power_iters: usize,
    hidden: &str,
    epochs: usize,
    lr: f32,
) -> anyhow::Result<()> {
    let levels = parse_levels(levels).map_err(|e| anyhow::anyhow!(e))?;
    let hop = hop.unwrap_or(frame_len / 2).max(1);

    println!("training ({:?}) on {} file(s)...", kind, inputs.len());
    let mut corpus = Vec::with_capacity(inputs.len());
    for input in inputs {
        corpus.push(read_audio(input)?);
    }

    let (id, codec_hint) = match kind {
        ModelKind::Linear => {
            let model = LinearAutoencoder::fit(&corpus, Config { frame_len, hop, levels }, power_iters)
                .map_err(|e| anyhow::anyhow!("training failed: {e}"))?;
            let path = ModelStore::default_location()
                .save(&model)
                .map_err(|e| anyhow::anyhow!("cannot store model: {e}"))?;
            let cfg = model.config();
            println!("trained '{}' v{}", model.descriptor().name, model.descriptor().version);
            println!("  stored : {}", path.display());
            println!(
                "  config : frame_len={} hop={} levels={:?} (k={})",
                cfg.frame_len, cfg.hop, cfg.levels, cfg.total_components()
            );
            (model.descriptor().id, "neural")
        }
        ModelKind::Mlp => {
            let hidden = parse_levels(hidden).map_err(|e| anyhow::anyhow!(e))?;
            let cfg = MlpConfig { frame_len, hop, hidden, levels };
            println!("  ({epochs} epochs, lr {lr}) — this can take a bit…");
            let model = MlpAutoencoder::fit(&corpus, cfg, epochs, lr, 1)
                .map_err(|e| anyhow::anyhow!("training failed: {e}"))?;
            let id = model.descriptor().id;
            let path = ByteStore::default_location()
                .save(&id, &model.to_bytes())
                .map_err(|e| anyhow::anyhow!("cannot store model: {e}"))?;
            let cfg = model.config();
            println!("trained '{}' v{}", model.descriptor().name, model.descriptor().version);
            println!("  stored : {}", path.display());
            println!(
                "  config : frame_len={} hop={} hidden={:?} levels={:?} (latent={})",
                cfg.frame_len, cfg.hop, cfg.hidden, cfg.levels, cfg.latent_dim()
            );
            (id, "neural-mlp")
        }
    };

    println!("  model id : {}", hex_id(&id));
    println!(
        "\nencode with:  neuroaudio encode <in> <out.naf> --codec {codec_hint} --model {}",
        hex_id(&id)
    );
    Ok(())
}

fn gen_tone(
    output: &PathBuf,
    freq: f32,
    seconds: f32,
    sample_rate: u32,
    channels: u16,
) -> anyhow::Result<()> {
    if channels == 0 || sample_rate == 0 || seconds <= 0.0 {
        bail!("channels, sample rate and duration must all be positive");
    }
    let frames = (seconds * sample_rate as f32) as usize;
    let mut samples = Vec::with_capacity(frames * channels as usize);
    for i in 0..frames {
        let t = i as f32 / sample_rate as f32;
        let value = (t * freq * std::f32::consts::TAU).sin() * 0.5;
        for _ in 0..channels {
            samples.push(value);
        }
    }
    let audio = AudioBuffer::new(sample_rate, channels, samples)?;
    write_wav(output, &audio)?;
    println!(
        "generated {} ({freq} Hz, {seconds} s, {sample_rate} Hz, {channels} ch)",
        output.display()
    );
    Ok(())
}

/// Read a WAV file into the canonical f32 buffer (supports 16/24/32-bit
/// int and 32-bit float WAVs).
/// Read any supported input file into the canonical f32 buffer.
///
/// WAV goes through `hound` (simple, battle-tested); every other format
/// (`.m4a`/AAC/ALAC, `.mp3`, `.flac`, `.ogg`) goes through `symphonia`.
/// The native sample rate and channel count are preserved — no resampling.
fn read_audio(path: &PathBuf) -> anyhow::Result<AudioBuffer> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "wav" | "wave" => read_wav(path),
        _ => read_encoded(path),
    }
}

/// Read a WAV file (16/24/32-bit int or 32-bit float) via `hound`.
fn read_wav(path: &PathBuf) -> anyhow::Result<AudioBuffer> {
    let mut wav =
        hound::WavReader::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let spec = wav.spec();

    let samples: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => wav.samples::<f32>().collect::<Result<_, _>>()?,
        (hound::SampleFormat::Int, bits @ (16 | 24 | 32)) => {
            let scale = (1i64 << (bits - 1)) as f32;
            wav.samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<_, _>>()?
        }
        (format, bits) => bail!("unsupported WAV format: {bits}-bit {format:?}"),
    };

    Ok(AudioBuffer::new(
        spec.sample_rate,
        spec.channels,
        samples,
    )?)
}

/// Decode a compressed/containerized audio file via `symphonia` into
/// interleaved f32.
fn read_encoded(path: &PathBuf) -> anyhow::Result<AudioBuffer> {
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
    use symphonia::core::errors::Error as SymphoniaError;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions {
                enable_gapless: true,
                ..Default::default()
            },
            &MetadataOptions::default(),
        )
        .with_context(|| format!("unsupported or unrecognized audio format: {}", path.display()))?;
    let mut format = probed.format;

    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| anyhow::anyhow!("no decodable audio track in {}", path.display()))?;
    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .with_context(|| "no decoder available for this audio codec")?;

    let mut samples: Vec<f32> = Vec::new();
    let mut sample_rate = 0u32;
    let mut channels = 0u16;

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            // Clean end of stream.
            Err(SymphoniaError::IoError(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                bail!("audio stream requires a reset (chained streams unsupported)")
            }
            Err(e) => return Err(anyhow::Error::new(e).context("error reading audio packet")),
        };
        if packet.track_id() != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                if sample_rate == 0 {
                    sample_rate = spec.rate;
                    channels = spec.channels.count() as u16;
                }
                // A fresh buffer sized to this packet — robust against
                // packets whose length varies across the stream.
                let mut buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
                buf.copy_interleaved_ref(decoded);
                samples.extend_from_slice(buf.samples());
            }
            // Recoverable: skip the damaged packet and keep going.
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(anyhow::Error::new(e).context("error decoding audio")),
        }
    }

    if samples.is_empty() || sample_rate == 0 || channels == 0 {
        bail!("decoded no audio from {}", path.display());
    }
    Ok(AudioBuffer::new(sample_rate, channels, samples)?)
}

/// Write the canonical f32 buffer as a 16-bit PCM WAV.
fn write_wav(path: &PathBuf, audio: &AudioBuffer) -> anyhow::Result<()> {
    let spec = hound::WavSpec {
        channels: audio.channels(),
        sample_rate: audio.sample_rate(),
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let file = File::create(path).with_context(|| format!("cannot create {}", path.display()))?;
    let mut writer = hound::WavWriter::new(BufWriter::new(file), spec)?;
    for &sample in audio.samples() {
        writer.write_sample(f32_to_i16(sample))?;
    }
    writer.finalize()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../examples").join(name)
    }

    fn assert_speech(audio: &AudioBuffer, expect_rate: u32, expect_channels: u16) {
        assert_eq!(audio.sample_rate(), expect_rate);
        assert_eq!(audio.channels(), expect_channels);
        assert!(audio.duration_secs() > 1.0, "clip too short: {}s", audio.duration_secs());
        let peak = audio.samples().iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!(peak > 0.05, "decoded (near) silence: peak {peak}");
    }

    #[test]
    fn reads_wav_input() {
        let audio = read_audio(&example("philipp_reis_phrase.wav")).expect("wav decodes");
        assert_speech(&audio, 48_000, 1);
    }

    #[test]
    fn reads_m4a_input() {
        // Same phrase, AAC in an MP4 container — decoded via symphonia.
        let audio = read_audio(&example("philipp_reis_phrase.m4a")).expect("m4a decodes");
        assert_speech(&audio, 48_000, 1);
    }

    #[test]
    fn wav_and_m4a_of_the_same_phrase_are_close_in_length() {
        let wav = read_audio(&example("philipp_reis_phrase.wav")).expect("wav decodes");
        let m4a = read_audio(&example("philipp_reis_phrase.m4a")).expect("m4a decodes");
        // AAC adds a little encoder padding, but the two must describe the
        // same ~2.4 s sentence, not wildly different audio.
        let diff = (wav.duration_secs() - m4a.duration_secs()).abs();
        assert!(diff < 0.25, "durations differ by {diff}s");
    }
}

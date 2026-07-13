//! [`PlaybackSession`] — the real-time playback state machine.
//!
//! **Design (decision D13):** the session is a *pure state machine* with
//! two non-blocking operations:
//!
//! * [`apply_layer`](PlaybackSession::apply_layer) — a layer arrived
//!   (from disk, a channel, a simulated slow link); decode it and swap in
//!   the improved reconstruction.
//! * [`render`](PlaybackSession::render) — fill the next audio chunk from
//!   the best reconstruction available *right now*.
//!
//! Everything that can block (fetching layers) stays **outside** the
//! session, so an audio callback can share it behind a `Mutex` with a
//! network thread and never wait on I/O. This split is also what makes
//! playback deterministic to test: tests interleave `apply_layer` and
//! `render` explicitly instead of racing real time.
//!
//! **Underrun policy — "play what we have":** before the base layer
//! arrives the session renders silence without advancing; from the moment
//! the base layer is applied, playback advances and never rewinds. Later
//! layers only upgrade what has not been played yet.
//!
//! **Quality switches crossfade.** Jumping mid-song from the coarse to the
//! refined reconstruction would click; the session linearly crossfades
//! over [`DEFAULT_FADE_FRAMES`] (~43 ms at 48 kHz). A perceptually tuned
//! fade is future research (`docs/roadmap.md`).
//!
//! **Looping (optional).** With monolithic v1 layers, a short clip can end
//! before its (large) enhancement layers finish streaming — so the
//! progressive upgrade would never be heard. In [`set_looping`] mode the
//! session repeats the clip while layers keep arriving: each repetition
//! plays at the best quality available then, and playback stops after one
//! clean pass that *began* with every layer already applied. This is a
//! demo affordance for short samples; long-form audio upgrades in place
//! and does not need it. It also models a real streaming client replaying
//! a track while the rest of it downloads.
//!
//! [`set_looping`]: PlaybackSession::set_looping
//!
//! **Limitations:** no seeking (layers are monolithic in format v1);
//! reconstruction memory is the whole signal (fine for research-scale
//! files, wrong for hour-long streams — chunked layers are the v2 answer);
//! loop wrap-around is a hard cut (a small click at the loop point).

use neuroaudio_codec::error::CodecError;
use neuroaudio_codec::registry::create_decoder;
use neuroaudio_codec::traits::NafDecoder;
use neuroaudio_core::format::{LayerDesc, NafHeader};

use crate::PlayerError;

/// Default crossfade length on quality switches (~43 ms at 48 kHz).
pub const DEFAULT_FADE_FRAMES: usize = 2048;

/// What a [`PlaybackSession::render`] call produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderInfo {
    /// Frames filled with signal (the rest of the buffer is silence —
    /// either waiting for the base layer or past the end of the stream).
    pub rendered_frames: usize,
    /// Playback has stopped for good: either the single pass ended (not
    /// looping) or the final full-quality pass ended (looping).
    pub finished: bool,
}

/// Real-time playback state: current best reconstruction + play position.
pub struct PlaybackSession {
    decoder: Box<dyn NafDecoder + Send>,
    channels: usize,
    sample_rate: u32,
    total_frames: u64,
    /// Best reconstruction so far (interleaved), `None` until the base
    /// layer arrives.
    current: Option<Vec<f32>>,
    /// Superseded reconstruction, kept only while crossfading out of it.
    previous: Option<Vec<f32>>,
    fade_frames: usize,
    fade_remaining: usize,
    position: u64,
    layers_applied: usize,
    /// Repeat the clip while layers stream in (see module docs).
    looping: bool,
    /// The layer source has delivered everything it will.
    source_complete: bool,
    /// Was `source_complete` already true when the current pass began? A
    /// pass for which this holds is fully full-quality and, when it ends,
    /// terminates looping.
    pass_started_complete: bool,
    /// Completed passes over the clip (for progress reporting).
    loops_completed: u64,
}

impl PlaybackSession {
    /// Create a session for the stream described by `header`.
    ///
    /// # Errors
    ///
    /// [`PlayerError::Codec`] if no codec is registered for the header's
    /// codec id or the codec rejects the header.
    pub fn new(header: &NafHeader) -> Result<Self, PlayerError> {
        let mut decoder = create_decoder(header.codec_id)
            .ok_or(PlayerError::Codec(CodecError::UnsupportedCodec(header.codec_id)))?;
        decoder.begin(header).map_err(PlayerError::Codec)?;
        Ok(PlaybackSession {
            decoder,
            channels: header.channels as usize,
            sample_rate: header.sample_rate,
            total_frames: header.duration_frames,
            current: None,
            previous: None,
            fade_frames: DEFAULT_FADE_FRAMES,
            fade_remaining: 0,
            position: 0,
            layers_applied: 0,
            looping: false,
            source_complete: false,
            pass_started_complete: false,
            loops_completed: 0,
        })
    }

    /// Override the crossfade length in frames (`0` = hard switches).
    pub fn with_fade_frames(mut self, fade_frames: usize) -> Self {
        self.fade_frames = fade_frames;
        self
    }

    /// Enable looping: repeat the clip while layers stream in, stopping
    /// after one clean pass that began with every layer applied. See the
    /// module docs. Off by default.
    pub fn set_looping(&mut self, looping: bool) {
        self.looping = looping;
    }

    /// Tell the session that the layer source is exhausted. In looping
    /// mode this lets playback stop after the next full-quality pass; with
    /// looping off it has no effect.
    pub fn mark_source_complete(&mut self) {
        self.source_complete = true;
    }

    /// Completed passes over the clip so far (always 0 unless looping).
    pub fn loops_completed(&self) -> u64 {
        self.loops_completed
    }

    /// Sample rate of the stream in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Number of interleaved channels.
    pub fn channels(&self) -> u16 {
        self.channels as u16
    }

    /// Total stream duration in frames.
    pub fn total_frames(&self) -> u64 {
        self.total_frames
    }

    /// Current play position in frames.
    pub fn position(&self) -> u64 {
        self.position
    }

    /// Number of layers applied so far.
    pub fn layers_applied(&self) -> usize {
        self.layers_applied
    }

    /// `true` while the session is still waiting for the base layer.
    pub fn waiting_for_base(&self) -> bool {
        self.current.is_none()
    }

    /// `true` once the stream has been rendered to its end.
    pub fn is_finished(&self) -> bool {
        self.position >= self.total_frames
    }

    /// Feed one layer (in storage order) into the session.
    ///
    /// If the layer completes a decodable state, the reconstruction is
    /// upgraded; if playback has already started, the upgrade is
    /// crossfaded in. Layers of unknown kind are ignored (the decoder
    /// contract), and an enhancement arriving before any base simply
    /// keeps the session in its waiting state.
    pub fn apply_layer(&mut self, desc: LayerDesc, payload: &[u8]) -> Result<(), PlayerError> {
        self.decoder
            .push_layer(desc, payload)
            .map_err(PlayerError::Codec)?;
        self.layers_applied += 1;

        match self.decoder.reconstruct() {
            Ok(audio) => {
                let fresh = audio.into_samples();
                if self.position > 0
                    && self.fade_frames > 0
                    && let Some(old) = self.current.take()
                {
                    self.previous = Some(old);
                    self.fade_remaining = self.fade_frames;
                }
                self.current = Some(fresh);
                Ok(())
            }
            // Nothing decodable yet (e.g. only unknown-kind layers so
            // far): keep playing silence, that is the underrun policy.
            Err(CodecError::MissingBaseLayer) => Ok(()),
            Err(e) => Err(PlayerError::Codec(e)),
        }
    }

    /// Fill `out` (interleaved, length a multiple of the channel count)
    /// with the next chunk of audio.
    ///
    /// Always fills the whole buffer: with signal where available, with
    /// silence while waiting for the base layer or past the end. Never
    /// blocks.
    pub fn render(&mut self, out: &mut [f32]) -> RenderInfo {
        out.fill(0.0);
        let frames = out.len() / self.channels;

        let Some(current) = &self.current else {
            return RenderInfo {
                rendered_frames: 0,
                finished: self.is_finished(),
            };
        };

        let mut rendered = 0usize;
        for frame in 0..frames {
            // End of the clip: stop for good, or wrap for another pass.
            if self.position >= self.total_frames {
                self.loops_completed += 1;
                if self.looping && !self.pass_started_complete {
                    self.position = 0;
                } else {
                    break;
                }
            }
            // Latch, at the first frame of each pass, whether every layer
            // was already applied when the pass began. Such a pass is fully
            // full-quality and ends looping.
            if self.position == 0 {
                self.pass_started_complete = self.source_complete;
            }

            let src = self.position as usize * self.channels;
            let dst = frame * self.channels;

            if self.fade_remaining > 0 {
                let weight =
                    (self.fade_frames - self.fade_remaining) as f32 / self.fade_frames as f32;
                let previous = self.previous.as_deref().unwrap_or(current);
                for c in 0..self.channels {
                    out[dst + c] =
                        previous[src + c] * (1.0 - weight) + current[src + c] * weight;
                }
                self.fade_remaining -= 1;
                if self.fade_remaining == 0 {
                    self.previous = None;
                }
            } else {
                out[dst..dst + self.channels]
                    .copy_from_slice(&current[src..src + self.channels]);
            }

            self.position += 1;
            rendered += 1;
        }

        // "Finished for good" = we are parked at the end and will not wrap:
        // either not looping, or the pass we just ended was fully complete.
        let finished = self.position >= self.total_frames
            && (!self.looping || self.pass_started_complete);
        RenderInfo {
            rendered_frames: rendered,
            finished,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaudio_codec::dummy_latent::DummyLatentEncoder;
    use neuroaudio_codec::traits::{EncodedAudio, NafEncoder};
    use neuroaudio_core::AudioBuffer;

    fn encoded_tone() -> (AudioBuffer, EncodedAudio, NafHeader) {
        let samples: Vec<f32> = (0..8192)
            .map(|i| (i as f32 / 24.0).sin() * 0.6)
            .collect();
        let audio = AudioBuffer::new(48_000, 1, samples).expect("valid buffer");
        let encoded = DummyLatentEncoder::new().encode(&audio).expect("encodes");
        let mut header = encoded.to_header();
        header.layer_count = encoded.layers.len() as u16;
        (audio, encoded, header)
    }

    #[test]
    fn silence_before_base_then_playback_from_the_start() {
        let (_, encoded, header) = encoded_tone();
        let mut session = PlaybackSession::new(&header).expect("session opens");

        // Nothing has arrived: silence, position must not advance.
        let mut chunk = vec![1.0f32; 512];
        let info = session.render(&mut chunk);
        assert_eq!(info.rendered_frames, 0);
        assert!(chunk.iter().all(|&s| s == 0.0));
        assert!(session.waiting_for_base());
        assert_eq!(session.position(), 0);

        // Base arrives: playback starts at frame 0 — nothing was skipped.
        session
            .apply_layer(encoded.layers[0].desc, &encoded.layers[0].payload)
            .expect("base applies");
        let info = session.render(&mut chunk);
        assert_eq!(info.rendered_frames, 512);
        assert!(chunk.iter().any(|&s| s != 0.0));
        assert_eq!(session.position(), 512);
    }

    #[test]
    fn quality_switch_crossfades_without_jumps() {
        let (audio, encoded, header) = encoded_tone();
        let fade = 256usize;
        let mut session = PlaybackSession::new(&header)
            .expect("session opens")
            .with_fade_frames(fade);

        session
            .apply_layer(encoded.layers[0].desc, &encoded.layers[0].payload)
            .expect("base applies");
        let mut chunk = vec![0.0f32; 1024];
        session.render(&mut chunk);

        // All remaining layers arrive mid-playback.
        for layer in &encoded.layers[1..] {
            session
                .apply_layer(layer.desc, &layer.payload)
                .expect("layer applies");
        }

        // The fade region must move smoothly: no frame-to-frame jump much
        // larger than the signal's own slope.
        let mut faded = vec![0.0f32; fade + 64];
        session.render(&mut faded);
        let max_step = faded
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_step < 0.1, "audible discontinuity: step {max_step}");

        // After the fade, output equals the full-quality reconstruction.
        let mut settled = vec![0.0f32; 512];
        let start = session.position() as usize;
        session.render(&mut settled);
        let reference = &audio.samples()[start..start + 512];
        let max_err = settled
            .iter()
            .zip(reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "post-fade error {max_err}");
    }

    #[test]
    fn renders_to_the_end_and_reports_finished() {
        let (_, encoded, header) = encoded_tone();
        let mut session = PlaybackSession::new(&header).expect("session opens");
        for layer in &encoded.layers {
            session
                .apply_layer(layer.desc, &layer.payload)
                .expect("layer applies");
        }

        let mut chunk = vec![0.0f32; 1000];
        let mut total = 0u64;
        loop {
            let info = session.render(&mut chunk);
            total += info.rendered_frames as u64;
            if info.finished {
                break;
            }
        }
        assert_eq!(total, session.total_frames());
        // Past the end: pure silence, still finished.
        let info = session.render(&mut chunk);
        assert_eq!(info.rendered_frames, 0);
        assert!(info.finished);
        assert!(chunk.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn unknown_codec_is_rejected_cleanly() {
        let (_, _, mut header) = encoded_tone();
        header.codec_id = 9999;
        assert!(PlaybackSession::new(&header).is_err());
    }

    /// Drain a looping session in fixed chunks, applying `layers` (each
    /// after `apply_every` completed passes) as a slow source would, then
    /// marking the source complete. Returns the passes completed.
    fn drive_looping(
        session: &mut PlaybackSession,
        layers: &[neuroaudio_codec::traits::EncodedLayer],
        apply_after_pass: &[u64],
    ) -> u64 {
        let mut chunk = vec![0.0f32; 1000];
        let mut next_layer = 0;
        let mut guard_iters = 0;
        loop {
            guard_iters += 1;
            assert!(guard_iters < 1_000_000, "looping did not terminate");

            // Deliver the next pending layer once enough passes have run.
            if next_layer < layers.len()
                && session.loops_completed() >= apply_after_pass[next_layer]
            {
                session
                    .apply_layer(layers[next_layer].desc, &layers[next_layer].payload)
                    .expect("layer applies");
                next_layer += 1;
                if next_layer == layers.len() {
                    session.mark_source_complete();
                }
            }
            if session.render(&mut chunk).finished {
                break;
            }
        }
        session.loops_completed()
    }

    #[test]
    fn looping_repeats_until_a_full_quality_pass_then_stops() {
        let (audio, encoded, header) = encoded_tone();
        let mut session = PlaybackSession::new(&header)
            .expect("session opens")
            .with_fade_frames(0);
        session.set_looping(true);

        // Base immediately, the two enhancement layers only after several
        // repetitions — a short clip streamed over a slow link.
        let passes = drive_looping(&mut session, &encoded.layers, &[0, 3, 6]);

        // It must have repeated (not stopped after one muffled pass) and
        // terminated once a clean full-quality pass completed.
        assert!(passes >= 7, "expected several repetitions, got {passes}");
        assert!(session.is_finished());

        // The very last thing rendered is a full-quality pass: re-render
        // from a fresh full-quality, non-looping session and compare tails.
        let mut reference = PlaybackSession::new(&header).expect("opens");
        for layer in &encoded.layers {
            reference.apply_layer(layer.desc, &layer.payload).expect("applies");
        }
        let mut a = vec![0.0f32; 512];
        reference.render(&mut a);
        let max_err = a
            .iter()
            .zip(&audio.samples()[..512])
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "reference full-quality error {max_err}");
    }

    #[test]
    fn looping_with_all_layers_present_plays_exactly_once() {
        // If the source is already complete before the first pass starts
        // (local playback), looping must not add extra repetitions.
        let (_, encoded, header) = encoded_tone();
        let mut session = PlaybackSession::new(&header).expect("session opens");
        session.set_looping(true);
        for layer in &encoded.layers {
            session.apply_layer(layer.desc, &layer.payload).expect("applies");
        }
        session.mark_source_complete();

        let mut chunk = vec![0.0f32; 1000];
        loop {
            if session.render(&mut chunk).finished {
                break;
            }
        }
        assert_eq!(session.loops_completed(), 1, "played more than once");
    }
}

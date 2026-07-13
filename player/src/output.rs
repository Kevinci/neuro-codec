//! Real audio output through the system's speakers (cpal).
//!
//! Only compiled with the `output` feature — the one deliberate exception
//! to the "no third-party dependencies in library crates" rule (D2),
//! because talking to CoreAudio/ALSA/WASAPI from scratch is not this
//! project's research. The feature is off by default; only binaries that
//! opt in (the CLI) pull cpal.
//!
//! **Threading model (D13):** the caller's thread becomes the *pump* — it
//! blocks on the [`LayerSource`] and applies arriving layers to a shared
//! [`PlaybackSession`]; the audio device's callback thread renders chunks
//! from the same session. The session never blocks, so the only contention
//! is the microseconds-to-milliseconds of `apply_layer` (a few times per
//! stream), which the crossfade masks.
//!
//! **Resampling:** if the device does not support the stream's sample rate
//! (very real: Bluetooth speakers are often 44.1 kHz-only), output falls
//! back to the device's default rate through a linear resampler. Linear
//! interpolation is audibly fine for a research player; a windowed-sinc
//! resampler is future work.
//!
//! **Limitations:** channel mapping is minimal (mono is duplicated, extra
//! device channels stay silent); output format must be f32.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use neuroaudio_stream::LayerSource;

use crate::session::PlaybackSession;
use crate::PlayerError;

/// Streams source-rate frames out at the device rate via linear
/// interpolation, preserving fractional position across callbacks.
struct LinearResampler {
    channels: usize,
    /// Source frames per output frame (`source_rate / device_rate`).
    ratio: f64,
    /// Fractional source position of the next output frame, relative to
    /// the first frame in `buffered`.
    frac: f64,
    /// Source frames fetched but not yet fully consumed (starts with one
    /// silent frame so interpolation always has a left neighbor).
    buffered: Vec<f32>,
}

impl LinearResampler {
    fn new(channels: usize, source_rate: u32, device_rate: u32) -> Self {
        LinearResampler {
            channels,
            ratio: f64::from(source_rate) / f64::from(device_rate),
            frac: 0.0,
            buffered: vec![0.0; channels],
        }
    }

    /// Fill `out` (interleaved at the device rate, same channel count as
    /// the source) by pulling frames from the session as needed. Returns
    /// whether the session has finished.
    fn produce(&mut self, session: &mut PlaybackSession, out: &mut [f32]) -> bool {
        let frames_out = out.len() / self.channels;
        let span = self.frac + frames_out as f64 * self.ratio;

        // Ensure `buffered` covers every index interpolation will touch
        // (floor(span) + 1 frames beyond the current first frame).
        let needed_frames = span.floor() as usize + 2;
        let have_frames = self.buffered.len() / self.channels;
        let mut finished = false;
        if needed_frames > have_frames {
            let deficit = (needed_frames - have_frames) * self.channels;
            let start = self.buffered.len();
            self.buffered.resize(start + deficit, 0.0);
            finished = session.render(&mut self.buffered[start..]).finished;
        }

        for frame in 0..frames_out {
            let p = self.frac + frame as f64 * self.ratio;
            let i0 = p.floor() as usize;
            let w = (p - i0 as f64) as f32;
            for c in 0..self.channels {
                let a = self.buffered[i0 * self.channels + c];
                let b = self.buffered[(i0 + 1) * self.channels + c];
                out[frame * self.channels + c] = a + (b - a) * w;
            }
        }

        // Drop fully consumed frames, keeping the carry for continuity.
        let consumed = span.floor() as usize;
        self.buffered.drain(0..consumed * self.channels);
        self.frac = span - consumed as f64;
        finished
    }
}

/// Play a stream through the default output device, blocking until the
/// audio has been rendered to its end.
///
/// With `looping` the short clip repeats while layers stream in, so a
/// progressive upgrade that would otherwise arrive after the clip ends is
/// still audible; playback stops after one clean full-quality pass (see
/// [`PlaybackSession`] docs). `on_layer` is invoked (from the calling
/// thread) each time a layer has been applied — CLI progress reporting
/// hangs off this.
pub fn play_blocking<S, F>(
    mut source: S,
    looping: bool,
    mut on_layer: F,
) -> Result<(), PlayerError>
where
    S: LayerSource,
    F: FnMut(&PlaybackSession),
{
    let header = source.header().clone();
    let session = {
        let mut s = PlaybackSession::new(&header)?;
        s.set_looping(looping);
        Arc::new(Mutex::new(s))
    };
    let done = Arc::new(AtomicBool::new(false));

    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| PlayerError::Output("no default audio output device".into()))?;

    // Prefer a config at the stream's exact rate; otherwise fall back to
    // the device default and resample.
    let stream_rate = header.sample_rate;
    let exact = device
        .supported_output_configs()
        .map_err(|e| PlayerError::Output(format!("cannot query output configs: {e}")))?
        .find(|range| {
            range.sample_format() == cpal::SampleFormat::F32
                && range.min_sample_rate().0 <= stream_rate
                && stream_rate <= range.max_sample_rate().0
        })
        .map(|range| range.with_sample_rate(cpal::SampleRate(stream_rate)));
    let supported = match exact {
        Some(config) => config,
        None => {
            let default = device
                .default_output_config()
                .map_err(|e| PlayerError::Output(format!("cannot query default config: {e}")))?;
            if default.sample_format() != cpal::SampleFormat::F32 {
                return Err(PlayerError::Output(
                    "output device does not support f32 samples".into(),
                ));
            }
            default
        }
    };

    let device_rate = supported.sample_rate().0;
    let device_channels = supported.channels() as usize;
    let stream_channels = header.channels as usize;
    let config: cpal::StreamConfig = supported.into();

    let stream = {
        let session = Arc::clone(&session);
        let done = Arc::clone(&done);
        let mut resampler = (device_rate != stream_rate)
            .then(|| LinearResampler::new(stream_channels, stream_rate, device_rate));
        let mut scratch: Vec<f32> = Vec::new();

        device
            .build_output_stream(
                &config,
                move |data: &mut [f32], _| {
                    let frames = data.len() / device_channels;
                    scratch.resize(frames * stream_channels, 0.0);

                    let finished = {
                        let mut guard = session.lock().expect("session lock poisoned");
                        match &mut resampler {
                            Some(r) => r.produce(&mut guard, &mut scratch),
                            None => guard.render(&mut scratch).finished,
                        }
                    };
                    if finished {
                        done.store(true, Ordering::Release);
                    }

                    // Minimal channel mapping: duplicate mono, pass
                    // matching channels through, mute the rest.
                    for frame in 0..frames {
                        for ch in 0..device_channels {
                            data[frame * device_channels + ch] = if stream_channels == 1 {
                                scratch[frame]
                            } else if ch < stream_channels {
                                scratch[frame * stream_channels + ch]
                            } else {
                                0.0
                            };
                        }
                    }
                },
                |err| eprintln!("audio output error: {err}"),
                None,
            )
            .map_err(|e| PlayerError::Output(format!("cannot open output stream: {e}")))?
    };
    stream
        .play()
        .map_err(|e| PlayerError::Output(format!("cannot start output stream: {e}")))?;

    // Pump: block on the source, apply layers, report progress.
    while let Some((desc, payload)) = source.next_layer().map_err(PlayerError::Stream)? {
        let mut guard = session.lock().expect("session lock poisoned");
        guard.apply_layer(desc, &payload)?;
        on_layer(&guard);
    }
    // The source is exhausted; in looping mode this lets playback stop
    // after the next full-quality pass instead of repeating forever.
    session
        .lock()
        .expect("session lock poisoned")
        .mark_source_complete();

    // Wait for the audio to finish. After the source is complete at most
    // one more full pass remains, so one clip duration plus a stall margin
    // is enough even in looping mode.
    let duration = Duration::from_secs_f64(
        header.duration_frames as f64 / f64::from(header.sample_rate.max(1)),
    );
    let deadline = Instant::now() + duration + Duration::from_secs(10);
    while !done.load(Ordering::Acquire) {
        if Instant::now() > deadline {
            return Err(PlayerError::Output(
                "audio device did not reach end of stream in time".into(),
            ));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

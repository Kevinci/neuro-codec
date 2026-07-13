//! Real-time playback across threads: layers arrive from a feeder thread
//! (as they would from a network) while a "device" thread renders chunks —
//! the full Milestone 4 pipeline minus the physical speaker.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use neuroaudio_codec::dummy_latent::DummyLatentEncoder;
use neuroaudio_codec::traits::NafEncoder;
use neuroaudio_core::AudioBuffer;
use neuroaudio_player::PlaybackSession;
use neuroaudio_stream::{ChannelLayerSource, LayerSource};

fn music_like() -> AudioBuffer {
    let frames = 48_000; // one second
    let samples: Vec<f32> = (0..frames)
        .map(|i| {
            let t = i as f32 / 48_000.0;
            (t * 330.0 * std::f32::consts::TAU).sin() * 0.5
                + (t * 660.0 * std::f32::consts::TAU).sin() * 0.2
        })
        .collect();
    AudioBuffer::new(48_000, 1, samples).expect("valid buffer")
}

#[test]
fn layers_arriving_over_time_upgrade_live_playback() {
    let audio = music_like();
    let encoded = DummyLatentEncoder::new().encode(&audio).expect("encodes");
    let mut header = encoded.to_header();
    header.layer_count = encoded.layers.len() as u16;

    let (mut source, feeder) = ChannelLayerSource::new(header.clone());
    let session = Arc::new(Mutex::new(
        PlaybackSession::new(&header).expect("session opens"),
    ));

    // Feeder thread: layers trickle in with delays, like a slow download.
    let layers = encoded.layers.clone();
    let feeder_thread = std::thread::spawn(move || {
        for layer in layers {
            std::thread::sleep(Duration::from_millis(30));
            feeder
                .send((layer.desc, layer.payload))
                .expect("receiver alive");
        }
        // Dropping the sender ends the stream.
    });

    // Pump thread: blocks on the source, applies layers to the shared
    // session — exactly what `player::output::play_blocking` does.
    let pump_session = Arc::clone(&session);
    let pump_thread = std::thread::spawn(move || -> Result<usize, String> {
        let mut applied = 0;
        while let Some((desc, payload)) = source.next_layer().map_err(|e| e.to_string())? {
            pump_session
                .lock()
                .expect("lock")
                .apply_layer(desc, &payload)
                .map_err(|e| e.to_string())?;
            applied += 1;
        }
        Ok(applied)
    });

    // "Device" (this thread): render 10 ms chunks in a timed loop and
    // stitch the rendered timeline together.
    let chunk_frames = 480;
    let mut chunk = vec![0.0f32; chunk_frames];
    let mut timeline: Vec<f32> = Vec::new();
    let mut saw_silence_phase = false;
    let mut saw_partial_quality = false;
    loop {
        let info = {
            let mut guard = session.lock().expect("lock");
            let info = guard.render(&mut chunk);
            if guard.waiting_for_base() {
                saw_silence_phase = true;
            }
            if !guard.waiting_for_base() && guard.layers_applied() < encoded.layers.len() {
                saw_partial_quality = true;
            }
            info
        };
        timeline.extend_from_slice(&chunk[..info.rendered_frames]);
        if info.finished {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }

    let applied = pump_thread
        .join()
        .expect("pump thread joins")
        .expect("pump succeeds");
    feeder_thread.join().expect("feeder thread joins");

    assert_eq!(applied, encoded.layers.len(), "all layers were delivered");
    assert!(saw_silence_phase, "playback began before any layer arrived");
    assert!(
        saw_partial_quality,
        "some audio was rendered at reduced quality while layers were in flight"
    );
    assert_eq!(
        timeline.len(),
        audio.samples().len(),
        "every frame of the stream was rendered exactly once"
    );

    // The tail was rendered after all layers had arrived: it must match
    // the full-quality reconstruction almost exactly.
    let tail = 4096;
    let rendered_tail = &timeline[timeline.len() - tail..];
    let original_tail = &audio.samples()[audio.samples().len() - tail..];
    let max_err = rendered_tail
        .iter()
        .zip(original_tail)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-3, "tail error {max_err}");
}

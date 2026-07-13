//! Framing and weighted overlap-add (WOLA) reconstruction.
//!
//! **Design:** the model works on short overlapping windows of one channel
//! at a time. Analysis applies a Hann window; synthesis places the
//! reconstructed windowed frames back and divides by the accumulated
//! window at each sample. This is standard WOLA: if the per-frame model
//! reproduced the windowed frame exactly, the output equals the input;
//! with a lossy model the overlap smooths frame boundaries so there are no
//! block clicks. Every output sample is covered by at least one window, so
//! the normalization never divides by zero.

/// A half-sample-shifted Hann analysis window of length `n`:
/// `0.5 - 0.5·cos(2π(i+0.5)/n)`.
///
/// The half-sample shift keeps the window strictly positive at both ends
/// (a plain Hann is zero at `i = 0`, which would leave the first sample of
/// the signal with zero coverage). With 50 % overlap the shifted windows
/// still sum to a constant over the interior, so weighted overlap-add is
/// exact wherever the signal is fully covered.
pub fn hann(n: usize) -> Vec<f32> {
    if n <= 1 {
        return vec![1.0; n];
    }
    (0..n)
        .map(|i| {
            let x = std::f32::consts::TAU * (i as f32 + 0.5) / n as f32;
            0.5 - 0.5 * x.cos()
        })
        .collect()
}

/// Number of analysis frames for a signal of `len` samples at `hop`.
///
/// Frames start at `0, hop, 2·hop, …` for every start strictly inside the
/// signal, so the final samples are always covered.
pub fn frame_count(len: usize, hop: usize) -> usize {
    if len == 0 {
        0
    } else {
        len.div_ceil(hop)
    }
}

/// Split one channel into windowed analysis frames.
///
/// Returns a row-major `[frame_count, frame_len]` buffer; frames that run
/// past the end of `signal` are zero-padded before windowing.
pub fn analyze(signal: &[f32], frame_len: usize, hop: usize, window: &[f32]) -> Vec<f32> {
    debug_assert_eq!(window.len(), frame_len);
    let frames = frame_count(signal.len(), hop);
    let mut out = vec![0.0f32; frames * frame_len];
    for f in 0..frames {
        let start = f * hop;
        for i in 0..frame_len {
            let s = start + i;
            if s < signal.len() {
                out[f * frame_len + i] = signal[s] * window[i];
            }
        }
    }
    out
}

/// Overlap-add windowed frames back into a `len`-sample signal.
///
/// `frames` is a row-major `[frame_count, frame_len]` buffer of
/// reconstructed *windowed* frames. Each output sample is normalized by the
/// sum of the analysis window over the frames that covered it.
pub fn synthesize(
    frames: &[f32],
    frame_len: usize,
    hop: usize,
    window: &[f32],
    len: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; len];
    let mut norm = vec![0.0f32; len];
    let frame_count = frames.len() / frame_len;
    for f in 0..frame_count {
        let start = f * hop;
        for i in 0..frame_len {
            let s = start + i;
            if s < len {
                out[s] += frames[f * frame_len + i];
                norm[s] += window[i];
            }
        }
    }
    for (o, n) in out.iter_mut().zip(&norm) {
        if *n > 1e-6 {
            *o /= *n;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wola_is_identity_for_unmodified_frames() {
        // Analyze then synthesize with no model in between must reproduce
        // the signal (that is the WOLA invariant the model relies on).
        let signal: Vec<f32> = (0..1000).map(|i| (i as f32 / 7.0).sin() * 0.5).collect();
        let n = 64;
        let hop = 32;
        let w = hann(n);
        let frames = analyze(&signal, n, hop, &w);
        let recon = synthesize(&frames, n, hop, &w, signal.len());
        let max_err = signal
            .iter()
            .zip(&recon)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "WOLA round-trip error {max_err}");
    }

    #[test]
    fn every_sample_is_covered() {
        let len = 777;
        let n = 64;
        let hop = 32;
        let w = hann(n);
        let ones = vec![1.0f32; len];
        let frames = analyze(&ones, n, hop, &w);
        let recon = synthesize(&frames, n, hop, &w, len);
        // A constant signal must come back constant (no zero-coverage gaps).
        for (i, &v) in recon.iter().enumerate() {
            assert!((v - 1.0).abs() < 1e-3, "sample {i} not covered: {v}");
        }
    }
}

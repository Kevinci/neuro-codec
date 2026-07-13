//! Principal component analysis — the "training" of the linear autoencoder.
//!
//! **Design:** a linear autoencoder whose reconstruction error is minimal
//! for a given latent size is exactly PCA (this is a classical result).
//! So "training" here means: over a corpus of windowed frames, compute the
//! mean frame and the top-`k` principal directions of their covariance.
//! Encoding projects a frame onto those directions; decoding reconstructs
//! from the projection. The directions are ordered by captured variance,
//! which is what makes the latent naturally *progressive*: the first
//! coefficients matter most.
//!
//! We find the top eigenvectors of the `n×n` covariance by power iteration
//! with deflation. It needs no external linear-algebra library, is
//! deterministic (fixed seed, no `Math::random`), and is robust for the
//! modest `n` (frame length) and `k` used here. It is not the fastest
//! method for large `n` — correctness and zero dependencies over speed,
//! per the project rules.

/// Result of fitting: the mean frame and `k` orthonormal components.
pub struct Basis {
    /// Mean windowed frame, length `n`.
    pub mean: Vec<f32>,
    /// `k` components, row-major `[k, n]`, unit-norm and (near-)orthogonal,
    /// ordered by descending captured variance.
    pub components: Vec<f32>,
    /// Frame length `n`.
    pub n: usize,
    /// Number of components `k`.
    pub k: usize,
}

/// Fit a [`Basis`] of `k` components to `frames` (row-major `[count, n]`).
///
/// `iters` power-iteration steps per component (20–50 is plenty here).
/// Deterministic: components depend only on the input frames.
pub fn fit(frames: &[f32], n: usize, k: usize, iters: usize) -> Basis {
    let count = frames.len() / n;
    let k = k.min(n);

    // Mean frame.
    let mut mean = vec![0.0f32; n];
    if count > 0 {
        for f in 0..count {
            for i in 0..n {
                mean[i] += frames[f * n + i];
            }
        }
        for m in &mut mean {
            *m /= count as f64 as f32;
        }
    }

    // Centered data as f64 for numerical stability during accumulation.
    let mut centered = vec![0.0f64; count * n];
    for f in 0..count {
        for i in 0..n {
            centered[f * n + i] = f64::from(frames[f * n + i]) - f64::from(mean[i]);
        }
    }

    // Covariance C = Xᵀ X  (n×n), symmetric positive semi-definite.
    let mut cov = vec![0.0f64; n * n];
    for f in 0..count {
        let row = &centered[f * n..(f + 1) * n];
        for i in 0..n {
            let ri = row[i];
            if ri == 0.0 {
                continue;
            }
            let base = i * n;
            for j in i..n {
                cov[base + j] += ri * row[j];
            }
        }
    }
    // Mirror the upper triangle into the lower one.
    for i in 0..n {
        for j in (i + 1)..n {
            cov[j * n + i] = cov[i * n + j];
        }
    }

    let mut found = vec![0.0f64; k * n]; // orthonormal components, f64
    let mut v = vec![0.0f64; n];
    let mut tmp = vec![0.0f64; n];
    for c in 0..k {
        // Deterministic, non-degenerate start vector for this component,
        // made orthonormal to everything found so far.
        for (idx, vi) in v.iter_mut().enumerate() {
            *vi = 1.0 + ((c * 31 + idx * 7) % 13) as f64 * 0.01;
        }
        if !orthonormalize(&mut v, &found, c, n) {
            break; // subspace exhausted (c == n); leave the rest as zero
        }

        for _ in 0..iters {
            matvec(&cov, &v, &mut tmp, n);
            let norm = norm2(&tmp);
            if norm < 1e-15 {
                break; // no variance left in this direction; keep v as is
            }
            for (vi, ti) in v.iter_mut().zip(&tmp) {
                *vi = ti / norm;
            }
            // Reorthogonalize so the iterate cannot drift back into an
            // already-captured direction. This is what guarantees an
            // orthonormal basis — and thus monotonically decreasing
            // reconstruction error — even when the covariance is nearly
            // rank-deficient and later "components" are just noise.
            if !orthonormalize(&mut v, &found, c, n) {
                break;
            }
        }

        found[c * n..(c + 1) * n].copy_from_slice(&v);

        // Rayleigh quotient = captured variance (eigenvalue) along v.
        matvec(&cov, &v, &mut tmp, n);
        let eigenvalue = dot(&v, &tmp);
        if eigenvalue > 0.0 {
            // Deflate to speed up convergence of the next component.
            for i in 0..n {
                let vi = v[i];
                if vi == 0.0 {
                    continue;
                }
                let base = i * n;
                for j in 0..n {
                    cov[base + j] -= eigenvalue * vi * v[j];
                }
            }
        }
    }

    let components: Vec<f32> = found.iter().map(|&x| x as f32).collect();

    Basis {
        mean,
        components,
        n,
        k,
    }
}

/// Make `v` orthogonal to the first `c` rows of `found` (each length `n`)
/// and unit-norm. Two Gram-Schmidt passes for numerical stability.
/// Returns `false` if `v` collapses to (near) zero — the found subspace
/// already spans everything.
fn orthonormalize(v: &mut [f64], found: &[f64], c: usize, n: usize) -> bool {
    for _ in 0..2 {
        for p in 0..c {
            let comp = &found[p * n..(p + 1) * n];
            let proj = dot(v, comp);
            for (vi, ci) in v.iter_mut().zip(comp) {
                *vi -= proj * ci;
            }
        }
    }
    let norm = norm2(v);
    if norm < 1e-12 {
        return false;
    }
    for x in v.iter_mut() {
        *x /= norm;
    }
    true
}

fn matvec(mat: &[f64], v: &[f64], out: &mut [f64], n: usize) {
    for (i, o) in out.iter_mut().enumerate() {
        let row = &mat[i * n..(i + 1) * n];
        *o = row.iter().zip(v).map(|(m, x)| m * x).sum();
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm2(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_dominant_direction() {
        // Frames strung along the (1,1)/√2 direction: the first component
        // must recover it and capture almost all the variance.
        let frames = [1.0, 1.0, 2.0, 2.0, -1.0, -1.0, 3.0, 3.0];
        let basis = fit(&frames, 2, 2, 50);
        let c0 = &basis.components[0..2];
        // Components are sign-ambiguous; compare the absolute alignment.
        let align = (c0[0] * c0[1]).signum() * (c0[0].abs() + c0[1].abs());
        assert!(
            (c0[0].abs() - c0[1].abs()).abs() < 0.05 && align.abs() > 0.9,
            "first component {c0:?} is not along (1,1)"
        );
    }

    #[test]
    fn components_are_orthonormal() {
        let frames: Vec<f32> = (0..400).map(|i| (i as f32 / 5.0).sin()).collect();
        let basis = fit(&frames, 8, 4, 40);
        for a in 0..basis.k {
            let va = &basis.components[a * basis.n..(a + 1) * basis.n];
            let norm: f32 = va.iter().map(|x| x * x).sum();
            assert!((norm - 1.0).abs() < 1e-3, "component {a} not unit-norm");
            for b in (a + 1)..basis.k {
                let vb = &basis.components[b * basis.n..(b + 1) * basis.n];
                let dot: f32 = va.iter().zip(vb).map(|(x, y)| x * y).sum();
                assert!(dot.abs() < 1e-2, "components {a},{b} not orthogonal: {dot}");
            }
        }
    }
}

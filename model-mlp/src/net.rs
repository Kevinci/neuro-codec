//! A small feed-forward neural network with hand-written backpropagation
//! and an Adam optimizer.
//!
//! **Design:** deliberately no ML framework (decision D16). The whole
//! engine is a stack of dense layers with `tanh` nonlinearities; forward,
//! backward and the optimizer are ~200 lines we can read and verify. It is
//! not fast for large models — correctness and zero dependencies over
//! speed, per the project rules — but it is a genuine trained neural
//! network, not a closed-form fit.
//!
//! Determinism: weights are initialized from a fixed-seed LCG (no
//! `Math::random`/`Date`), so training is fully reproducible.

/// Activation function of a dense layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    /// Hyperbolic tangent (hidden layers).
    Tanh,
    /// Identity (latent and output layers).
    Identity,
}

impl Act {
    fn apply(self, x: f32) -> f32 {
        match self {
            Act::Tanh => x.tanh(),
            Act::Identity => x,
        }
    }
    /// Derivative given the *pre*-activation `z`.
    fn deriv(self, z: f32) -> f32 {
        match self {
            Act::Tanh => {
                let t = z.tanh();
                1.0 - t * t
            }
            Act::Identity => 1.0,
        }
    }
}

/// A deterministic linear congruential generator for weight init.
struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Lcg(seed.wrapping_mul(6364136223846793005).wrapping_add(1))
    }
    /// Next value in `[-1, 1)`.
    fn next_unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = (self.0 >> 40) as f32 / (1u64 << 24) as f32; // [0,1)
        v * 2.0 - 1.0
    }
}

/// One dense layer `a = act(W·x + b)` with Adam state and grad accumulators.
#[derive(Debug, Clone)]
pub struct Dense {
    in_dim: usize,
    out_dim: usize,
    act: Act,
    w: Vec<f32>, // [out_dim * in_dim]
    b: Vec<f32>, // [out_dim]
    gw: Vec<f32>,
    gb: Vec<f32>,
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
}

impl Dense {
    fn new(in_dim: usize, out_dim: usize, act: Act, lcg: &mut Lcg) -> Self {
        // Xavier-ish scale.
        let scale = (6.0 / (in_dim + out_dim) as f32).sqrt();
        let w = (0..in_dim * out_dim).map(|_| lcg.next_unit() * scale).collect();
        Dense {
            in_dim,
            out_dim,
            act,
            w,
            b: vec![0.0; out_dim],
            gw: vec![0.0; in_dim * out_dim],
            gb: vec![0.0; out_dim],
            mw: vec![0.0; in_dim * out_dim],
            vw: vec![0.0; in_dim * out_dim],
            mb: vec![0.0; out_dim],
            vb: vec![0.0; out_dim],
        }
    }

    fn from_weights(in_dim: usize, out_dim: usize, act: Act, w: Vec<f32>, b: Vec<f32>) -> Self {
        Dense {
            in_dim,
            out_dim,
            act,
            w,
            b,
            gw: vec![0.0; in_dim * out_dim],
            gb: vec![0.0; out_dim],
            mw: vec![0.0; in_dim * out_dim],
            vw: vec![0.0; in_dim * out_dim],
            mb: vec![0.0; out_dim],
            vb: vec![0.0; out_dim],
        }
    }

    /// Forward: fills pre-activations `z` and activations `a` (both
    /// `out_dim`).
    fn forward(&self, x: &[f32], z: &mut [f32], a: &mut [f32]) {
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.b[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            z[o] = acc;
            a[o] = self.act.apply(acc);
        }
    }

    /// Backward: given `da` (dL/da), the cached input `x` and pre-acts `z`,
    /// accumulate grads and write `dx` (dL/dx, `in_dim`).
    fn backward(&mut self, x: &[f32], z: &[f32], da: &[f32], dx: &mut [f32]) {
        dx.iter_mut().for_each(|v| *v = 0.0);
        for o in 0..self.out_dim {
            let dz = da[o] * self.act.deriv(z[o]);
            self.gb[o] += dz;
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let grow = &mut self.gw[o * self.in_dim..(o + 1) * self.in_dim];
            for i in 0..self.in_dim {
                grow[i] += dz * x[i];
                dx[i] += row[i] * dz;
            }
        }
    }

    fn zero_grad(&mut self) {
        self.gw.iter_mut().for_each(|v| *v = 0.0);
        self.gb.iter_mut().for_each(|v| *v = 0.0);
    }

    fn adam_step(&mut self, lr: f32, t: i32, scale: f32) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        let bc1 = 1.0 - B1.powi(t);
        let bc2 = 1.0 - B2.powi(t);
        let step = |p: &mut f32, g: f32, m: &mut f32, v: &mut f32| {
            let g = g * scale;
            *m = B1 * *m + (1.0 - B1) * g;
            *v = B2 * *v + (1.0 - B2) * g * g;
            let mhat = *m / bc1;
            let vhat = *v / bc2;
            *p -= lr * mhat / (vhat.sqrt() + EPS);
        };
        for k in 0..self.w.len() {
            step(&mut self.w[k], self.gw[k], &mut self.mw[k], &mut self.vw[k]);
        }
        for k in 0..self.b.len() {
            step(&mut self.b[k], self.gb[k], &mut self.mb[k], &mut self.vb[k]);
        }
    }
}

/// A symmetric autoencoder: an encoder stack producing a latent vector and
/// a decoder stack reconstructing the input.
#[derive(Debug, Clone)]
pub struct AutoencoderNet {
    enc: Vec<Dense>,
    dec: Vec<Dense>,
    in_dim: usize,
    latent_dim: usize,
}

impl AutoencoderNet {
    /// Build `in → hidden… → latent`, `latent → hidden… (reversed) → in`.
    pub fn new(in_dim: usize, hidden: &[usize], latent_dim: usize, seed: u64) -> Self {
        let mut lcg = Lcg::new(seed);
        let mut enc = Vec::new();
        let mut prev = in_dim;
        for &h in hidden {
            enc.push(Dense::new(prev, h, Act::Tanh, &mut lcg));
            prev = h;
        }
        enc.push(Dense::new(prev, latent_dim, Act::Identity, &mut lcg)); // latent

        let mut dec = Vec::new();
        let mut prev = latent_dim;
        for &h in hidden.iter().rev() {
            dec.push(Dense::new(prev, h, Act::Tanh, &mut lcg));
            prev = h;
        }
        dec.push(Dense::new(prev, in_dim, Act::Identity, &mut lcg)); // output

        AutoencoderNet {
            enc,
            dec,
            in_dim,
            latent_dim,
        }
    }

    /// Encode a centered frame into a latent vector.
    pub fn encode(&self, x: &[f32]) -> Vec<f32> {
        let mut cur = x.to_vec();
        for layer in &self.enc {
            let mut z = vec![0.0; layer.out_dim];
            let mut a = vec![0.0; layer.out_dim];
            layer.forward(&cur, &mut z, &mut a);
            cur = a;
        }
        cur
    }

    /// Decode a latent vector (already truncated/zeroed as desired) into a
    /// centered frame.
    pub fn decode(&self, latent: &[f32]) -> Vec<f32> {
        let mut cur = latent.to_vec();
        for layer in &self.dec {
            let mut z = vec![0.0; layer.out_dim];
            let mut a = vec![0.0; layer.out_dim];
            layer.forward(&cur, &mut z, &mut a);
            cur = a;
        }
        cur
    }

    /// One full-batch training epoch over `frames` (each `in_dim`,
    /// already centered). `cuts` is the list of latent prefix lengths to
    /// train (ordered-dropout for progressive latents). Returns mean MSE.
    pub fn train_epoch(&mut self, frames: &[Vec<f32>], cuts: &[usize], epoch: usize, lr: f32, t: i32) -> f32 {
        for l in self.enc.iter_mut() {
            l.zero_grad();
        }
        for l in self.dec.iter_mut() {
            l.zero_grad();
        }

        let mut total = 0.0f64;
        let n = self.in_dim as f32;
        for (fi, x) in frames.iter().enumerate() {
            // --- forward encoder, caching (x_in, z) per layer ---
            let mut enc_in: Vec<Vec<f32>> = Vec::with_capacity(self.enc.len());
            let mut enc_z: Vec<Vec<f32>> = Vec::with_capacity(self.enc.len());
            let mut cur = x.clone();
            for layer in &self.enc {
                let mut z = vec![0.0; layer.out_dim];
                let mut a = vec![0.0; layer.out_dim];
                layer.forward(&cur, &mut z, &mut a);
                enc_in.push(cur);
                enc_z.push(z);
                cur = a;
            }
            let mut latent = cur; // encoder output

            // ordered dropout: keep a prefix, zero the rest
            let cut = cuts[(fi + epoch) % cuts.len()].min(self.latent_dim);
            for v in latent.iter_mut().skip(cut) {
                *v = 0.0;
            }

            // --- forward decoder, caching ---
            let mut dec_in: Vec<Vec<f32>> = Vec::with_capacity(self.dec.len());
            let mut dec_z: Vec<Vec<f32>> = Vec::with_capacity(self.dec.len());
            let mut cur = latent.clone();
            for layer in &self.dec {
                let mut z = vec![0.0; layer.out_dim];
                let mut a = vec![0.0; layer.out_dim];
                layer.forward(&cur, &mut z, &mut a);
                dec_in.push(cur);
                dec_z.push(z);
                cur = a;
            }
            let out = cur;

            // --- loss + gradient at output (MSE) ---
            let mut grad: Vec<f32> = (0..self.in_dim)
                .map(|i| {
                    let e = out[i] - x[i];
                    total += (e as f64) * (e as f64);
                    2.0 * e / n
                })
                .collect();

            // --- backprop decoder ---
            for li in (0..self.dec.len()).rev() {
                let mut dx = vec![0.0; self.dec[li].in_dim];
                self.dec[li].backward(&dec_in[li], &dec_z[li], &grad, &mut dx);
                grad = dx;
            }
            // grad is now dL/dlatent; zeroed dims must not train the encoder
            for v in grad.iter_mut().skip(cut) {
                *v = 0.0;
            }
            // --- backprop encoder ---
            for li in (0..self.enc.len()).rev() {
                let mut dx = vec![0.0; self.enc[li].in_dim];
                self.enc[li].backward(&enc_in[li], &enc_z[li], &grad, &mut dx);
                grad = dx;
            }
        }

        // --- Adam step (average grads over frames) ---
        let scale = 1.0 / frames.len().max(1) as f32;
        for l in self.enc.iter_mut() {
            l.adam_step(lr, t, scale);
        }
        for l in self.dec.iter_mut() {
            l.adam_step(lr, t, scale);
        }
        (total / (frames.len().max(1) * self.in_dim) as f64) as f32
    }

    /// Serialize all layer weights (encoder then decoder), row-major.
    pub fn weights_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for l in self.enc.iter().chain(self.dec.iter()) {
            for &x in l.w.iter().chain(l.b.iter()) {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        out
    }

    /// Rebuild a net from a topology and flat weight bytes.
    pub fn from_weights_bytes(
        in_dim: usize,
        hidden: &[usize],
        latent_dim: usize,
        bytes: &[u8],
    ) -> Option<Self> {
        let mut pos = 0usize;
        let mut read = |count: usize| -> Option<Vec<f32>> {
            let end = pos + count * 4;
            if end > bytes.len() {
                return None;
            }
            let v = bytes[pos..end]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            pos = end;
            Some(v)
        };
        // encoder dims
        let mut enc = Vec::new();
        let mut prev = in_dim;
        let mut enc_dims: Vec<(usize, usize, Act)> = Vec::new();
        for &h in hidden {
            enc_dims.push((prev, h, Act::Tanh));
            prev = h;
        }
        enc_dims.push((prev, latent_dim, Act::Identity));
        for (i, o, act) in enc_dims {
            let w = read(i * o)?;
            let b = read(o)?;
            enc.push(Dense::from_weights(i, o, act, w, b));
        }
        let mut dec = Vec::new();
        let mut prev = latent_dim;
        let mut dec_dims: Vec<(usize, usize, Act)> = Vec::new();
        for &h in hidden.iter().rev() {
            dec_dims.push((prev, h, Act::Tanh));
            prev = h;
        }
        dec_dims.push((prev, in_dim, Act::Identity));
        for (i, o, act) in dec_dims {
            let w = read(i * o)?;
            let b = read(o)?;
            dec.push(Dense::from_weights(i, o, act, w, b));
        }
        if pos != bytes.len() {
            return None;
        }
        Some(AutoencoderNet {
            enc,
            dec,
            in_dim,
            latent_dim,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_to_reconstruct_a_low_rank_signal() {
        // Frames drawn from a 2-D subspace: a good autoencoder with a
        // small latent must drive reconstruction error down.
        let mut frames = Vec::new();
        for i in 0..200 {
            let a = (i as f32 / 13.0).sin();
            let b = (i as f32 / 7.0).cos();
            frames.push((0..8).map(|k| a * (k as f32 * 0.3).sin() + b * (k as f32 * 0.5).cos()).collect::<Vec<f32>>());
        }
        let mut net = AutoencoderNet::new(8, &[16], 3, 42);
        let cuts = vec![3];
        let first = net.train_epoch(&frames, &cuts, 0, 0.01, 1);
        let mut last = first;
        for e in 1..400 {
            last = net.train_epoch(&frames, &cuts, e, 0.01, (e + 1) as i32);
        }
        assert!(last < first * 0.2, "MLP did not learn: {first} -> {last}");
        assert!(last < 0.02, "final MSE {last} too high");
    }

    #[test]
    fn weights_roundtrip() {
        let net = AutoencoderNet::new(8, &[16], 3, 7);
        let bytes = net.weights_bytes();
        let net2 = AutoencoderNet::from_weights_bytes(8, &[16], 3, &bytes).expect("parses");
        let x = vec![0.1, -0.2, 0.3, 0.0, 0.5, -0.4, 0.2, -0.1];
        assert_eq!(net.encode(&x), net2.encode(&x));
    }
}

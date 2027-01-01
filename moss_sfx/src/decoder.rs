//! Continuous DAC at 50 frames/s. Each residual unit has three dilations.
use super::*;
const RATES: [usize; 5] = [8, 5, 4, 3, 2];
pub fn weight(g: &Device, name: &str, dims: &[usize], raw: Vec<f32>) -> Result<Buf> {
    if !name.ends_with(".weight") || dims[0] == 1 {
        return g.input(raw);
    }
    let (k, c) = (dims[0], dims[1]);
    let rows = raw.len() / (c * k);
    let mut packed = vec![0.; raw.len()];
    if k == 7 {
        // Regular convolution: [output, input, tap] to [output, tap, input].
        for i in 0..rows {
            for j in 0..c {
                for a in 0..k {
                    packed[(i * k + a) * c + j] = raw[(i * c + j) * k + a];
                }
            }
        }
    } else {
        // Transposed convolution: [input, output, tap] to [tap, output, input].
        for i in 0..rows {
            for j in 0..c {
                for a in 0..k {
                    packed[(a * c + j) * rows + i] = raw[(i * c + j) * k + a];
                }
            }
        }
    }
    g.input(packed)
}
impl Model {
    fn conv(&self, x: &Buf, key: &str, c: usize, dil: usize) -> Result<Buf> {
        let n = x.len / c;
        let rows = self.g.map(c"patches", &[n, c, dil], &[x], n * c * 7, |y| {
            for (i, v) in y.chunks_exact_mut(c).enumerate() {
                let a = (i / 7 + (i % 7) * dil).wrapping_sub(3 * dil);
                if a < n {
                    v.copy_from_slice(&x.data[a * c..a * c + c]);
                }
            }
        })?;
        self.linear(&rows, key, 7 * c, 0)
    }
    fn snake(&self, x: &Buf, key: &str) -> Result<Buf> {
        let a = self.w(&format!("{key}.alpha"));
        self.g.map(c"snake", &[a.len], &[x, a], x.len, |y| {
            for (i, v) in y.iter_mut().enumerate() {
                let b = a.data[i % a.len];
                let z = x.data[i];
                *v = z + (b * z).sin().powi(2) / (b + 1e-9);
            }
        })
    }
    fn tile(&self, input: &[f32]) -> Result<Buf> {
        let g = &self.g;
        let x = self.linear(&g.input(input.to_vec())?, "vae/post_quant_conv", 128, 0)?;
        let mut x = self.conv(&x, "vae/decoder.model.0", 128, 1)?;
        let mut c = 2048;
        for (i, rate) in RATES.into_iter().enumerate() {
            let key = format!("vae/decoder.model.{}.block", i + 1);
            let a = self.snake(&x, &format!("{key}.0"))?;
            let h = g.mm(&a, self.w(&format!("{key}.1.weight")), c)?;
            let bias = self.w(&format!("{key}.1.bias"));
            c /= 2;
            x = g.map(c"overlap", &[c, rate, h.len], &[&h, bias], h.len / 2, |y| {
                for (j, v) in y.iter_mut().enumerate() {
                    let pos = j + rate.div_ceil(2) * c;
                    let a = pos + pos / (rate * c) * rate * c;
                    *v = bias.data[j % c]
                        + h.data.get(a).copied().unwrap_or(0.)
                        + h.data.get(a.wrapping_sub(rate * c)).copied().unwrap_or(0.);
                }
            })?;
            for (j, dil) in [1, 3, 9].into_iter().enumerate() {
                let p = format!("{key}.{}.block", j + 2);
                let v = self.snake(&x, &format!("{p}.0"))?;
                let v = self.conv(&v, &format!("{p}.1"), c, dil)?;
                let v = self.snake(&v, &format!("{p}.2"))?;
                let v = self.linear(&v, &format!("{p}.3"), c, 0)?;
                x = g.add(&x, &v)?;
            }
        }
        let v = self.snake(&x, "vae/decoder.model.6")?;
        self.conv(&v, "vae/decoder.model.7", 64, 1)
    }
    pub(crate) fn decode(&self, z: &[f32], samples: usize) -> Result<Vec<f32>> {
        // A stage adds 3*(1+3+9) samples of context per side, then
        // the transpose convolution divides the required span by its stride.
        // 12 latent frames cover all five stages and the initial convolution.
        const EDGE: usize = 12;
        const TILE: usize = 128;
        let mut result = Vec::with_capacity(samples);
        let frames = samples.div_ceil(HOP);
        for i in (0..frames).step_by(TILE) {
            let start = i.saturating_sub(EDGE);
            let end = (i + TILE).min(frames);
            let last = (end + EDGE).min(z.len() / 128);
            let data = self
                .g
                .batch(|| self.tile(&z[start * 128..last * 128]))?
                .into_vec();
            let offset = (i - start) * HOP;
            let count = (end * HOP).min(samples) - i * HOP;
            result.extend(data[offset..offset + count].iter().map(|&a| a.tanh()));
        }
        if !result.iter().all(|v| v.is_finite()) {
            return Err(invalid("Non-finite audio"));
        }
        Ok(result)
    }
}

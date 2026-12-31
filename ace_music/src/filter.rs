//! Mid/side complex gain prediction with overlapping ten-second windows.
use crate::{
    encoder::{assets, mid_side, weights},
    gpu::{Buf, Gpu},
    releases,
    spectral::{Complex, inverse, stft},
    *,
};
use std::collections::HashMap;

pub(crate) struct Filter(HashMap<String, Buf>);

fn narrow(g: &Gpu, x: &[f32]) -> Result<Buf> {
    let b = g.scratch(x.len())?;
    let raw = g.upload(unsafe { x.align_to::<u8>().1 })?;
    g.run(c"narrow", x.len(), &[], &[&raw, &b])?;
    Ok(b)
}
impl Filter {
    pub fn load(g: &Gpu, offline: bool) -> Result<Self> {
        let source = weights(
            &assets(&releases::HISSYFILTER, offline)?,
            "hissyfilter.safetensors",
        )?;
        let mut params = HashMap::new();
        for name in source.names() {
            let v = source.tensor(name)?;
            let mut data = v.values();
            if let &[out, input, h, w] = v.shape.as_slice() {
                let cin = input.next_multiple_of(8);
                let mut packed = vec![0.; out.next_multiple_of(24) * cin * h * w];
                for (id, value) in packed.iter_mut().enumerate() {
                    let lane = id / 2 % 32;
                    let tile = id / 192;
                    let k = (tile % (cin / 8)) * 8
                        + ((lane / 4) & 4)
                        + ((lane / 2) & 1)
                        + ((lane / 4) & 1) * 2;
                    let c = tile / (cin / 8 * h * w) * 24
                        + id / 64 % 3 * 8
                        + ((lane / 4) & 2) * 2
                        + (lane & 1) * 2
                        + id % 2;
                    let d = tile / (cin / 8) % (h * w);
                    if k < input && c < out {
                        *value = data[(c * input + k) * h * w + d];
                    }
                }
                data = packed;
            }
            params.insert(name.to_owned(), narrow(g, &data)?);
        }
        g.wait()?;
        Ok(Self(params))
    }
    fn once(&self, g: &Gpu, x: &[f32], strength: f32) -> Result<Vec<f32>> {
        let (mid, side) = mid_side(x);
        let mut spec = [
            stft(&mid, 4096, 480, 2049, true)?,
            stft(&side, 4096, 480, 2049, true)?,
        ];
        let n = spec[0].len();
        let mut features = vec![0.; n * 8];
        for (i, row) in features.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            for ch in 0..2 {
                let a = spec[ch][i];
                let mag = a.norm() + 1e-5;
                let b = a.scale(mag.powf(-0.7));
                row[ch] = b.0;
                row[ch + 2] = b.1;
                row[ch + 4] = mag.ln() * 0.2;
            }
        }
        let w = |name: &str| &self.0[name];
        let conv = |name: &str, x: &Buf, y: &Buf, [input, output, k, df, dt, act]: [usize; 6]| {
            g.run(
                c"hiss_conv",
                n.div_ceil(32) * output.div_ceil(24) * 32,
                &[n, input, output, k, df, dt, act],
                &[
                    x,
                    w(&format!("{name}.weight")),
                    w(&format!("{name}.bias")),
                    y,
                ],
            )
        };
        let h = g.scratch(n * 48)?;
        let norm = g.scratch(n * 48)?;
        let act = g.scratch(n * 48)?;
        conv("inp", &narrow(g, &features)?, &h, [8, 48, 3, 1, 1, 0])?;
        for (i, (time, freq)) in [
            (1, 1),
            (2, 1),
            (4, 2),
            (8, 1),
            (16, 4),
            (1, 2),
            (2, 1),
            (4, 1),
            (8, 2),
            (16, 1),
        ]
        .into_iter()
        .enumerate()
        {
            let name = format!("blocks.{i}");
            g.run(
                c"hiss_norm",
                n * 32,
                &[],
                &[
                    &h,
                    w(&format!("{name}.norm.norm.weight")),
                    w(&format!("{name}.norm.norm.bias")),
                    &norm,
                ],
            )?;
            conv(
                &format!("{name}.conv"),
                &norm,
                &act,
                [48, 48, 3, freq, time, 1],
            )?;
            conv(&format!("{name}.mix"), &act, &h, [48, 48, 1, 1, 1, 2])?;
        }
        let gain = g.scratch(n * 4)?;
        conv("out", &h, &gain, [48, 4, 3, 1, 1, 0])?;
        let gains = g.read(&gain, 0, n * 4, true)?;
        for (ch, s) in spec.iter_mut().enumerate() {
            for (z, f) in s.iter_mut().zip(gains.as_chunks::<4>().0.iter()) {
                let mut gain = Complex(1. + f[ch], f[ch + 2]);
                if strength != 1. {
                    let size = (gain.norm() + 1e-8).powf(strength);
                    let (sin, cos) = (strength * gain.1.atan2(gain.0)).sin_cos();
                    gain = Complex(cos * size, sin * size);
                }
                *z = z.advance(Complex(gain.0, -gain.1));
            }
        }
        let m = inverse(&spec[0], 2049, x.len() / 2)?;
        let s = inverse(&spec[1], 2049, x.len() / 2)?;
        Ok(m.into_iter()
            .zip(s)
            .flat_map(|(m, s)| [m + s, m - s])
            .collect())
    }
    pub fn apply(&self, g: &Gpu, x: &[f32], strength: f32) -> Result<Vec<f32>> {
        const MARGIN: usize = 36000;
        const FADE: usize = 24000;
        const CHUNK: usize = 480000;
        let count = x.len() / 2;
        if count <= 2048 || strength == 0. {
            return Ok(x.to_vec());
        }
        let mut out = vec![0.; x.len()];
        let mut weights = vec![0.; count];
        let mut start = 0;
        loop {
            let end = (start + CHUNK).min(count);
            start = end.saturating_sub(CHUNK);
            let y = self.once(g, &x[2 * start..2 * end], strength)?;
            let ramp = |d: usize| d.saturating_sub(MARGIN).min(FADE - 1) as f32 / (FADE - 1) as f32;
            for i in start..end {
                let mut a = 1.;
                if start != 0 {
                    a = ramp(i - start);
                }
                if end < count {
                    a *= ramp(end - 1 - i);
                }
                weights[i] += a;
                for j in 0..2 {
                    out[2 * i + j] += a * y[(i - start) * 2 + j];
                }
            }
            if end == count {
                break;
            }
            start = end - 2 * MARGIN - FADE;
        }
        for (row, w) in out.as_chunks_mut::<2>().0.iter_mut().zip(weights) {
            for v in row {
                *v /= w.max(1e-6);
            }
        }
        Ok(out)
    }
}

use crate::{Result, gguf::Gguf, invalid};
use std::f32::consts::PI;

pub(crate) struct Features {
    pub sample_rate: usize,
    pub hop: usize,
    pub mels: usize,
    fft: usize,
    window: Vec<f32>,
    window_offset: usize,
    basis: Vec<Vec<(usize, f32)>>,
    preemph: f32,
    normalize: bool,
    mask: bool,
    twiddles: Vec<(f32, f32)>,
    permutation: Vec<usize>,
}
impl Features {
    pub fn load(g: &mut Gguf) -> Result<Self> {
        let sample_rate = g.get("asr.preprocessor.sample_rate")?.integer()?;
        let fft = g.get("asr.preprocessor.n_fft")?.integer()?;
        let mels = g.get("asr.preprocessor.features")?.integer()?;
        let win =
            (g.get("asr.preprocessor.window_size")?.float()? * sample_rate as f32 + 0.5) as usize;
        let hop =
            (g.get("asr.preprocessor.window_stride")?.float()? * sample_rate as f32 + 0.5) as usize;
        if sample_rate != 16000
            || !fft.is_power_of_two()
            || fft > 16384
            || win < 2
            || win > fft
            || hop == 0
        {
            return Err(invalid("invalid Parakeet frontend geometry"));
        }
        let periodic = g
            .meta
            .get("asr.preprocessor.hann_periodic")
            .map(|v| v.boolean())
            .transpose()?
            .unwrap_or(true);
        let centered = g
            .meta
            .get("asr.preprocessor.stft_center_window")
            .map(|v| v.boolean())
            .transpose()?
            .unwrap_or(false);
        let denom = if periodic { win } else { win - 1 } as f32;
        let window = (0..win)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / denom).cos()))
            .collect();
        let fb = g.take("preprocessor.fb")?;
        if fb.dims != [fft / 2 + 1, mels] {
            return Err(invalid("invalid mel filterbank shape"));
        }
        let bits = fft.trailing_zeros();
        Ok(Self {
            sample_rate,
            hop,
            mels,
            fft,
            window,
            window_offset: if centered { (fft - win) / 2 } else { 0 },
            // Triangular mel filters are sparse; retain their original bin
            // order and skip exact zeros without changing the weighted sum.
            basis: fb
                .data
                .chunks_exact(fft / 2 + 1)
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .filter_map(|(i, w)| if *w == 0.0 { None } else { Some((i, *w)) })
                        .collect()
                })
                .collect(),
            preemph: g.get("asr.preprocessor.preemph")?.float()?,
            normalize: g.get("asr.preprocessor.normalize")?.string()? == "per_feature",
            mask: g
                .meta
                .get("asr.preprocessor.mask_invalid_frames")
                .map(|v| v.boolean())
                .transpose()?
                .unwrap_or(false),
            twiddles: (0..fft / 2)
                .map(|i| {
                    let a = -2.0 * PI * i as f32 / fft as f32;
                    (a.cos(), a.sin())
                })
                .collect(),
            permutation: (0..fft)
                .map(|i| i.reverse_bits() >> (usize::BITS - bits))
                .collect(),
        })
    }
    pub fn compute(&self, audio: &[f32]) -> Vec<f32> {
        if audio.is_empty() {
            return Vec::new();
        }
        let t = audio.len() / self.hop + 1;
        let valid = audio.len() / self.hop;
        let mut pre = vec![0.0; audio.len() + self.fft];
        pre[self.fft / 2] = audio[0];
        for i in 1..audio.len() {
            pre[self.fft / 2 + i] = audio[i] - self.preemph * audio[i - 1];
        }
        let bins = self.fft / 2 + 1;
        let mut re = vec![0.0; self.fft];
        let mut im = vec![0.0; self.fft];
        let mut power = vec![0.0; bins];
        let mut out = vec![0.0; t * self.mels];
        for f in 0..t {
            re.fill(0.0);
            im.fill(0.0);
            for (i, w) in self.window.iter().enumerate() {
                let j = i + self.window_offset;
                re[self.permutation[j]] = pre[f * self.hop + j] * w;
            }
            let mut len = 2;
            while len <= self.fft {
                let half = len / 2;
                let step = self.fft / len;
                for start in (0..self.fft).step_by(len) {
                    for j in 0..half {
                        let (wr, wi) = self.twiddles[j * step];
                        let a = start + j;
                        let b = a + half;
                        let tr = wr * re[b] - wi * im[b];
                        let ti = wr * im[b] + wi * re[b];
                        re[b] = re[a] - tr;
                        im[b] = im[a] - ti;
                        re[a] += tr;
                        im[a] += ti;
                    }
                }
                len *= 2;
            }
            for k in 0..bins {
                power[k] = re[k] * re[k] + im[k] * im[k];
            }
            for m in 0..self.mels {
                let sum: f32 = self.basis[m].iter().map(|(bin, w)| w * power[*bin]).sum();
                out[f * self.mels + m] = (sum + 1.0 / 16_777_216.0).ln();
            }
        }
        if self.normalize {
            for m in 0..self.mels {
                let mean = if valid == 0 {
                    0.0
                } else {
                    (0..valid)
                        .map(|f| out[f * self.mels + m] as f64)
                        .sum::<f64>()
                        / valid as f64
                };
                let var = (0..valid)
                    .map(|f| {
                        let d = out[f * self.mels + m] as f64 - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / valid.saturating_sub(1).max(1) as f64;
                let inv = 1.0 / (var.sqrt() + 1e-5);
                for f in 0..t {
                    out[f * self.mels + m] = if f < valid {
                        ((out[f * self.mels + m] as f64 - mean) * inv) as f32
                    } else {
                        0.0
                    };
                }
            }
        } else if self.mask {
            out[valid * self.mels..].fill(0.0);
        }
        out
    }
}

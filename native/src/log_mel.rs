//! Windowed log-mel power spectra shared by the speech models.
// Extracted from the Parakeet frontend. See parakeet/NOTICE.
use crate::{Result, invalid};
use std::f32::consts::PI;

pub struct LogMel {
    hop: usize,
    mels: usize,
    fft: usize,
    window: Vec<f32>,
    window_offset: usize,
    basis: Vec<Vec<(usize, f32)>>,
    preemph: f32,
    twiddles: Vec<(f32, f32)>,
    permutation: Vec<usize>,
}

impl LogMel {
    /// One triangle per row, with FFT bins in increasing frequency order.
    pub fn new(
        fft: usize,
        hop: usize,
        win: usize,
        periodic: bool,
        centered: bool,
        preemph: f32,
        filters: &[f32],
    ) -> Result<Self> {
        if !fft.is_power_of_two()
            || fft > 16384
            || win < 2
            || win > fft
            || hop == 0
            || filters.is_empty()
            || !filters.len().is_multiple_of(fft / 2 + 1)
        {
            return Err(invalid("invalid log-mel geometry"));
        }
        let mels = filters.len() / (fft / 2 + 1);
        let denom = if periodic { win } else { win - 1 } as f32;
        let window = (0..win)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / denom).cos()))
            .collect();
        let bits = fft.trailing_zeros();
        Ok(Self {
            hop,
            mels,
            fft,
            window,
            window_offset: if centered { (fft - win) / 2 } else { 0 },
            // Triangular mel filters are sparse; retain their original bin
            // order and skip exact zeros without changing the weighted sum.
            basis: filters
                .chunks_exact(fft / 2 + 1)
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .filter_map(|(i, w)| if *w == 0.0 { None } else { Some((i, *w)) })
                        .collect()
                })
                .collect(),
            preemph,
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

    /// Centered, zero-padded windows including the final partial frame.
    pub fn compute(&self, audio: &[f32]) -> Vec<f32> {
        if audio.is_empty() {
            return Vec::new();
        }
        let t = audio.len() / self.hop + 1;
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
        out
    }
}

#[test]
fn impulse_and_silence() -> Result<()> {
    let mel = LogMel::new(8, 4, 4, true, true, 0., &[1.; 5])?;
    let mut audio = [0.; 8];
    audio[0] = 1.;
    let frames = mel.compute(&audio);
    assert!((frames[0] - 5f32.ln()).abs() < 1e-6);
    assert_eq!(frames[1..], [(1f32 / 16777216.).ln(); 2]);
    Ok(())
}

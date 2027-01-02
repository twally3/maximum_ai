use crate::{Result, gguf::Gguf, invalid};
use native::log_mel::LogMel;

pub(crate) struct Features {
    pub sample_rate: usize,
    pub hop: usize,
    pub mels: usize,
    mel: LogMel,
    normalize: bool,
    mask: bool,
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
        let fb = g.take("preprocessor.fb")?;
        if fb.dims != [fft / 2 + 1, mels] {
            return Err(invalid("invalid mel filterbank shape"));
        }

        let preemph = g.get("asr.preprocessor.preemph")?.float()?;
        Ok(Self {
            sample_rate,
            hop,
            mels,
            mel: LogMel::new(fft, hop, win, periodic, centered, preemph, &fb.data)?,
            normalize: g.get("asr.preprocessor.normalize")?.string()? == "per_feature",
            mask: g
                .meta
                .get("asr.preprocessor.mask_invalid_frames")
                .map(|v| v.boolean())
                .transpose()?
                .unwrap_or(false),
        })
    }
    pub fn compute(&self, audio: &[f32]) -> Vec<f32> {
        if audio.is_empty() {
            return Vec::new();
        }
        let t = audio.len() / self.hop + 1;
        let valid = audio.len() / self.hop;
        let mut out = self.mel.compute(audio);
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

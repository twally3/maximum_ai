use crate::Result;
use native::gguf::{Gguf, Value};
pub use native::wav::read_wav;

pub(crate) struct Frontend {
    pub mels: usize,
    pub fft: usize,
    pub hop: usize,
    window: Vec<f32>,
    basis: Vec<f32>,
    preemph: f32,
    mask: bool,
    normalize: bool,
}
impl Frontend {
    pub fn new(g: &Gguf) -> Result<Self> {
        let mels = g.int("asr.preprocessor.features")?;
        let fft = g.int("asr.preprocessor.n_fft")?;
        let rate = g.int("asr.preprocessor.sample_rate")?;
        let float = |k: &str| g.get(k)?.float();
        let win = (float("asr.preprocessor.window_size")? * rate as f32 + 0.5) as usize;
        let hop = (float("asr.preprocessor.window_stride")? * rate as f32 + 0.5) as usize;
        if rate != 16000 || fft != 512 || mels != 128 || win < 2 || win > fft || hop != 160 {
            return Err("Unsupported mel frontend geometry".into());
        }
        let periodic = g
            .meta
            .get("asr.preprocessor.hann_periodic")
            .map(Value::boolean)
            .transpose()?
            .unwrap_or(true);
        let centered = g
            .meta
            .get("asr.preprocessor.stft_center_window")
            .map(Value::boolean)
            .transpose()?
            .unwrap_or(false);
        let mut window = vec![0.; fft];
        let start = if centered { (fft - win) / 2 } else { 0 };
        for i in 0..win {
            window[start + i] = 0.5
                * (1.
                    - (2. * std::f32::consts::PI * i as f32
                        / (win - usize::from(!periodic)) as f32)
                        .cos());
        }
        let basis = g.tensor("preprocessor.fb")?;
        if basis.dims != [fft / 2 + 1, mels] {
            return Err(format!("Invalid mel filterbank shape {:?}", basis.dims).into());
        }
        Ok(Self {
            mels,
            fft,
            hop,
            window,
            basis: basis.data.clone(),
            preemph: float("asr.preprocessor.preemph")?,
            mask: g
                .meta
                .get("asr.preprocessor.mask_invalid_frames")
                .map(Value::boolean)
                .transpose()?
                .unwrap_or(false),
            normalize: g
                .meta
                .get("asr.preprocessor.normalize")
                .map(Value::string)
                .transpose()?
                == Some("per_feature"),
        })
    }
    pub fn compute(&self, audio: &[f32]) -> Vec<f32> {
        self.frames(audio, 0, audio.len() / self.hop + 1, true)
    }
    // Global frame indexing keeps streaming pre-emphasis continuous at chunk boundaries.
    pub fn frames(&self, audio: &[f32], first: usize, count: usize, final_mask: bool) -> Vec<f32> {
        let bins = self.fft / 2 + 1;
        let mut out = vec![0.; count * self.mels];
        let mut re = vec![0.; self.fft];
        let mut im = vec![0.; self.fft];
        let mut power = vec![0.; bins];
        for frame in 0..count {
            let t = first + frame;
            if final_mask && self.mask && t >= audio.len() / self.hop {
                continue;
            }
            re.fill(0.);
            im.fill(0.);
            for (i, w) in self.window.iter().enumerate() {
                let idx = (t * self.hop + i) as isize - self.fft as isize / 2;
                if idx >= 0 && (idx as usize) < audio.len() {
                    let j = idx as usize;
                    re[i] = (audio[j]
                        - if j > 0 {
                            self.preemph * audio[j - 1]
                        } else {
                            0.
                        })
                        * w;
                }
            }
            fft(&mut re, &mut im);
            for k in 0..bins {
                power[k] = re[k] * re[k] + im[k] * im[k];
            }
            for m in 0..self.mels {
                let sum = self.basis[m * bins..(m + 1) * bins]
                    .iter()
                    .zip(&power)
                    .map(|(w, p)| w * p)
                    .sum::<f32>();
                out[frame * self.mels + m] = (sum + 1. / 16777216.).ln();
            }
        }
        if self.normalize && final_mask {
            let valid = count.min(audio.len() / self.hop);
            for m in 0..self.mels {
                let mean = (0..valid)
                    .map(|t| out[t * self.mels + m] as f64)
                    .sum::<f64>()
                    / valid.max(1) as f64;
                let var = (0..valid)
                    .map(|t| (out[t * self.mels + m] as f64 - mean).powi(2))
                    .sum::<f64>()
                    / valid.saturating_sub(1).max(1) as f64;
                let inv = 1. / (var.sqrt() + 1e-5);
                for t in 0..count {
                    out[t * self.mels + m] = if t < valid {
                        ((out[t * self.mels + m] as f64 - mean) * inv) as f32
                    } else {
                        0.
                    };
                }
            }
        }
        out
    }
}

#[test]
fn filterbank_requires_frequency_bins_first() -> Result<()> {
    use native::gguf::Tensor;
    let mut g = Gguf {
        meta: [
            ("features", Value::Integer(128)),
            ("n_fft", Value::Integer(512)),
            ("sample_rate", Value::Integer(16000)),
            ("window_size", Value::Float(0.025)),
            ("window_stride", Value::Float(0.01)),
            ("preemph", Value::Float(0.97)),
        ]
        .into_iter()
        .map(|(key, value)| (format!("asr.preprocessor.{key}"), value))
        .collect(),
        tensors: [(
            "preprocessor.fb".into(),
            Tensor {
                dims: vec![257, 128],
                kind: 0,
                data: vec![0.; 257 * 128],
                q8: None,
            },
        )]
        .into(),
    };
    Frontend::new(&g)?;
    g.tensors
        .get_mut("preprocessor.fb")
        .unwrap()
        .dims
        .swap(0, 1);
    let err = Frontend::new(&g).err().expect("transposed filterbank");
    assert!(err.to_string().contains("filterbank shape"));
    Ok(())
}
fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = -2. * std::f32::consts::PI / len as f32;
        let (wi0, wr0) = angle.sin_cos();
        for start in (0..n).step_by(len) {
            let (mut wr, mut wi) = (1., 0.);
            for k in 0..len / 2 {
                let a = start + k;
                let b = a + len / 2;
                let tr = wr * re[b] - wi * im[b];
                let ti = wr * im[b] + wi * re[b];
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                let next = wr * wr0 - wi * wi0;
                wi = wr * wi0 + wi * wr0;
                wr = next;
            }
        }
        len *= 2;
    }
}

#[test]
fn trimmed_stream_frames_match_whole_recording_with_preemphasis() {
    let fe = Frontend {
        mels: 1,
        fft: 8,
        hop: 2,
        window: vec![1.; 8],
        basis: vec![0., 1., 0., 0., 0.],
        preemph: 0.97,
        mask: true,
        normalize: false,
    };
    let mut audio = vec![0.; 32];
    audio[11] = 1.;
    let offline = fe.compute(&audio);
    let tail = fe.frames(&audio[6..], 5, 8, false);
    assert_eq!(tail, offline[8..16]);
    assert_eq!(offline[16], 0.);
    // The first sample of frame 8 depends on the impulse at index 11.
    assert!((tail[0] - (0.97f32.powi(2) + 1. / 16777216.).ln()).abs() < 1e-6);
}

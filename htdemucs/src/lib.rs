//! Hybrid Transformer Demucs. Audio tensors contain interleaved stereo at 44.1 kHz.
#[cfg(feature = "metal")]
mod metal;
mod network;
mod ops;
pub mod releases;
mod spectral;
use native::invalid;
pub use native::{Result, runtime::Backend, tensor::Tensor};
use std::path::Path;
pub const RATE: usize = 44100;
const SEGMENT: usize = 343980;
const STEP: usize = SEGMENT * 3 / 4;
const FRAMES: usize = SEGMENT.div_ceil(1024);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Variant {
    #[default]
    Four,
    Six,
}
impl Variant {
    pub fn id(self) -> &'static str {
        match self {
            Self::Four => "htdemucs",
            Self::Six => "htdemucs-6s",
        }
    }
    pub fn names(self) -> &'static [&'static str] {
        match self {
            Self::Four => &["drums", "bass", "other", "vocals"],
            Self::Six => &["drums", "bass", "other", "vocals", "guitar", "piano"],
        }
    }
    pub fn file(self) -> &'static str {
        match self {
            Self::Four => releases::FOUR,
            Self::Six => releases::SIX,
        }
    }
}
impl std::str::FromStr for Variant {
    type Err = native::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "htdemucs" => Ok(Self::Four),
            "htdemucs-6s" => Ok(Self::Six),
            _ => Err(invalid("Expected htdemucs or htdemucs-6s")),
        }
    }
}
#[derive(Debug, Default, Clone, Copy)]
pub struct Config {
    pub variant: Variant,
    pub backend: Backend,
    pub local_files_only: bool,
}
pub struct Stem {
    pub name: &'static str,
    pub audio: Tensor,
}
pub struct Model {
    network: network::Network,
    variant: Variant,
}
#[derive(Clone, Copy)]
struct Stats {
    mean: f32,
    std: f32,
}
fn stats(samples: impl Iterator<Item = f64>, epsilon: f64) -> Stats {
    let (mut s, mut sq, mut n) = (0., 0., 0usize);
    for a in samples {
        s += a;
        sq += a * a;
        n += 1
    }
    let mean = s / n as f64;
    Stats {
        mean: mean as f32,
        std: (((sq - s * mean).max(0.) / n.saturating_sub(1).max(1) as f64).sqrt() + epsilon)
            as f32,
    }
}
fn normalize(x: &mut [f32]) -> Stats {
    let s = stats(x.iter().map(|&v| v as f64), 1e-5);
    for a in x {
        *a = (*a - s.mean) / s.std
    }
    s
}
pub fn read(path: impl AsRef<Path>) -> Result<Tensor> {
    native::audio::read_stereo_polyphase(path.as_ref(), RATE as u32, 3600)
}
impl Model {
    pub fn load(config: Config) -> Result<Self> {
        let cache = checkpoints::Cache::workspace(config.local_files_only)?;
        let spec = &releases::RELEASE;
        let path = cache
            .pinned_files(spec, Path::new(spec.id))?
            .file(config.variant.file())?;
        Ok(Self {
            network: network::Network::load(&path, config.variant, config.backend)?,
            variant: config.variant,
        })
    }
    pub fn separate(&self, audio: &Tensor) -> Result<Vec<Stem>> {
        self.separate_with_progress(audio, |_, _| {})
    }
    pub fn separate_with_progress(
        &self,
        audio: &Tensor,
        progress: impl FnMut(usize, usize),
    ) -> Result<Vec<Stem>> {
        self.run(audio, 0..self.variant.names().len(), progress)
    }
    /// Reconstruct only the requested stem, without allocating the other tracks.
    pub fn stem(
        &self,
        audio: &Tensor,
        name: &str,
        progress: impl FnMut(usize, usize),
    ) -> Result<Stem> {
        let i = self
            .variant
            .names()
            .iter()
            .position(|&s| s == name)
            .ok_or_else(|| invalid(format!("Unknown stem {name}")))?;
        Ok(self.run(audio, i..i + 1, progress)?.remove(0))
    }
    fn run(
        &self,
        audio: &Tensor,
        selection: std::ops::Range<usize>,
        mut progress: impl FnMut(usize, usize),
    ) -> Result<Vec<Stem>> {
        let n = audio.rows;
        if n == 0
            || n > 3600 * RATE
            || audio.cols != 2
            || audio.data.len() != n * 2
            || !audio.finite()
        {
            return Err(invalid(
                "Expected nonempty finite 44.1 kHz stereo, up to one hour",
            ));
        }
        let global = stats(
            audio
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| (p[0] as f64 + p[1] as f64) * 0.5),
            1e-8,
        );
        // The reference uses a centered final window with available left context.
        // The triangular weights start at the first valid frame, even for a short tail.
        let mut outputs: Vec<_> = self.variant.names()[selection.clone()]
            .iter()
            .map(|&name| Stem {
                name,
                audio: Tensor::zeros(n, 2),
            })
            .collect();
        let mut weights = vec![0.; n];
        for (index, start) in (0..n).step_by(STEP).enumerate() {
            let count = SEGMENT.min(n - start);
            let pad = (SEGMENT - count) / 2;
            let mut wave = vec![0.; SEGMENT * 2];
            let src = start.saturating_sub(pad);
            let dst = pad.saturating_sub(start);
            let len = (n - src).min(SEGMENT - dst);
            for (v, &x) in wave[2 * dst..]
                .iter_mut()
                .zip(&audio.data[2 * src..2 * (src + len)])
            {
                *v = (x - global.mean) / global.std
            }
            let mut freq = spectral::analyze(&wave)?;
            let fs = normalize(&mut freq);
            let ts = normalize(&mut wave);
            let (freq, wave) = self.network.forward(freq, wave)?;
            let data = spectral::synthesize(
                &freq,
                &wave,
                fs,
                ts,
                self.variant.names().len() * 2,
                selection.start * 2..selection.end * 2,
            )?;
            for j in 0..count {
                let w = (j + 1).min(SEGMENT - j) as f32 / (SEGMENT / 2) as f32;
                weights[start + j] += w;
                for (stem, pair) in outputs.iter_mut().zip(data.as_chunks::<2>().0.iter()) {
                    for ch in 0..2 {
                        stem.audio.data[(start + j) * 2 + ch] += w * pair[ch][pad + j]
                    }
                }
            }
            progress(index + 1, n.div_ceil(STEP));
        }
        for stem in &mut outputs {
            for (pair, &w) in stem
                .audio
                .data
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(&weights)
            {
                for v in pair {
                    *v = *v / w * global.std + global.mean
                }
            }
            if !stem.audio.finite() {
                return Err(invalid("Non-finite stem output"));
            }
        }
        Ok(outputs)
    }
}
/// Store unnormalized floating point samples. No per-stem gain changes.
pub fn write_wav(path: impl AsRef<Path>, audio: &Tensor) -> Result<()> {
    native::audio::write_float_wav(path, audio, RATE as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn models_and_weights() {
        for (name, v, count) in [
            ("htdemucs", Variant::Four, 4),
            ("htdemucs-6s", Variant::Six, 6),
        ] {
            assert_eq!(name.parse::<Variant>().unwrap(), v);
            assert_eq!(v.names().len(), count);
            assert_eq!(v.id(), name);
            assert_eq!(v.names()[3], "vocals");
            assert!(
                releases::RELEASE
                    .files
                    .iter()
                    .any(|(path, hash)| *path == v.file() && hash.len() == 64)
            );
        }
        assert!("other".parse::<Variant>().is_err());
    }
    #[test]
    fn signal_normalization() {
        let mut v = [0., 1., 2.];
        let s = normalize(&mut v);
        assert_eq!(s.mean, 1.);
        assert!((s.std - 1.00001).abs() < 1e-6);
        assert_eq!(v[0], -v[2]);
        let mut constant = [0.75; 2];
        normalize(&mut constant);
        assert_eq!(constant, [0.; 2]);
    }
    #[test]
    fn spectral_alignment_and_stereo() -> Result<()> {
        let mut x = vec![0.; 2 * SEGMENT];
        for (i, p) in x.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            p[0] = (i as f32 * 0.031).sin();
            p[1] = (i as f32 * 0.12).cos() * 0.5;
        }
        let bins = spectral::analyze(&x)?;
        let s = Stats { mean: 0., std: 1. };
        let y = spectral::synthesize(&bins, &vec![0.; x.len()], s, s, 2, 0..2)?;
        for i in 4096..SEGMENT - 4096 {
            for ch in 0..2 {
                assert!((x[2 * i + ch] - y[ch][i]).abs() < 0.0003)
            }
        }
        Ok(())
    }
    #[test]
    fn float_wav_round_trip() -> Result<()> {
        let path = std::env::temp_dir().join(format!("htdemucs-{}.wav", std::process::id()));
        let pcm = Tensor::from_vec(3, 2, vec![-1.2, 0., 0.25, 0.5, 0.75, 1.3])?;
        write_wav(&path, &pcm)?;
        let decoded = read(&path)?;
        std::fs::remove_file(path)?;
        assert_eq!(pcm.data, decoded.data);
        Ok(())
    }
    #[test]
    fn patch_alignment() -> Result<()> {
        let device = ops::Device::new(Backend::Cpu)?;
        let x = device.input(vec![1., 2., 3., 4., 5., 6.])?;
        let y = device.patches(&x, [2, 3], [1, 3], 2)?.into_vec();
        assert_eq!(
            y,
            [
                0., 1., 3., 0., 2., 0., 1., 3., 0., 0., 4., 6., 0., 5., 0., 4., 6., 0.
            ]
        );
        Ok(())
    }
    #[test]
    #[ignore = "requires both cached GGUFs, optionally HTDEMUCS_FIXTURES for audio.cpp"]
    fn compare_stems() -> Result<()> {
        let root = std::env::var_os("HTDEMUCS_FIXTURES").map(std::path::PathBuf::from);
        let audio = if let Some(dir) = &root {
            read(dir.join("input.wav"))?
        } else {
            // Exercise the overlap and a partial final window without external audio.
            let mut input = Tensor::zeros(STEP + 256, 2);
            for (i, pair) in input.data.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                pair[0] = 0.3 * (i as f32 * 0.031).sin();
                pair[1] = 0.1 * (i as f32 * 0.057).cos();
            }
            input
        };
        for variant in [Variant::Four, Variant::Six] {
            let model = Model::load(Config {
                variant,
                local_files_only: true,
                ..Default::default()
            })?;
            let stems = model.separate(&audio)?;
            let vocal = model.stem(&audio, "vocals", |_, _| {})?;
            assert_eq!(vocal.audio.data, stems[3].audio.data);
            assert_eq!(stems.len(), variant.names().len());
            for stem in &stems {
                assert_eq!(stem.audio.rows, audio.rows);
                assert!(stem.audio.finite());
                let Some(root) = &root else { continue };
                let expected = read(
                    root.join(variant.names().len().to_string())
                        .join(format!("{}.wav", stem.name)),
                )?;
                assert_eq!(expected.rows, audio.rows);
                let energy = expected
                    .data
                    .iter()
                    .map(|&v| (v as f64).powi(2))
                    .sum::<f64>();
                let error = expected
                    .data
                    .iter()
                    .zip(&stem.audio.data)
                    .map(|(a, b)| f64::from(a - b).powi(2))
                    .sum::<f64>();
                let snr = 10. * (energy / error).log10();
                eprintln!("{variant:?} {} {snr:.2} dB", stem.name);
                assert!(error <= energy * 0.001 + expected.data.len() as f64 * 1e-10);
            }
        }
        Ok(())
    }
}

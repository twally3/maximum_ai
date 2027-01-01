//! MOSS-SoundEffect v2 inference. Load once and reuse the model for new prompts.
//! The CPU uses Accelerate. The default build also supports Metal.
use native::invalid;
pub use native::{Result, runtime::Backend};
mod decoder;
#[cfg(feature = "metal")]
mod metal;
mod network;
mod ops;
mod random;
pub mod releases;
mod tokenizer;
use ops::{Buf, Device};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};
/// Mono output sample rate in Hz.
pub const RATE: usize = 48000;
const HOP: usize = 960;
const WIDTH: usize = 1536;
const TEXT: usize = 2048;
#[derive(Debug, Clone)]
pub struct Config {
    /// Auto selects Metal when present, otherwise Accelerate.
    pub backend: Backend,
    /// Checkpoint precision. Use 8 for Q8_0 or 16 for BF16.
    pub bits: usize,
    pub local_files_only: bool,
    /// Pinned Hub ID or a local copy of the release directory.
    pub model: PathBuf,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            backend: Backend::Auto,
            bits: 8,
            local_files_only: false,
            model: releases::RELEASE.id.into(),
        }
    }
}
impl Config {
    /// Resolve and verify only the selected checkpoint.
    pub fn download(&self) -> Result<PathBuf> {
        let (file, (bytes, parts)) = match self.bits {
            8 => (releases::Q8, releases::Q8_PARTS),
            16 => (releases::BF16, releases::BF16_PARTS),
            _ => return Err(invalid("Use 8 or 16 bits")),
        };
        checkpoints::Cache::workspace(self.local_files_only)?
            .pinned_files(&releases::RELEASE, &self.model)?
            .file_with_parts(file, bytes, &parts)
    }
}
#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: String,
    pub negative_prompt: String,
    /// Requested output length in seconds. Rounded to one decimal place.
    pub duration: f64,
    pub steps: usize,
    /// Classifier-free guidance. A value of one skips the negative pass.
    pub guidance: f32,
    pub sigma_shift: f32,
    /// As in PyTorch CPU MT19937, the low 32 bits initialize the generator.
    pub seed: u64,
    pub append_duration_suffix: bool,
    /// Length of the latent canvas in whole seconds. The trained window is 30.
    pub window: usize,
}
impl Default for Request {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative_prompt: String::new(),
            duration: 10.,
            steps: 100,
            guidance: 4.,
            sigma_shift: 5.,
            seed: 0,
            append_duration_suffix: true,
            window: 30,
        }
    }
}
impl Request {
    fn seconds(&self) -> Result<f64> {
        Ok(format!("{:.1}", self.duration).parse()?)
    }
    pub fn validate(&self) -> Result<()> {
        if self.prompt.trim().is_empty() {
            return Err(invalid("Provide a sound description"));
        }
        if !(1..=30).contains(&self.window)
            || !(0.1..=self.window as f64).contains(&self.seconds()?)
        {
            return Err(invalid(
                "Duration must be 0.1–30 seconds and within the generation window",
            ));
        }
        if self.steps == 0
            || !self.guidance.is_finite()
            || !self.sigma_shift.is_finite()
            || self.sigma_shift <= 0.
        {
            return Err(invalid(
                "Expected positive steps, finite guidance and positive sigma shift",
            ));
        }
        Ok(())
    }
    pub fn formatted_prompt(&self) -> String {
        let p = self.prompt.trim();
        if self.append_duration_suffix {
            format!("{p} duration: {:.1}s", self.duration)
        } else {
            p.into()
        }
    }
}
/// A loaded Qwen3 encoder, flow transformer and DAC decoder.
pub struct Model {
    g: Device,
    weights: HashMap<String, Buf>,
    tok: tokenizer::Tokenizer,
    embed: (u32, Vec<u8>),
}
impl Model {
    pub fn load(config: Config) -> Result<Self> {
        let path = config.download()?;
        let g = Device::new(config.backend)?;
        let mut weights = HashMap::new();
        let mut embed = None;
        let mut tok = None;
        use native::gguf::{Gguf, Value};
        g.batch(|| {
            Gguf::visit(
                &path,
                |dir| {
                    if dir.get("audiocpp.model_spec.family")?.string()? != "moss_soundeffect" {
                        return Err(invalid("Expected MOSS-SoundEffect v2"));
                    }
                    let names = dir.strings("audiocpp.embedded_files.names")?;
                    let i = names
                        .iter()
                        .position(|s| s == "tokenizer.json")
                        .ok_or_else(|| invalid("Missing tokenizer"))?;
                    let Value::Bytes(data) = dir.get("audiocpp.embedded_files.data")? else {
                        return Err(invalid("Invalid embedded data"));
                    };
                    let Value::Array(offsets) = dir.get("audiocpp.embedded_files.offsets")? else {
                        return Err(invalid("Invalid file offsets"));
                    };
                    let at = |i| {
                        offsets
                            .get(i)
                            .ok_or_else(|| invalid("Missing offset"))
                            .and_then(Value::integer)
                    };
                    let bytes = data
                        .get(at(i)?..at(i + 1)?)
                        .ok_or_else(|| invalid("Invalid embedded tokenizer"))?;
                    tok = Some(tokenizer::Tokenizer::load(std::str::from_utf8(bytes)?)?);
                    Ok(())
                },
                |name, dims, kind, raw| {
                    let count = dims.iter().product();
                    if name == "text_encoder/model.embed_tokens.weight" {
                        embed = Some((kind, raw));
                        return Ok(());
                    }
                    let buf = if name.starts_with("vae/") {
                        decoder::weight(&g, &name, &dims, native::gguf::decode(kind, &raw)?)?
                    } else {
                        let half = name.ends_with(".weight")
                            && dims.len() > 1
                            && !name.starts_with("dit/time");
                        g.weight(kind, raw, count, half)?
                    };
                    weights.insert(name, buf);
                    Ok(())
                },
            )?;
            Ok(())
        })?;
        Ok(Self {
            g,
            weights,
            embed: embed.ok_or_else(|| invalid("Missing embedding"))?,
            tok: tok.ok_or_else(|| invalid("Missing tokenizer"))?,
        })
    }
    /// Generate one unnormalized mono clip in sample order.
    pub fn generate(&self, r: &Request) -> Result<Vec<f32>> {
        self.generate_with_progress(r, |_| {})
    }
    pub fn generate_with_progress(
        &self,
        r: &Request,
        mut progress: impl FnMut(&str),
    ) -> Result<Vec<f32>> {
        let mut audio = self.generate_batch_with_progress(r, &[], |_, event| progress(event))?;
        Ok(audio.pop().unwrap())
    }

    /// Render the request followed by any additional prompts in order.
    /// This uses the upstream batch noise layout, keeping one latent on the
    /// compute device at a time. All prompts share the request's settings.
    pub fn generate_batch(&self, r: &Request, additional: &[String]) -> Result<Vec<Vec<f32>>> {
        self.generate_batch_with_progress(r, additional, |_, _| {})
    }

    /// The callback receives the zero-based clip index and a stage or step.
    pub fn generate_batch_with_progress(
        &self,
        r: &Request,
        additional: &[String],
        mut report: impl FnMut(usize, &str),
    ) -> Result<Vec<Vec<f32>>> {
        r.validate()?;
        let n = r.window * RATE / HOP;
        if additional.iter().any(|s| s.trim().is_empty()) {
            return Err(invalid("Provide a sound description"));
        }
        let samples = (r.seconds()? * RATE as f64) as usize;
        report(0, "Encoding text");
        let neg = if r.guidance != 1. {
            Some(self.condition(&r.negative_prompt)?)
        } else {
            None
        };
        let freq = self.g.input(network::frequencies(n, 10000.))?;
        let mut noise = random::noise(r.seed, n);
        let mut results = Vec::with_capacity(additional.len() + 1);
        let mut request = r.clone();
        for (index, prompt) in std::iter::once(&r.prompt).chain(additional).enumerate() {
            let mut progress = |msg: &str| report(index, msg);
            if index > 0 {
                progress("Encoding text");
                request.prompt.clone_from(prompt);
            }
            let ctx = self.condition(&request.formatted_prompt())?;
            let mut latent = self.g.input(noise())?;
            let mut sigma = 1.;
            for i in 0..r.steps {
                let next = network::sigma(i + 1, r.steps, r.sigma_shift);
                latent = self.g.batch(|| {
                    let (t, modulation) = self.time(sigma * 1000.)?;
                    let a = self.predict(&latent, &ctx, &t, &modulation, &freq)?;
                    let b = neg
                        .as_ref()
                        .map(|c| self.predict(&latent, c, &t, &modulation, &freq))
                        .transpose()?;
                    let b = b.as_ref().unwrap_or(&a);
                    let dt = next - sigma;
                    self.g.map(
                        c"update",
                        &[dt.to_bits() as usize, r.guidance.to_bits() as usize],
                        &[&latent, &a, b],
                        latent.len,
                        |y| {
                            for (j, v) in y.iter_mut().enumerate() {
                                *v = latent.data[j]
                                    + dt * (b.data[j] + r.guidance * (a.data[j] - b.data[j]));
                            }
                        },
                    )
                })?;
                sigma = next;
                progress(&format!("Denoising step {}/{}", i + 1, r.steps));
            }
            progress("Decoding audio");
            let data = latent.into_vec();
            if !data.iter().all(|v| v.is_finite()) {
                return Err(invalid("Non-finite latent"));
            }
            results.push(self.decode(&data, samples)?);
        }
        Ok(results)
    }
}

/// Write a 48 kHz mono float WAV without gain, clipping, or resampling.
pub fn write_wav(path: impl AsRef<Path>, samples: &[f32]) -> Result<()> {
    if samples.len() > RATE * 30 {
        return Err(invalid("Sound exceeds 30 seconds"));
    }
    let path = path.as_ref();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    native::audio::write_mono_float_wav(path, samples, RATE as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn default_prompt_and_rounding() -> Result<()> {
        let mut r = Request {
            prompt: "  Thunder  ".into(),
            ..Default::default()
        };
        assert_eq!(r.formatted_prompt(), "Thunder duration: 10.0s");
        assert_eq!(
            (r.steps, r.guidance, r.sigma_shift, r.window),
            (100, 4., 5., 30)
        );
        r.duration = 1.25;
        assert_eq!(r.formatted_prompt(), "Thunder duration: 1.2s");
        r.duration = 1.35;
        assert_eq!(r.formatted_prompt(), "Thunder duration: 1.4s");
        r.append_duration_suffix = false;
        assert_eq!(r.formatted_prompt(), "Thunder");
        r.validate()?;
        for d in [-1., 0., 0.049, 30.2, f64::NAN, f64::INFINITY] {
            r.duration = d;
            assert!(r.validate().is_err());
        }
        r.duration = 10.;
        r.window = 9;
        assert!(r.validate().is_err());
        assert!(Request::default().validate().is_err());
        assert!(
            Config {
                bits: 4,
                ..Default::default()
            }
            .download()
            .is_err()
        );
        Ok(())
    }
    #[test]
    fn schedule_ends_at_zero() {
        for n in [1, 2, 8, 32, 100] {
            for shift in [0.5, 1., 5., 7.] {
                assert_eq!(network::sigma(0, n, shift), 1.);
                assert_eq!(network::sigma(n, n, shift), 0.);
                for i in 0..n {
                    assert!(network::sigma(i, n, shift) > network::sigma(i + 1, n, shift));
                }
            }
        }
        assert_eq!(network::sigma(1, 2, 5.), 5. / 6.);
    }
    #[test]
    #[ignore = "requires both cached GGUF files"]
    fn batch_is_reproducible_and_crop_preserves_prefix() -> Result<()> {
        for bits in [8, 16] {
            let m = Model::load(Config {
                bits,
                local_files_only: true,
                ..Default::default()
            })?;
            let mut r = Request {
                prompt: "Dry leaves in the wind".into(),
                window: 4,
                duration: 4.,
                steps: 1,
                seed: 9,
                append_duration_suffix: false,
                guidance: 1.,
                ..Default::default()
            };
            let pair = m.generate_batch(&r, std::slice::from_ref(&r.prompt))?;
            assert_eq!(pair.len(), 2);
            assert_ne!(pair[0], pair[1]);
            assert!(
                pair.iter()
                    .all(|a| a.len() == RATE * 4 && a.iter().any(|&v| v.abs() > 1e-6))
            );
            r.duration = 3.;
            let first = m.generate(&r)?;
            assert_eq!(first.len(), RATE * 3);
            let error = first
                .iter()
                .zip(&pair[0])
                .map(|(&x, &y)| (x - y).abs())
                .fold(0f32, f32::max);
            assert!(error < 1e-4, "prefix error {error}");
        }
        Ok(())
    }
}

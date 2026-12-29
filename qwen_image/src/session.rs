//! The tokenizer, weights, compiled graphs and device live for a session.
//! Variations share conditioning and prefix KV within a request. Each batch
//! owns its noise and prediction history. VAE decoding is per image.
use crate::{
    LoadOptions, Request, dit, encoder,
    gpu::{self, Tensor},
    image::Image,
    sampling,
    tokenizer::Tokenizer,
    vae::Vae,
    weights::Weights,
};
use native::Result;
use std::{
    io::{self, BufRead, Write},
    time::{Duration, Instant},
};

/// A loaded pipeline and its exclusive Metal queue.
pub struct Session {
    scheduler: sampling::Scheduler,
    text_residency: Option<gpu::Residency>,
    dit_residency: Option<gpu::Residency>,
    text: Option<Weights>,
    denoiser: dit::Denoiser,
    tokenizer: Tokenizer,
    vae: Vae,
    _device: std::sync::MutexGuard<'static, ()>,
}

impl Session {
    /// The model uses a process-wide Metal queue. Drop the session before opening another.
    pub fn open(options: &LoadOptions) -> Result<Self> {
        options.check_backend()?;
        let device = gpu::init()?;
        let start = Instant::now();
        eprintln!("Resolving and verifying {}", options.model.display());
        let snapshot = options.resolve()?;
        eprintln!(
            "Checkpoint verified in {:.2}s",
            start.elapsed().as_secs_f32()
        );
        Ok(Self {
            text_residency: None,
            dit_residency: None,
            scheduler: sampling::Scheduler::load(snapshot.path())?,
            tokenizer: Tokenizer::load(snapshot.path())?,
            text: Some(Weights::open(&snapshot, "text_encoder")?),
            denoiser: dit::Denoiser::new(
                Weights::open(&snapshot, "transformer")?,
                options.precision,
                options.sdpa,
            ),
            vae: Vae::open(&snapshot)?,
            _device: device,
        })
    }
    /// Release the text encoder before denoising the variations of one request.
    pub fn generate_once(mut self, job: &Request) -> Result<()> {
        self.run(job, false)
    }
    /// Retain weights and compiled graphs for the next request.
    pub fn generate(&mut self, job: &Request) -> Result<()> {
        self.run(job, true)
    }
    fn run(&mut self, o: &Request, persistent: bool) -> Result<()> {
        o.validate()?;
        if let Some(dir) = o.output.parent()
            && !dir.as_os_str().is_empty()
        {
            std::fs::create_dir_all(dir)?;
        }
        if o.output.is_dir() {
            return Err(native::invalid(format!(
                "Invalid output path {}",
                o.output.display()
            )));
        }
        let images = o
            .images
            .iter()
            .map(|p| Image::load(p, o.resolution))
            .collect::<Result<Vec<_>>>()?;
        let (width, height) = o
            .size
            .unwrap_or_else(|| images.last().map_or((2048, 2048), |i| (i.w, i.h)));
        let target = (width / 16, height / 16);
        let tokens = target.0 * target.1;
        let batch_size = o.checked_batch_size(tokens)?;
        let grids: Vec<_> = images.iter().map(Image::grid).collect();
        let schedule = self.scheduler.schedule(tokens, o.steps)?;
        let sigmas = &schedule.sigmas;
        eprintln!(
            "{width}x{height}, {} references, {} steps, seed {}",
            images.len(),
            sigmas.len() - 1,
            o.seed
        );
        let keep = persistent || o.repeat > 1;
        // Allow the system to page out the encoder when the target or
        // reference cache needs more space, without reloading its weights.
        let pin_text = keep && tokens * batch_size <= 4096 && images.len() <= 1;
        if !pin_text {
            self.text_residency = None;
        }
        for iteration in 1..=o.repeat {
            let now = Instant::now();
            let p = self.tokenizer.prompt(&o.prompt, &grids)?;
            let prefix_tokens = dit::prefix_tokens(&p)?;
            let text = self
                .text
                .as_ref()
                .expect("single-shot session already consumed");
            let encoded = encoder::encode(text, &p, &images);
            gpu::trim();
            if !keep {
                self.text = None;
            }
            eprintln!("Prompt {:.2}s", now.elapsed().as_secs_f32());
            let refs: Vec<_> = images.iter().map(|i| self.vae.encode(i)).collect();
            let cond = dit::Condition::prepare(
                &self.denoiser,
                &p,
                &encoded,
                &refs,
                &grids,
                target,
                prefix_tokens,
            );
            drop(encoded);
            drop(refs);
            gpu::trim();
            eprintln!("Prefix ready at {:.2}s", now.elapsed().as_secs_f32());
            if pin_text && self.text_residency.is_none() {
                self.text_residency = self.text.as_ref().map(Weights::resident);
            }
            self.dit_residency
                .get_or_insert_with(|| self.denoiser.resident());
            let mut condition = Some(cond);
            let mut io_time = Duration::ZERO;
            for first in (0..o.variations).step_by(batch_size) {
                let count = batch_size.min(o.variations - first);
                let noise = Tensor::upload(count * tokens, 64, |rows| {
                    for (i, image) in rows.chunks_exact_mut(tokens * 64).enumerate() {
                        image
                            .copy_from_slice(&sampling::noise(o.seed + (first + i) as u32, tokens));
                    }
                });
                let x = self.denoise(o, condition.as_ref().unwrap(), &schedule, noise);
                if first + count == o.variations {
                    // The final decode can use the memory held by the prefix.
                    condition.take();
                    if !persistent && iteration == o.repeat {
                        self.dit_residency = None;
                        self.text_residency = None;
                    }
                }
                let mut latents = x.read();
                drop(x);
                gpu::trim();
                match self.decode_batch(o, first, (width, height), &mut latents) {
                    Ok(elapsed) => io_time += elapsed,
                    Err(error) => {
                        drop(condition);
                        gpu::trim();
                        return Err(error);
                    }
                }
            }
            eprintln!(
                "Run {iteration} {:.3}s",
                (now.elapsed() - io_time).as_secs_f32()
            );
        }
        Ok(())
    }

    fn denoise(
        &self,
        o: &Request,
        cond: &dit::Condition,
        schedule: &sampling::Schedule,
        mut x: Tensor,
    ) -> Tensor {
        // History stores one row range per seed and resets for every batch.
        let mut history = sampling::History::new(schedule, o.cache);
        for (i, t) in schedule.sigmas.windows(2).enumerate() {
            let step = Instant::now();
            let (pred, label) = history.velocity(i, |sigma| {
                cond.predict(&self.denoiser, &x, sigma, o.attention)
            });
            x = x.step(&pred, t[1] - t[0]);
            gpu::wait();
            eprintln!(
                "Step {}/{} {:.3}s{}",
                i + 1,
                schedule.sigmas.len() - 1,
                step.elapsed().as_secs_f32(),
                label
            );
        }
        x
    }

    // Keep full-resolution VAE memory independent of batch size. Return the
    // PNG writing time separately for the existing --repeat benchmark.
    fn decode_batch(
        &self,
        o: &Request,
        first: usize,
        (width, height): (usize, usize),
        latents: &mut [u16],
    ) -> Result<Duration> {
        let mut io_time = Duration::ZERO;
        let tokens = (width / 16) * (height / 16);
        for (i, image) in latents.chunks_exact_mut(tokens * 64).enumerate() {
            let index = first + i;
            let output = o.variation_output(index);
            let rgba = self.vae.decode(image, width / 16);
            gpu::wait();
            let save_start = Instant::now();
            Image::save(&output, &rgba, width, height)?;
            drop(rgba);
            gpu::trim();
            if o.variations > 1 {
                eprintln!(
                    "Variation {}/{} seed {}: {}",
                    index + 1,
                    o.variations,
                    o.seed + index as u32,
                    output.display()
                );
            }
            io_time += save_start.elapsed();
        }
        Ok(io_time)
    }

    pub fn serve(mut self) -> Result<()> {
        eprintln!("Ready for JSON requests on stdin");
        self.serve_lines(io::stdin().lock(), io::stdout().lock())
    }
    fn serve_lines(&mut self, input: impl BufRead, mut stdout: impl Write) -> Result<()> {
        for (index, line) in input.lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let now = Instant::now();
            let result = Request::from_json(&line).and_then(|o| self.generate(&o));
            let number = index + 1;
            if let Err(e) = &result {
                eprintln!("Request {number} failed: {e}");
            }
            writeln!(
                stdout,
                "{{\"line\":{number},\"ok\":{},\"seconds\":{:.3}}}",
                result.is_ok(),
                now.elapsed().as_secs_f64()
            )
            .and_then(|_| stdout.flush())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read_rgba;
    use native::json;
    use std::path::Path;

    fn check_png(path: &Path, size: (u32, u32)) -> Result<Vec<u8>> {
        let data = std::fs::read(path)?;
        assert_eq!(&data[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&data[24..26], &[8, 6], "expected 8-bit RGBA");
        let (w, h, pixels) = read_rgba(path)?;
        assert_eq!((w, h), size);
        assert!(pixels.as_chunks::<4>().0.iter().any(|p| p[3] > 0));
        assert!(
            pixels
                .as_chunks::<4>()
                .0
                .windows(2)
                .any(|p| p[0][..3] != p[1][..3]),
            "flat rendering"
        );
        Ok(pixels)
    }

    #[test]
    #[ignore = "requires Metal, cached Turbo weights and about 32 GB of unified memory"]
    fn turbo_session_recovers_and_resets() -> Result<()> {
        let dir = test_dir::TestDir::new();
        let mut session = Session::open(&LoadOptions {
            local_files_only: true,
            ..Default::default()
        })?;
        let first = dir.0.join("first.png");
        let edit = dir.0.join("edit.png");
        let last = dir.0.join("last.png");
        let prompt = "A red ceramic teapot on a wooden table, soft window light, photograph.";
        let original = |path: &Path| {
            json::stringify(&json::object([
                ("prompt", prompt.into()),
                ("size", "256x256".into()),
                ("output", path.to_str().unwrap().into()),
            ]))
        };
        let change = json::stringify(&json::object([
            ("prompt", "Change the teapot to blue.".into()),
            (
                "images",
                json::Value::Array(vec![first.to_str().unwrap().into()]),
            ),
            ("seed", 123usize.into()),
            ("variations", 3usize.into()),
            ("batch_size", 2usize.into()),
            ("resolution", 256usize.into()),
            ("cache", "taylor".into()),
            ("output", edit.to_str().unwrap().into()),
        ]));
        // The same square image at a higher resolution would need 98,304
        // latent rows before text. It must fail without running the encoder.
        let oversized = json::stringify(&json::object([
            ("prompt", prompt.into()),
            (
                "images",
                json::Value::Array(vec![first.to_str().unwrap().into(); 6]),
            ),
            ("resolution", 2048usize.into()),
            (
                "output",
                dir.0.join("oversized.png").to_str().unwrap().into(),
            ),
        ]));
        let bad_batch = r#"{"prompt":"test","output":"invalid.png","variations":6,"batch_size":6}"#;
        let lines = format!(
            "{}\n\ninvalid\n{oversized}\n{bad_batch}\n{change}\n{}\n",
            original(&first),
            original(&last)
        );
        let mut responses = Vec::new();
        session.serve_lines(lines.as_bytes(), &mut responses)?;
        // The partial last batch should match a standalone edit with seed 125.
        let replay = Request {
            seed: 125,
            variations: 1,
            batch_size: 1,
            output: dir.0.join("replay.png"),
            ..Request::from_json(&change)?
        };
        session.generate(&replay)?;
        drop(session);
        assert_eq!(gpu::recycled_bytes(), 0);
        let results = std::str::from_utf8(&responses)?
            .lines()
            .map(|line| {
                let row = json::parse(line)?;
                Ok((row.get("line")?.usize()?, row.get("ok")?.boolean()?))
            })
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(
            results,
            [
                (1, true),
                (3, false),
                (4, false),
                (5, false),
                (6, true),
                (7, true)
            ]
        );
        assert!(!dir.0.join("oversized.png").exists());
        let pixels = check_png(&first, (256, 256))?;
        assert!(!edit.exists());
        let edits = (1..=3)
            .map(|i| check_png(&dir.0.join(format!("edit_{i}.png")), (256, 256)))
            .collect::<Result<Vec<_>>>()?;
        assert!(edits.iter().all(|image| *image != pixels));
        assert!(edits[0] != edits[1]);
        assert!(edits[2] == check_png(&replay.output, (256, 256))?);
        assert_eq!(pixels, check_png(&last, (256, 256))?);
        Ok(())
    }

    #[test]
    #[ignore = "requires Metal and cached base weights"]
    fn base_single_shot() -> Result<()> {
        let dir = test_dir::TestDir::new();
        let job = Request {
            prompt: "A mountain lake at sunrise".into(),
            size: Some((384, 256)),
            steps: 4,
            output: dir.0.join("base.png"),
            ..Default::default()
        };
        Session::open(&LoadOptions {
            model: "base".into(),
            local_files_only: true,
            ..Default::default()
        })?
        .generate_once(&job)?;
        assert_eq!(gpu::recycled_bytes(), 0);
        check_png(&job.output, (384, 256))?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../native/src/test_dir.rs"]
mod test_dir;

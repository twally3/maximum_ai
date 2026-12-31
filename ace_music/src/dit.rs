use crate::{
    Condition, Render,
    gpu::{Buf, Gpu, Params},
    solver,
    tokenizer::Tokenizer,
    tower::Tower,
};
use checkpoints::PinnedFiles;
use native::{Result, checkpoint::Weights, invalid};

#[derive(Default)]
pub struct Context<'a> {
    pub before: &'a [f32],
    pub after: &'a [f32],
    pub variation: Option<(&'a [f32], f32)>,
}

pub struct Dit {
    pub(crate) weights: Params,
    tok: Tokenizer,
    silence: Vec<f32>,
    cached: Option<([String; 2], Text)>,
    // Each tower depends only on its own tokens. In particular, many
    // different instrumental plans share the same lyric embedding.
    encoded: [Vec<(Vec<usize>, Buf)>; 2],
}
struct Text {
    positive: Buf,
    negative: Buf,
    len: usize,
}
struct Window {
    source: Buf,
    music: Buf,
    frames: usize,
    valid: usize,
}
impl Dit {
    pub fn load(g: &Gpu, files: &PinnedFiles) -> Result<Self> {
        files.file("dit/config.json")?;
        let path = files.file("dit/weights.safetensors")?;
        let raw = Weights::open_files(path.parent().unwrap(), ["weights.safetensors"])?;
        let silence = raw.tensor("silence_latents")?.values();
        let mut weights = Params::load(g, &raw)?;
        weights.pack(g, false)?;
        let tok = Tokenizer::load(&files.file("dit/tokenizer/tokenizer.json")?)?;
        Ok(Self {
            weights,
            tok,
            silence,
            cached: None,
            encoded: Default::default(),
        })
    }
    pub fn prepare(&mut self, g: &Gpu, condition: &Condition) -> Result<()> {
        if condition.caption.trim().is_empty()
            || !(condition.duration > 0. && condition.duration <= 600.)
            || condition
                .bpm
                .is_some_and(|bpm| !bpm.is_finite() || bpm <= 0.)
        {
            return Err(invalid("Invalid render caption, duration or tempo"));
        }
        g.progress.log(format_args!("Preparing text conditioning"));
        let text = condition.text();
        if self.cached.as_ref().is_some_and(|(key, _)| *key == text) {
            return Ok(());
        }
        let w = &self.weights;
        let mut ids = [self.tok.encode(&text[0])?, self.tok.encode(&text[1])?];
        ids[0].truncate(512);
        ids[1].truncate(2048);
        let len = ids[0].len() + ids[1].len() + 1;
        let positive = g.scratch(len * 2048)?;
        let negative = g.scratch(len * 2048)?;
        let mut offset = 0;
        for (i, (name, proj)) in [("prompt", "prompt"), ("lyrics", "lyric")]
            .into_iter()
            .enumerate()
        {
            let tokens = &ids[i];
            let m = tokens.len();
            let dest = format!("model.{proj}_proj");
            let cache = &mut self.encoded[i];
            let entry = if let Some(at) = cache.iter().position(|(key, _)| key == tokens) {
                cache.remove(at)
            } else {
                let prefix = format!("{name}_encoder");
                let tower = Tower {
                    g,
                    w,
                    prefix: &format!("{prefix}.transformer."),
                    width: 1024,
                    offset: true,
                    audio: None,
                };
                let input = w.embed(g, &format!("{prefix}.embed_tokens"), tokens, 1024)?;
                let states = tower.forward(input, m, &format!("{prefix}.norm.weight"), None)?;
                let encoded = w.linear(g, &states, m, 1024, 2048, &dest)?;
                if cache.len() == 8 {
                    cache.remove(0);
                }
                (tokens.clone(), encoded)
            };
            g.copy(&entry.1, &positive, m * 2048, 0, offset)?;
            cache.push(entry);
            let null = w.linear(g, &w[&format!("{name}_null_emb")], 1, 1024, 2048, &dest)?;
            for row in 0..m {
                g.copy(&null, &negative, 2048, 0, offset + row * 2048)?;
            }
            offset += m * 2048;
        }
        for dest in [&positive, &negative] {
            g.copy(
                &w["model.vocal_ref_encoder.null_token"],
                dest,
                2048,
                0,
                offset,
            )?;
        }
        if let Err(error) = g.wait() {
            self.encoded = Default::default();
            return Err(error);
        }
        self.cached = Some((
            text,
            Text {
                positive,
                negative,
                len,
            },
        ));
        Ok(())
    }
    fn forward(&self, g: &Gpu, window: &Window, x: &[f32], t: f32, null: bool) -> Result<Vec<f32>> {
        let w = &self.weights;
        let text = &self.cached.as_ref().unwrap().1;
        let m = window.frames;
        let target = w.linear(g, &g.bf(x)?, m, 128, 2048, "model.target_proj")?;
        let patches = g.scratch(m * 8192)?;
        g.run(
            c"conditioning",
            m * 2048,
            &[window.valid],
            &[
                &target,
                &window.source,
                &w["model.embeddings.mask_embed.weight"],
                &w["model.embeddings.time_embed.weight"],
                &patches,
            ],
        )?;
        let audio = w.linear(g, &patches, m, 8192, 2048, "model.proj_in")?;
        g.run(c"add", m * 2048, &[], &[&audio, &window.music])?;
        let mut time = [0.; 256];
        for i in 0..128 {
            let angle = t * 10000f32.powf(-(i as f32) / 128.);
            (time[128 + i], time[i]) = angle.sin_cos();
        }
        let hidden = w.linear(g, &g.bf(&time)?, 1, 256, 2048, "model.t_embed.mlp.0")?;
        g.run(c"activate", 2048, &[0], &[&hidden, &hidden])?;
        let embedding = w.linear(g, &hidden, 1, 2048, 2048, "model.t_embed.mlp.2")?;
        let start = text.len + 1;
        let seq = g.scratch((start + m) * 2048)?;
        g.copy(
            if null { &text.negative } else { &text.positive },
            &seq,
            text.len * 2048,
            0,
            0,
        )?;
        g.copy(&embedding, &seq, 2048, 0, text.len * 2048)?;
        g.copy(&audio, &seq, m * 2048, 0, start * 2048)?;
        let tower = Tower {
            g,
            w,
            prefix: "model.transformer.",
            width: 2048,
            offset: true,
            audio: Some(start),
        };
        let h = tower.forward(seq, start + m, "model.final_norm.weight", None)?;
        let expanded = w.project(g, &h, [m, 2048, 2048], "model.proj_out", 0, start)?;
        let output = w.linear(g, &expanded, m, 2048, 128, "model.flow_head")?;
        g.read(&output, 0, m * 128, false)
    }
    pub fn generate(
        &self,
        g: &Gpu,
        ids: &[usize],
        options: &Render,
        noise: &[f32],
        context: Context,
    ) -> Result<Vec<f32>> {
        let w = &self.weights;
        let Context {
            before: reference,
            after: tail,
            variation,
        } = context;
        let valid = ids.len();
        let m = valid + usize::from(options.whole_song && valid % 2 == 1);
        let mut codes = ids.to_vec();
        codes.resize(m, ids[valid - 1]);
        let source: Vec<_> = self.silence.iter().copied().cycle().take(m * 128).collect();
        let src = w.linear(g, &g.bf(&source)?, m, 128, 2048, "model.src_proj")?;
        let emb = w.embed(g, "model.embeddings.ace_music_token_embed", &codes, 512)?;
        let music = w.linear(
            g,
            &emb,
            m,
            512,
            2048,
            "model.embeddings.ace_music_token_proj",
        )?;
        let window = Window {
            source: src,
            music,
            frames: m,
            valid,
        };
        let mut initial = noise.to_vec();
        let mut strength = 1.;
        if let Some((base, amount)) = variation {
            strength = amount;
            for (v, &original) in initial.iter_mut().zip(base) {
                *v = original * (1. - amount) + *v * amount;
            }
        }
        initial.extend_from_slice(&source[valid * 128..]);
        let mut momentum = vec![0.; m * 128];
        let redo = options.redo.min(reference.len() / 128);
        let locked = reference.len() - redo * 128;
        let tail_redo = options.redo.min(tail.len() / 128);
        let begin = valid * 128 - tail.len();
        g.progress.log(format_args!(
            "Diffusion • {:?} • {valid} frames",
            options.sampler
        ));
        let step_done = |step| {
            g.progress
                .log(format_args!("Diffusion step {step}/{}", options.steps))
        };
        let mut result = solver::integrate(initial, options, strength, step_done, |x, t, mid| {
            let mut input = x.to_vec();
            for i in 0..locked {
                input[i] = (1. - t) * reference[i] + t * noise[i];
            }
            for i in tail_redo * 128..tail.len() {
                input[begin + i] = (1. - t) * tail[i] + t * noise[begin + i];
            }
            let mut v = self.forward(g, &window, &input, t, false)?;
            v[valid * 128..].fill(0.);
            if options.cfg_scale != 1. {
                let mut null = self.forward(g, &window, &input, t, true)?;
                null[valid * 128..].fill(0.);
                solver::guide(&mut v, &null, &mut momentum, options.cfg_scale, mid);
            }
            Ok(v)
        })?;
        result.truncate(valid * 128);
        result[..locked].copy_from_slice(&reference[..locked]);
        for i in locked..reference.len() {
            let blend = ((i - locked) / 128) as f32 / redo.saturating_sub(1).max(1) as f32;
            result[i] = reference[i] * (1. - blend) + result[i] * blend;
        }
        for (i, &v) in tail.iter().enumerate() {
            let blend = if i >= tail_redo * 128 {
                1.
            } else {
                (i / 128) as f32 / tail_redo.saturating_sub(1).max(1) as f32
            };
            result[begin + i] = result[begin + i] * (1. - blend) + v * blend;
        }
        if result.iter().any(|x| !x.is_finite()) {
            return Err(invalid("Non-finite latent"));
        }
        Ok(result)
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires cached DiT and Metal"]
fn compare_dit() -> Result<()> {
    let g = Gpu::new()?;
    let frames = if std::env::var_os("ACE_LONG").is_some() {
        768
    } else {
        25
    };
    let cache = checkpoints::Cache::workspace(true)?;
    let files = cache.pinned_files(
        &crate::releases::RELEASE,
        std::path::Path::new(crate::releases::ID),
    )?;
    let mut dit = Dit::load(&g, &files)?;
    let noise = crate::input_fixture("noise", frames * 128);
    let cond = Condition {
        caption: "Sparse brushed drums and soft piano".into(),
        duration: (frames as f64 / 25.).ceil(),
        ..Default::default()
    };
    for _ in 0..2 {
        let t = std::time::Instant::now();
        dit.prepare(&g, &cond)?;
        eprintln!("condition {:?}", t.elapsed());
        let t = std::time::Instant::now();
        let x = dit.generate(
            &g,
            &(0..frames).collect::<Vec<_>>(),
            &Render {
                steps: 2,
                whole_song: true,
                ..Default::default()
            },
            &noise,
            Context::default(),
        )?;
        eprintln!("dit {:?}", t.elapsed());
        crate::fixture("latent", &x);
        assert_eq!(x.len(), frames * 128);
        assert!(x.iter().any(|v| v.abs() > 0.1));
    }
    Ok(())
}

#[test]
#[ignore = "requires cached DiT and Metal"]
fn independent_condition_cache() -> Result<()> {
    let g = Gpu::new()?;
    let cache = checkpoints::Cache::workspace(true)?;
    let files = cache.pinned_files(
        &crate::releases::RELEASE,
        std::path::Path::new(crate::releases::ID),
    )?;
    let mut dit = Dit::load(&g, &files)?;
    let mut cond = Condition {
        caption: "Quiet piano".into(),
        duration: 3.,
        ..Default::default()
    };
    let read = |d: &Dit| {
        let text = &d.cached.as_ref().unwrap().1;
        g.read(&text.positive, 0, text.len * 2048, false)
    };
    dit.prepare(&g, &cond)?;
    let first = read(&dit)?;
    cond.caption = "String quartet".into();
    dit.prepare(&g, &cond)?;
    assert_ne!(first, read(&dit)?);
    assert_eq!((dit.encoded[0].len(), dit.encoded[1].len()), (2, 1));
    cond.lyrics = "A little morning light".into();
    cond.language = "en".into();
    dit.prepare(&g, &cond)?;
    assert_eq!((dit.encoded[0].len(), dit.encoded[1].len()), (2, 2));
    cond.caption = "Quiet piano".into();
    cond.lyrics.clear();
    dit.prepare(&g, &cond)?;
    assert!(read(&dit)? == first);
    Ok(())
}

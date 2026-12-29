use crate::{
    Kind, Request, adapter, audio,
    dit::{self, Condition},
    encoder, gpu, math, media, model, tokenizer, video,
    weights::Weights,
};
use native::{Result, invalid};
use std::{ffi::c_void, time::Instant};

unsafe extern "C" {
    fn h3_pool_start() -> *mut c_void;
    fn h3_pool_end(p: *mut c_void);
}
pub(crate) struct Pool(*mut c_void);
impl Pool {
    pub fn new() -> Self {
        Self(unsafe { h3_pool_start() })
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        unsafe { h3_pool_end(self.0) }
    }
}

pub fn run(mut r: Request) -> Result<()> {
    let _pool = Pool::new();
    let plan = if r.download_only {
        None
    } else {
        let plan = crate::budget::Plan::detect(&r)?;
        if r.auto_budget {
            r.target.max_tokens = plan.budget.automatic();
        }
        Some(plan)
    };
    let target = &r.target;
    let mut refs = Vec::new();
    let mut reference_tokens = 0;
    if !r.download_only {
        if !r.dry_run && r.output.exists() {
            return Err(invalid(format!(
                "Output already exists: {}",
                r.output.display()
            )));
        }
        if !r.dry_run {
            r.check_minimum()?;
        }
        for (_, file) in &r.refs {
            if !file.is_file() {
                return Err(invalid(format!("Missing reference {}", file.display())));
            }
        }
        for (kind, file) in &r.refs {
            let item = media::load(file, *kind, target, r.edge)?;
            reference_tokens += item.packed_tokens();
            let limit = if r.dry_run {
                crate::Target::MAX_TOKENS
            } else {
                target.max_tokens
            };
            target.check_limits(reference_tokens, 1, limit)?;
            refs.push(item);
        }
    }
    let _guard = if r.dry_run {
        None
    } else {
        Some(gpu::try_init()?)
    };
    let setup = Instant::now();
    // Only the tokenizer is needed to check the exact conditioning length.
    let cache = checkpoints::Cache::workspace(r.local_files_only || r.dry_run)?;
    let files = cache.pinned_files(&crate::releases::H3, &r.root)?;
    let tokenizer_file = "processor/tokenizer.json";
    let inputs = if let Some(plan) = plan {
        let tokenizer_path = if r.dry_run {
            let Some(path) = files.cached_file(tokenizer_file)? else {
                plan.report(&r, reference_tokens, None);
                target.check_budget(reference_tokens, 1)?;
                println!("Incomplete dry run. Cache the pinned tokenizer for an exact check.");
                return Ok(());
            };
            path
        } else {
            files.file(tokenizer_file)?
        };
        let tok = tokenizer::Tokenizer::load(&tokenizer_path)?;
        let inputs = tokenizer::presentation(&tok, &r.prompt, &refs);
        plan.report(&r, reference_tokens, Some(inputs.1.len()));
        target.check_budget(reference_tokens, inputs.1.len())?;
        if r.dry_run {
            println!("Within token budget. No inference or export.");
            return Ok(());
        }
        if let Some(parent) = r.output.parent() {
            std::fs::create_dir_all(parent)?;
        }
        Some(inputs)
    } else {
        files.file(tokenizer_file)?;
        None
    };
    let model = model::resolve(&r, &cache, &files)?;
    drop(files);
    eprintln!(
        "Checkpoint preparation and verification took {:.2}s",
        setup.elapsed().as_secs_f32()
    );
    let start = Instant::now();
    // Validate the truncated language stack and the separate visual tower.
    {
        let text = Weights::open(&model.text);
        if !text.has("model.language_model.embed_tokens.weight")
            || (0..50).any(|i| text.count(&format!("model.language_model.layers.{i}.")) != 11)
            || (r.refs.iter().any(|(k, _)| *k != Kind::Audio) && text.count("model.visual.") != 351)
        {
            return Err(invalid("Incomplete H3 text encoder"));
        }
    }
    for (shards, required) in [
        (&model.transformer, 638),
        (&model.video.shards, 703),
        (&model.audio.shards, 1087),
    ] {
        if Weights::open(shards).count("") != required {
            return Err(invalid(format!(
                "Incomplete checkpoint: {}",
                shards[0].display()
            )));
        }
    }
    let Some((prompt, tags, images)) = inputs else {
        return Ok(());
    };
    eprintln!(
        "{}×{} • {} frames at 24 fps • {} model evaluations",
        target.grid[1] * 32,
        target.grid[0] * 32,
        target.frames,
        target.steps - 1
    );
    eprintln!("Encoding {} Qwen tokens", tags.len());
    let text = encoder::encode(&Weights::open(&model.text), &prompt, &images);
    gpu::trim();
    eprintln!("Prompt encoded in {:.2}s", start.elapsed().as_secs_f32());
    let mut rng = math::Noise(r.seed);
    let mut conditions = vec![];
    for (i, reference) in refs.iter().enumerate() {
        eprintln!("Encoding reference {}", i + 1);
        let frames = &reference.frames;
        let grid = frames
            .first()
            .map_or(target.grid, |img| [img.h / 32, img.w / 32]);
        let video = if frames.is_empty() {
            vec![]
        } else {
            let len = if frames.len() == 1 {
                1
            } else {
                (frames.len() - 5) / 17 * 17 + 5
            };
            video::encode(&model.video, &frames[..len], &mut rng)
        };
        gpu::trim();
        let audio = if reference.audio.is_empty() {
            vec![]
        } else {
            audio::encode(&model.audio, &reference.audio)
        };
        conditions.push(Condition {
            kind: reference.kind,
            grid,
            video,
            audio,
        });
    }
    drop(refs);
    let mut weights = Weights::open(&model.transformer);
    let sampling = adapter::Sampling::load(
        &mut weights,
        model.adapter.as_ref().map(|(s, p)| (*s, p.as_path())),
        r.cache_threshold,
    )?;
    let (z, a) = dit::generate(
        &weights,
        text,
        &tags,
        &conditions,
        target,
        &mut rng,
        sampling,
        #[cfg(test)]
        None,
    )?;
    drop(weights);
    gpu::trim();
    eprintln!(
        "Decoding video and audio at {:.2}s",
        start.elapsed().as_secs_f32()
    );
    let (video, audio) = std::thread::scope(|scope| {
        let task = scope.spawn(|| {
            let _pool = Pool::new();
            audio::decode(&model.audio, &a)
        });
        (
            video::decode(&model.video, &z, target),
            task.join().unwrap(),
        )
    });
    gpu::trim();
    media::save(&r.output, target, &video, &audio)?;
    eprintln!(
        "Wrote {} in {:.2}s",
        r.output.display(),
        start.elapsed().as_secs_f32()
    );
    Ok(())
}

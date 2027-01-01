use crate::*;
use checkpoints::{Cache, PinnedFiles};
use native::{
    runtime::{Backend, ComputeConfig},
    tensor::Tensor,
};
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct Config {
    pub model: PathBuf,
    pub local_files_only: bool,
    pub backend: Backend,
    /// Language model and drafter precision: 4, 8 or 16 (BF16).
    pub bits: usize,
    /// Release the LM before loading the audio models for generation.
    pub staged: bool,
    /// DSpark proposals per plan or ABC round. Set both caps to zero to skip DSpark.
    pub draft_text: usize,
    /// DSpark proposals per music round. Zero disables music drafting.
    pub draft_music: usize,
    pub lora: Option<Adapter>,
    pub dit_lora: Option<Adapter>,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            model: releases::ID.into(),
            local_files_only: false,
            backend: Backend::Auto,
            bits: 16,
            staged: false,
            draft_text: 7,
            draft_music: 4,
            lora: None,
            dit_lora: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Composition {
    pub plan: String,
    pub score: Option<String>,
    pub condition: Condition,
    pub tokens: Vec<usize>,
}

/// A reusable, single-queue inference session. Components load on first use.
pub struct Model {
    config: Config,
    g: gpu::Gpu,
    lm: Option<lm::Language>,
    dit: Option<dit::Dit>,
    decoder: Option<decoder::Decoder>,
    filter: Option<filter::Filter>,
}
fn groups(requests: &[Request], concurrency: usize) -> Result<std::slice::Chunks<'_, Request>> {
    if !(1..=4).contains(&concurrency) {
        return Err(invalid("Choose a concurrency from 1 to 4"));
    }
    for r in requests {
        r.validate()?;
    }
    Ok(requests.chunks(concurrency))
}

impl Model {
    pub fn new(config: Config) -> Result<Self> {
        let compute = ComputeConfig {
            backend: config.backend,
            ..Default::default()
        }
        .resolve_features(cfg!(feature = "metal"))?;
        if compute.backend == Backend::Cpu {
            return Err(invalid("Flash inference requires Metal"));
        }
        if config.draft_text > 8 || config.draft_music > 8 {
            return Err(invalid("Draft lengths must be in 0–8"));
        }
        if !matches!(config.bits, 4 | 8 | 16) {
            return Err(invalid("Expected 4, 8 or 16 bits"));
        }
        let g = gpu::Gpu::new()?;
        Ok(Self {
            config,
            g,
            lm: None,
            dit: None,
            decoder: None,
            filter: None,
        })
    }
    /// Receive human-readable stage and progress messages. The library is
    /// silent by default. This does not change streaming or checkpoint callbacks.
    pub fn set_progress_handler(&mut self, report: impl Fn(&str) + 'static) {
        self.g.progress.0 = Some(Box::new(report));
    }

    /// Stop reporting status messages for this session.
    pub fn clear_progress_handler(&mut self) {
        self.g.progress.0 = None;
    }

    fn files(&self) -> Result<PinnedFiles<'static>> {
        let files = Cache::workspace(self.config.local_files_only)?
            .pinned_files(&releases::RELEASE, &self.config.model)?;
        for name in ["LICENSE", "LICENSE-APACHE-2.0.txt", "config.json"] {
            files.file(name)?;
        }
        Ok(files)
    }
    fn language(&mut self) -> Result<()> {
        if self.lm.is_none() {
            let precision = match self.config.bits {
                4 => "Q4",
                8 => "Q8",
                _ => "BF16",
            };
            self.g
                .progress
                .log(format_args!("Loading {precision} language model"));
            let adapters = self
                .config
                .lora
                .as_ref()
                .map(|a| a.load(&self.g, false))
                .transpose()?;
            let mut language = lm::Language::load(&self.g, &self.files()?, self.config.bits)?;
            if let Some(adapters) = adapters {
                language.weights.adapters = adapters;
            }
            if self.config.draft_text + self.config.draft_music > 0 {
                self.g
                    .progress
                    .log(format_args!("Loading DSpark draft model"));
                language.load_draft(
                    &self.g,
                    &self.files()?,
                    self.config.draft_text,
                    self.config.draft_music,
                )?;
            }
            self.lm = Some(language);
        }
        Ok(())
    }
    fn diffusion(&mut self) -> Result<()> {
        if self.dit.is_none() {
            self.g
                .progress
                .log(format_args!("Loading diffusion model and text encoders"));
            let adapters = self
                .config
                .dit_lora
                .as_ref()
                .map(|a| a.load(&self.g, true))
                .transpose()?;
            let mut dit = dit::Dit::load(&self.g, &self.files()?)?;
            if let Some(adapters) = adapters {
                dit.weights.adapters = adapters;
            }
            self.dit = Some(dit);
        }
        Ok(())
    }
    fn codec(&mut self) -> Result<()> {
        if self.decoder.is_none() {
            self.g.progress.log(format_args!("Loading audio decoder"));
            self.decoder = Some(decoder::Decoder::load(&self.g, &self.files()?)?);
        }
        Ok(())
    }
    pub fn preload(&mut self) -> Result<()> {
        self.language()?;
        self.diffusion()?;
        self.codec()
    }
    /// Verify or download the additional assets for importing audio and
    /// filtering. This does not retain a second copy of the language model.
    pub fn cache_audio_models(&self) -> Result<()> {
        let files = self.files()?;
        for file in [
            "lm/config.json",
            "lm/model.safetensors",
            "lm-mlx-4bit/loop/config.json",
            "lm-mlx-4bit/loop/weights.safetensors",
            "lm-mlx-4bit/tokenizer.json",
            "decoder/config.json",
            "decoder/weights.safetensors",
        ] {
            files.file(file)?;
        }
        for spec in [&releases::MS2, &releases::TOKENIZER, &releases::HISSYFILTER] {
            let files = encoder::assets(spec, self.config.local_files_only)?;
            for (file, _) in spec.files {
                if file.ends_with(".safetensors") {
                    files.file(file)?;
                }
            }
        }
        Ok(())
    }
    pub fn plan(&mut self, r: &Request) -> Result<String> {
        r.validate()?;
        self.language()?;
        self.lm.as_ref().unwrap().plan(&self.g, r)
    }
    pub fn score(&mut self, r: &Request) -> Result<Composition> {
        Ok(self
            .score_group(std::slice::from_ref(r), true)?
            .pop()
            .unwrap())
    }
    fn score_group(
        &mut self,
        requests: &[Request],
        require_score: bool,
    ) -> Result<Vec<Composition>> {
        let mut group = requests.to_vec();
        for settings in &mut group {
            // Flash uses an ABC guide to keep a cloned voice on the new lyrics.
            settings.abc |= settings.voice.is_some();
            if let Some(score) = &settings.score {
                let meta = options::score_fields(score);
                if settings.bpm.is_none() {
                    settings.bpm = meta.get("bpm").and_then(|s| s.parse().ok())
                }
                settings.keyscale = settings
                    .keyscale
                    .take()
                    .or_else(|| meta.get("keyscale").cloned());
                settings.timesignature = settings
                    .timesignature
                    .take()
                    .or_else(|| meta.get("timesignature").cloned());
            }
            settings.validate()?;
        }
        self.language()?;
        let lm = self.lm.as_ref().unwrap();
        let plans = lm.plans(&self.g, &group)?;
        let scores = lm.scores_for(&self.g, &group, &plans)?;
        let mut results = Vec::new();
        for ((settings, mut plan), score) in group.iter().zip(plans).zip(scores) {
            if require_score && settings.abc && score.is_none() {
                return Err(invalid("The score has no playable bar"));
            }
            if let Some(s) = &score {
                for (k, v) in options::score_fields(s) {
                    if !settings.overrides().contains_key(k) {
                        plan = options::rewrite(&plan, k, &v, false);
                    }
                }
            }
            let condition = settings.condition(&plan)?;
            results.push(Composition {
                plan,
                score,
                condition,
                tokens: vec![],
            });
        }
        Ok(results)
    }

    /// Generate just the plans for a queue without sampling scores or music.
    pub fn plan_batch(&mut self, requests: &[Request], concurrency: usize) -> Result<Vec<String>> {
        let mut result = Vec::new();
        for group in groups(requests, concurrency)? {
            self.g
                .progress
                .group(result.len(), group.len(), requests.len());
            self.language()?;
            result.extend(self.lm.as_ref().unwrap().plans(&self.g, group)?);
            self.g.clear();
        }
        Ok(result)
    }
    /// Generate plans and any requested ABC scores without sampling music.
    pub fn score_batch(
        &mut self,
        requests: &[Request],
        concurrency: usize,
    ) -> Result<Vec<Composition>> {
        let mut result = Vec::new();
        for group in groups(requests, concurrency)? {
            self.g
                .progress
                .group(result.len(), group.len(), requests.len());
            result.extend(self.score_group(group, true)?);
            self.g.clear();
        }
        Ok(result)
    }
    /// Write plans, optional scores and music codes in input order. Concurrency
    /// bounds the number of resident sequences, independently of queue length.
    pub fn compose_batch(
        &mut self,
        requests: &[Request],
        concurrency: usize,
    ) -> Result<Vec<Composition>> {
        self.compose_batch_with_progress(requests, concurrency, |_, _, _, _| Ok(()))
    }

    /// Report stable prefixes by original request index. Return an error to
    /// stop the batch. Empty queues do not load any model.
    pub fn compose_batch_with_progress(
        &mut self,
        requests: &[Request],
        concurrency: usize,
        mut progress: impl FnMut(usize, &str, Option<&str>, &[usize]) -> Result<()>,
    ) -> Result<Vec<Composition>> {
        let mut results = Vec::new();
        for group in groups(requests, concurrency)? {
            self.g
                .progress
                .group(results.len(), group.len(), requests.len());
            let mut compositions = self.score_group(group, false)?;
            let mut jobs = Vec::new();
            for (i, (request, c)) in group.iter().zip(&compositions).enumerate() {
                progress(
                    results.len() + i,
                    &c.plan,
                    c.score.as_deref(),
                    &request.prefix,
                )?;
                jobs.push(lm::Track {
                    request,
                    plan: &c.plan,
                    score: c.score.as_deref(),
                    following: &[],
                });
            }
            let codes = self.lm.as_ref().unwrap().tracks(&self.g, &jobs, |i, ids| {
                progress(results.len() + i, jobs[i].plan, jobs[i].score, ids)
            })?;
            for (c, tokens) in compositions.iter_mut().zip(codes) {
                c.tokens = tokens;
            }
            results.extend(compositions);
            self.g.clear();
        }
        Ok(results)
    }

    /// Render a finished composition with the same windows, reference clips
    /// and decoder as generate. Useful for processing a queue one song at a time.
    pub fn render_composition(&mut self, r: &Request, composition: Composition) -> Result<Song> {
        r.validate()?;
        validate_tokens(&composition.tokens)?;
        if self.config.staged {
            self.lm = None;
            self.g.clear();
        }
        self.collect_song(r, None, Some(composition), |_, _, _| Ok(()))
    }
    pub fn generate_batch(
        &mut self,
        requests: &[Request],
        concurrency: usize,
    ) -> Result<Vec<Song>> {
        if self.config.staged {
            self.dit = None;
            self.decoder = None;
            self.g.clear();
        }
        let compositions = self.compose_batch(requests, concurrency)?;
        if self.config.staged {
            self.lm = None;
        }
        requests
            .iter()
            .zip(compositions)
            .map(|(r, c)| self.render_composition(r, c))
            .collect()
    }
    fn prepare_music(&mut self, r: &Request) -> Result<Composition> {
        Ok(self
            .score_group(std::slice::from_ref(r), false)?
            .pop()
            .unwrap())
    }
    pub fn compose(&mut self, r: &Request) -> Result<Composition> {
        let mut c = self.prepare_music(r)?;
        c.tokens = self.lm.as_ref().unwrap().music(
            &self.g,
            r,
            &c.plan,
            c.score.as_deref(),
            &[],
            |_| Ok(()),
        )?;
        self.g.clear();
        Ok(c)
    }
    pub fn render(
        &mut self,
        tokens: &[usize],
        condition: &Condition,
        seed: u64,
        options: &Render,
    ) -> Result<Vec<f32>> {
        options.validate()?;
        validate_tokens(tokens)?;
        self.diffusion()?;
        let dit = self.dit.as_mut().unwrap();
        dit.prepare(&self.g, condition)?;
        let mut song = Timeline::new(options, seed);
        song.advance(&self.g, dit, tokens, true, |_, _| Ok(()))?;
        self.g.clear();
        Ok(song.latent)
    }
    /// Render the same composition starting partway between its saved latent
    /// and noise. Strength one is the ordinary generation path.
    pub fn variation(
        &mut self,
        codes: &[usize],
        condition: &Condition,
        base: &[f32],
        strength: f32,
        seed: u64,
        options: &Render,
    ) -> Result<Vec<f32>> {
        options.validate()?;
        validate_tokens(codes)?;
        validate_latent(base)?;
        if base.len() != codes.len() * 128 || !(strength > 0. && strength <= 1.) {
            return Err(invalid(
                "Variation needs matching tokens and latent, and strength in (0,1]",
            ));
        }
        self.diffusion()?;
        let dit = self.dit.as_mut().unwrap();
        dit.prepare(&self.g, condition)?;
        let mut song = Timeline::new(options, seed);
        song.variation = Some((base, strength));
        song.advance(&self.g, dit, codes, true, |_, _| Ok(()))?;
        self.g.clear();
        Ok(song.latent)
    }
    /// Replace a half-open range of 25 Hz frames with new music. Preserve the
    /// source latent outside the edit and its 16-frame crossfade margins.
    pub fn edit(
        &mut self,
        r: &Request,
        codes: &[usize],
        base: &[f32],
        range: std::ops::Range<usize>,
        frames: usize,
    ) -> Result<Song> {
        self.edit_with_audio(r, codes, base, range, frames, None)
    }

    /// With source PCM, decode only the changed window. Preserve the
    /// original samples outside the margins, fading over 20 ms at each join.
    pub fn edit_with_audio(
        &mut self,
        r: &Request,
        codes: &[usize],
        base: &[f32],
        range: std::ops::Range<usize>,
        frames: usize,
        source: Option<&Tensor>,
    ) -> Result<Song> {
        r.validate()?;
        validate_tokens(codes)?;
        validate_latent(base)?;
        if let Some(pcm) = source {
            section::check(pcm, codes.len())?;
        }
        let (start, end) = (range.start, range.end);
        if codes.len() * 128 != base.len()
            || start > end
            || end > codes.len()
            || frames > 15000
            || frames == 0 && start == end
            || start == 0 && frames != 0
        {
            return Err(invalid(
                "Invalid source or edit range. New music needs a preceding frame",
            ));
        }
        let total = start + frames + codes.len() - end;
        if !(2..=15000).contains(&total) {
            return Err(invalid("Edited song must contain 2–15000 frames"));
        }
        let mut req = r.clone();
        req.prefix = codes[..start].to_vec();
        req.duration = Some(total as f64 / 25.);
        req.max_duration = 600.;
        let mut c = self.prepare_music(&req)?;
        c.tokens = if frames == 0 {
            req.prefix.clone()
        } else {
            req.max_duration = (start + frames) as f64 / 25. + 1e-8;
            req.duration = None;
            if req.next_line > req.lyrics.lines().count() + 1 {
                return Err(invalid("Invalid line after edit"));
            }
            let following = if req.next_line > 0 {
                &codes[end..]
            } else {
                &[]
            };
            let wanted = start + frames;
            let mut retries = 0;
            loop {
                let mut written = self.lm.as_ref().unwrap().music(
                    &self.g,
                    &req,
                    &c.plan,
                    c.score.as_deref(),
                    following,
                    |_| Ok(()),
                )?;
                if written.len() >= wanted {
                    written.truncate(wanted);
                    break written;
                }
                if req.no_end {
                    return Err(invalid("Insufficient LM context for this edit"));
                }
                // Back up two more seconds per premature stop. Only mask
                // EOS after the five normal continuation attempts.
                retries += 1;
                req.no_end = retries > 5;
                written.truncate(start.max(written.len().saturating_sub(50 * retries)));
                req.prefix = written;
                req.seed = r.seed.wrapping_add(retries as u64);
            }
        };
        c.tokens.extend_from_slice(&codes[end..]);
        let mut latent = base[..start * 128].to_vec();
        latent.resize((start + frames) * 128, 0.);
        latent.extend_from_slice(&base[end * 128..]);
        let from = start.saturating_sub(256);
        let to = total.min(start + frames + 256);
        let render = frames != 0 || start > 0 && end < codes.len();
        if render {
            self.diffusion()?;
            let dit = self.dit.as_mut().unwrap();
            dit.prepare(&self.g, &c.condition)?;
            let mut rng = Random::new(r.seed);
            let noise: Vec<_> = (0..(to - from) * 128).map(|_| rng.normal()).collect();
            let context = dit::Context {
                before: &latent[from * 128..start * 128],
                after: &latent[(start + frames) * 128..to * 128],
                variation: None,
            };
            let opts = Render {
                whole_song: true,
                redo: 16,
                ..r.render.clone()
            };
            let part = dit.generate(&self.g, &c.tokens[from..to], &opts, &noise, context)?;
            latent[from * 128..to * 128].copy_from_slice(&part);
        }
        let audio = match source {
            Some(pcm) if render => {
                let part = self.decode(&latent[from * 128..to * 128])?;
                section::join(pcm, range, frames, &part.data, from)?
            }
            Some(pcm) => section::join(pcm, range, frames, &[], 0)?,
            None => self.decode(&latent)?,
        };
        Ok(Song {
            composition: c,
            latent,
            audio,
        })
    }
    /// Decode a row-major [frames,128] latent to interleaved 48 kHz stereo.
    pub fn decode(&mut self, latent: &[f32]) -> Result<Tensor> {
        validate_latent(latent)?;
        self.codec()?;
        let mut samples = Vec::with_capacity(latent.len() * 30);
        self.decoder
            .as_ref()
            .unwrap()
            .decode(&self.g, latent, |chunk| {
                samples.extend_from_slice(chunk);
                Ok(())
            })?;
        self.g.clear();
        Tensor::from_vec(samples.len() / 2, 2, samples)
    }
    /// Emit irrevocable interleaved stereo blocks. Returning an error from
    /// the callback stops generation. The returned latent can be re-decoded.
    pub fn stream(
        &mut self,
        r: &Request,
        emit: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<(Composition, Vec<f32>)> {
        self.stream_with_progress(r, emit, |_, _, _| Ok(()))
    }

    /// The progress callback receives the plan, optional ABC and the entire
    /// stable token prefix. The first call precedes music sampling. Either
    /// callback may return an error to cancel, including in staged mode.
    pub fn stream_with_progress(
        &mut self,
        r: &Request,
        emit: impl FnMut(&[f32]) -> Result<()>,
        progress: impl FnMut(&str, Option<&str>, &[usize]) -> Result<()>,
    ) -> Result<(Composition, Vec<f32>)> {
        self.stream_from(r, None, None, emit, progress)
    }
    fn stream_from(
        &mut self,
        r: &Request,
        retained: Option<(&[f32], &Tensor)>,
        ready: Option<Composition>,
        mut emit: impl FnMut(&[f32]) -> Result<()>,
        mut progress: impl FnMut(&str, Option<&str>, &[usize]) -> Result<()>,
    ) -> Result<(Composition, Vec<f32>)> {
        if self.config.staged && ready.is_none() {
            self.dit = None;
            self.decoder = None;
            self.g.clear();
        }
        let prepared = ready.is_some();
        let mut c = match ready {
            Some(c) => c,
            None => self.prepare_music(r)?,
        };
        progress(&c.plan, c.score.as_deref(), &r.prefix)?;
        let mut report = |ids: &[usize]| progress(&c.plan, c.score.as_deref(), ids);
        if !prepared && (self.config.staged || r.audible().is_some()) {
            c.tokens = self.lm.as_ref().unwrap().music(
                &self.g,
                r,
                &c.plan,
                c.score.as_deref(),
                &[],
                &mut report,
            )?;
            self.g.clear();
            if self.config.staged {
                self.lm = None;
            }
        }
        self.diffusion()?;
        self.codec()?;
        let dit = self.dit.as_mut().unwrap();
        dit.prepare(&self.g, &c.condition)?;
        let g = &self.g;
        let decoder = self.decoder.as_ref().unwrap();
        // A prepared reference precedes the song in one full-context pass.
        // Keep it locked and discard it before decoding or returning any audio.
        if let Some((clip, before)) = r.audible() {
            let ids = [clip, &c.tokens].concat();
            let mut rng = Random::new(r.seed);
            let noise: Vec<_> = (0..ids.len() * 128).map(|_| rng.normal()).collect();
            let opts = Render {
                whole_song: true,
                redo: 0,
                ..r.render.clone()
            };
            let mut latent = dit.generate(
                g,
                &ids,
                &opts,
                &noise,
                dit::Context {
                    before,
                    ..Default::default()
                },
            )?;
            latent.drain(..before.len());
            decoder.decode(g, &latent, emit)?;
            g.clear();
            return Ok((c, latent));
        }
        let mut song = Timeline::new(&r.render, r.seed);
        let mut pending = Vec::new();
        let mut skip = 0;
        if let Some((latent, audio)) = retained {
            let frames = r.prefix.len();
            let cut = frames * 3840;
            emit(&audio.data[..cut])?;
            song.retake = true;
            song.latent.extend_from_slice(&latent[..frames * 128]);
            skip = frames.min(256) * 3840;
        }
        let mut accept = |part: &[f32], last: bool| -> Result<()> {
            let mut pcm = Vec::with_capacity(part.len() * 30);
            decoder.decode(g, part, |chunk| {
                pcm.extend_from_slice(chunk);
                Ok(())
            })?;
            if skip != 0
                && let Some((_, audio)) = retained
            {
                pcm.drain(..skip);
                let cut = r.prefix.len() * 3840;
                pending
                    .extend_from_slice(&audio.data[cut..(cut + 256 * 3840).min(audio.data.len())]);
                skip = 0;
            }
            let fade = pcm.len().min(pending.len()) / 2;
            for i in 0..fade * 2 {
                let a = (i / 2) as f32 / (fade - 1).max(1) as f32;
                pcm[i] = pending[i] * (1. - a) + pcm[i] * a;
            }
            let stable = if last {
                pcm.len()
            } else {
                pcm.len().saturating_sub(256 * 3840)
            };
            if stable > 0 {
                emit(&pcm[..stable])?
            }
            pending = pcm.split_off(stable);
            Ok(())
        };
        if !prepared && let Some(lm) = &self.lm {
            c.tokens = lm.music(g, r, &c.plan, c.score.as_deref(), &[], |ids| {
                report(ids)?;
                song.advance(g, dit, ids, false, &mut accept)
            })?;
        }
        song.advance(g, dit, &c.tokens, true, &mut accept)?;
        if !pending.is_empty() {
            emit(&pending)?;
        }
        g.clear();
        Ok((c, song.latent))
    }
    pub fn generate(&mut self, r: &Request) -> Result<Song> {
        self.generate_with_progress(r, |_, _, _| Ok(()))
    }
    pub fn generate_with_progress(
        &mut self,
        r: &Request,
        progress: impl FnMut(&str, Option<&str>, &[usize]) -> Result<()>,
    ) -> Result<Song> {
        self.collect_song(r, None, None, progress)
    }

    /// Continue a saved performance. Use Session::retake to set an even
    /// prefix, and pass the corresponding full original latent and PCM.
    /// The locked PCM ends at the cut. Fading begins on its right.
    pub fn retake_with_progress(
        &mut self,
        r: &Request,
        latent: &[f32],
        audio: &Tensor,
        progress: impl FnMut(&str, Option<&str>, &[usize]) -> Result<()>,
    ) -> Result<Song> {
        validate_latent(latent)?;
        section::check(audio, latent.len() / 128)?;
        let cut = r.prefix.len();
        if !cut.is_multiple_of(2)
            || cut >= r.budget()
            || cut * 3840 > audio.data.len()
            || r.audible().is_some()
        {
            return Err(invalid(
                "Retake needs an even prefix within the audio, room to continue and no additional reference",
            ));
        }
        self.collect_song(r, Some((latent, audio)), None, progress)
    }

    fn collect_song(
        &mut self,
        r: &Request,
        retained: Option<(&[f32], &Tensor)>,
        ready: Option<Composition>,
        progress: impl FnMut(&str, Option<&str>, &[usize]) -> Result<()>,
    ) -> Result<Song> {
        let mut pcm = Vec::new();
        let (composition, latent) = self.stream_from(
            r,
            retained,
            ready,
            |s| {
                pcm.extend_from_slice(s);
                Ok(())
            },
            progress,
        )?;
        Ok(Song {
            composition,
            latent,
            audio: Tensor::from_vec(pcm.len() / 2, 2, pcm)?,
        })
    }
}
pub struct Song {
    pub composition: Composition,
    pub latent: Vec<f32>,
    pub audio: Tensor,
}

struct Timeline<'a> {
    options: &'a Render,
    seed: u64,
    latent: Vec<f32>,
    variation: Option<(&'a [f32], f32)>,
    retake: bool,
}
impl<'a> Timeline<'a> {
    fn new(options: &'a Render, seed: u64) -> Self {
        Self {
            options,
            seed,
            latent: vec![],
            variation: None,
            retake: false,
        }
    }
    fn advance(
        &mut self,
        g: &gpu::Gpu,
        dit: &dit::Dit,
        ids: &[usize],
        closed: bool,
        mut accept: impl FnMut(&[f32], bool) -> Result<()>,
    ) -> Result<()> {
        let opts = self.options;
        while self.latent.len() / 128 < ids.len() {
            let previous = self.latent.len() / 128;
            let start = previous.saturating_sub(256);
            let whole_song = opts.whole_song && !opts.fixed_window;
            let target = if whole_song {
                if !closed {
                    break;
                }
                ids.len()
            } else if opts.fixed_window {
                start + 768
            } else if previous == 0 && !self.retake {
                256
            } else {
                previous + 512
            };
            if !closed && ids.len() < target {
                break;
            }
            let end = target.min(ids.len());
            let mut rng = Random::new(self.seed);
            let noise: Vec<_> = (0..(end - start) * 128).map(|_| rng.normal()).collect();
            let mut window = opts.clone();
            window.whole_song = whole_song;
            if self.retake {
                window.redo = 0;
                self.retake = false;
            }
            g.progress.log(format_args!(
                "Rendering window {:.2}–{:.2} s",
                start as f64 / 25.,
                end as f64 / 25.
            ));
            let part = dit.generate(
                g,
                &ids[start..end],
                &window,
                &noise,
                dit::Context {
                    before: &self.latent[start * 128..],
                    after: &[],
                    variation: self
                        .variation
                        .map(|(base, s)| (&base[start * 128..end * 128], s)),
                },
            )?;
            accept(&part, closed && end == ids.len())?;
            self.latent.truncate(start * 128);
            self.latent.extend(part);
        }
        Ok(())
    }
}

/// Music frames and the original-level latent for an imported recording.
pub struct Recording {
    pub tokens: Vec<usize>,
    pub latent: Vec<f32>,
}
impl Model {
    fn analyze(&mut self, audio: &Tensor, level: bool) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        if audio.cols != 2
            || !(1..=600 * RATE).contains(&audio.rows)
            || audio.rows * 2 != audio.data.len()
            || !audio.finite()
        {
            return Err(invalid(
                "Expected up to 600 seconds of finite stereo PCM at 48 kHz",
            ));
        }
        self.g.progress.log(format_args!("Encoding source audio"));
        let files = encoder::assets(&releases::MS2, self.config.local_files_only)?;
        let net =
            encoder::Network::load(&encoder::weights(&files, "ms2_latent_encoder.safetensors")?)?;
        self.codec()?;
        let decoder = self.decoder.as_ref().unwrap();
        let encode = |pcm: &[f32]| net.encode(&self.g, decoder, pcm);
        let latent = encode(&audio.data)?;
        let mut leveled = None;
        if level {
            let rms = (audio.data.iter().map(|&v| (v as f64).powi(2)).sum::<f64>()
                / audio.data.len() as f64)
                .sqrt();
            if rms > 1e-5 {
                let gain = (10f64.powf(-13. / 20.) / rms) as f32;
                if gain != 1. {
                    leveled = Some(encode(
                        &audio.data.iter().map(|v| v * gain).collect::<Vec<_>>(),
                    )?);
                }
            }
        }
        self.g.clear();
        Ok((latent, leveled))
    }
    /// Convert interleaved 48 kHz stereo to 25 Hz Flash latents.
    pub fn encode_latent(&mut self, audio: &Tensor) -> Result<Vec<f32>> {
        Ok(self.analyze(audio, false)?.0)
    }
}

impl Model {
    /// Recover 25 Hz codes from an existing latent with the pinned BF16 audio tokenizer.
    pub fn tokenize(&mut self, latent: &[f32], caption: &str, lyrics: &str) -> Result<Vec<usize>> {
        validate_latent(latent)?;
        if caption.chars().count() + lyrics.chars().count() > 4096 {
            return Err(invalid("Audio prompt exceeds 4096 characters"));
        }
        let ids = lm::Language::audio(
            &self.g,
            &self.files()?,
            self.config.local_files_only,
            latent,
            caption,
            lyrics,
        )?;
        self.g.clear();
        Ok(ids)
    }
    /// Keep the original level for playback. Only the tokenizer sees level matching.
    pub fn encode(&mut self, audio: &Tensor, caption: &str, lyrics: &str) -> Result<Recording> {
        let (latent, leveled) = self.analyze(audio, true)?;
        let tokens = self.tokenize(leveled.as_deref().unwrap_or(&latent), caption, lyrics)?;
        Ok(Recording { tokens, latent })
    }
}

impl Model {
    /// Apply the optional Flash Hissyfilter to interleaved 48 kHz stereo.
    pub fn filter(&mut self, audio: &Tensor, strength: f32) -> Result<Tensor> {
        if audio.cols != 2
            || audio.rows == 0
            || audio.rows.checked_mul(2) != Some(audio.data.len())
            || !audio.finite()
            || !(0.0..=1.0).contains(&strength)
        {
            return Err(invalid(
                "Expected finite stereo PCM and filter strength in [0,1]",
            ));
        }
        if strength == 0. {
            return Ok(audio.clone());
        }
        self.g.progress.log(format_args!("Filtering audio"));
        if self.filter.is_none() {
            self.filter = Some(filter::Filter::load(&self.g, self.config.local_files_only)?);
        }
        let data = self
            .filter
            .as_ref()
            .unwrap()
            .apply(&self.g, &audio.data, strength)?;
        self.g.clear();
        Tensor::from_vec(audio.rows, 2, data)
    }
}

impl Model {
    /// Choose a passage from a mix (empty words) or an isolated vocal.
    pub fn reference(&mut self, path: &std::path::Path, words: &str) -> Result<Recording> {
        let kind = if words.trim().is_empty() {
            ReferenceKind::Style
        } else {
            ReferenceKind::Voice
        };
        self.reference_at(path, kind, words, None)
    }

    /// Start is in seconds. Voice words should describe the selected passage.
    pub fn reference_at(
        &mut self,
        path: &std::path::Path,
        kind: ReferenceKind,
        words: &str,
        start: Option<f64>,
    ) -> Result<Recording> {
        let x = read_audio(path)?;
        let range = reference_window(&x, kind, start)?;
        self.encode_passage(x, range, kind, words)
    }

    /// Choose an isolated vocal passage using timed words and the pauses
    /// between phrases. Inspect the returned lyrics before reusing the clip.
    #[cfg(feature = "covers")]
    pub fn recognize_voice(&mut self, path: &std::path::Path, start: Option<f64>) -> Result<Voice> {
        let x = read_audio(path)?;
        if !(3 * RATE..=600 * RATE).contains(&x.rows) {
            return Err(invalid("Voice input must be 3–600 seconds"));
        }
        let heard = recognize(path, self.config.local_files_only)?;
        let times: Vec<_> = heard
            .words
            .iter()
            .map(|w| w.start_ms as usize..w.end_ms as usize)
            .collect();
        let range = reference::select(&x, ReferenceKind::Voice, start, &times)?;
        let lyrics = reference::words(&heard.words, range.clone());
        if lyrics.is_empty() {
            return Err(invalid(
                "No words recognized in this passage. Use --voice-audio with a lyrics file",
            ));
        }
        let clip = self.encode_passage(x, range, ReferenceKind::Voice, &lyrics)?;
        Ok(Voice {
            lyrics,
            latent: clip.latent,
            tokens: clip.tokens,
        })
    }

    fn encode_passage(
        &mut self,
        mut x: Tensor,
        range: std::ops::Range<usize>,
        kind: ReferenceKind,
        words: &str,
    ) -> Result<Recording> {
        let n = range.len();
        x.data.copy_within(range.start * 2..range.end * 2, 0);
        let fade = RATE / 50;
        for i in 0..fade {
            let weight = i as f32 / (fade - 1) as f32;
            for j in 0..2 {
                x.data[i * 2 + j] *= weight;
                x.data[(n - i - 1) * 2 + j] *= weight;
            }
        }
        x.data.truncate(n * 2);
        x.rows = n + 26 * 1920;
        x.data.resize(x.rows * 2, 0.);
        let (caption, lyrics) = kind.tokenizer_text(words);
        self.encode(&x, caption, lyrics)
    }
}

impl Model {
    /// Prepare an isolated voice with supplied passage lyrics, or use Parakeet.
    pub fn voice_from_audio(
        &mut self,
        path: &std::path::Path,
        words: Option<&str>,
        start: Option<f64>,
    ) -> Result<Voice> {
        if let Some(lyrics) = words {
            let clip = self.reference_at(path, ReferenceKind::Voice, lyrics, start)?;
            return Ok(Voice {
                tokens: clip.tokens,
                latent: clip.latent,
                lyrics: lyrics.to_owned(),
            });
        }
        #[cfg(feature = "covers")]
        {
            self.recognize_voice(path, start)
        }
        #[cfg(not(feature = "covers"))]
        Err(invalid(
            "Automatic voice references require the covers feature",
        ))
    }

    /// Extract vocals before selecting a passage. Supplied words describe only
    /// the selected passage. Start is in seconds relative to the original mix.
    #[cfg(feature = "stems")]
    pub fn voice_from_mix(
        &mut self,
        path: &std::path::Path,
        words: Option<&str>,
        start: Option<f64>,
        options: &stems::VoiceOptions,
    ) -> Result<Voice> {
        if words.is_none() && !cfg!(feature = "covers") {
            return Err(invalid("Supply voice lyrics or enable the covers feature"));
        }
        if words.is_some_and(|s| s.trim().is_empty()) {
            return Err(invalid("Voice lyrics are empty"));
        }
        let config = stems::Config {
            variant: options.variant,
            local_files_only: self.config.local_files_only,
            backend: Backend::Metal,
        };
        let path = stems::cache::vocals(path, &options.cache, config, &self.g.progress)?;
        self.voice_from_audio(&path, words, start)
    }
}

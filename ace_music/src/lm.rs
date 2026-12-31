use crate::{
    gpu::{Gpu, Params},
    tokenizer::Tokenizer,
    tower::{State, Tower},
    *,
};
use checkpoints::PinnedFiles;
use native::{Result, checkpoint::Weights, invalid};

#[cfg(test)]
mod bench;
mod draft;
use draft::Generation;
const MUSIC: usize = 248077;
const END: usize = 248044;
const CONTEXT: usize = 24576;
pub struct Language {
    pub(crate) weights: Params,
    drafter: Option<draft::Drafter>,
    boundary: Params,
    tok: Tokenizer,
    offset: bool,
}
#[derive(PartialEq, Clone, Copy)]
enum Stage {
    Plan,
    Score,
    Header,
    Music,
}
impl Stage {
    fn range(self) -> (usize, usize) {
        match self {
            Stage::Plan => (0, MUSIC),
            Stage::Score | Stage::Header => (0, END),
            Stage::Music => (END, 32768 + MUSIC - END),
        }
    }
}
impl Language {
    pub fn load_draft(
        &mut self,
        g: &Gpu,
        files: &PinnedFiles,
        text: usize,
        music: usize,
    ) -> Result<()> {
        if text + music > 0 {
            self.drafter = Some(draft::Drafter::load(
                g,
                files,
                text,
                music,
                if self.weights.q4() {
                    4
                } else if self.offset {
                    16
                } else {
                    8
                },
            )?);
        }
        Ok(())
    }

    pub fn load(g: &Gpu, files: &PinnedFiles, bits: usize) -> Result<Self> {
        let dir = match bits {
            4 => "lm-mlx-4bit",
            8 => "lm-mlx-8bit",
            16 => "lm",
            _ => return Err(invalid("Expected 4, 8 or 16 bits")),
        };
        files.file(&format!("{dir}/config.json"))?;
        let path = files.file(&format!("{dir}/model.safetensors"))?;
        let (raw, packed) = Weights::open_packed(path.parent().unwrap(), "model.safetensors")?;
        let prefix = if bits == 16 {
            "model.language_model."
        } else {
            "language_model.model."
        };
        let mut weights = Params::load(g, &raw.submodule(prefix))?;
        for (k, t) in packed {
            let name = k
                .strip_prefix(prefix)
                .ok_or_else(|| invalid("Invalid packed tensor name"))?;
            weights
                .tensors
                .insert(name.into(), g.upload(t.raw_bytes())?);
        }
        weights.pack(g, true)?;
        // The loop and vocabulary are byte-identical for all three releases.
        files.file("lm-mlx-4bit/loop/config.json")?;
        let path = files.file("lm-mlx-4bit/loop/weights.safetensors")?;
        let raw = Weights::open_files(path.parent().unwrap(), ["weights.safetensors"])?;
        let mut boundary = Params::load(g, &raw)?;
        let scale: Vec<_> = raw
            .tensor("dt_bias")?
            .values()
            .into_iter()
            .map(|v| v.exp().ln_1p())
            .collect();
        let decay: Vec<_> = raw
            .tensor("log_a")?
            .values()
            .into_iter()
            .zip(&scale)
            .map(|(v, s)| (-s * v.exp()).exp())
            .collect();
        boundary.tensors.insert("scale".into(), g.bf(&scale)?);
        boundary.tensors.insert("decay".into(), g.bf(&decay)?);
        let mut initial = vec![0u16; CONTEXT * 2048];
        let block = initial.len() / 8;
        std::thread::scope(|scope| {
            for (j, chunk) in initial.chunks_mut(block).enumerate() {
                scope.spawn(move || {
                    for (i, row) in chunk.chunks_mut(2048).enumerate() {
                        let mut rng = Random::new(42 + (j * block / 2048 + i) as u64);
                        for item in row {
                            *item = (native::tensor::round_bf16(rng.normal() / 2048f32.sqrt())
                                .to_bits()
                                >> 16) as u16;
                        }
                    }
                });
            }
        });
        boundary.tensors.insert(
            "initial".into(),
            g.upload(unsafe { initial.align_to::<u8>().1 })?,
        );
        let tok = Tokenizer::load(&files.file("lm-mlx-4bit/tokenizer.json")?)?;
        Ok(Self {
            weights,
            drafter: None,
            boundary,
            tok,
            offset: bits == 16,
        })
    }
    fn hidden(&self, g: &Gpu, cache: &mut State, x: gpu::Buf, rows: usize) -> Result<gpu::Buf> {
        let tower = Tower {
            g,
            w: &self.weights,
            prefix: "",
            width: 2048,
            offset: self.offset,
            audio: None,
        };
        tower.forward(x, rows, "norm.weight", Some((&mut [cache], &self.boundary)))
    }
    #[cfg(test)]
    fn logits(&self, g: &Gpu, cache: &mut State, ids: &[usize], stage: Stage) -> Result<Vec<f32>> {
        let out = self.scores(g, cache, ids, stage)?;
        g.read(&out, 0, stage.range().1, false)
    }
    fn scores(&self, g: &Gpu, cache: &mut State, ids: &[usize], stage: Stage) -> Result<gpu::Buf> {
        let w = &self.weights;
        let m = ids.len();
        if m == 0 || m + cache.pos > CONTEXT {
            return Err(invalid("ACE language context exhausted"));
        }
        let mut last = None;
        for chunk in ids.chunks(512) {
            let x = w.embed(g, "embed_tokens", chunk, 2048)?;
            let h = self.hidden(g, cache, x, chunk.len())?;
            last = Some((h, chunk.len() - 1));
            if ids.len() > 512 {
                g.wait()?
            }
        }
        let (h, row) = last.unwrap();
        let (start, n) = stage.range();
        w.project(g, &h, [1, 2048, n], "embed_tokens", start, row)
    }
}
#[cfg(test)]
#[test]
#[ignore = "requires cached Flash LM and Metal"]
fn compare_lm() -> Result<()> {
    let g = Gpu::new()?;
    let cache = checkpoints::Cache::workspace(true)?;
    let files = cache.pinned_files(&releases::RELEASE, std::path::Path::new(releases::ID))?;
    let lm = Language::load(&g, &files, 4)?;
    let ids = lm.tok.encode(
        &Request {
            caption: "Sparse brushed drums and soft piano".into(),
            abc: false,
            ..Default::default()
        }
        .chat()?,
    )?;
    assert_eq!(ids.len(), 55);
    for _ in 0..5 {
        let mut state = State::new(&g, 2, 200)?;
        let t = std::time::Instant::now();
        let logits = lm.logits(&g, &mut state, &ids, Stage::Plan)?;
        eprintln!("prefill {:?}", t.elapsed());
        fixture("logits", &logits);
        let mut out = vec![];
        let mut scores = logits;
        let t = std::time::Instant::now();
        for _ in 0..50 {
            let i = scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            out.push(i);
            scores = lm.logits(&g, &mut state, &[i], Stage::Plan)?;
        }
        eprintln!("decode {:?} {}", t.elapsed(), lm.tok.decode(&out));
        assert!(lm.tok.decode(&out).starts_with("<think>\nbpm: "));
    }
    Ok(())
}

fn plan_start(r: &Request) -> String {
    r.bpm
        .map_or(String::new(), |b| format!("<think>\nbpm: {b}\n"))
}

enum Plan {
    Complete(String),
    Continue(String),
}

// Supplied plans are edited in place. For sampled plans, preserve the
// prefix up to the first changed field and let the LM finish the rest.
fn finish_plan(r: &Request, mut plan: String) -> Result<Plan> {
    for (key, value) in r.overrides() {
        if !plan.lines().any(|s| {
            s.split_once(':')
                .is_some_and(|(k, v)| k == key && v.trim() == value)
        }) {
            if r.plan.is_none() {
                return Ok(Plan::Continue(options::rewrite(&plan, key, &value, true)));
            }
            plan = options::rewrite(&plan, key, &value, false);
        }
    }
    if let Some(caption) = &r.plan_caption {
        plan = options::rewrite(
            &plan,
            "caption",
            &format!("'{}'", caption.replace('\'', "''")),
            false,
        );
    }
    let c = r.condition(&plan)?;
    Ok(Plan::Complete(options::rewrite(
        &plan,
        "duration",
        &c.duration.to_string(),
        false,
    )))
}

struct Text<'a> {
    request: &'a Request,
    prompt: String,
    opening: String,
    seed: u64,
}
pub(crate) struct Track<'a> {
    pub request: &'a Request,
    pub plan: &'a str,
    pub score: Option<&'a str>,
    pub following: &'a [usize],
}

impl Language {
    fn text(
        &self,
        g: &Gpu,
        r: &Request,
        prompt: &str,
        stage: Stage,
        opening: &str,
        seed: u64,
    ) -> Result<String> {
        self.texts(
            g,
            stage,
            &[Text {
                request: r,
                prompt: prompt.into(),
                opening: opening.into(),
                seed,
            }],
        )?
        .pop()
        .unwrap()
    }

    fn texts(&self, g: &Gpu, stage: Stage, jobs: &[Text<'_>]) -> Result<Vec<Result<String>>> {
        let mut active = Vec::new();
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        let label = match stage {
            Stage::Plan => "Plan pass",
            Stage::Header => "ABC header",
            Stage::Score => "ABC score",
            Stage::Music => unreachable!(),
        };
        let mut meter = g.progress.tokens(label);
        let mut starts = Vec::new();
        let mut results = Vec::new();
        for (index, job) in jobs.iter().enumerate() {
            let mut prompt = self.tok.encode(&job.prompt)?;
            let ids = self.tok.encode(&job.opening)?;
            let limit = match stage {
                Stage::Plan => 1024,
                Stage::Header => ids.len() + 24,
                _ => 8192,
            };
            let cap = CONTEXT.saturating_sub(prompt.len()).min(limit);
            if ids.len() >= cap {
                return Err(invalid("Text prefix exceeds context"));
            }
            let generation = Generation::new(g, self, job.request, prompt.len() + cap, stage)?;
            starts.push(ids.len());
            prompt.extend_from_slice(&ids);
            g.progress
                .log(format_args!("{label} • prefilling {} tokens", prompt.len()));
            active.push(draft::Row::start(
                generation,
                g,
                &prompt,
                ids,
                job.seed,
                index,
                jobs.len(),
            )?);
            results.push(Err(invalid("Language model did not finish its text stage")));
        }
        while !active.is_empty() {
            active.retain_mut(|row| {
                let i = row.index;
                let mut closed = false;
                let mut terminal = 0;
                let before = row.ids.len();
                let finished = row.drain(|ids, token| {
                    if matches!(token, END | 248046) {
                        return true;
                    }
                    let tail = || {
                        let mut tail = ids[ids.len().saturating_sub(7)..].to_vec();
                        tail.push(token);
                        self.tok.decode(&tail)
                    };
                    terminal = token;
                    closed = match stage {
                        Stage::Plan => token == 248069,
                        Stage::Header => self.tok.decode(&[token]).contains('\n'),
                        Stage::Score => tail().contains("</abc>"),
                        _ => unreachable!(),
                    };
                    closed
                });
                if let Some(meter) = &mut meter {
                    meter.count += row.ids.len() - before + usize::from(closed);
                }
                if !finished {
                    return true;
                }
                if closed {
                    row.ids.push(terminal);
                }
                match stage {
                    Stage::Plan if closed => {
                        results[i] = Ok(self.tok.decode(&row.ids));
                    }
                    Stage::Header => {
                        results[i] = Ok(if closed {
                            self.tok
                                .decode(&row.ids[starts[i]..])
                                .split('\n')
                                .next()
                                .unwrap()
                                .trim()
                                .to_owned()
                        } else {
                            String::new()
                        });
                    }
                    Stage::Score => {
                        let text = self.tok.decode(&row.ids);
                        if closed {
                            results[i] = Ok(text.split("</abc>").next().unwrap().trim_end().into());
                        } else if let Some(complete) = crate::score::complete(&text) {
                            results[i] = Ok(complete.into());
                        }
                    }
                    _ => {}
                }
                false
            });
            if let Some(meter) = &mut meter {
                meter.update(None, active.is_empty());
            }
            if !active.is_empty() {
                draft::Row::advance(g, &mut active)?;
            }
        }
        Ok(results)
    }

    pub fn plans(&self, g: &Gpu, requests: &[Request]) -> Result<Vec<String>> {
        let mut plans = vec![String::new(); requests.len()];
        let mut jobs = Vec::new();
        let mut rows = Vec::new();
        for (index, r) in requests.iter().enumerate() {
            let prompt = r.chat()?;
            if let Some(plan) = &r.plan {
                let plan = if plan.trim().starts_with("<think>") {
                    plan.trim().to_owned()
                } else {
                    format!("<think>\n{}\n</think>", plan.trim())
                };
                let Plan::Complete(plan) = finish_plan(r, plan)? else {
                    return Err(invalid("Supplied plan was incomplete"));
                };
                plans[index] = plan;
            } else {
                jobs.push(Text {
                    request: r,
                    prompt,
                    opening: plan_start(r),
                    seed: r.seed,
                });
                rows.push((index, 0u64, 0usize));
            }
        }

        // A requested duration (or another field) often changes every
        // plan. Decode the remaining suffixes together, retiring rows
        // independently just as for the first pass.
        while !jobs.is_empty() {
            if rows
                .iter()
                .any(|&(_, attempt, corrections)| attempt > 0 || corrections > 0)
            {
                g.progress.log(format_args!("Revising plan"));
            }
            let decoded = self.texts(g, Stage::Plan, &jobs)?;
            let pending = std::mem::take(&mut jobs);
            let indices = std::mem::take(&mut rows);
            for ((mut job, (i, mut attempt, mut corrections)), result) in
                pending.into_iter().zip(indices).zip(decoded)
            {
                let r = job.request;
                let result = result.and_then(|plan| finish_plan(r, plan));
                match result {
                    Ok(Plan::Complete(plan)) => {
                        plans[i] = plan;
                        continue;
                    }
                    Ok(Plan::Continue(prefix)) if corrections < r.overrides().len() => {
                        corrections += 1;
                        job.opening = prefix;
                    }
                    other => {
                        attempt += 1;
                        if attempt == 5 {
                            return Err(other.err().unwrap_or_else(|| {
                                invalid("Plan did not retain requested fields")
                            }));
                        }
                        corrections = 0;
                        job.opening = plan_start(r);
                        job.seed = r.seed.wrapping_add(attempt * 1_000_003);
                    }
                }
                jobs.push(job);
                rows.push((i, attempt, corrections));
            }
        }
        Ok(plans)
    }
    pub fn plan(&self, g: &Gpu, r: &Request) -> Result<String> {
        Ok(self.plans(g, std::slice::from_ref(r))?.pop().unwrap())
    }
    pub fn scores_for(
        &self,
        g: &Gpu,
        requests: &[Request],
        plans: &[String],
    ) -> Result<Vec<Option<String>>> {
        let mut jobs = Vec::new();
        let mut indices = Vec::new();
        let mut scores = vec![None; requests.len()];
        for (i, (r, plan)) in requests.iter().zip(plans).enumerate() {
            if let Some(s) = &r.score {
                let body =
                    crate::score::complete(s).ok_or_else(|| invalid("No complete ABC bar"))?;
                scores[i] = Some(match r.bpm {
                    Some(bpm) => crate::tempo::set_tempo(body.trim(), bpm)?,
                    None => body.trim().to_owned(),
                });
            } else if r.abc {
                let prompt = format!("{}{plan}\n<abc>\n", r.stage_chat(true, false)?);
                let opening = if let Some(prefix) = &r.score_prefix {
                    prefix.clone()
                } else {
                    options::score_opening(r, |prefix, attempt| {
                        self.text(
                            g,
                            r,
                            &prompt,
                            Stage::Header,
                            prefix,
                            r.seed.wrapping_add(attempt),
                        )
                    })?
                };
                indices.push(i);
                jobs.push(Text {
                    request: r,
                    prompt,
                    opening,
                    seed: r.seed,
                });
            }
        }
        for (index, score) in indices.into_iter().zip(self.texts(g, Stage::Score, &jobs)?) {
            // An exhausted ABC stage can still yield a usable song. Only a
            // score-only request requires a playable bar. GPU and input errors
            // propagate from texts before this stage completion check.
            scores[index] = score.ok().filter(|s| !s.is_empty());
        }
        Ok(scores)
    }
    pub fn music(
        &self,
        g: &Gpu,
        r: &Request,
        plan: &str,
        score: Option<&str>,
        following: &[usize],
        mut emit: impl FnMut(&[usize]) -> Result<()>,
    ) -> Result<Vec<usize>> {
        let track = Track {
            request: r,
            plan,
            score,
            following,
        };
        Ok(self.tracks(g, &[track], |_, ids| emit(ids))?.pop().unwrap())
    }
    fn music_prompt(&self, track: &Track<'_>) -> Result<(Vec<usize>, usize)> {
        let Track {
            request: r,
            plan,
            score,
            following,
        } = *track;
        let chat = r.chat_with_score(true, true, score.is_some())?;
        let score = score.map_or(String::new(), |s| format!("\n<abc>\n{s}\n</abc>"));
        let mut prompt = self.tok.encode(&format!("{chat}{plan}{score}\n\n"))?;
        if let Some(v) = &r.voice {
            prompt.extend(v.tokens.iter().map(|id| id + MUSIC));
        }
        // For middle edits the kept ending goes before the beginning in
        // the prompt. The continuation budget and repetition penalty still
        // apply only to the left prefix and the newly written section.
        if !following.is_empty() {
            let mut edit = r.clone();
            edit.lyrics = lyrics_around_section(&r.lyrics, r.next_line);
            edit.abc = false;
            edit.score = None;
            edit.voice = None;
            edit.plan_caption_prompt = true;
            if !r.plan_caption_prompt {
                edit.plan_caption = None
            }
            if let Ok(chat) = edit.stage_chat(true, false) {
                let length = options::fields(plan)?
                    .get("duration")
                    .ok_or_else(|| invalid("Missing duration"))?
                    .parse::<f64>()?;
                let longer = (length * 1.5).round_ties_even().min(600.).max(length);
                let extended = options::rewrite(plan, "duration", &longer.to_string(), false);
                let mut ids = self.tok.encode(&format!("{chat}{extended}\n\n"))?;
                if ids.len() + following.len() + r.budget() <= CONTEXT {
                    ids.extend(following.iter().map(|id| MUSIC + id));
                    prompt = ids;
                }
            }
        }
        let cap = r.budget().min(CONTEXT.saturating_sub(prompt.len()));
        if cap < 2 || r.prefix.len() > cap {
            return Err(invalid("Music prefix exceeds context"));
        }
        Ok((prompt, cap))
    }
    pub fn tracks(
        &self,
        g: &Gpu,
        jobs: &[Track<'_>],
        mut emit: impl FnMut(usize, &[usize]) -> Result<()>,
    ) -> Result<Vec<Vec<usize>>> {
        #[derive(Default)]
        struct Progress {
            run: usize,
            emitted: usize,
            repeats: u64,
            early: u64,
        }
        let prompts = jobs
            .iter()
            .map(|job| self.music_prompt(job))
            .collect::<Result<Vec<_>>>()?;
        let mut codes: Vec<_> = jobs.iter().map(|j| j.request.prefix.clone()).collect();
        let prefix = codes.iter().map(Vec::len).sum::<usize>();
        let budget = prompts.iter().map(|(_, cap)| cap).sum::<usize>();
        g.progress.log(format_args!(
            "Generating music • budget {budget} tokens ({:.2} s)",
            budget as f64 / 25.
        ));
        // Count only stable codes. A retry may discard uncommitted repetitions.
        let mut tracking = g.progress.tokens("Music").map(|meter| {
            let lengths = codes.iter().map(Vec::len).collect::<Vec<_>>();
            (meter, lengths)
        });
        let mut report = |i: usize, ids: &[usize]| {
            if let Some((meter, lengths)) = &mut tracking {
                meter.count += ids.len().saturating_sub(lengths[i]);
                lengths[i] = lengths[i].max(ids.len());
                meter.update(Some((prefix, budget)), false);
                let start = std::time::Instant::now();
                emit(i, ids)?;
                meter.exclude(start.elapsed());
                Ok(())
            } else {
                emit(i, ids)
            }
        };
        let mut progress = Vec::new();
        let mut active = Vec::new();
        let start = |i: usize, codes: &[usize], attempt: u64| -> Result<_> {
            let r = jobs[i].request;
            let (prompt, cap) = &prompts[i];
            let mut input = prompt.clone();
            let ids: Vec<_> = codes.iter().map(|id| MUSIC + id).collect();
            input.extend_from_slice(&ids);
            g.progress
                .log(format_args!("Music • prefilling {} tokens", input.len()));
            let s = Generation::new(g, self, r, prompt.len() + cap, Stage::Music)?;
            draft::Row::start(
                s,
                g,
                &input,
                ids,
                r.seed.wrapping_add(1 + attempt),
                i,
                jobs.len(),
            )
        };
        for (i, prefix) in codes.iter().enumerate() {
            progress.push(Progress::default());
            if prefix.len() < prompts[i].1 {
                active.push(start(i, prefix, 0)?);
            } else {
                report(i, prefix)?;
            }
        }
        while !active.is_empty() {
            let mut j = 0;
            while j < active.len() {
                let row = &mut active[j];
                let i = row.index;
                let r = jobs[i].request;
                let p = &mut progress[i];
                let out = &mut codes[i];
                let penalty = r.music_sampling;
                let limit = if penalty.penalty > 1. && penalty.window > 0 {
                    16
                } else {
                    250
                };
                let mut retry = false;
                let mut error = None;
                let finished = row.drain(|ids, token| {
                    if token < MUSIC {
                        if r.voice.is_some() && out.len() < 25 && p.emitted == 0 {
                            p.early += 1;
                            retry = true;
                            out.truncate(r.prefix.len());
                        }
                        return true;
                    }
                    p.run = if ids.last() == Some(&token) {
                        p.run + 1
                    } else {
                        1
                    };
                    if p.run == limit {
                        out.truncate(ids.len() + 1 - limit);
                        p.repeats += 1;
                        retry = true;
                        return true;
                    }
                    out.push(token - MUSIC);
                    if out.len() - p.run > p.emitted
                        && (r.voice.is_none() || out.len() - p.run >= 25)
                    {
                        p.emitted = out.len() - p.run;
                        if let Err(e) = report(i, &out[..p.emitted]) {
                            error = Some(e);
                            return true;
                        }
                    }
                    false
                });
                if let Some(e) = error {
                    return Err(e);
                }
                if !finished {
                    j += 1;
                    continue;
                }
                if retry {
                    if p.early > 5 {
                        return Err(invalid("Song ended immediately after voice reference"));
                    }
                    if p.repeats > 3 {
                        return Err(invalid("Repeated music token after three retries"));
                    }
                    p.run = 0;
                    active[j] = start(i, out, p.repeats + p.early)?;
                    continue;
                }
                if out.is_empty() {
                    return Err(invalid("Model emitted no music tokens"));
                }
                if out.len() > p.emitted {
                    report(i, out)?;
                }
                active.remove(j);
            }
            if !active.is_empty() {
                draft::Row::advance(g, &mut active)?;
            }
        }
        if let Some((mut meter, _)) = tracking {
            meter.update(Some((prefix, budget)), true);
        }
        Ok(codes)
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires cached Flash LM and Metal"]
fn music_benchmark() -> Result<()> {
    let g = Gpu::new()?;
    let cache = checkpoints::Cache::workspace(true)?;
    let files = cache.pinned_files(&releases::RELEASE, std::path::Path::new(releases::ID))?;
    let lm = Language::load(&g, &files, 4)?;
    let r = Request {
        caption: "Sparse brushed drums and soft piano".into(),
        abc: false,
        ..Default::default()
    };
    let plan = "<think>\nbpm: 86\ncaption: Sparse brushed drums and soft piano\nduration: 30\nkeyscale: G major\ntimesignature: 4\n</think>\n\n";
    let ids = lm.tok.encode(&(r.chat()? + plan))?;
    for _ in 0..5 {
        let mut state = State::new(&g, 2, 700)?;
        let t = std::time::Instant::now();
        let mut scores = lm.logits(&g, &mut state, &ids, Stage::Music)?;
        eprintln!("prefill {:?}", t.elapsed());
        let mut out = vec![];
        let t = std::time::Instant::now();
        for _ in 0..500 {
            let i = scores
                .iter()
                .enumerate()
                .skip(MUSIC - END)
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .unwrap()
                .0
                + END;
            out.push(i);
            scores = lm.logits(&g, &mut state, &[i], Stage::Music)?;
        }
        eprintln!("decode {:?} {:?}", t.elapsed(), &out[..5]);
        assert_eq!(state.pos, ids.len() + 500);
    }
    Ok(())
}

// The audio tokenizer is a separate depth-two BF16 Flash model. It sees the
// entire audio window before predicting one token per projected slot.
impl Language {
    pub fn audio(
        g: &Gpu,
        files: &PinnedFiles,
        offline: bool,
        z: &[f32],
        caption: &str,
        lyrics: &str,
    ) -> Result<Vec<usize>> {
        use native::tensor::{gemm_cpu, round_bf16};
        let assets = encoder::assets(&releases::TOKENIZER, offline)?;
        let proj = encoder::Network::load(&encoder::weights(
            &assets,
            "flash-audiotok-lm-projector.safetensors",
        )?)?;
        let lora = encoder::weights(&assets, "flash-audiotok-lm-lora.safetensors")?;
        let mut lm = Self::load(g, files, 16)?;
        for name in lora.names().filter_map(|s| s.strip_suffix("/A")) {
            let down = lora.tensor(&format!("{name}/A"))?;
            let up = lora.tensor(&format!("{name}/B"))?;
            let target = format!("layers.{}", name.replace('/', "."));
            lm.weights.adapters.insert(
                target,
                adapter::Pair {
                    down: g.bf(&down.values())?,
                    up: g.bf(&up.values())?,
                    rank: 64,
                },
            );
        }
        let mut head = String::from(
            "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n",
        );
        for (name, s) in [("Caption", caption.trim()), ("Lyric", lyrics.trim())] {
            if !s.is_empty() {
                head.push_str(&format!("# {name}\n{s}\n\n"));
            }
        }
        head.push_str("# Audio\n");
        let head = lm.tok.encode(&head)?;
        let tail = lm.tok.encode("<|im_end|>\n<|im_start|>assistant\n\n")?;
        let table = g.read(
            &lm.weights["embed_tokens.weight"],
            MUSIC * 2048,
            32768 * 2048,
            false,
        )?;
        let frames = z.len() / 128;
        let last = frames.saturating_sub(5000);
        let starts: Vec<_> = (0..last).step_by(4000).chain([last]).collect();
        let mut result = Vec::with_capacity(frames);
        let mut carried = Vec::<f32>::new();
        for (i, &start) in starts.iter().enumerate() {
            let count = (frames - start).min(5000);
            let done = starts.get(i + 1).map_or(count, |n| n - start);
            let rows = head.len() + count * 2 + tail.len();
            if rows > CONTEXT {
                return Err(invalid("Audio prompt exceeds Flash context"));
            }
            let mut projected = proj.project(&z[start * 128..(start + count) * 128]);
            let mut state = State::new(g, 2, rows)?;
            let mut consume = |b: gpu::Buf, m| -> Result<()> {
                let _ = lm.hidden(g, &mut state, b, m)?;
                g.wait()
            };
            for ids in head.chunks(512) {
                consume(lm.weights.embed(g, "embed_tokens", ids, 2048)?, ids.len())?;
            }
            for block in projected.chunks(512 * 2048) {
                consume(g.bf(block)?, block.len() / 2048)?;
            }
            consume(
                lm.weights.embed(g, "embed_tokens", &tail, 2048)?,
                tail.len(),
            )?;
            for (v, &slot) in projected.iter_mut().zip(proj["slot"].iter().cycle()) {
                *v = round_bf16(*v) + round_bf16(slot);
            }
            let mut next = Vec::with_capacity((count - done) * 32768);
            for (part, block) in projected.chunks(512 * 2048).enumerate() {
                let m = block.len() / 2048;
                let h = lm.hidden(g, &mut state, g.bf(block)?, m)?;
                let values = g.read(&h, 0, m * 2048, false)?;
                let mut votes = vec![0.; m * 32768];
                gemm_cpu(
                    &values, &table, &mut votes, m, 32768, 2048, true, 2048, 2048, 32768, 0.,
                );
                for (j, row) in votes.as_chunks_mut::<32768>().0.iter_mut().enumerate() {
                    let pos = part * 512 + j;
                    // Log-softmax only adds a common offset to each row.
                    let weight = (pos + 1).min(count - pos).min(400) as f32;
                    let old = carried.get(pos * 32768..(pos + 1) * 32768);
                    if old.is_some() || pos >= done {
                        for (k, v) in row.iter_mut().enumerate() {
                            *v = *v * weight + old.map_or(0., |s| s[k]);
                        }
                    }
                    if pos < done {
                        let best = row
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                            .unwrap()
                            .0;
                        result.push(best);
                    } else {
                        next.extend_from_slice(row);
                    }
                }
            }
            carried = next;
        }
        validate_tokens(&result)?;
        Ok(result)
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires cached Flash LM and Metal"]
fn rejected_tail_does_not_change_next_logits() -> Result<()> {
    let g = Gpu::new()?;
    let cache = checkpoints::Cache::workspace(true)?;
    let files = cache.pinned_files(&releases::RELEASE, std::path::Path::new(releases::ID))?;
    let lm = Language::load(&g, &files, 4)?;
    let prefix = lm.tok.encode("Piano over brushed drums")?;
    let run = |tail: usize, keep: usize| -> Result<Vec<f32>> {
        let mut state = State::allocate(&g, 2, 64, 3)?;
        lm.logits(&g, &mut state, &prefix, Stage::Music)?;
        let start = state.pos;
        state.verifying = true;
        let ids = [MUSIC, MUSIC + 1, MUSIC + tail, MUSIC + tail + 1];
        lm.logits(&g, &mut state, &ids, Stage::Music)?;
        state.commit_prefix(&g, start, keep)?;
        assert_eq!(state.pos, start + keep);
        lm.logits(&g, &mut state, &[MUSIC + 99], Stage::Music)
    };
    let a = run(2, 2)?;
    assert_eq!(a, run(700, 2)?);
    assert_ne!(a, run(700, 3)?);
    // With no rejection both update banks must give the same recurrent
    // state as committing every row immediately, including the anchor.
    let replay = |speculative: bool| -> Result<Vec<f32>> {
        let mut state = State::allocate(&g, 2, 64, 3)?;
        lm.logits(&g, &mut state, &prefix, Stage::Music)?;
        for i in 0..3 {
            let start = state.pos;
            state.verifying = speculative;
            let ids = [MUSIC + i, MUSIC + 1, MUSIC + 2, MUSIC + 3];
            lm.logits(&g, &mut state, &ids, Stage::Music)?;
            if speculative {
                state.commit_prefix(&g, start, 4)?;
            }
        }
        lm.logits(&g, &mut state, &[MUSIC + 99], Stage::Music)
    };
    assert_eq!(replay(true)?, replay(false)?);
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires cached Flash LM, optional drafter and Metal"]
fn sampled_benchmark() -> Result<()> {
    let g = Gpu::new()?;
    let cache = checkpoints::Cache::workspace(true)?;
    let files = cache.pinned_files(&releases::RELEASE, std::path::Path::new(releases::ID))?;
    let mut lm = Language::load(&g, &files, 4)?;
    let r = Request {
        caption: "Sparse brushed drums and soft piano".into(),
        abc: false,
        no_end: true,
        ..Default::default()
    };
    let plan = "<think>\nbpm: 86\ncaption: Sparse brushed drums and soft piano\nduration: 30\nkeyscale: G major\ntimesignature: 4\n</think>\n\n";
    let draft = std::env::var("ACE_DRAFT")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(0);
    lm.load_draft(
        &g,
        &files,
        draft.min(7),
        std::env::var("ACE_DRAFT_MUSIC")
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()?
            .unwrap_or(draft.min(4))
            .min(8),
    )?;
    for (stage, limit, tail) in [(Stage::Plan, 50, ""), (Stage::Music, 500, plan)] {
        let ids = lm.tok.encode(&(r.chat()? + tail))?;
        let runs = std::env::var("ACE_RUNS")
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()?
            .unwrap_or(5);
        for _ in 0..runs {
            let mut rng = Random::new(42);
            let t = std::time::Instant::now();
            let mut session = Generation::new(&g, &lm, &r, ids.len() + limit, stage)?;
            let mut out = Vec::new();
            let mut rounds = 0;
            for _ in 0..limit {
                let input = if out.is_empty() {
                    &ids[..]
                } else {
                    &out[out.len() - 1..]
                };
                let pos = session.cache.pos;
                let id = session.next(&g, input, &out, &mut rng)?;
                if session.cache.pos != pos {
                    rounds += 1;
                }
                out.push(id);
            }
            g.wait()?;
            eprintln!("sampled {limit} in {:?}, {rounds} rounds", t.elapsed());
            assert_eq!(session.cache.pos, ids.len() + limit - 1);
        }
    }
    Ok(())
}

#[test]
fn plan_corrections_keep_prior_fields() -> Result<()> {
    let mut r = Request {
        caption: "Piano".into(),
        duration: Some(6.),
        language: Some("en".into()),
        ..Default::default()
    };
    let plan =
        "<think>\nbpm: 90\ncaption: Piano\nduration: 30\nlanguage: fr\ntimesignature: 4\n</think>";
    let Plan::Continue(first) = finish_plan(&r, plan.into())? else {
        panic!()
    };
    assert_eq!(first, "<think>\nbpm: 90\ncaption: Piano\nduration: 6\n");
    let Plan::Continue(second) = finish_plan(&r, format!("{first}language: fr\n</think>"))? else {
        panic!()
    };
    assert_eq!(second, format!("{first}language: en\n"));
    let expected = format!("{second}timesignature: 4\n</think>");
    let Plan::Complete(done) = finish_plan(&r, expected.clone())? else {
        panic!()
    };
    assert_eq!(done, expected);
    r.plan = Some(plan.into());
    let Plan::Complete(edited) = finish_plan(&r, plan.into())? else {
        panic!()
    };
    assert_eq!(edited, expected);
    Ok(())
}

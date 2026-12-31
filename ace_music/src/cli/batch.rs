//! A local queue with one output directory per take. Keep only one decoded
//! waveform resident, even for queues much larger than the active batch.
use super::*;

#[derive(Default)]
pub(super) struct Queue {
    pub input: Option<String>,
    pub count: Option<usize>,
    pub concurrency: Option<usize>,
    pub stage: String,
    pub root: PathBuf,
    pub normalize: bool,
    pub format: String,
    pub hiss: f32,
    pub score_format: Option<ScoreFormat>,
}
impl Queue {
    pub fn validate(&self) -> Result<()> {
        if !matches!(
            self.stage.as_str(),
            "" | "generate" | "tokens" | "score" | "plan"
        ) {
            return Err(invalid("Choose --stage generate, tokens, score or plan"));
        }
        if self.count == Some(0) || !(1..=4).contains(&self.concurrency.unwrap_or(4)) {
            return Err(invalid("Expected positive count and concurrency 1–4"));
        }
        if self.stage == "plan" && self.score_format.is_some() {
            return Err(invalid("Choose a stage that produces a score"));
        }
        Ok(())
    }
    pub fn run(&self, model: &mut Model, base: &Request, quiet: bool) -> Result<()> {
        let mut requests = if let Some(text) = &self.input {
            base.batch_json(text)?
        } else {
            let n = self.count.unwrap();
            let mut jobs = Vec::new();
            jobs.try_reserve(n)?;
            for i in 0..n {
                jobs.push(Request {
                    seed: base.seed.wrapping_add(i as u64),
                    ..base.clone()
                });
            }
            jobs
        };
        if self.stage == "score" || self.score_format.is_some() {
            for r in &mut requests {
                r.abc = true;
            }
        }
        let width = self.concurrency.unwrap_or(4);
        if !quiet {
            eprintln!("ACE Music • {} songs • concurrency {width}", requests.len());
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let dirs: Vec<_> = requests
            .iter()
            .enumerate()
            .map(|(i, r)| self.root.join(format!("ace-{now}-{i:04}-{}", r.seed)))
            .collect();
        let start = Instant::now();
        let logs: Vec<_> = dirs
            .iter()
            .map(|path| record::Record::new(path, start))
            .collect();
        let mut reported = vec![None; requests.len()];
        let compositions = match self.stage.as_str() {
            "plan" => {
                for (i, plan) in model.plan_batch(&requests, width)?.into_iter().enumerate() {
                    write(&dirs[i].join("plan.txt"), plan.as_bytes())?;
                    write(&dirs[i].join("caption.txt"), requests[i].caption.as_bytes())?;
                    write(&dirs[i].join("lyrics.txt"), requests[i].lyrics.as_bytes())?;
                    println!(
                        "{}",
                        json::stringify(&json::object([
                            ("index", i.into()),
                            ("session", dirs[i].display().to_string().into()),
                            ("plan", plan.into()),
                            ("seed", requests[i].seed.into())
                        ]))
                    );
                }
                return Ok(());
            }
            "score" => model.score_batch(&requests, width)?,
            _ => model.compose_batch_with_progress(&requests, width, |i, plan, score, ids| {
                if reported[i].is_none_or(|last| ids.len() >= last + 125) {
                    save_prefix(
                        &dirs[i].join("checkpoint.json"),
                        &requests[i],
                        plan,
                        score,
                        ids,
                    )?;
                    logs[i].progress(plan, score, ids.len())?;
                    reported[i] = Some(ids.len());
                }
                Ok(())
            })?,
        };
        let compose_seconds = start.elapsed().as_secs_f64();
        for (i, c) in compositions.into_iter().enumerate() {
            let r = &requests[i];
            let dir = &dirs[i];
            let count = c.tokens.len();
            write(&dir.join("caption.txt"), r.caption.as_bytes())?;
            write(&dir.join("lyrics.txt"), r.lyrics.as_bytes())?;
            write(&dir.join("plan.txt"), c.plan.as_bytes())?;
            if let Some(v) = &r.voice {
                write(&dir.join("voice.txt"), v.lyrics.as_bytes())?;
            }
            if let Some(abc) = &c.score {
                write(&dir.join("score.abc"), abc.as_bytes())?;
                if let Some(fmt) = self.score_format {
                    let name = match fmt {
                        ScoreFormat::Midi => "score.mid",
                        ScoreFormat::MusicXml => "score.musicxml",
                        ScoreFormat::Abc => "score.abc",
                    };
                    local::write_score(abc, Some(&dir.join(name)), Some(fmt))?;
                }
            }
            if count > 0 {
                write(
                    &dir.join("tokens.json"),
                    json::stringify(&json::ids(&c.tokens)).as_bytes(),
                )?;
                save_prefix(
                    &dir.join("checkpoint.json"),
                    r,
                    &c.plan,
                    c.score.as_deref(),
                    &c.tokens,
                )?;
            }
            let mut frames = 0;
            let mut gain = Value::Null;
            let mut output = Value::Null;
            if matches!(self.stage.as_str(), "" | "generate") {
                if !quiet {
                    eprintln!(
                        "Rendering song {}/{} • seed {}",
                        i + 1,
                        requests.len(),
                        r.seed
                    );
                }
                let song = model.render_composition(r, c)?;
                logs[i].finish(&song.audio.data, count)?;
                let path = dir.join(format!("music.{}", self.format));
                let audio = if self.hiss > 0. {
                    model.filter(&song.audio, self.hiss)?
                } else {
                    song.audio
                };
                frames = audio.rows;
                gain = f64::from(save_audio_with_gain(&path, &audio, self.normalize)?).into();
                write(&dir.join("latent.f32"), unsafe {
                    song.latent.align_to::<u8>().1
                })?;
                if !quiet {
                    eprintln!("Wrote {}", path.display());
                }
                output = path.display().to_string().into();
            }
            let info = json::object([
                ("index", i.into()),
                ("session", dir.display().to_string().into()),
                ("seed", r.seed.into()),
                ("output", output),
                ("music_tokens", count.into()),
                ("samples", frames.into()),
                ("wav_gain", gain),
                ("compose_seconds", compose_seconds.into()),
                ("elapsed", start.elapsed().as_secs_f64().into()),
            ]);
            println!("{}", json::stringify(&info));
        }
        Ok(())
    }
}

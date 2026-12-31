//! Append-only progress and pre-mastering PCM for a local generation.
use super::*;
use std::{cell::Cell, io::Write};

pub(super) struct Record {
    dir: PathBuf,
    start: Instant,
    seq: Cell<usize>,
    frames: Cell<usize>,
}

impl Record {
    pub fn new(dir: &Path, start: Instant) -> Self {
        Self {
            dir: dir.into(),
            start,
            seq: Cell::new(0),
            frames: Cell::new(0),
        }
    }
    fn event(&self, event: &str, fields: &[(&str, Value)]) -> Result<()> {
        fs::create_dir_all(&self.dir)?;
        let seq = self.seq.get() + 1;
        let mut data = json::object([
            (
                "id",
                self.dir
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned()
                    .into(),
            ),
            ("event", event.into()),
            ("seq", seq.into()),
            ("elapsed", self.start.elapsed().as_secs_f64().into()),
        ]);
        if let Value::Object(map) = &mut data {
            for (k, v) in fields {
                map.insert((*k).into(), v.clone());
            }
        }
        let mut file = fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(self.dir.join("events.jsonl"))?;
        writeln!(file, "{}", json::stringify(&data))?;
        self.seq.set(seq);
        Ok(())
    }
    pub fn progress(&self, plan: &str, abc: Option<&str>, count: usize) -> Result<()> {
        if self.seq.get() == 0 {
            self.event("plan", &[("text", plan.into())])?;
            if let Some(score) = abc {
                self.event("abc_final", &[("text", score.into())])?;
            }
        }
        self.event(
            "lm_progress",
            &[("stage", "music".into()), ("tokens", count.into())],
        )
    }
    pub fn append(&self, pcm: &[f32]) -> Result<()> {
        if pcm.is_empty() {
            return Ok(());
        }
        fs::create_dir_all(&self.dir)?;
        let mut file = fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(self.dir.join("audio.f32"))?;
        // Apple silicon uses little-endian IEEE 754 samples.
        file.write_all(unsafe { pcm.align_to::<u8>().1 })?;
        let start = self.frames.get();
        let frames = pcm.len() / 2;
        self.frames.set(start + frames);
        self.event(
            if start == 0 { "first_pcm" } else { "pcm" },
            &[("start", start.into()), ("samples", frames.into())],
        )
    }
    pub fn finish(&self, pcm: &[f32], tokens: usize) -> Result<()> {
        if self.frames.get() == 0 {
            self.append(pcm)?;
        }
        if self.frames.get() * 2 != pcm.len() {
            return Err(invalid("Session audio length mismatch"));
        }
        self.event(
            "complete",
            &[
                ("samples", self.frames.get().into()),
                ("music_tokens", tokens.into()),
            ],
        )
    }
}

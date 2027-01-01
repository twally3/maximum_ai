//! Editable continuous dialogue. Only the requested turn is sampled again.
use super::*;
use json::{Value, object};
use std::path::Path;

const SAMPLES: usize = 1920;

/// Turn numbers used by the editor start at one. Omitted values are inherited.
#[derive(Clone, Debug)]
pub struct TurnEdit {
    pub turn: usize,
    pub text: Option<String>,
    pub instruction: Option<String>,
    pub cfg_scale: Option<f32>,
    pub seed: Option<u64>,
    /// An empty name removes guidance, including any negative guide.
    pub performance: Option<String>,
    /// An empty name removes just the contrasting example.
    pub negative_performance: Option<String>,
}
impl TurnEdit {
    pub fn new(turn: usize) -> Self {
        Self {
            turn,
            text: None,
            instruction: None,
            cfg_scale: None,
            seed: None,
            performance: None,
            negative_performance: None,
        }
    }
    pub fn with_text(mut self, text: impl Into<String>) -> Self {
        self.text = Some(text.into());
        self
    }
    pub fn with_instruction(mut self, instruction: impl Into<String>) -> Self {
        self.instruction = Some(instruction.into());
        self
    }
    pub fn with_cfg_scale(mut self, scale: f32) -> Self {
        self.cfg_scale = Some(scale);
        self
    }
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }
    pub fn with_performance(mut self, name: impl Into<String>) -> Self {
        self.performance = Some(name.into());
        self
    }
    pub fn with_negative_performance(mut self, name: impl Into<String>) -> Self {
        self.negative_performance = Some(name.into());
        self
    }

    fn apply(&self, t: &mut Turn) {
        if let Some(text) = &self.text {
            t.text = text.clone();
        }
        if let Some(instruction) = &self.instruction {
            t.instruction = instruction.clone();
        }
        if let Some(scale) = self.cfg_scale {
            t.cfg_scale = Some(scale);
        }
        if let Some(name) = &self.performance {
            t.performance = (!name.is_empty()).then(|| name.clone());
            if name.is_empty() {
                t.negative_performance = None;
            }
        }
        if let Some(name) = &self.negative_performance {
            t.negative_performance = (!name.is_empty()).then(|| name.clone());
        }
    }
}

#[derive(Clone, Debug)]
pub struct DialogueSession {
    dialogue: Dialogue,
    generation: Generation,
    // A new take changes only its own seed.
    seeds: Vec<u64>,
    pub(super) codes: AudioCodes,
    pub(super) ends: Vec<usize>,
    audio: Audio,
    source_wav: Option<PathBuf>,
}

fn check_audio(audio: &Audio, ends: &[usize], turns: usize, limit: usize) -> Result<()> {
    if ends.len() != turns
        || ends.is_empty()
        || ends[0] == 0
        || ends.windows(2).any(|w| w[0] >= w[1])
        || ends[turns - 1] > limit
        || audio.samples.len() != ends[turns - 1] * SAMPLES
        || audio.sample_rate != RATE
        || audio.samples.iter().any(|x| !x.is_finite())
    {
        return Err(invalid(
            "expected one increasing exclusive frame end per turn and exactly 1920 mono 24 kHz samples per frame within the dialogue budget",
        ));
    }
    Ok(())
}
impl DialogueSession {
    pub(super) fn into_audio(self) -> (Audio, Vec<usize>) {
        (self.audio, self.ends)
    }
    /// Sampling seed for this one-based turn, including any override from a previous edit.
    pub fn turn_seed(&self, turn: usize) -> Result<u64> {
        self.bounds(turn)?;
        Ok(self.seeds[turn - 1])
    }
    pub fn dialogue(&self) -> &Dialogue {
        &self.dialogue
    }
    pub fn generation(&self) -> &Generation {
        &self.generation
    }
    /// WAV backing a loaded session. New and edited takes have no associated file.
    pub fn source_wav(&self) -> Option<&Path> {
        self.source_wav.as_deref()
    }
    pub fn audio(&self) -> &Audio {
        &self.audio
    }
    pub fn codes(&self) -> &AudioCodes {
        &self.codes
    }
    pub fn turn_ends(&self) -> &[usize] {
        &self.ends
    }
    fn bounds(&self, turn: usize) -> Result<(usize, usize)> {
        if turn == 0 || turn > self.ends.len() {
            return Err(invalid(format!("expected turn 1..={}", self.ends.len())));
        }
        Ok((
            if turn == 1 { 0 } else { self.ends[turn - 2] },
            self.ends[turn - 1],
        ))
    }
    pub fn turn_audio(&self, turn: usize) -> Result<Audio> {
        let (a, b) = self.bounds(turn)?;
        Audio::new(self.audio.samples[a * SAMPLES..b * SAMPLES].to_vec(), RATE)
    }
    fn validate(&self) -> Result<()> {
        self.dialogue.validate(&self.generation)?;
        for r in self
            .dialogue
            .references()
            .map(|(_, r)| r)
            .chain(self.dialogue.performances.values())
        {
            r.validate()?;
        }
        check_audio(
            &self.audio,
            &self.ends,
            self.dialogue.turns.len(),
            self.generation.max_new_tokens,
        )?;
        if self.seeds.len() != self.ends.len()
            || self.codes.frames != self.ends[self.ends.len() - 1]
            || self.codes.quantizers != 16
            || self.codes.data.len() != self.codes.frames * 16
            || self.codes.data.iter().any(|&id| id >= 2048)
        {
            return Err(invalid("invalid session seeds or audio codes"));
        }
        Ok(())
    }

    /// Write a JSON session and a sibling PCM16 file (take.session.json -> take.session.wav).
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        self.save_with_wav(path.as_ref(), path.as_ref().with_extension("wav"))
    }

    /// Write the full WAV and record its location and SHA-256 in the JSON.
    pub fn save_with_wav(&self, path: impl AsRef<Path>, wav: impl AsRef<Path>) -> Result<()> {
        let (path, wav) = (path.as_ref(), wav.as_ref());
        self.validate()?;
        let resolve = |file: &Path| -> Result<PathBuf> {
            let parent = file
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            std::fs::create_dir_all(parent)?;
            if file.exists() {
                return Ok(file.canonicalize()?);
            }
            Ok(parent.canonicalize()?.join(
                file.file_name()
                    .ok_or_else(|| invalid("expected output filename"))?,
            ))
        };
        let metadata = resolve(path)?;
        let full = resolve(wav)?;
        if metadata == full {
            return Err(invalid("session and WAV paths must be distinct"));
        }
        let parent = metadata
            .parent()
            .ok_or_else(|| invalid("expected session filename"))?;
        let audio_path = full
            .strip_prefix(parent)
            .unwrap_or(&full)
            .to_str()
            .ok_or_else(|| invalid("expected UTF-8 WAV path"))?;
        self.audio.write_wav(wav)?;
        let meta = object([
            ("version", 1usize.into()),
            ("revision", releases::BREEZE.revision.into()),
            ("dialogue", dialogue_json(&self.dialogue)),
            ("generation", settings_json(&self.generation)),
            (
                "turn_seeds",
                Value::Array(self.seeds.iter().copied().map(Value::from).collect()),
            ),
            ("ends", json::ids(&self.ends)),
            ("audio_codes", codes_json(&self.codes)),
            ("wav", audio_path.into()),
            ("wav_sha256", checkpoints::sha256_file(wav)?.into()),
        ]);
        let digest = checkpoints::sha256_reader(json::stringify(&meta).as_bytes())?;
        json::write(
            path,
            &object([("session", meta), ("sha256", digest.into())]),
        )
    }

    /// Load an editable take without the original reference files or model.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let root = json::read(path)?;
        let v = root.get("session")?;
        if v.get("version")?.usize()? != 1
            || v.get("revision")?.string()? != releases::BREEZE.revision
        {
            return Err(invalid("unsupported session version or checkpoint"));
        }
        if checkpoints::sha256_reader(json::stringify(v).as_bytes())?
            != root.get("sha256")?.string()?
        {
            return Err(invalid("session checksum mismatch"));
        }
        let wav = path
            .parent()
            .unwrap_or(Path::new("."))
            .join(v.get("wav")?.string()?);
        if checkpoints::sha256_file(&wav)? != v.get("wav_sha256")?.string()? {
            return Err(invalid(format!(
                "session WAV checksum mismatch: {}",
                wav.display()
            )));
        }
        let session = Self {
            dialogue: Dialogue::parse_with(v.get("dialogue")?, |r| {
                Ok(Reference {
                    transcript: r.get("transcript")?.string()?.into(),
                    codes: AudioCodes::from_json(r.get("audio_codes")?)?,
                })
            })?,
            generation: read_settings(v.get("generation")?)?,
            seeds: v
                .get("turn_seeds")?
                .array()?
                .iter()
                .map(Value::u64)
                .collect::<Result<_>>()?,
            codes: AudioCodes::from_json(v.get("audio_codes")?)?,
            ends: v
                .get("ends")?
                .array()?
                .iter()
                .map(Value::usize)
                .collect::<Result<_>>()?,
            audio: Audio::read(&wav)?,
            source_wav: Some(wav),
        };
        session.validate()?;
        Ok(session)
    }
}

impl Breeze {
    pub fn generate_dialogue_session(
        &self,
        d: &Dialogue,
        g: &Generation,
    ) -> Result<DialogueSession> {
        let mut data = vec![];
        let ends = self.generate_dialogue(d, g, |_, frame| {
            data.extend_from_slice(frame);
            Ok(())
        })?;
        let codes = AudioCodes::new(data.len() / 16, 16, data)?;
        let audio = self.codec.decode(&codes)?;
        Ok(DialogueSession {
            dialogue: d.clone(),
            generation: g.clone(),
            seeds: vec![g.seed; ends.len()],
            codes,
            ends,
            audio,
            source_wav: None,
        })
    }

    /// Import an existing recording using known exclusive turn ends in codec frames.
    /// The encoder approximates the original tokens. Keep the unmodified PCM for splicing.
    pub fn import_dialogue_session(
        &self,
        d: &Dialogue,
        g: &Generation,
        audio: Audio,
        ends: &[usize],
    ) -> Result<DialogueSession> {
        d.validate(g)?;
        check_audio(&audio, ends, d.turns.len(), g.max_new_tokens)?;
        let capacity = self.dialogue_prompts(d, g)?.1;
        if ends[ends.len() - 1] > capacity {
            return Err(invalid("import exceeds 2048-position context"));
        }
        let codes = self.codec.encode(&audio)?;
        let session = DialogueSession {
            dialogue: d.clone(),
            generation: g.clone(),
            seeds: vec![g.seed; ends.len()],
            codes,
            ends: ends.to_vec(),
            audio,
            source_wav: None,
        };
        session.validate()?;
        Ok(session)
    }

    /// Sample one replacement in the context of previous turns. The following
    /// turns move in time but never enter the conditioning context.
    pub fn regenerate_turn(
        &self,
        original: &DialogueSession,
        edit: &TurnEdit,
    ) -> Result<DialogueSession> {
        let (start, stop) = original.bounds(edit.turn)?;
        let index = edit.turn - 1;
        let mut result = original.clone();
        result.source_wav = None;
        edit.apply(&mut result.dialogue.turns[index]);
        if let Some(seed) = edit.seed {
            result.seeds[index] = seed;
        }
        let mut settings = result.generation.clone();
        settings.seed = result.seeds[index];
        let mut replacement = Vec::new();
        let ends = self.run_dialogue(
            &result.dialogue,
            &settings,
            Some((original, index)),
            |_, f| {
                replacement.extend_from_slice(f);
                Ok(())
            },
        )?;
        let end = ends[index];
        result.codes.data.splice(start * 16..stop * 16, replacement);
        result.codes.frames = result.codes.data.len() / 16;
        for offset in &mut result.ends[index..] {
            *offset = *offset - stop + end;
        }
        let decoded = self.codec.decode(&result.codes.slice(0, end))?;
        result.audio.samples.splice(
            start * SAMPLES..stop * SAMPLES,
            decoded.samples.into_iter().skip(start * SAMPLES),
        );
        result.validate()?;
        Ok(result)
    }
}

fn codes_json(codes: &AudioCodes) -> Value {
    Value::Array(
        codes
            .data
            .as_chunks::<16>()
            .0
            .iter()
            .map(|row| json::ids(row))
            .collect(),
    )
}
fn reference_json(r: &Reference) -> Value {
    object([
        ("transcript", r.transcript.as_str().into()),
        ("audio_codes", codes_json(&r.codes)),
    ])
}
fn dialogue_json(d: &Dialogue) -> Value {
    let speakers = object(d.speakers.iter().map(|(id, first)| {
        let clips =
            std::iter::once(first).chain(d.additional_references.get(id).into_iter().flatten());
        (
            id,
            object([(
                "references",
                Value::Array(clips.map(reference_json).collect()),
            )]),
        )
    }));
    let performances = object(
        d.performances
            .iter()
            .map(|(name, r)| (name, reference_json(r))),
    );
    let turns = d
        .turns
        .iter()
        .map(|t| {
            let mut fields = vec![
                ("speaker", t.speaker.as_str().into()),
                ("text", t.text.as_str().into()),
                ("instruction", t.instruction.as_str().into()),
            ];
            if let Some(cfg) = t.cfg_scale {
                fields.push(("cfg_scale", f64::from(cfg).into()));
            }
            if let Some(name) = &t.performance {
                fields.push(("performance", name.as_str().into()));
            }
            if let Some(name) = &t.negative_performance {
                fields.push(("negative_performance", name.as_str().into()));
            }
            object(fields)
        })
        .collect();
    object([
        ("speakers", speakers),
        ("performances", performances),
        ("turns", Value::Array(turns)),
    ])
}
fn settings_json(g: &Generation) -> Value {
    let sampling = |s: &Sampling| {
        object([
            ("do_sample", s.do_sample.into()),
            ("top_k", s.top_k.into()),
            ("top_p", f64::from(s.top_p).into()),
            ("temperature", f64::from(s.temperature).into()),
            ("repetition_penalty", f64::from(s.repetition_penalty).into()),
        ])
    };
    object([
        ("seed", g.seed.into()),
        ("max_new_tokens", g.max_new_tokens.into()),
        ("cfg_scale", f64::from(g.cfg_scale).into()),
        ("backbone", sampling(&g.backbone)),
        ("depth", sampling(&g.depth)),
    ])
}
fn read_settings(v: &Value) -> Result<Generation> {
    let sampling = |s: &Value| -> Result<Sampling> {
        Ok(Sampling {
            do_sample: s.get("do_sample")?.boolean()?,
            top_k: s.get("top_k")?.usize()?,
            top_p: s.get("top_p")?.f64()? as f32,
            temperature: s.get("temperature")?.f64()? as f32,
            repetition_penalty: s.get("repetition_penalty")?.f64()? as f32,
        })
    };
    Ok(Generation {
        seed: v.get("seed")?.u64()?,
        max_new_tokens: v.get("max_new_tokens")?.usize()?,
        cfg_scale: v.get("cfg_scale")?.f64()? as f32,
        backbone: sampling(v.get("backbone")?)?,
        depth: sampling(v.get("depth")?)?,
        dual_cfg: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Result<DialogueSession> {
        let reference = Reference {
            transcript: "Hello.".into(),
            codes: AudioCodes::new(1, 16, vec![9; 16])?,
        };
        let d = Dialogue {
            speakers: [("S0".into(), reference.clone())].into(),
            additional_references: [("S0".into(), vec![reference.clone()])].into(),
            performances: [
                ("fast".into(), reference.clone()),
                ("slow".into(), reference),
            ]
            .into(),
            turns: vec![
                Turn {
                    speaker: "S0".into(),
                    text: "Yes!".into(),
                    cfg_scale: Some(2.),
                    performance: Some("fast".into()),
                    negative_performance: Some("slow".into()),
                    ..Default::default()
                },
                Turn {
                    speaker: "S0".into(),
                    text: "Goodbye.".into(),
                    ..Default::default()
                },
            ],
        };
        let mut g = Generation {
            seed: u64::MAX,
            ..Default::default()
        };
        g.depth.do_sample = false;
        g.backbone.top_p = 0.8;
        Ok(DialogueSession {
            dialogue: d,
            generation: g,
            seeds: vec![u64::MAX, 7],
            ends: vec![2, 3],
            codes: AudioCodes::new(3, 16, vec![13; 48])?,
            source_wav: None,
            audio: Audio::new(
                (0..3 * SAMPLES)
                    .map(|i| if i < 2 * SAMPLES { 0.5 } else { -0.25 })
                    .collect(),
                RATE,
            )?,
        })
    }

    #[test]
    fn session_roundtrip_and_integrity() -> Result<()> {
        let session = fixture()?;
        let dir = std::env::temp_dir().join(format!(
            "breeze-session-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        let path = dir.join("sample.session.json");
        let wav = path.with_extension("wav");
        session.save(&path)?;
        let restored = DialogueSession::load(&path)?;
        assert_eq!(restored.seeds, session.seeds);
        assert_eq!(restored.codes.data, session.codes.data);
        assert_eq!(restored.turn_ends(), [2, 3]);
        assert_eq!(restored.audio.samples, session.audio.samples);
        assert_eq!(restored.turn_audio(2)?.samples, vec![-0.25; SAMPLES]);
        assert_eq!(
            settings_json(&restored.generation),
            settings_json(&session.generation)
        );
        assert_eq!(
            dialogue_json(&restored.dialogue),
            dialogue_json(&session.dialogue)
        );
        let original = std::fs::read_to_string(&path)?;
        std::fs::write(&path, original.replace("Goodbye.", "Welcome."))?;
        assert!(
            DialogueSession::load(&path)
                .unwrap_err()
                .to_string()
                .contains("checksum")
        );
        std::fs::write(&path, original)?;
        std::fs::write(&wav, b"bad audio")?;
        assert!(
            DialogueSession::load(&path)
                .unwrap_err()
                .to_string()
                .contains("checksum")
        );
        std::fs::remove_file(wav)?;
        std::fs::remove_file(path)?;
        std::fs::remove_dir(dir)?;
        Ok(())
    }
    #[test]
    fn rejects_bad_sessions_and_ambiguous_turns() -> Result<()> {
        let mut s = fixture()?;
        for ends in [
            vec![],
            vec![3],
            vec![0, 3],
            vec![2, 2],
            vec![3, 2],
            vec![1, 4],
            vec![1, usize::MAX],
        ] {
            assert!(check_audio(s.audio(), &ends, 2, MAX_FRAMES).is_err());
        }
        assert!(s.turn_audio(0).is_err());
        assert!(s.turn_audio(3).is_err());
        s.codes.data[0] = 2048;
        assert!(s.validate().is_err());
        s.codes.data[0] = 1;
        s.seeds.pop();
        assert!(s.validate().is_err());
        Ok(())
    }
    #[test]
    fn partial_edits_inherit_or_clear_fields() -> Result<()> {
        let mut s = fixture()?;
        let t = &mut s.dialogue.turns[0];
        TurnEdit::new(1).with_text("New.").apply(t);
        assert_eq!(t.cfg_scale, Some(2.));
        assert_eq!(t.performance.as_deref(), Some("fast"));
        assert_eq!(t.negative_performance.as_deref(), Some("slow"));
        TurnEdit::new(1)
            .with_performance("")
            .with_instruction("Softly.")
            .apply(t);
        assert!(t.performance.is_none() && t.negative_performance.is_none());
        assert_eq!(t.text, "New.");
        s.validate()
    }
}

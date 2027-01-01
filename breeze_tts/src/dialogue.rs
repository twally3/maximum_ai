//! Scripted, continuous dialogue with a shared set of reference voices.
use super::*;
use std::{collections::BTreeMap, path::Path};

#[derive(Debug, Clone, Default)]
pub struct Turn {
    /// A key in the dialogue's speaker map, S0 through S9.
    pub speaker: String,
    pub text: String,
    pub instruction: String,
    /// Overrides Generation::cfg_scale for this turn only.
    pub cfg_scale: Option<f32>,
    pub performance: Option<String>,
    pub negative_performance: Option<String>,
}

/// Speakers are prefixed once in speaker ID order, regardless of JSON key order.
#[derive(Debug, Clone)]
pub struct Dialogue<R = Reference> {
    pub speakers: BTreeMap<String, R>,
    pub additional_references: BTreeMap<String, Vec<R>>,
    pub performances: BTreeMap<String, R>,
    pub turns: Vec<Turn>,
}

#[derive(Debug, Clone)]
pub struct VoiceFile {
    pub audio: PathBuf,
    pub transcript: String,
}

/// A script before its audio files have been encoded.
pub type DialogueScript = Dialogue<VoiceFile>;

fn fields(value: &json::Value, allowed: &[&str]) -> Result<()> {
    for key in value.object()?.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(invalid(format!("unknown dialogue field {key:?}")));
        }
    }
    Ok(())
}

impl<R> Default for Dialogue<R> {
    fn default() -> Self {
        Self {
            speakers: BTreeMap::new(),
            additional_references: BTreeMap::new(),
            performances: BTreeMap::new(),
            turns: vec![],
        }
    }
}

impl VoiceFile {
    fn parse(voice: &json::Value, base: &Path) -> Result<Self> {
        fields(voice, &["ref_audio", "ref_text", "ref_text_file"])?;
        let audio = voice.get("ref_audio")?.string()?;
        let transcript = match (voice.optional("ref_text"), voice.optional("ref_text_file")) {
            (Some(text), None) => text.string()?.to_owned(),
            (None, Some(file)) => {
                let path = base.join(file.string()?);
                std::fs::read_to_string(&path)
                    .map_err(|e| invalid(format!("transcript {}: {e}", path.display())))?
            }
            _ => return Err(invalid("expected exactly one of ref_text or ref_text_file")),
        };
        if audio.trim().is_empty() || transcript.trim().is_empty() {
            return Err(invalid("expected audio and a transcript"));
        }
        Ok(Self {
            audio: base.join(audio),
            transcript,
        })
    }

    pub fn prepare(&self, model: &Breeze) -> Result<Reference> {
        Audio::read(&self.audio)
            .and_then(|a| model.reference(&a, &self.transcript))
            .map_err(|e| invalid(format!("audio {}: {e}", self.audio.display())))
    }
}

impl DialogueScript {
    /// Read JSON and resolve audio and transcript paths relative to the script.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::parse(&json::read(path)?, path.parent().unwrap_or(Path::new(".")))
    }
    fn parse(root: &json::Value, base: &Path) -> Result<Self> {
        Self::parse_with(root, |v| VoiceFile::parse(v, base))
    }
    /// Encode each voice and named guide once, including guides saved for later edits.
    pub fn prepare(self, model: &Breeze) -> Result<Dialogue> {
        let mut d = Dialogue {
            turns: self.turns,
            ..Default::default()
        };
        for (id, voice) in self.speakers {
            d.speakers.insert(id, voice.prepare(model)?);
        }
        for (id, clips) in self.additional_references {
            d.additional_references.insert(
                id,
                clips
                    .iter()
                    .map(|v| v.prepare(model))
                    .collect::<Result<_>>()?,
            );
        }
        for (name, voice) in self.performances {
            d.performances.insert(name, voice.prepare(model)?);
        }
        Ok(d)
    }
}

impl<R> Dialogue<R> {
    // Scripts contain file paths. Saved sessions use the same schema with encoded references.
    pub(crate) fn parse_with(
        root: &json::Value,
        read: impl Fn(&json::Value) -> Result<R>,
    ) -> Result<Self> {
        fields(root, &["speakers", "turns", "performances"])?;
        let mut d = Self::default();
        for (id, voice) in root.get("speakers")?.object()? {
            let clips = if let Some(list) = voice.optional("references") {
                fields(voice, &["references"])?;
                list.array()?
            } else {
                std::slice::from_ref(voice)
            };
            let (first, rest) = clips
                .split_first()
                .ok_or_else(|| invalid(format!("speaker {id} has no references")))?;
            let parse = |v| read(v).map_err(|e| invalid(format!("speaker {id}: {e}")));
            d.speakers.insert(id.clone(), parse(first)?);
            if !rest.is_empty() {
                d.additional_references
                    .insert(id.clone(), rest.iter().map(parse).collect::<Result<_>>()?);
            }
        }
        if let Some(guides) = root.optional("performances") {
            for (name, voice) in guides.object()? {
                d.performances.insert(
                    name.clone(),
                    read(voice).map_err(|e| invalid(format!("performance {name}: {e}")))?,
                );
            }
        }
        for item in root.get("turns")?.array()? {
            fields(
                item,
                &[
                    "speaker",
                    "text",
                    "instruction",
                    "cfg_scale",
                    "performance",
                    "negative_performance",
                ],
            )?;
            let name = |key| {
                item.optional(key)
                    .map(|v| v.string().map(String::from))
                    .transpose()
            };
            d.turns.push(Turn {
                speaker: item.get("speaker")?.string()?.into(),
                text: item.get("text")?.string()?.into(),
                instruction: item.text_or("instruction", "")?.into(),
                cfg_scale: item
                    .optional("cfg_scale")
                    .map(|v| v.f64().map(|x| x as f32))
                    .transpose()?,
                performance: name("performance")?,
                negative_performance: name("negative_performance")?,
            });
        }
        Ok(d)
    }

    pub fn references(&self) -> impl Iterator<Item = (&str, &R)> {
        self.speakers.iter().flat_map(|(id, first)| {
            std::iter::once(first)
                .chain(self.additional_references.get(id).into_iter().flatten())
                .map(move |r| (id.as_str(), r))
        })
    }
    pub(crate) fn guide_speaker(&self) -> Option<String> {
        (0..10)
            .map(|i| format!("S{i}"))
            .find(|id| !self.speakers.contains_key(id))
    }
    /// Check speaker routing, turn settings and sampling before inference.
    pub fn validate(&self, g: &Generation) -> Result<()> {
        if self.speakers.is_empty()
            || self
                .speakers
                .keys()
                .any(|id| !matches!(id.as_bytes(), [b'S', b'0'..=b'9']))
        {
            return Err(invalid("expected dialogue speakers named S0 through S9"));
        }
        if self
            .additional_references
            .keys()
            .any(|k| !self.speakers.contains_key(k))
        {
            return Err(invalid("additional references for unknown speaker"));
        }
        if self.performances.keys().any(|k| k.trim().is_empty()) {
            return Err(invalid("empty performance name"));
        }
        if self.turns.is_empty() || self.turns.len() > g.max_new_tokens {
            return Err(invalid(
                "dialogue needs at least one turn and one available frame per turn",
            ));
        }
        if g.dual_cfg.is_some() {
            return Err(invalid("dialogue does not support dual guidance"));
        }
        if !g.cfg_scale.is_finite() || g.cfg_scale <= 0. {
            return Err(invalid("expected positive dialogue cfg_scale"));
        }
        let mut settings = g.clone();
        for (i, turn) in self.turns.iter().enumerate() {
            if !self.speakers.contains_key(&turn.speaker) {
                return Err(invalid(format!(
                    "turn {}: unknown speaker {:?}",
                    i + 1,
                    turn.speaker
                )));
            }
            if turn.negative_performance.is_some() && turn.performance.is_none() {
                return Err(invalid(format!(
                    "turn {}: negative_performance requires performance",
                    i + 1
                )));
            }
            if turn.performance.is_some() && self.guide_speaker().is_none() {
                return Err(invalid("a performance requires one unused speaker ID"));
            }
            for name in turn.performance.iter().chain(&turn.negative_performance) {
                if !self.performances.contains_key(name) {
                    return Err(invalid(format!(
                        "turn {}: unknown performance {name:?}",
                        i + 1
                    )));
                }
            }
            settings.cfg_scale = turn.cfg_scale.unwrap_or(g.cfg_scale);
            if settings.cfg_scale == 0. {
                return Err(invalid(format!(
                    "turn {}: expected positive cfg_scale",
                    i + 1
                )));
            }
            settings
                .validate_for(
                    &turn.text,
                    &turn.instruction,
                    true,
                    turn.negative_performance.is_some(),
                )
                .map_err(|e| invalid(format!("turn {}: {e}", i + 1)))?;
        }
        Ok(())
    }
}

impl Breeze {
    /// Decode the complete conversation as a single waveform. Turn ends are
    /// exclusive frame offsets from the beginning of the audio (80 ms/frame).
    pub fn synthesize_dialogue(
        &self,
        dialogue: &Dialogue,
        g: &Generation,
    ) -> Result<(Audio, Vec<usize>)> {
        Ok(self.generate_dialogue_session(dialogue, g)?.into_audio())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> Result<DialogueScript> {
        DialogueScript::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/dialogue.json"))
    }

    #[test]
    fn named_performances_and_reference_order() -> Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/performance.json");
        let mut d = DialogueScript::read(path)?;
        let g = Generation::default();
        d.validate(&g)?;
        assert_eq!(d.guide_speaker().as_deref(), Some("S2"));
        assert_eq!(
            d.references()
                .map(|(id, r)| (id, r.audio.file_name().unwrap().to_str().unwrap()))
                .collect::<Vec<_>>(),
            [("S0", "deep.wav"), ("S0", "second.wav"), ("S1", "high.wav")]
        );
        assert_eq!(d.turns[3].negative_performance.as_deref(), Some("calm"));
        d.turns[3].performance = None;
        assert!(d.validate(&g).is_err());
        d.turns[3].performance = Some("missing".into());
        assert!(d.validate(&g).is_err());
        d.turns[3].performance = Some("excited".into());
        for i in 2..10 {
            d.speakers.insert(format!("S{i}"), d.speakers["S0"].clone());
        }
        assert!(d.validate(&g).is_err());
        d.turns.truncate(1);
        d.validate(&g)
    }

    #[test]
    fn reference_lists_are_unambiguous() {
        for voice in [
            r#"{"references":[]}"#,
            r#"{"references":[{"ref_audio":"a.wav","ref_text":"ok"}],"ref_audio":"b.wav"}"#,
            r#"{"references":[{"ref_audio":"a.wav"}]}"#,
        ] {
            let input = format!(r#"{{"speakers":{{"S0":{voice}}},"turns":[]}}"#);
            assert!(DialogueScript::parse(&json::parse(&input).unwrap(), Path::new(".")).is_err());
        }
    }

    #[test]
    fn script_paths_and_overrides() -> Result<()> {
        let script = example()?;
        script.validate(&Generation::default())?;
        assert!(
            script.speakers["S1"]
                .audio
                .ends_with("examples/../../outputs/breeze-dialogue/high.wav")
        );
        assert_eq!(script.turns.len(), 4);
        assert!(script.turns[0].instruction.is_empty());
        assert_eq!(script.turns[0].cfg_scale, None);
        assert_eq!(script.turns[2].cfg_scale, Some(2.5));
        let g = Generation {
            cfg_scale: 4.,
            ..Default::default()
        };
        assert!(
            script
                .validate(&g)
                .unwrap_err()
                .to_string()
                .contains("turn 1")
        );
        let mut script = script;
        script.turns[0].cfg_scale = Some(1.);
        script.validate(&g)
    }

    #[test]
    fn rejects_unknown_and_conflicting_fields() -> Result<()> {
        for extra in [r#""ref_text_file":"other.txt""#, r#""cfg_scale":4"#] {
            let json = format!(
                r#"{{"speakers":{{"S0":{{"ref_audio":"a.wav","ref_text":"hi",{extra}}}}},"turns":[]}}"#
            );
            assert!(DialogueScript::parse(&json::parse(&json)?, Path::new(".")).is_err());
        }
        let json = include_str!("../examples/dialogue.json");
        for bad in [
            json.replace("cfg_scale", "cfg_sclae"),
            json.replace("2.5", "\"2.5\""),
        ] {
            assert!(DialogueScript::parse(&json::parse(&bad)?, Path::new(".")).is_err());
        }
        Ok(())
    }

    #[test]
    fn requires_valid_turns_and_speakers() -> Result<()> {
        let mut d = example()?;
        let g = Generation::default();
        assert!(
            d.validate(&Generation {
                dual_cfg: Some((2., 3.)),
                ..g.clone()
            })
            .is_err()
        );
        assert!(
            d.validate(&Generation {
                max_new_tokens: 3,
                ..g.clone()
            })
            .is_err()
        );
        for cfg in [0., -1., f32::NAN, f32::INFINITY] {
            d.turns[1].cfg_scale = Some(cfg);
            assert!(d.validate(&g).is_err());
        }
        d.turns[1].cfg_scale = None;
        d.turns[1].speaker = "S9".into();
        assert!(d.validate(&g).is_err());
        d.speakers.insert("S9".into(), d.speakers["S0"].clone());
        d.validate(&g)?;
        d.speakers.insert("S10".into(), d.speakers["S1"].clone());
        assert!(d.validate(&g).is_err());
        d.speakers.remove("S10");
        d.turns[1].text.clear();
        assert!(d.validate(&g).is_err());
        d.turns.clear();
        assert!(d.validate(&g).is_err());
        Ok(())
    }
}

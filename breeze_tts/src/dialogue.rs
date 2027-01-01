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
}

/// Speakers are prefixed once in speaker ID order, regardless of JSON key order.
#[derive(Debug, Clone)]
pub struct Dialogue<R = Reference> {
    pub speakers: BTreeMap<String, R>,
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

impl DialogueScript {
    /// Read JSON and resolve audio and transcript paths relative to the script.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::parse(&json::read(path)?, path.parent().unwrap_or(Path::new(".")))
    }

    fn parse(root: &json::Value, base: &Path) -> Result<Self> {
        fields(root, &["speakers", "turns"])?;
        let mut speakers = BTreeMap::new();
        for (id, voice) in root.get("speakers")?.object()? {
            fields(voice, &["ref_audio", "ref_text", "ref_text_file"])?;
            let audio = voice.get("ref_audio")?.string()?;
            let transcript = match (voice.optional("ref_text"), voice.optional("ref_text_file")) {
                (Some(text), None) => text.string()?.to_owned(),
                (None, Some(file)) => {
                    let path = base.join(file.string()?);
                    std::fs::read_to_string(&path).map_err(|e| {
                        invalid(format!("speaker {id} transcript {}: {e}", path.display()))
                    })?
                }
                _ => {
                    return Err(invalid(format!(
                        "speaker {id} needs exactly one of ref_text or ref_text_file"
                    )));
                }
            };
            if audio.trim().is_empty() || transcript.trim().is_empty() {
                return Err(invalid(format!(
                    "speaker {id} needs audio and a transcript"
                )));
            }
            speakers.insert(
                id.clone(),
                VoiceFile {
                    audio: base.join(audio),
                    transcript,
                },
            );
        }
        let mut turns = Vec::new();
        for item in root.get("turns")?.array()? {
            fields(item, &["speaker", "text", "instruction", "cfg_scale"])?;
            turns.push(Turn {
                speaker: item.get("speaker")?.string()?.into(),
                text: item.get("text")?.string()?.into(),
                instruction: item.text_or("instruction", "")?.into(),
                cfg_scale: item
                    .optional("cfg_scale")
                    .map(|v| v.f64().map(|x| x as f32))
                    .transpose()?,
            });
        }
        Ok(Self { speakers, turns })
    }

    /// Encode each voice once. The resulting dialogue can be reused with new turns.
    pub fn prepare(self, model: &Breeze) -> Result<Dialogue> {
        let mut speakers = BTreeMap::new();
        for (id, voice) in self.speakers {
            let reference = Audio::read(&voice.audio)
                .and_then(|audio| model.reference(&audio, &voice.transcript))
                .map_err(|e| {
                    invalid(format!("speaker {id} audio {}: {e}", voice.audio.display()))
                })?;
            speakers.insert(id, reference);
        }
        Ok(Dialogue {
            speakers,
            turns: self.turns,
        })
    }
}

impl<R> Dialogue<R> {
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
        if self.turns.is_empty() || self.turns.len() > g.max_new_tokens {
            return Err(invalid(
                "dialogue needs at least one turn and one available frame per turn",
            ));
        }
        if g.dual_cfg.is_some() {
            return Err(invalid("dialogue supports instruction CFG only"));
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
            settings.cfg_scale = turn.cfg_scale.unwrap_or(g.cfg_scale);
            if settings.cfg_scale == 0. {
                return Err(invalid(format!(
                    "turn {}: expected positive cfg_scale",
                    i + 1
                )));
            }
            settings
                .validate_for(&turn.text, &turn.instruction, true)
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
        let mut data = Vec::new();
        let ends = self.generate_dialogue(dialogue, g, |_, frame| {
            data.extend_from_slice(frame);
            Ok(())
        })?;
        let codes = AudioCodes::new(data.len() / 16, 16, data)?;
        Ok((self.codec.decode(&codes)?, ends))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> Result<DialogueScript> {
        DialogueScript::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/dialogue.json"))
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

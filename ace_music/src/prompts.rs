//! Flash prompt collection and per-song overrides for local batch generation.
use crate::{Request, Result, Sampler, Sampling, ScoreEdit, invalid};
use native::json::{self, Value};

#[derive(Clone, Debug)]
pub struct Example {
    pub id: String,
    pub language: String,
    pub family: String,
    pub style: String,
    pub caption: String,
    pub lyrics: String,
}

pub fn examples() -> Result<Vec<Example>> {
    json::parse(include_str!("../data/examples.json"))?
        .array()?
        .iter()
        .map(|v| {
            let string = |key| -> Result<String> { Ok(v.get(key)?.string()?.into()) };
            Ok(Example {
                id: string("id")?,
                language: string("language")?,
                family: string("family")?,
                style: string("style")?,
                caption: string("caption")?,
                lyrics: string("lyrics")?,
            })
        })
        .collect()
}

fn sampling(r: &mut Request, stage: &str, name: &str, v: &Value) -> Result<()> {
    let s: &mut Sampling = match stage {
        "music" => &mut r.music_sampling,
        "plan" => &mut r.plan_sampling,
        "abc" => &mut r.score_sampling,
        _ => return Err(invalid(format!("Unknown sampling stage {stage}"))),
    };
    match name {
        "temperature" => s.temperature = v.f64()? as f32,
        "top_k" => s.top_k = v.usize()?,
        "top_p" => s.top_p = v.f64()? as f32,
        "penalty" => s.penalty = v.f64()? as f32,
        "window" => s.window = v.usize()?,
        _ => return Err(invalid(format!("Unknown sampling option {name}"))),
    }
    Ok(())
}

impl Request {
    /// Apply only the example's caption and lyrics, keeping all other controls.
    pub fn with_example(mut self, id: &str) -> Result<Self> {
        let id = format!("{:03}", id.parse::<usize>()?);
        let entry = examples()?
            .into_iter()
            .find(|x| x.id == id)
            .ok_or_else(|| invalid("Choose a Flash example from 001 to 200"))?;
        self.caption = entry.caption;
        self.lyrics = entry.lyrics;
        Ok(self)
    }

    /// Read an array of captions or generation objects, inheriting unspecified
    /// fields from this request. Explicit row seeds override base seed + index.
    pub fn batch_json(&self, text: &str) -> Result<Vec<Self>> {
        let input = json::parse(text)?;
        let rows = input.array()?;
        if rows.is_empty() {
            return Err(invalid("Provide a nonempty array of songs"));
        }
        rows.iter()
            .enumerate()
            .map(|(i, row)| {
                let mut request = self.clone();
                request.seed = request.seed.wrapping_add(i as u64);
                request
                    .apply_row(row)
                    .and_then(|()| request.validate())
                    .map_err(|e| invalid(format!("Song {}: {e}", i + 1)))?;
                Ok(request)
            })
            .collect()
    }
    fn apply_row(&mut self, row: &Value) -> Result<()> {
        if let Value::String(s) = row {
            self.caption = s.clone();
            return Ok(());
        }
        if let Some(id) = row.optional("example") {
            let id = match id {
                Value::Number(n) => n.as_str(),
                _ => id.string()?,
            };
            *self = std::mem::take(self).with_example(id)?;
        }
        let mut edit = ScoreEdit::default();
        let mut tempo = None;
        let integer = |v: &Value| -> Result<i32> {
            match v {
                Value::Number(n) => Ok(n.parse()?),
                _ => Err(invalid("Expected integer")),
            }
        };
        for (key, v) in row.object()? {
            if v == &Value::Null {
                continue;
            }
            match key.as_str() {
                "example" => {}
                "caption" => self.caption = v.string()?.into(),
                "lyrics" => self.lyrics = v.string()?.into(),
                "seed" => self.seed = v.u64()?,
                "abc" => self.abc = v.boolean()?,
                "bpm" => self.bpm = Some(v.f64()?),
                "duration" => self.duration = Some(v.f64()?.min(600.)),
                "max_duration" => self.max_duration = v.f64()?.min(600.),
                "loop_depth" => self.loop_depth = v.usize()?,
                "plan" => self.plan = Some(v.string()?.into()),
                "plan_caption" => {
                    self.plan_caption =
                        Some(v.string()?.split_whitespace().collect::<Vec<_>>().join(" "))
                }
                "plan_caption_prompt" => self.plan_caption_prompt = v.boolean()?,
                "score" => {
                    self.score = Some(v.string()?.into());
                    self.abc = true;
                }
                "score_prefix" => {
                    self.score_prefix = Some(v.string()?.into());
                    self.abc = true;
                }
                "score_semitones" => edit.semitones = integer(v)?,
                "score_octaves" => edit.vocal_octaves = integer(v)?,
                "score_instrumental" => edit.instrumental = v.boolean()?,
                "score_chords" => edit.melody_only = !v.boolean()?,
                "score_speed" => edit.speed = Some(v.f64()?),
                "score_bpm" => tempo = Some(v.f64()?),
                "keyscale" => self.keyscale = Some(v.string()?.into()),
                "timesignature" => self.timesignature = Some(v.string()?.into()),
                "language" => self.language = Some(v.string()?.to_ascii_lowercase()),
                "no_end" => self.no_end = v.boolean()?,
                "prefix" | "style" => {
                    let ids = v
                        .array()?
                        .iter()
                        .map(Value::usize)
                        .collect::<Result<Vec<_>>>()?;
                    if key == "style" {
                        self.style = ids;
                        self.style_latent = None;
                    } else {
                        self.prefix = ids;
                    }
                }
                "style_turn" => self.style_turn = v.boolean()?,
                "style_slot" => self.style_slot = v.boolean()?,
                "sampler" => {
                    let (method, steps) = match v.string()? {
                        "euler" | "euler16" => (Sampler::Euler, 16),
                        "euler50" => (Sampler::Euler, 50),
                        "ab3" => (Sampler::Ab3, 15),
                        "midpoint" => (Sampler::Midpoint, 16),
                        _ => return Err(invalid("Unknown sampler")),
                    };
                    self.render.sampler = method;
                    self.render.steps = steps;
                }
                "steps" => self.render.steps = v.usize()?,
                "cfg_scale" => self.render.cfg_scale = v.f64()? as f32,
                "redo" => self.render.redo = v.usize()?,
                "streaming" => self.render.whole_song = !v.boolean()?,
                "whole_song" => self.render.whole_song = v.boolean()?,
                "fixed_window" => self.render.fixed_window = v.boolean()?,
                "sampling" => {
                    for (stage, fields) in v.object()? {
                        for (name, value) in fields.object()? {
                            sampling(self, stage, name, value)?;
                        }
                    }
                }
                k if k.starts_with("sampling.") => {
                    let (stage, name) = k[9..]
                        .split_once('.')
                        .ok_or_else(|| invalid("Expected sampling.STAGE.FIELD"))?;
                    sampling(self, stage, name, v)?;
                }
                _ => return Err(invalid(format!("Unknown generation option {key}"))),
            }
        }
        if let Some(bpm) = tempo {
            if edit.speed.is_some() || self.bpm.is_some() || !(30.0..=300.0).contains(&bpm) {
                return Err(invalid(
                    "Expected score_bpm in 30–300 without another tempo setting",
                ));
            }
            let (abc, rate) = crate::retime(
                self.score
                    .as_deref()
                    .ok_or_else(|| invalid("Provide a score for retiming"))?,
                bpm,
            )?;
            self.score = Some(abc);
            self.duration = self.duration.map(|v| (v / rate * 100.).round() / 100.);
        }
        if edit != ScoreEdit::default() {
            edit.apply(self)?;
        }
        self.duration = self.duration.map(|d| d.min(self.max_duration));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flash_examples() -> Result<()> {
        let all = examples()?;
        assert_eq!(all.len(), 200);
        for (i, x) in all.iter().enumerate() {
            assert_eq!(x.id, format!("{:03}", i + 1));
            assert!(!x.caption.is_empty());
        }
        let r = Request::default().with_example("9")?;
        assert_eq!(r.lyrics, all[8].lyrics);
        assert!(Request::default().with_example("201").is_err());
        Ok(())
    }
    #[test]
    fn queue_controls_are_independent() -> Result<()> {
        let r = Request {
            seed: 100,
            abc: false,
            ..Default::default()
        };
        let songs=r.batch_json(r#"["Acoustic drums",{"caption":"Piano","duration":10,"max_duration":6,"sampler":"ab3","sampling":{"music":{"top_k":30}}},{"caption":"Cello","seed":7,"sampling.abc.top_p":0.8,"prefix":[1,2]}]"#)?;
        assert_eq!(
            songs.iter().map(|r| r.seed).collect::<Vec<_>>(),
            [100, 101, 7]
        );
        assert_eq!(songs[1].duration, Some(6.));
        assert_eq!(songs[1].render.steps, 15);
        assert_eq!(songs[1].music_sampling.top_k, 30);
        assert_eq!(songs[2].music_sampling.top_k, 100);
        assert_eq!(songs[2].score_sampling.top_p, 0.8);
        assert_eq!(songs[2].prefix, [1, 2]);
        for bad in [
            "[]",
            r#"["ok",{"caption":"x","duraton":2}]"#,
            r#"[{"caption":"x","prefix":[32768]}]"#,
        ] {
            assert!(r.batch_json(bad).is_err());
        }
        Ok(())
    }
}

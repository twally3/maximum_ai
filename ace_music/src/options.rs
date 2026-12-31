use crate::{Condition, Render, Result, invalid};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub penalty: f32,
    pub window: usize,
}
impl Sampling {
    pub const PLAN: Self = Self {
        temperature: 1.,
        top_k: 30,
        top_p: 0.9,
        penalty: 1.,
        window: 0,
    };
    pub const SCORE: Self = Self {
        temperature: 0.7,
        top_k: 30,
        top_p: 0.9,
        penalty: 1.005,
        window: 100,
    };
    pub const MUSIC: Self = Self {
        temperature: 1.,
        top_k: 100,
        top_p: 0.95,
        penalty: 1.2,
        window: 50,
    };
    #[cfg(test)]
    pub(crate) fn sample(
        &self,
        scores: Vec<f32>,
        history: &[usize],
        base: usize,
        rng: &mut crate::Random,
    ) -> usize {
        self.distribution(scores, history, base).draw(rng)
    }
    #[cfg(test)]
    pub(crate) fn distribution(
        &self,
        scores: Vec<f32>,
        history: &[usize],
        base: usize,
    ) -> Distribution {
        self.sparse(scores.into_iter().enumerate().collect(), history, base)
    }
    #[cfg(any(feature = "metal", test))]
    pub(crate) fn sparse(
        &self,
        mut scores: Vec<(usize, f32)>,
        history: &[usize],
        base: usize,
    ) -> Distribution {
        for &i in history.iter().rev().take(self.window) {
            let Ok(at) = scores.binary_search_by_key(&(i - base), |e| e.0) else {
                continue;
            };
            let s = &mut scores[at].1;
            *s = if *s < 0. {
                *s * self.penalty
            } else {
                *s / self.penalty
            };
        }
        let mut best = if self.top_k > 256 {
            // Keep ties in vocabulary order without shifting a thousand
            // entries every time another candidate clears the cutoff.
            let order = |a: &(usize, f32), b: &(usize, f32)| {
                b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0))
            };
            if scores.len() > self.top_k {
                scores.select_nth_unstable_by(self.top_k, order);
                scores.truncate(self.top_k);
            }
            scores.sort_unstable_by(order);
            scores
        } else {
            let mut best = Vec::with_capacity(self.top_k + 1);
            let mut floor = f32::NEG_INFINITY;
            for (i, score) in scores {
                if score <= floor {
                    continue;
                }
                let j = best.partition_point(|&(_, v)| v >= score);
                best.insert(j, (i, score));
                if best.len() >= self.top_k {
                    best.truncate(self.top_k);
                    floor = best[self.top_k - 1].1;
                }
            }
            best
        };
        let peak = best[0].1;
        let mut total = 0.;
        for (_, v) in &mut best {
            total += ((*v - peak) / self.temperature).exp();
            *v = total;
        }
        let last = best
            .partition_point(|&(_, v)| v < total * self.top_p)
            .min(best.len() - 1);
        best.truncate(last + 1);
        Distribution { base, best }
    }
}
#[cfg(any(feature = "metal", test))]
pub(crate) struct Distribution {
    pub base: usize,
    pub best: Vec<(usize, f32)>,
}
#[cfg(any(feature = "metal", test))]
impl Distribution {
    pub fn draw(&self, rng: &mut crate::Random) -> usize {
        let best = &self.best;
        let last = best.len() - 1;
        let base = self.base;
        let draw = rng.uniform() * best[last].1;
        base + best[best.partition_point(|&(_, v)| v < draw).min(last)].0
    }
    fn probability(&self, id: usize) -> f32 {
        let mut prev = 0.;
        for &(i, p) in &self.best {
            if i + self.base == id {
                return (p - prev) / self.best.last().unwrap().1;
            }
            prev = p;
        }
        0.
    }
    /// Return None to accept the proposal, otherwise sample from (p-q)+.
    pub fn verify(&self, q: &Self, id: usize, rng: &mut crate::Random) -> Option<usize> {
        if rng.uniform() * q.probability(id) <= self.probability(id) {
            return None;
        }
        let mut total = 0.;
        let mut residual = Vec::new();
        let masses = |d: &Self| {
            let scale = d.best.last().unwrap().1;
            let mut previous = 0.;
            let mut result = Vec::with_capacity(d.best.len());
            for &(i, cdf) in &d.best {
                result.push((d.base + i, (cdf - previous) / scale));
                previous = cdf;
            }
            result
        };
        let mut lookup = masses(q);
        lookup.sort_unstable_by_key(|x| x.0);
        for (token, p) in masses(self) {
            let proposed = lookup
                .binary_search_by_key(&token, |x| x.0)
                .map_or(0., |i| lookup[i].1);
            let mass = p - proposed;
            if mass > 0. {
                total += mass;
                residual.push((token, total));
            }
        }
        if residual.is_empty() {
            return Some(self.draw(rng));
        }
        let draw = rng.uniform() * total;
        Some(
            residual[residual
                .partition_point(|&(_, p)| p < draw)
                .min(residual.len() - 1)]
            .0,
        )
    }
}

/// A prepared ACE reference. The audio is only used as context.
#[derive(Clone, Debug)]
pub struct Voice {
    pub tokens: Vec<usize>,
    pub latent: Vec<f32>,
    pub lyrics: String,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub caption: String,
    pub lyrics: String,
    pub duration: Option<f64>,
    pub max_duration: f64,
    pub seed: u64,
    pub loop_depth: usize,
    pub abc: bool,
    pub score: Option<String>,
    /// Continue an ABC score from a header or completed bar.
    pub score_prefix: Option<String>,
    pub plan: Option<String>,
    pub plan_caption: Option<String>,
    pub bpm: Option<f64>,
    pub keyscale: Option<String>,
    pub timesignature: Option<String>,
    pub language: Option<String>,
    pub plan_sampling: Sampling,
    pub score_sampling: Sampling,
    pub music_sampling: Sampling,
    pub no_end: bool,
    /// Previously generated 25 Hz codes to retain at the beginning.
    pub prefix: Vec<usize>,
    /// One-based line after a replacement. Zero disables lyric rotation.
    pub next_line: usize,
    /// Music codes placed in the model's reference slot.
    pub style: Vec<usize>,
    /// Optional matching latent for whole-song style conditioning.
    pub style_latent: Option<Vec<f32>>,
    pub style_slot: bool,
    pub style_turn: bool,
    pub voice: Option<Voice>,
    /// Also use the plan caption as the prompt after planning.
    pub plan_caption_prompt: bool,
    pub render: Render,
}
impl Default for Request {
    fn default() -> Self {
        Self {
            caption: String::new(),
            lyrics: String::new(),
            duration: None,
            max_duration: 600.,
            seed: 0,
            loop_depth: 2,
            abc: true,
            score: None,
            score_prefix: None,
            plan: None,
            plan_caption: None,
            bpm: None,
            keyscale: None,
            timesignature: None,
            language: None,
            plan_sampling: Sampling::PLAN,
            score_sampling: Sampling::SCORE,
            music_sampling: Sampling::MUSIC,
            no_end: false,
            prefix: vec![],
            next_line: 0,
            style: vec![],
            style_latent: None,
            style_slot: true,
            style_turn: false,
            voice: None,
            plan_caption_prompt: false,
            render: Render::default(),
        }
    }
}
impl Request {
    fn clip_duration(&self) -> f64 {
        self.voice
            .as_ref()
            .map_or(0., |v| v.tokens.len() as f64 / 25.)
    }
    pub(crate) fn words(&self) -> String {
        if let Some(voice) = &self.voice {
            let words = voice.lyrics.trim();
            let heading = if words.starts_with('[') {
                ""
            } else {
                "[Verse]\n"
            };
            format!("{heading}{words}\n\n{}", self.lyrics)
        } else {
            self.lyrics.clone()
        }
    }
    #[cfg(feature = "metal")]
    pub(crate) fn audible(&self) -> Option<(&[usize], &[f32])> {
        if let Some(v) = &self.voice {
            Some((&v.tokens, &v.latent))
        } else {
            self.style_latent
                .as_deref()
                .map(|x| (self.style.as_slice(), x))
        }
    }
    pub fn validate(&self) -> Result<()> {
        let clip = |tokens: &[usize], data: &[f32]| -> Result<()> {
            crate::validate_tokens(tokens)?;
            crate::validate_latent(data)?;
            if tokens.len() * 128 != data.len()
                || !tokens.len().is_multiple_of(2)
                || tokens.len() > 526
            {
                return Err(invalid(
                    "Reference needs matching codes and latent, up to 526 frames in pairs",
                ));
            }
            Ok(())
        };
        if let Some(voice) = &self.voice {
            clip(&voice.tokens, &voice.latent)?;
            if crate::instrumental(&self.lyrics) {
                return Err(invalid("A voice reference needs lyrics for the new song"));
            }
            if self.score.is_some() && self.plan.is_none() {
                return Err(invalid("A new voice reference needs a generated score"));
            }
            if voice.lyrics.trim().is_empty() {
                return Err(invalid("Supply the words sung in the voice reference"));
            }
        }
        if let Some(data) = &self.style_latent {
            clip(&self.style, data)?;
        }
        if !self.style.is_empty() && !(self.style_slot || self.style_turn) {
            return Err(invalid("Choose a reference slot or a style turn"));
        }
        if self.plan_caption_prompt && self.plan_caption.is_none() {
            return Err(invalid("Provide a plan caption for use after planning"));
        }
        if let Some(caption) = &self.plan_caption {
            if caption.chars().count() > 2048
                || matches!(
                    caption.trim().to_ascii_lowercase().as_str(),
                    "n/a" | "none" | "null"
                )
            {
                return Err(invalid(
                    "Provide a descriptive plan caption of at most 2048 characters",
                ));
            }
            if self.plan_caption_prompt {
                self.stage_chat(true, false)?;
            }
        }
        self.chat()?;
        if let Some(plan) = &self.plan {
            if plan.len() > 65536 {
                return Err(invalid("Plan too long"));
            }
            self.condition(plan)?;
        }
        if !(0.08..=600.).contains(&self.max_duration)
            || self.duration.is_some_and(|v| !(0.08..=600.).contains(&v))
        {
            return Err(invalid("Duration must be between 0.08 and 600 seconds"));
        }
        if !(1..=3).contains(&self.loop_depth)
            || self.bpm.is_some_and(|v| !(0.08..=300.).contains(&v))
        {
            return Err(invalid("Expected loop depth 1–3 and tempo 0.08–300"));
        }
        if self.language.as_deref().is_some_and(|s| {
            !(2..=3).contains(&s.len()) || !s.bytes().all(|c| c.is_ascii_lowercase())
        }) {
            return Err(invalid(
                "Language must be a lowercase two or three letter code",
            ));
        }
        for field in [&self.keyscale, &self.timesignature, &self.plan_caption]
            .into_iter()
            .flatten()
        {
            if field.trim().is_empty()
                || field.contains(['\n', '\r'])
                || field.contains("<|")
                || field.contains("<think>")
                || field.contains("</think>")
            {
                return Err(invalid(
                    "Plan fields must be single lines without control markers",
                ));
            }
        }
        if self.style.len() > 15000
            || self.prefix.len() > self.budget()
            || self.style.iter().chain(&self.prefix).any(|&id| id >= 32768)
        {
            return Err(invalid("Invalid reference or continuation codes"));
        }
        if let Some(prefix) = &self.score_prefix {
            let trimmed = prefix.trim_end();
            if !self.abc
                || self.score.is_some()
                || prefix.len() > 1_000_000
                || prefix.contains("</abc>")
                || !prefix.lines().any(|l| l.starts_with("K:"))
                || !(trimmed.ends_with(['|', ']', ':'])
                    || prefix.ends_with('\n')
                        && trimmed.lines().last().is_some_and(|l| l.starts_with("K:")))
            {
                return Err(invalid(
                    "Expected a standalone ABC prefix ending at a key header or bar",
                ));
            }
        }
        if self.score.as_ref().is_some_and(|s| {
            s.len() > 1_000_000 || s.contains("</abc>") || crate::score::complete(s).is_none()
        }) {
            return Err(invalid(
                "Expected a standalone ABC score with a K: field and a complete bar",
            ));
        }
        for s in [self.plan_sampling, self.score_sampling, self.music_sampling] {
            if !(0.05..=2.).contains(&s.temperature)
                || !(1..=1000).contains(&s.top_k)
                || !(0.01..=1.).contains(&s.top_p)
                || !(1.0..=2.).contains(&s.penalty)
                || s.window > 100
            {
                return Err(invalid("Invalid LM sampling settings"));
            }
        }
        self.render.validate()
    }
    pub fn budget(&self) -> usize {
        (self
            .duration
            .unwrap_or(self.max_duration)
            .min(self.max_duration)
            * 25.)
            .floor() as usize
    }
    pub(crate) fn overrides(&self) -> BTreeMap<&'static str, String> {
        let mut fields = BTreeMap::new();
        if let Some(bpm) = self.bpm {
            fields.insert("bpm", bpm.to_string());
        }
        if let Some(v) = &self.language {
            fields.insert(
                "language",
                if v == "no" { "'no'".into() } else { v.clone() },
            );
        }
        if let Some(v) = &self.keyscale {
            fields.insert("keyscale", v.clone());
        }
        if let Some(v) = &self.timesignature {
            fields.insert("timesignature", v.split('/').next().unwrap().trim().into());
        }
        if let Some(v) = self.duration {
            fields.insert(
                "duration",
                (v.min(self.max_duration) + self.clip_duration())
                    .min(600.)
                    .to_string(),
            );
        }
        fields
    }
    pub fn condition(&self, plan: &str) -> Result<Condition> {
        let mut f = fields(plan)?;
        f.extend(self.overrides().into_iter().map(|(k, v)| (k.to_owned(), v)));
        let duration = f
            .get("duration")
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.)
            .ok_or_else(|| invalid("Missing or invalid plan duration"))?;
        let duration = if self.duration.is_none() && self.plan.is_none() {
            duration.max(30.)
        } else {
            duration
        }
        .min(self.max_duration + self.clip_duration())
        .min(600.);
        Ok(Condition {
            duration,
            caption: self
                .plan_caption
                .clone()
                .or_else(|| f.remove("caption"))
                .unwrap_or_else(|| self.caption.clone()),
            lyrics: self.words().trim().into(),
            bpm: f
                .get("bpm")
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite()),
            keyscale: f.remove("keyscale").unwrap_or_default(),
            timesignature: f.remove("timesignature").unwrap_or_default(),
            language: f
                .remove("language")
                .unwrap_or_default()
                .trim_matches('\'')
                .into(),
        })
    }
}
impl Render {
    pub fn validate(&self) -> Result<()> {
        if !(1..=100).contains(&self.steps)
            || !(1.0..=20.).contains(&self.cfg_scale)
            || !matches!(self.redo, 12 | 16 | 32)
        {
            return Err(invalid(
                "Expected 1–100 steps, guidance 1–20 and redo 12, 16 or 32",
            ));
        }
        Ok(())
    }
}
#[cfg(any(feature = "metal", test))]
pub(crate) const FIELDS: [&str; 6] = [
    "bpm",
    "caption",
    "duration",
    "keyscale",
    "language",
    "timesignature",
];
// Flash emits a flat mapping with wrapped scalars. Do not interpret arbitrary
// YAML directives, aliases, tags or constructors in generated text.
pub(crate) fn fields(plan: &str) -> Result<BTreeMap<String, String>> {
    let body = if plan.trim().starts_with("<think>") {
        plan.trim()
            .strip_prefix("<think>")
            .and_then(|s| s.strip_suffix("</think>"))
            .ok_or_else(|| invalid("Expected a complete <think> plan"))?
    } else {
        plan
    };
    let mut result = BTreeMap::<String, String>::new();
    let mut key = "";
    for line in body.lines().filter(|s| !s.trim().is_empty()) {
        if line.trim_start().starts_with('#') {
            continue;
        }
        if line.starts_with(char::is_whitespace) && !key.is_empty() {
            let value = result.get_mut(key).unwrap();
            value.push(' ');
            value.push_str(line.trim());
        } else {
            let (k, v) = line
                .split_once(':')
                .ok_or_else(|| invalid("Malformed plan field"))?;
            key = k.trim();
            let v = match v.trim() {
                "|" | ">" | ">-" | "|-" => "",
                s => s,
            };
            if result.insert(key.into(), v.into()).is_some() {
                return Err(invalid("Duplicate plan field"));
            }
        }
    }
    for v in result.values_mut() {
        let s = v.trim();
        *v = if s.starts_with('"') && s.ends_with('"') {
            native::json::parse(s)?.string()?.into()
        } else if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
            s[1..s.len() - 1].replace("''", "'")
        } else {
            s.into()
        };
    }
    result.retain(|_, v| !matches!(v.to_lowercase().as_str(), "" | "n/a" | "none" | "null"));
    Ok(result)
}

#[cfg(any(feature = "metal", test))]
pub(crate) fn rewrite(plan: &str, key: &str, value: &str, cut: bool) -> String {
    let mut out = String::new();
    let mut skip = false;
    let mut written = false;
    for line in plan.lines() {
        if line.starts_with(char::is_whitespace) && skip {
            continue;
        }
        skip = line.starts_with(&format!("{key}:"));
        let later = line
            .split_once(':')
            .is_some_and(|(k, _)| FIELDS.contains(&k) && k > key);
        if !written && (skip || later || line == "</think>") {
            out.push_str(&format!("{key}: {value}\n"));
            if cut {
                return out;
            }
            written = true;
        }
        if !skip {
            out.push_str(line);
            out.push('\n');
        }
    }
    out.trim_end().into()
}

pub(crate) fn score_fields(score: &str) -> BTreeMap<&'static str, String> {
    let mut fields = BTreeMap::new();
    for line in score.lines() {
        if let Some(v) = line.strip_prefix("M:")
            && let Some((beats, _)) = v.trim().split_once('/')
            && beats.parse::<u8>().is_ok()
        {
            fields.insert("timesignature", beats.into());
        }
        if let Some(v) = line.strip_prefix("Q:") {
            let (unit, tempo) = v.split_once('=').unwrap_or(("1/4", v));
            if let Some((a, b)) = unit.trim().split_once('/')
                && let (Ok(a), Ok(b), Ok(rate)) = (
                    a.parse::<f64>(),
                    b.parse::<f64>(),
                    tempo.trim().parse::<f64>(),
                )
            {
                let bpm = (40. * rate * a / b).round() / 10.;
                if bpm.is_finite() && bpm > 0. {
                    fields.insert("bpm", bpm.to_string());
                }
            }
        }
        if let Some(v) = line.strip_prefix("K:") {
            let mut chars = v.trim().chars().peekable();
            if let Some(letter @ 'A'..='G') = chars.next() {
                let accidental = match chars.next_if(|&c| c == 'b' || c == '#') {
                    Some('b') => "♭",
                    Some(_) => "#",
                    None => "",
                };
                let mode = match chars.collect::<String>().trim() {
                    "m" | "min" | "minor" => "minor",
                    "" | "maj" | "major" => "major",
                    _ => break,
                };
                fields.insert("keyscale", format!("{letter}{accidental} {mode}"));
            }
            break;
        }
    }
    fields
}

// The notes depend on the header. Complete any missing lines up to the last
// supplied value before asking the LM to write the rest of the score.
#[cfg(any(feature = "metal", test))]
pub(crate) fn score_opening(
    r: &Request,
    mut sample: impl FnMut(&str, u64) -> Result<String>,
) -> Result<String> {
    let metre = r.timesignature.as_deref().and_then(|m| {
        let mut parts = m.split('/');
        let beats = parts.next()?.trim().parse::<u8>().ok()?;
        let unit = match parts.next() {
            Some(s) => s.trim().parse::<u8>().ok()?,
            None if matches!(beats, 6 | 9 | 12) => 8,
            None => 4,
        };
        (parts.next().is_none() && (1..100).contains(&beats) && matches!(unit, 1 | 2 | 4 | 8 | 16))
            .then(|| format!("{beats}/{unit}"))
    });
    let key = r.keyscale.as_deref().and_then(|s| {
        let mut chars = s.chars().filter(|c| !c.is_whitespace()).peekable();
        let letter = chars.next()?.to_ascii_uppercase();
        if !matches!(letter, 'A'..='G') {
            return None;
        }
        let accidental = match chars.next_if(|&c| matches!(c, '#' | '♯' | 'b' | '♭')) {
            Some('b' | '♭') => "b",
            Some(_) => "#",
            None => "",
        };
        let mode = chars.collect::<String>();
        let suffix = match mode.to_ascii_lowercase().as_str() {
            "" | "maj" | "major" => "",
            "m" if mode == "M" => "",
            "m" | "min" | "minor" => "m",
            _ => return None,
        };
        Some(format!("{letter}{accidental}{suffix}"))
    });
    let tempo = r.bpm.map(|b| format!("1/4={b}"));
    let lines = [("M:", metre), ("L:", None), ("Q:", tempo), ("K:", key)];
    let Some(last) = lines.iter().rposition(|(_, v)| v.is_some()) else {
        return Ok(String::new());
    };
    let mut prefix = String::from("X:1\nT:\n");
    for (label, field) in &lines[..=last] {
        if *label == "K:" {
            prefix.push_str("V: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\nV: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\n");
        }
        if let Some(value) = field {
            prefix.push_str(label);
            prefix.push_str(value);
        } else {
            let mut complete = false;
            for attempt in 0..4 {
                let line = sample(&prefix, attempt)?;
                if line
                    .strip_prefix(label)
                    .is_some_and(|s| !s.trim().is_empty())
                {
                    prefix.push_str(&line);
                    complete = true;
                    break;
                }
            }
            if !complete {
                return Err(invalid(format!("Model did not complete ABC field {label}")));
            }
        }
        prefix.push('\n');
    }
    Ok(prefix)
}

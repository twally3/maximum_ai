//! A local composition directory can be reopened without initializing Metal.
use crate::{Request, Result, invalid, validate_tokens};
use native::json::{self, Value};
use std::{fs, path::Path};

#[derive(Debug, Clone)]
pub struct Session {
    pub caption: String,
    pub lyrics: String,
    pub plan: Option<String>,
    pub score: Option<String>,
    pub tokens: Vec<usize>,
}
impl Session {
    /// Open the files written by generate, render, edit or encode.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let ids = json::read(dir.join("tokens.json"))?;
        let tokens = ids
            .array()?
            .iter()
            .map(Value::usize)
            .collect::<Result<Vec<_>>>()?;
        validate_tokens(&tokens)?;
        let read = |file: &str| -> Result<Option<String>> {
            match fs::read_to_string(dir.join(file)) {
                Ok(text) => Ok(Some(text)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(e.into()),
            }
        };
        let plan = read("plan.txt")?;
        let score = read("score.abc")?;
        let lyrics = read("lyrics.txt")?.unwrap_or_default();
        let caption = match read("caption.txt")? {
            Some(text) if !text.trim().is_empty() => text,
            _ => match &plan {
                Some(text) => Request::default().condition(text)?.caption,
                None => String::new(),
            },
        };
        Ok(Self {
            caption,
            lyrics,
            plan,
            score,
            tokens,
        })
    }

    pub fn request(&self) -> Request {
        Request {
            caption: self.caption.clone(),
            lyrics: self.lyrics.clone(),
            plan: self.plan.clone(),
            abc: self.score.is_some(),
            score: self.score.clone(),
            duration: Some(self.tokens.len() as f64 / 25.),
            ..Default::default()
        }
    }
    /// Recompose after the retained music tokens, rounding down to a pair of frames.
    pub fn retake(&self, seconds: f64) -> Result<Request> {
        let mut request = self.request();
        let frames = (seconds * 25.) as usize / 2 * 2;
        if !seconds.is_finite()
            || seconds < 0.
            || seconds > self.tokens.len() as f64 / 25.
            || frames >= self.tokens.len()
        {
            return Err(invalid(
                "Choose a retake position before the end of the song",
            ));
        }
        request.prefix = self.tokens[..frames].to_vec();
        Ok(request)
    }
    pub fn remix(&self, caption: impl Into<String>) -> Result<Request> {
        if self.score.is_none() {
            return Err(invalid(
                "Remix needs a score or a recording for transcription",
            ));
        }
        Ok(Request {
            caption: caption.into(),
            plan: None,
            ..self.request()
        })
    }
}

/// Put lyrics after the edit first, keeping the next verse's heading with it.
/// A zero line number leaves the original text in order.
pub fn lyrics_around_section(lyrics: &str, next_line: usize) -> String {
    let lines: Vec<_> = lyrics.lines().collect();
    let mut split = next_line.saturating_sub(1).min(lines.len());
    while split > 0 && split < lines.len() && crate::instrumental(lines[split - 1]) {
        split -= 1;
    }
    [lines[split..].join("\n"), lines[..split].join("\n")]
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[test]
fn local_operations_keep_score_and_prefix() -> Result<()> {
    let s = Session {
        caption: "brass".into(),
        lyrics: "one\n\n[Chorus]\ntwo\nthree".into(),
        plan: Some("duration: 2".into()),
        score: Some("K:C\nC|".into()),
        tokens: (0..50).collect(),
    };
    assert_eq!(s.retake(0.4)?.prefix, s.tokens[..10]);
    assert_eq!(s.retake(1.)?.prefix.len(), 24);
    assert!(s.retake(2.).is_err());
    assert!(s.retake(f64::NAN).is_err());
    let remix = s.remix("piano")?;
    assert_eq!(remix.score, s.score);
    assert!(remix.plan.is_none());
    assert_eq!(
        lyrics_around_section(&s.lyrics, 4),
        "[Chorus]\ntwo\nthree\n\none"
    );
    assert_eq!(lyrics_around_section(&s.lyrics, 0), s.lyrics);
    Ok(())
}

/// Infer which line follows a replacement. If a verse begins with changed
/// words, leave the continuation in the natural left-to-right order.
pub fn line_after_edit(old: &str, new: &str) -> usize {
    if crate::instrumental(new) {
        return 1;
    }
    fn lines(s: &str) -> Vec<&str> {
        s.lines().map(crate::strip_marks).collect()
    }
    let a = lines(old);
    let b = lines(new);
    if a == b {
        return 0;
    }
    let kept = a
        .iter()
        .rev()
        .zip(b.iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    let changed = b.len() - kept;
    let same = a
        .iter()
        .zip(&b[..changed])
        .take_while(|(x, y)| x == y)
        .count();
    if let Some(first) = (same..changed).find(|&i| !crate::instrumental(b[i]))
        && (first == 0 || crate::instrumental(b[first - 1]))
    {
        return 0;
    }
    changed + 1
}

#[test]
fn follows_changed_lines() {
    let original = "[Verse]\nOne\nTwo\nThree";
    assert_eq!(line_after_edit(original, "[Verse]\nOne\nNew\nThree"), 4);
    assert_eq!(line_after_edit(original, "[Verse]\nNew\nTwo\nThree"), 0);
    assert_eq!(line_after_edit(original, "[Verse]\nOne\nTwo\nLast"), 5);
    assert_eq!(line_after_edit(original, original), 0);
    assert_eq!(line_after_edit("", "[Instrumental]"), 1);
}

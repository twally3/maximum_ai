//! ABC transformations for Flash and SheetSage2 scores. Adapted from the
//! Apache-2.0 ACE Music cover/transpose.py implementation for native ICU.
mod export;
use crate::{Request, Result, invalid};
pub use export::{ScoreFormat, encode_score};
use native::icu::Regex;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScoreEdit {
    pub semitones: i32,
    pub vocal_octaves: i32,
    pub instrumental: bool,
    pub melody_only: bool,
    pub speed: Option<f64>,
}

const LETTERS: &[u8] = b"CDEFGAB";
const FIFTHS: &[u8] = b"FCGDAEB";
fn degree(letter: u8) -> i32 {
    LETTERS
        .iter()
        .position(|&l| l == letter.to_ascii_uppercase())
        .unwrap() as i32
}
fn natural(index: i32) -> i32 {
    index.div_euclid(7) * 12 + [0, 2, 4, 5, 7, 9, 11][index.rem_euclid(7) as usize]
}
fn symbol(index: i32) -> char {
    LETTERS[index.rem_euclid(7) as usize] as char
}
fn signature(fifths: i32, index: i32) -> i32 {
    let rank = FIFTHS
        .iter()
        .position(|&l| l == symbol(index) as u8)
        .unwrap() as i32;
    i32::from(rank < fifths) - i32::from(rank >= 7 + fifths)
}

#[derive(Clone, Copy)]
struct Key {
    old: i32,
    new: i32,
    steps: i32,
}
impl Key {
    fn shift(text: &str, shift: i32) -> (Self, String) {
        let key = text.trim_start();
        let Some(&root @ b'A'..=b'G') = key.as_bytes().first() else {
            return (
                Self {
                    old: 0,
                    new: 0,
                    steps: (shift as f64 * 7. / 12.).round_ties_even() as i32,
                },
                text.into(),
            );
        };
        let (acc, tail) = accidental(&key[1..]);
        let mode = tail
            .trim_start()
            .split(|c: char| !c.is_ascii_alphabetic())
            .next()
            .unwrap()
            .to_ascii_lowercase();
        let offset = match mode.as_str() {
            "m" | "min" | "minor" | "aeo" | "aeolian" => -3,
            "dor" | "dorian" => -2,
            "phr" | "phrygian" => -4,
            "lyd" | "lydian" => 1,
            "mix" | "mixolydian" => -1,
            "loc" | "locrian" => -5,
            _ => 0,
        };
        let old = FIFTHS.iter().position(|&l| l == root).unwrap() as i32 - 1 + 7 * acc + offset;
        let new = (old + 7 * shift + 5).rem_euclid(12) - 5;
        let index = new - offset + 1;
        let letter = FIFTHS[index.rem_euclid(7) as usize];
        let steps = degree(letter) - degree(root);
        let steps = steps + 7 * ((shift as f64 / 12. - steps as f64 / 7.).round() as i32);
        let key = Self { old, new, steps };
        let accidental = index.div_euclid(7);
        let marks =
            if accidental < 0 { "b" } else { "#" }.repeat(accidental.unsigned_abs() as usize);
        let lead = &text[..text.len() - text.trim_start().len()];
        (key, format!("{lead}{}{marks}{tail}", letter as char))
    }
}
fn accidental(s: &str) -> (i32, &str) {
    match s.as_bytes().first() {
        Some(b'b') => (-1, &s[1..]),
        Some(b'#') => (1, &s[1..]),
        _ => (0, s),
    }
}
fn closest(index: i32, pitch: i32) -> (i32, i32) {
    let mut i = index;
    while (pitch - natural(i)).abs() > 1 {
        i += (pitch - natural(i)).signum();
    }
    (i, pitch - natural(i))
}
fn chord(text: &str, steps: i32, shift: i32) -> String {
    text.split('/')
        .map(|part| {
            let Some(&l @ b'A'..=b'G') = part.as_bytes().first() else {
                return part.to_owned();
            };
            let (acc, tail) = accidental(&part[1..]);
            let (i, a) = closest(degree(l) + steps, natural(degree(l)) + shift + acc);
            let mark = match a {
                1 => "#",
                -1 => "b",
                _ => "",
            };
            format!("{}{mark}{tail}", symbol(i))
        })
        .collect::<Vec<_>>()
        .join("/")
}

#[derive(Default)]
struct Bar {
    read: HashMap<i32, i32>,
    written: HashMap<i32, i32>,
}
impl Bar {
    fn note(&mut self, token: &str, key: Key, shift: i32, octaves: i32) -> String {
        let rest = token.trim_start_matches(['^', '_', '=']);
        let Some(&letter @ (b'A'..=b'G' | b'a'..=b'g')) = rest.as_bytes().first() else {
            return token.into();
        };
        let mut prefix = &token[..token.len() - rest.len()];
        let height = i32::from(letter.is_ascii_lowercase()) + rest.matches('\'').count() as i32
            - rest.matches(',').count() as i32;
        let mut index = degree(letter) + 7 * height;
        if shift != 0 {
            if !prefix.is_empty() {
                let a = match prefix {
                    "^^" => 2,
                    "^" => 1,
                    "__" => -2,
                    "_" => -1,
                    _ => 0,
                };
                self.read.insert(index, a);
            }
            let acc = self
                .read
                .get(&index)
                .copied()
                .unwrap_or_else(|| signature(key.old, index));
            let (target, a) = closest(index + key.steps, natural(index) + acc + shift);
            let implied = self
                .written
                .get(&target)
                .copied()
                .unwrap_or_else(|| signature(key.new, target));
            prefix = if a == implied {
                ""
            } else {
                self.written.insert(target, a);
                match a {
                    1 => "^",
                    -1 => "_",
                    _ => "=",
                }
            };
            index = target;
        }
        let h = index.div_euclid(7) + octaves;
        let l = symbol(index);
        if h > 0 {
            format!(
                "{prefix}{}{}",
                l.to_ascii_lowercase(),
                "'".repeat((h - 1) as usize)
            )
        } else {
            format!("{prefix}{l}{}", ",".repeat((-h) as usize))
        }
    }
}

fn voice(line: &str) -> Option<&str> {
    line.trim_start()
        .strip_prefix("V:")?
        .split_whitespace()
        .next()
}
fn field(line: &str) -> bool {
    matches!(line.as_bytes(), [b'A'..=b'Z' | b'a'..=b'z', b':', ..])
}
impl ScoreEdit {
    /// Apply once, before planning. Retain the transformed score in the request.
    pub fn apply(&self, r: &mut Request) -> Result<()> {
        let score = r
            .score
            .as_deref()
            .ok_or_else(|| invalid("Score edits require a score or cover"))?;
        if !(-12..=12).contains(&self.semitones)
            || !(-2..=2).contains(&self.vocal_octaves)
            || self.speed.is_some_and(|v| !(0.5..=2.).contains(&v))
        {
            return Err(invalid(
                "Expected ±12 semitones, ±2 vocal octaves and speed 0.5–2",
            ));
        }
        let tempo = if let Some(speed) = self.speed {
            if r.bpm.is_some() {
                return Err(invalid("Choose either speed or BPM"));
            }
            let bpm = crate::options::score_fields(score)
                .get("bpm")
                .and_then(|v| v.parse::<f64>().ok())
                .ok_or_else(|| invalid("Changing speed requires a score tempo"))?;
            Some(bpm * speed)
        } else {
            r.bpm
        };
        let abc = self.transform(score, tempo)?;
        if let Some(speed) = self.speed {
            r.duration = r
                .duration
                .map(|s| ((s / speed * 100.).round() / 100.).min(r.max_duration));
        }
        if self.instrumental {
            r.lyrics = "[Instrumental]".into();
        }
        r.score = Some(abc);
        Ok(())
    }

    fn transform(&self, score: &str, tempo: Option<f64>) -> Result<String> {
        let re = Regex::new(
            r#""[^"]*"|![^!]*!|\+[^+]*\+|\[[A-Za-z]:[^\]]*\]|\(\d+(?::\d*)*|\||::+|(?:\^\^|__|[\^_=])?[A-Ga-g][,']*"#,
        )?;
        let mut voices = Vec::new();
        for line in score.lines() {
            let line = line.split('%').next().unwrap();
            if let Some(v) = voice(line) {
                voices.push((v, line));
            }
            for part in line.split("[V:").skip(1) {
                let info = part.split(']').next().unwrap();
                if let Some(v) = info.split_whitespace().next() {
                    voices.push((v, info));
                }
            }
        }
        let vocal = voices.iter().find(|(_, s)| {
            let s = s.to_ascii_lowercase();
            s.contains("voice") || s.contains("vocal")
        });
        let first = voices.first().map_or("", |(id, _)| *id);
        let target = vocal.map_or(first, |(id, _)| *id);
        let rename = self.instrumental && vocal.is_some();
        let alias = (2..)
            .map(|i| format!("Ins{i}"))
            .find(|v| !voices.iter().any(|(id, _)| id == v))
            .unwrap();
        let mut active = first.to_string();
        let mut body = false;
        let mut lines = Vec::new();
        let mut keys = HashMap::new();
        let mut global = Key::shift("C", self.semitones).0;
        for raw in score.split('\n') {
            let (line, comment) = raw.find('%').map_or((raw, ""), |p| raw.split_at(p));
            let mut out = String::new();
            if let Some(k) = line.strip_prefix("K:") {
                let (key, moved) = Key::shift(k, self.semitones);
                global = key;
                keys.clear();
                if !body {
                    active = first.into();
                }
                body = true;
                out.push_str("K:");
                out.push_str(if self.semitones == 0 { k } else { &moved });
            } else if let Some(v) = voice(line) {
                active = v.into();
                if rename && active == target {
                    out = format!("V: {alias}");
                    if line.contains("clef=") {
                        out.push_str(&format!(
                            " clef=treble name=\"{alias} Melody\" snm=\"{alias}.\""
                        ));
                    }
                } else {
                    out.push_str(line);
                }
            } else if self.instrumental && (line.starts_with("w:") || line.starts_with("W:")) {
                continue;
            } else if !body || field(line) {
                out.push_str(line);
            } else {
                let mut bars = HashMap::<String, Bar>::new();
                for piece in re.split(line)? {
                    let t = piece.as_str();
                    let key = *keys.get(&active).unwrap_or(&global);
                    if t.starts_with("[V:")
                        && t.ends_with(']')
                        && let Some(v) = voice(&t[1..t.len() - 1])
                    {
                        active = v.into();
                        if rename && active == target {
                            out.push_str(&format!("[V:{alias}]"));
                            continue;
                        }
                    } else if t.starts_with("[K:") && t.ends_with(']') && self.semitones != 0 {
                        let (k, moved) = Key::shift(&t[3..t.len() - 1], self.semitones);
                        keys.insert(active.clone(), k);
                        bars.remove(&active);
                        out.push_str(&format!("[K:{moved}]"));
                        continue;
                    } else if t == "|" || t.starts_with("::") {
                        bars.remove(&active);
                    } else if matches!(t.as_bytes(), [b'"', b'A'..=b'G', .., b'"']) {
                        if self.melody_only {
                            continue;
                        }
                        if self.semitones != 0 {
                            out.push('"');
                            out.push_str(&chord(&t[1..t.len() - 1], key.steps, self.semitones));
                            out.push('"');
                            continue;
                        }
                    } else {
                        let octaves = if active == target {
                            self.vocal_octaves
                        } else {
                            0
                        };
                        if self.semitones != 0 || octaves != 0 {
                            out.push_str(&bars.entry(active.clone()).or_default().note(
                                t,
                                key,
                                self.semitones,
                                octaves,
                            ));
                            continue;
                        }
                    }
                    out.push_str(t);
                }
            }
            out.push_str(comment);
            lines.push(out);
        }
        let result = lines.join("\n");
        match tempo {
            Some(bpm) => crate::tempo::set_tempo(&result, bpm),
            None => Ok(result),
        }
    }
}

/// A cancelled generation can end in the middle of a measure.
pub(crate) fn complete(abc: &str) -> Option<&str> {
    let mut body = false;
    let mut note = false;
    let mut offset = 0;
    let mut end = None;
    for line in abc.split_inclusive('\n') {
        if line.starts_with("K:") {
            body = true;
        } else if body && !field(line.trim_start()) {
            let mut quoted = false;
            for (i, c) in line.char_indices() {
                match c {
                    '"' => quoted = !quoted,
                    _ if quoted => (),
                    '%' => break,
                    'A'..='G' | 'a'..='g' | 'z' | 'Z' => note = true,
                    '|' if note => {
                        let extra = usize::from(line[i + 1..].starts_with(['|', ']', ':']));
                        end = Some(offset + i + 1 + extra);
                    }
                    _ => (),
                }
            }
        }
        offset += line.len();
    }
    end.map(|n| &abc[..n])
}

#[cfg(test)]
mod tests {
    use super::*;
    const SCORE: &str = "X:1\nQ:1/4=90\nV: Vocal\nV: Ins\nK:C\n[V:Vocal]\"C/E\"CDEF|[V:Ins]C,D,E,F,| % C\nw: words\n";
    #[test]
    fn transpose_chords_and_vocal_register() -> Result<()> {
        let edit = ScoreEdit {
            semitones: 2,
            vocal_octaves: 1,
            ..Default::default()
        };
        let out = edit.transform(SCORE, None)?;
        assert!(
            out.contains("K:D\n[V:Vocal]\"D/F#\"defg|[V:Ins]D,E,F,G,| % C"),
            "{out}"
        );
        let s = ScoreEdit {
            semitones: 2,
            ..Default::default()
        }
        .transform("K:C\n^F F =F|F !abc! [K:G]F|", None)?;
        assert_eq!(s, "K:D\n^G G =G|G !abc! [K:A]G|");
        Ok(())
    }
    #[test]
    fn instrumental_remix_keeps_annotations_and_rescales_duration() -> Result<()> {
        let mut r = Request {
            score: Some(SCORE.replace("CDEF", "\"^soft\"CDEF")),
            duration: Some(12.),
            ..Default::default()
        };
        ScoreEdit {
            instrumental: true,
            melody_only: true,
            speed: Some(1.5),
            ..Default::default()
        }
        .apply(&mut r)?;
        assert_eq!(r.duration, Some(8.));
        assert_eq!(r.lyrics, "[Instrumental]");
        assert_eq!(
            r.score.unwrap(),
            "X:1\nQ:1/4=135\nV: Ins2\nV: Ins\nK:C\n[V:Ins2]\"^soft\"CDEF|[V:Ins]C,D,E,F,| % C\n"
        );
        Ok(())
    }
    #[test]
    fn partial_score_ignores_bars_in_comments_and_quotes() {
        assert_eq!(
            complete("X:1\nK:C\nC|] D \"A|\" % |"),
            Some("X:1\nK:C\nC|]")
        );
        assert_eq!(complete("K:C\n% C|\nV: Vocal\n\"Am|\""), None);
        assert_eq!(complete("C|"), None);
    }
}

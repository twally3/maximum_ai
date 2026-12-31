//! Export Flash's monophonic ABC voices without invoking a converter.
use super::*;
use std::fmt::Write;

const PPQ: u32 = 480;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScoreFormat {
    Abc,
    Midi,
    MusicXml,
}
impl std::str::FromStr for ScoreFormat {
    type Err = native::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "abc" => Ok(Self::Abc),
            "mid" | "midi" => Ok(Self::Midi),
            "xml" | "musicxml" => Ok(Self::MusicXml),
            _ => Err(invalid("Expected abc, midi or musicxml")),
        }
    }
}

#[derive(Default)]
struct Part {
    name: String,
    notes: Vec<Note>,
    accidentals: HashMap<i32, i32>,
    measure: usize,
}
struct Note {
    pitch: Option<(i32, i32)>,
    duration: u32,
    measure: usize,
    tie: bool,
    label: String,
}
struct Score {
    parts: Vec<Part>,
    bpm: f64,
    meter: (u32, u32),
    key: i32,
}

fn fraction(text: &str) -> Result<(u32, u32)> {
    let (a, b) = text
        .trim()
        .split_once('/')
        .ok_or_else(|| invalid("Missing ABC fraction"))?;
    let (a, b) = (a.parse()?, b.parse()?);
    if !(1..=255).contains(&a) || !(1..=255).contains(&b) {
        return Err(invalid("Invalid ABC fraction"));
    }
    Ok((a, b))
}
fn number(s: &mut &str) -> Result<Option<u32>> {
    let end = s.bytes().take_while(u8::is_ascii_digit).count();
    if end == 0 {
        return Ok(None);
    }
    let (n, next) = s.split_at(end);
    *s = next;
    Ok(Some(n.parse()?))
}
fn parse(abc: &str) -> Result<Score> {
    if abc.len() > 1_000_000 {
        return Err(invalid("ABC score is too large"));
    }
    if abc
        .chars()
        .any(|c| c.is_control() && !c.is_ascii_whitespace())
    {
        return Err(invalid("Control character in score"));
    }
    let bpm = crate::options::score_fields(abc)
        .get("bpm")
        .map(|s| s.parse::<f64>())
        .transpose()?
        .unwrap_or(120.);
    let mut score = Score {
        parts: Vec::new(),
        bpm,
        meter: (4, 4),
        key: 0,
    };
    let mut active = String::from("Melody");
    let mut unit = PPQ / 2;
    let mut body = false;
    let mut label = String::new();
    let mut events = 0;
    for line in abc.lines() {
        let mut s = line.split('%').next().unwrap().trim();
        if let Some(v) = voice(s) {
            active = v.to_owned();
            continue;
        }
        if let Some(k) = s.strip_prefix("K:") {
            score.key = Key::shift(k, 0).0.old;
            body = true;
            continue;
        }
        if let Some(v) = s.strip_prefix("M:") {
            score.meter = match v.trim() {
                "C" => (4, 4),
                "C|" => (2, 2),
                v => fraction(v)?,
            };
            continue;
        }
        if let Some(v) = s.strip_prefix("L:") {
            let (n, d) = fraction(v)?;
            unit = 4 * PPQ * n / d;
            continue;
        }
        if !body || field(s) {
            continue;
        }
        while !s.is_empty() {
            if let Some(rest) = s.strip_prefix("[V:") {
                let (name, rest) = rest
                    .split_once(']')
                    .ok_or_else(|| invalid("Unclosed ABC voice"))?;
                active = name.trim().to_owned();
                s = rest.trim_start();
                continue;
            }
            if let Some(rest) = s.strip_prefix('"') {
                let (name, rest) = rest
                    .split_once('"')
                    .ok_or_else(|| invalid("Unclosed chord name"))?;
                label = name.to_owned();
                s = rest.trim_start();
                continue;
            }
            if active.len() > 256 {
                return Err(invalid("Voice name too long"));
            }
            let index = score
                .parts
                .iter()
                .position(|p| p.name == active)
                .unwrap_or(score.parts.len());
            if index == score.parts.len() {
                if index >= 15 {
                    return Err(invalid("Too many score voices"));
                }
                score.parts.push(Part {
                    name: active.clone(),
                    ..Default::default()
                });
            }
            let part = &mut score.parts[index];
            if s.starts_with('|') || s.starts_with("[|") {
                if part.notes.last().is_some_and(|v| v.measure == part.measure) {
                    part.measure += 1;
                }
                part.accidentals.clear();
                s = s
                    .trim_start_matches('[')
                    .trim_start_matches('|')
                    .trim_start_matches(']')
                    .trim_start();
                continue;
            }
            let marks = s.len() - s.trim_start_matches(['_', '^', '=']).len();
            let (acc, rest) = s.split_at(marks);
            let Some(&letter) = rest.as_bytes().first() else {
                return Err(invalid("Incomplete note"));
            };
            if !matches!(letter,b'A'..=b'G'|b'a'..=b'g'|b'x'|b'z'|b'Z') {
                return Err(invalid(
                    "Use ABC export for notation outside the Flash note and rest grammar",
                ));
            }
            s = &rest[1..];
            let pitch = if matches!(letter, b'x' | b'z' | b'Z') {
                None
            } else {
                let mut degree = degree(letter) + 7 * i32::from(letter.is_ascii_lowercase());
                while s.starts_with([',', '\'']) {
                    degree += if s.starts_with(',') { -7 } else { 7 };
                    s = &s[1..];
                }
                if !acc.is_empty() {
                    part.accidentals.insert(
                        degree,
                        match acc {
                            "^" => 1,
                            "^^" => 2,
                            "=" => 0,
                            "_" => -1,
                            "__" => -2,
                            _ => return Err(invalid("Invalid accidental")),
                        },
                    );
                }
                let offset = part
                    .accidentals
                    .get(&degree)
                    .copied()
                    .unwrap_or_else(|| signature(score.key, degree));
                if !(0..=127).contains(&(60 + natural(degree) + offset)) {
                    return Err(invalid("Pitch exceeds MIDI range"));
                }
                Some((degree, offset))
            };
            let numerator = number(&mut s)?.unwrap_or(1);
            let mut denominator = 1u32;
            while let Some(rest) = s.strip_prefix('/') {
                s = rest;
                denominator = denominator
                    .checked_mul(number(&mut s)?.unwrap_or(2))
                    .ok_or_else(|| invalid("Length overflow"))?;
            }
            let multi = letter == b'Z';
            let beats = if multi {
                4 * PPQ * score.meter.0 / score.meter.1
            } else {
                unit
            };
            let duration = beats
                .checked_mul(if multi { 1 } else { numerator })
                .and_then(|v| v.checked_div(denominator))
                .filter(|v| *v > 0 && *v < 0x10000000)
                .ok_or_else(|| invalid("Invalid ABC note length"))?;
            let tie = s.starts_with('-');
            if tie {
                s = &s[1..];
            }
            let copies = if multi { numerator } else { 1 };
            events += u64::from(copies);
            if events > 200000 || copies == 0 {
                return Err(invalid("Invalid ABC event count"));
            }
            for i in 0..copies {
                if i != 0 {
                    part.measure += 1;
                }
                part.notes.push(Note {
                    pitch,
                    duration,
                    measure: part.measure,
                    tie,
                    label: std::mem::take(&mut label),
                });
            }
            s = s.trim_start();
        }
    }
    score.parts.retain(|p| !p.notes.is_empty());
    if score.parts.is_empty() {
        return Err(invalid("No score events"));
    }
    Ok(score)
}

fn vlq(out: &mut Vec<u8>, value: u32) {
    for shift in [21, 14, 7, 0] {
        if value >> shift != 0 || shift == 0 {
            out.push(((value >> shift) & 127) as u8 | if shift == 0 { 0 } else { 128 });
        }
    }
}
fn track(bytes: &mut Vec<u8>, mut events: Vec<u8>) {
    events.extend([0, 255, 47, 0]);
    bytes.extend(b"MTrk");
    bytes.extend((events.len() as u32).to_be_bytes());
    bytes.extend(events);
}
fn midi(score: &Score) -> Result<Vec<u8>> {
    let mut data = b"MThd\0\0\0\x06\0\x01".to_vec();
    data.extend((score.parts.len() as u16 + 1).to_be_bytes());
    data.extend((PPQ as u16).to_be_bytes());
    let micros = (60_000_000. / score.bpm).round() as u32;
    if !(1..=0xffffff).contains(&micros) {
        return Err(invalid("Tempo exceeds MIDI limits"));
    }
    let mut header = vec![0, 255, 81, 3];
    header.extend(&micros.to_be_bytes()[1..]);
    if score.meter.1.is_power_of_two() {
        header.extend([
            0,
            255,
            88,
            4,
            score.meter.0 as u8,
            score.meter.1.trailing_zeros() as u8,
            24,
            8,
        ]);
    }
    track(&mut data, header);
    for (i, p) in score.parts.iter().enumerate() {
        let channel = if i >= 9 { i + 1 } else { i } as u8;
        let mut events = vec![0, 255, 3];
        vlq(&mut events, p.name.len() as u32);
        events.extend(p.name.as_bytes());
        let mut sounding = None;
        for (pos, v) in p.notes.iter().enumerate() {
            if !v.label.is_empty() {
                events.extend([0, 255, 6]);
                vlq(&mut events, v.label.len() as u32);
                events.extend(v.label.as_bytes());
            }
            if let Some((degree, acc)) = v.pitch {
                let key = (60 + natural(degree) + acc) as u8;
                if sounding.is_none() {
                    events.extend([0, 144 + channel, key, 90]);
                }
                vlq(&mut events, v.duration);
                if v.tie && p.notes.get(pos + 1).is_some_and(|n| n.pitch == v.pitch) {
                    sounding = Some(key);
                    events.extend([255, 1, 0]);
                } else {
                    events.extend([128 + channel, key, 0]);
                    sounding = None;
                }
            } else {
                vlq(&mut events, v.duration);
                events.extend([255, 1, 0]);
            }
        }
        track(&mut data, events);
    }
    Ok(data)
}

fn escaped(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}
fn music_xml(score: &Score) -> Result<Vec<u8>> {
    let mut xml = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<score-partwise version=\"4.0\"><part-list>",
    );
    for (i, part) in score.parts.iter().enumerate() {
        write!(
            xml,
            "<score-part id=\"P{i}\"><part-name>{}</part-name></score-part>",
            escaped(&part.name)
        )?;
    }
    xml.push_str("</part-list>");
    for (i, part) in score.parts.iter().enumerate() {
        write!(xml, "<part id=\"P{i}\">")?;
        let mut measure = None;
        let mut tied = false;
        for (pos, n) in part.notes.iter().enumerate() {
            if measure != Some(n.measure) {
                if measure.is_some() {
                    xml.push_str("</measure>")
                }
                write!(xml, "<measure number=\"{}\">", n.measure + 1)?;
                if measure.is_none() {
                    write!(
                        xml,
                        "<attributes><divisions>{PPQ}</divisions><key><fifths>{}</fifths></key><time><beats>{}</beats><beat-type>{}</beat-type></time></attributes><sound tempo=\"{}\"/>",
                        score.key, score.meter.0, score.meter.1, score.bpm
                    )?;
                }
                measure = Some(n.measure);
            }
            if !n.label.is_empty() {
                write!(
                    xml,
                    "<direction><direction-type><words>{}</words></direction-type></direction>",
                    escaped(&n.label)
                )?;
            }
            xml.push_str("<note>");
            if let Some((d, a)) = n.pitch {
                write!(
                    xml,
                    "<pitch><step>{}</step><alter>{a}</alter><octave>{}</octave></pitch>",
                    symbol(d),
                    4 + d.div_euclid(7)
                )?;
            } else {
                xml.push_str("<rest/>");
            }
            write!(xml, "<duration>{}</duration>", n.duration)?;
            let next = n.pitch.is_some()
                && n.tie
                && part.notes.get(pos + 1).is_some_and(|v| v.pitch == n.pitch);
            if tied {
                xml.push_str("<tie type=\"stop\"/>")
            }
            if next {
                xml.push_str("<tie type=\"start\"/>")
            }
            if tied || next {
                xml.push_str("<notations>");
                if tied {
                    xml.push_str("<tied type=\"stop\"/>")
                }
                if next {
                    xml.push_str("<tied type=\"start\"/>")
                }
                xml.push_str("</notations>");
            }
            tied = next;
            xml.push_str("</note>");
        }
        xml.push_str("</measure></part>");
    }
    xml.push_str("</score-partwise>\n");
    Ok(xml.into_bytes())
}

/// Export the monophonic voices produced by Flash. ABC passthrough preserves
/// arbitrary annotations, including notation outside the supported subset.
pub fn encode_score(abc: &str, format: ScoreFormat) -> Result<Vec<u8>> {
    match format {
        ScoreFormat::Abc => Ok(abc.as_bytes().to_vec()),
        ScoreFormat::Midi => midi(&parse(abc)?),
        ScoreFormat::MusicXml => music_xml(&parse(abc)?),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exports_voices_ties_and_key_signature() -> Result<()> {
        let abc =
            "X:1\nM:3/4\nL:1/8\nQ:1/4=100\nK:G\nV: Voice\n\"C&F\"F2-F2=FF|F/2 z/2\nV: Ins\nZ2|";
        let data = encode_score(abc, ScoreFormat::Midi)?;
        assert_eq!(&data[..14], b"MThd\0\0\0\x06\0\x01\0\x03\x01\xe0");
        assert_eq!(data.windows(3).filter(|v| *v == [144, 66, 90]).count(), 2);
        assert_eq!(data.windows(3).filter(|v| *v == [144, 65, 90]).count(), 2);
        let xml = String::from_utf8(encode_score(abc, ScoreFormat::MusicXml)?)?;
        assert!(
            xml.contains("C&amp;F")
                && xml.contains("<tie type=\"stop\"/>")
                && xml.contains("<duration>120</duration>")
        );
        assert_eq!(xml.matches("<duration>1440</duration>").count(), 2);
        Ok(())
    }
    #[test]
    fn rejects_invalid_or_unsupported_notation() {
        for notes in ["[CEG]", "C/0", "Z999999", "^", "🙂", "C999999999999999"] {
            assert!(encode_score(&format!("K:C\n{notes}"), ScoreFormat::Midi).is_err());
        }
    }
}

//! Tempo changes and beat counting for ABC scores. The model understands
//! integer note lengths. Leave more complex notation intact on fallback.
use crate::{Result, invalid, options::score_fields};
use native::icu::Regex;
use std::collections::{HashMap, HashSet};

fn tempo(abc: &str) -> Option<f64> {
    score_fields(abc).get("bpm")?.parse().ok()
}

pub(crate) fn set_tempo(abc: &str, bpm: f64) -> Result<String> {
    let Some(old) = tempo(abc) else {
        if !abc.lines().any(|s| s.starts_with("Q:"))
            && let Some(key) = abc.lines().find(|s| s.starts_with("K:"))
        {
            return Ok(abc.replacen(key, &format!("Q:1/4={bpm}\n{key}"), 1));
        }
        return Ok(abc.into());
    };
    if (old - bpm).abs() < 0.1 {
        return Ok(abc.into());
    }
    let re = Regex::new(r"(?m)(?:^|\[)Q:\h*(?:\d+/\d+\h*=\h*)?\d+(?:\.\d+)?")?;
    let mut out = String::new();
    for piece in re.split(abc)? {
        if piece.starts_with("Q:") || piece.starts_with("[Q:") {
            let label = piece.trim_end_matches(|v: char| v.is_ascii_digit() || v == '.');
            if let Ok(value) = piece[label.len()..].parse::<f64>() {
                out.push_str(label);
                out.push_str(&((value * bpm / old * 10.).round_ties_even() / 10.).to_string());
                continue;
            }
        }
        out.push_str(&piece)
    }
    Ok(out)
}

/// Return the score and its effective playback rate. Count half or twice as
/// many beats if that keeps the melody nearer its original pace.
pub fn retime(abc: &str, bpm: f64) -> Result<(String, f64)> {
    if !(0.08..=300.).contains(&bpm) {
        return Err(invalid("Invalid remix BPM"));
    }
    let old = tempo(abc).ok_or_else(|| invalid("Remix requires a score tempo"))?;
    let ratio = bpm / old;
    let pace = if ratio > std::f64::consts::SQRT_2 {
        0.5
    } else if ratio < std::f64::consts::FRAC_1_SQRT_2 {
        2.
    } else {
        1.
    };
    let counted = if pace != 1. { recount(abc, pace) } else { None };
    let new = if counted.is_some() { bpm } else { bpm * pace };
    Ok((
        set_tempo(counted.as_deref().unwrap_or(abc), new)?,
        ratio * pace,
    ))
}

fn fraction(s: &str) -> Option<(usize, usize)> {
    let (a, b) = s.trim().split_once('/')?;
    let a = a.parse().ok()?;
    let b = b.parse().ok()?;
    ((1..=1024).contains(&a) && (1..=1024).contains(&b)).then_some((a, b))
}

fn recount(abc: &str, pace: f64) -> Option<String> {
    let unit = abc.lines().find(|l| l.starts_with("L:"))?;
    let (1, d) = fraction(&unit[2..])? else {
        return None;
    };
    let metre = abc.lines().find(|l| l.starts_with("M:"))?;
    let longer = pace == 0.5 && d <= 16;
    let mut counted = abc.to_owned();
    if !longer {
        counted = counted.replacen(unit, &format!("L:1/{}", (d as f64 * pace) as usize), 1)
    }
    let simple = abc.matches("M:").count() == 1 && abc.matches("L:").count() == 1;
    let change = match (fraction(&metre[2..])?, pace) {
        ((2, 4), 0.5) if simple => Some("M:4/4"),
        ((4, 4), 2.) if simple => Some("M:2/4"),
        _ => None,
    };
    if let Some(new) = change {
        counted = counted.replacen(metre, new, 1);
        if !longer {
            return Some(counted);
        }
    } else if pace == 2. {
        return None;
    }
    let re = Regex::new(r#""[^"]*"|(?:\^\^|__|[\^_=])?(?:z|[A-Ga-g][,']*)\d*-?|\s+"#).ok()?;
    let mut body = false;
    let mut out = String::new();
    let mut voice = "";
    let mut meters = HashMap::new();
    let mut begun = HashSet::new();
    let initial = fraction(&metre[2..])?;
    for line in counted.lines() {
        if !body || line.starts_with('%') || line.trim().is_empty() {
            body |= line.starts_with("K:");
            out.push_str(line);
        } else if line.starts_with("V:") {
            voice = line;
            out.push_str(line);
        } else if let Some(m) = line.strip_prefix("M:") {
            meters.insert(voice, fraction(m)?);
            out.push_str(line);
        } else {
            let (a, b) = *meters.get(voice).unwrap_or(&initial);
            let full = a * d * if longer { 2 } else { 1 };
            if change.is_none() && !full.is_multiple_of(2 * b) {
                return None;
            }
            let split = change.is_none().then_some(full / (2 * b));
            let mut bars = Vec::new();
            for bar in line
                .trim()
                .strip_suffix(']')
                .unwrap_or(line.trim())
                .strip_suffix('|')?
                .split('|')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let first = begun.insert(voice);
                if let Some(rest) = bar.strip_prefix('Z') {
                    let count = if rest.is_empty() {
                        1
                    } else {
                        rest.parse::<usize>().ok()?
                    };
                    let n = count.checked_mul(if split.is_some() { 2 } else { 1 })?;
                    bars.push(if n == 1 { "Z".into() } else { format!("Z{n}") });
                } else {
                    bars.extend(rewrite_bar(&re, bar, first, longer, split)?);
                }
            }
            for (i, group) in bars.chunks(4).enumerate() {
                if i > 0 {
                    out.push('\n');
                    if !voice.is_empty() {
                        out.push_str(voice);
                        out.push('\n')
                    }
                }
                out.push_str(&group.join("|"));
                out.push('|');
            }
        }
        out.push('\n');
    }
    body.then_some(out)
}

fn rewrite_bar(
    re: &Regex,
    s: &str,
    first: bool,
    longer: bool,
    half: Option<usize>,
) -> Option<Vec<String>> {
    let mut notes = Vec::new();
    let mut labels = String::new();
    let mut duration = 0usize;
    for t in re.split_exact(s).ok()? {
        if t.starts_with('"') {
            labels.push_str(&t);
            continue;
        }
        if t.trim().is_empty() {
            continue;
        }
        let v = t.trim_end_matches('-');
        let head = v.trim_end_matches(|c: char| c.is_ascii_digit());
        let name = head.trim_start_matches(['^', '_', '=']);
        let length = if v == head {
            1
        } else {
            v[head.len()..].parse::<usize>().ok()?
        };
        let length = length.checked_mul(if longer { 2 } else { 1 })?;
        duration = duration.checked_add(length)?;
        notes.push((
            std::mem::take(&mut labels),
            head[..head.len() - name.len()].to_string(),
            name.to_string(),
            length,
            v != t,
        ));
    }
    if notes.is_empty() || !labels.is_empty() {
        return None;
    }
    if let Some(h) = half
        && duration <= h
    {
        let rest = (
            String::new(),
            String::new(),
            "z".to_string(),
            2 * h - duration,
            false,
        );
        notes.insert(if first { 0 } else { notes.len() }, rest);
    }
    let mut bars = vec![String::new()];
    let mut chord = String::new();
    let mut altered = HashMap::new();
    let mut at = 0;
    for (mut label, mut accidental, name, mut length, tie) in notes {
        let harmony: String = label
            .split_inclusive('"')
            .collect::<Vec<_>>()
            .chunks(2)
            .filter_map(|pair| {
                let value = pair.get(1)?;
                matches!(value.as_bytes().first(), Some(b'A'..=b'G')).then(|| format!("\"{value}"))
            })
            .collect();
        if !harmony.is_empty() {
            chord.clone_from(&harmony)
        }
        if !accidental.is_empty() {
            altered.insert(name.clone(), accidental.clone());
        }
        if let Some(h) = half {
            if at < h && at + length > h {
                let n = h - at;
                bars[0].push_str(&format!(
                    "{label}{accidental}{name}{}{}",
                    units(n),
                    if name == "z" { "" } else { "-" }
                ));
                label.clear();
                length -= n;
                at = h;
            }
            if at >= h {
                if bars.len() == 1 {
                    bars.push(String::new());
                    if label.is_empty() || harmony.is_empty() {
                        label.insert_str(0, &chord)
                    }
                }
                if let Some(a) = altered.remove(&name) {
                    accidental = a
                }
            }
        }
        bars.last_mut()?.push_str(&format!(
            "{label}{accidental}{name}{}{}",
            units(length),
            if tie { "-" } else { "" }
        ));
        at += length;
    }
    Some(bars)
}
fn units(n: usize) -> String {
    if n > 1 { n.to_string() } else { String::new() }
}

#[test]
fn preserve_melody_at_double_and_half_tempo() -> Result<()> {
    let abc = "M:4/4\nL:1/16\nQ:1/4=72\nK:C\n\"D\"^F12A4|Z|";
    let (faster, pace) = retime(abc, 144.)?;
    assert_eq!(pace, 1.);
    assert!(faster.contains("\"D\"^F16-|\"D\"^F8A8|Z2|"), "{faster}");
    let (slower, pace) = retime(abc, 36.)?;
    assert_eq!(pace, 1.);
    assert!(slower.starts_with("M:2/4\nL:1/32\nQ:1/4=36"));
    assert_eq!(
        set_tempo("Q:3/8=60\nK:C\nC[Q:1/4=90]D|", 120.)?,
        "Q:3/8=80\nK:C\nC[Q:1/4=120]D|"
    );
    Ok(())
}

//! Passage selection uses the reference's 10 ms power measurements. Bounds
//! are returned in sample frames, aligned to the DiT's pairs of latent rows.
use crate::{RATE, Result, Tensor, invalid};
use std::ops::Range;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReferenceKind {
    Style,
    Voice,
}

#[cfg(any(feature = "metal", test))]
impl ReferenceKind {
    // Match the clip descriptions in ACE's engine.make_reference.
    pub(crate) fn tokenizer_text(self, words: &str) -> (&'static str, &str) {
        match self {
            Self::Voice => (
                "Solo singing voice, a cappella, no instruments",
                words.trim(),
            ),
            Self::Style => ("A song", ""),
        }
    }
}

#[test]
fn reference_tokenizer_prompts() {
    let words = "  First line\nSecond line\n";
    assert_eq!(
        ReferenceKind::Voice.tokenizer_text(words),
        (
            "Solo singing voice, a cappella, no instruments",
            "First line\nSecond line"
        )
    );
    assert_eq!(ReferenceKind::Style.tokenizer_text(words), ("A song", ""));
}

pub fn reference_window(
    audio: &Tensor,
    kind: ReferenceKind,
    start: Option<f64>,
) -> Result<Range<usize>> {
    select(audio, kind, start, &[])
}

pub(crate) fn select(
    audio: &Tensor,
    kind: ReferenceKind,
    start: Option<f64>,
    words: &[Range<usize>],
) -> Result<Range<usize>> {
    const HOP: usize = RATE / 100;
    const SHORT: usize = 300;
    const LONG: usize = 2000;
    if audio.cols != 2
        || audio.rows < 3 * RATE
        || audio.rows.checked_mul(2) != Some(audio.data.len())
        || !audio.finite()
    {
        return Err(invalid(
            "A reference needs at least three seconds of finite stereo audio",
        ));
    }
    let power: Vec<f64> = audio
        .data
        .as_chunks::<{ 2 * HOP }>()
        .0
        .iter()
        .map(|x| x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / (2 * HOP) as f64 + 1e-12)
        .collect();
    let n = power.len();
    let first = start.map(|s| (s * 100.) as usize);
    if start.is_some_and(|s| !s.is_finite() || s < 0.) || first.is_some_and(|i| i > n - SHORT) {
        return Err(invalid(
            "Start the reference at least three seconds before the end",
        ));
    }
    let mut level: Vec<_> = power.iter().map(|x| 10. * x.log10()).collect();
    level.sort_unstable_by(f64::total_cmp);
    let p = (n - 1) * 9;
    let i = p / 10;
    let threshold = (level[i] + (level[i + 1] - level[i]) * (p % 10) as f64 / 10. - 25.).max(-60.);
    let mut count = vec![0usize];
    let mut sum = vec![0.];
    for &x in &power {
        count.push(count.last().unwrap() + usize::from(10. * x.log10() > threshold));
        sum.push(sum.last().unwrap() + x);
    }
    if count[n] == 0 {
        return Err(invalid("Silent reference recording"));
    }
    let (begin, end) = match kind {
        ReferenceKind::Style => {
            let begin = first.unwrap_or_else(|| {
                (0..=n.saturating_sub(LONG))
                    .rev()
                    .max_by(|&a, &b| {
                        let energy = |i: usize| sum[(i + LONG).min(n)] - sum[i];
                        energy(a).total_cmp(&energy(b))
                    })
                    .unwrap()
            });
            (begin, (begin + LONG).min(n))
        }
        ReferenceKind::Voice => {
            // Reward audible passages with recognized words. A half second
            // either side allows gaps between successive words.
            let mut known = vec![words.is_empty(); n];
            for word in words {
                let a = (word.start / 10).saturating_sub(50).min(n);
                let b = (word.end / 10 + 50).min(n);
                if a < b {
                    known[a..b].fill(true)
                }
            }
            let mut worth = vec![0i64];
            for (i, &heard) in known.iter().enumerate() {
                let active = (count[i + 1] - count[i]) as i64;
                worth.push(worth[i] + if heard { active } else { -active });
            }
            let mut best = None;
            for end in SHORT..=n {
                if count[end] == count[end - 1] || count[(end + 30).min(n)] != count[end] {
                    continue;
                }
                let begin = first.unwrap_or_else(|| (end + 8).saturating_sub(LONG));
                if end < begin + SHORT || end > begin + LONG {
                    continue;
                }
                let active = worth[end] - worth[begin];
                if best.is_none_or(|(_, _, a)| active > a) {
                    best = Some((begin, end, active))
                }
            }
            if best.is_none() && first.is_some() {
                return Err(invalid("No vocal pause within 20 seconds of this start"));
            }
            let (mut begin, end, _) = best.unwrap_or(((n + 8).saturating_sub(LONG), n, 0));
            if count[end] - count[begin] < SHORT / 2 {
                return Err(invalid("Too little singing for a voice reference"));
            }
            if first.is_none()
                && let Some(i) =
                    (begin..end.saturating_sub(800)).find(|&i| count[i] == count[i + 1])
            {
                begin = i
            }
            (begin, (end + 8).min(n))
        }
    };
    let a = begin / 4;
    let b = end.div_ceil(4).min(a + 500).min(audio.rows / 1920);
    Ok(a * 1920..(a + (b - a) / 2 * 2) * 1920)
}

#[test]
fn select_passages() -> Result<()> {
    let mut audio = Tensor::from_vec(RATE * 24, 2, vec![0.; RATE * 48])?;
    assert!(reference_window(&audio, ReferenceKind::Style, None).is_err());
    audio.data[RATE * 6..RATE * 46].fill(0.5);
    assert_eq!(
        reference_window(&audio, ReferenceKind::Style, None)?,
        3 * RATE..23 * RATE
    );
    assert!(reference_window(&audio, ReferenceKind::Voice, Some(0.)).is_err());
    assert_eq!(
        reference_window(&audio, ReferenceKind::Voice, Some(5.))?,
        5 * RATE..23 * RATE + 3840
    );
    assert!(reference_window(&audio, ReferenceKind::Style, Some(f64::NAN)).is_err());
    Ok(())
}

/// A line of vocals with millisecond offsets in the original recording.
#[cfg(feature = "covers")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LyricLine {
    pub start_ms: u32,
    pub end_ms: u32,
    pub text: String,
}

/// Group the recognizer's words by punctuation, pause and display width.
#[cfg(feature = "covers")]
pub fn lyric_lines(words: &[parakeet::Word]) -> Vec<LyricLine> {
    lines(words.iter())
}

#[cfg(feature = "covers")]
fn lines<'a>(words: impl Iterator<Item = &'a parakeet::Word>) -> Vec<LyricLine> {
    let closed = |c| matches!(c, 'ぁ'..='ヿ' | '㐀'..='鿿' | '豈'..='﫿');
    let wide = |c| closed(c) || matches!(c, '가'..='힯');
    let punctuation = |c| ".,;:!?。，、！？；：।॥".contains(c);
    let mut result: Vec<LyricLine> = Vec::new();
    for word in words {
        let text = word.text.trim();
        let Some(first) = text.chars().next() else {
            continue;
        };
        if let Some(line) = result.last_mut() {
            let last = line.text.chars().next_back().unwrap();
            let space = !(punctuation(first) || closed(last) && closed(first));
            let len = line.text.chars().count() + usize::from(space) + text.chars().count();
            let limit = if line.text.chars().chain(text.chars()).any(wide) {
                24
            } else {
                64
            };
            if punctuation(first)
                || (word.start_ms.saturating_sub(line.end_ms) <= 800
                    && len <= limit
                    && !punctuation(last))
            {
                if space {
                    line.text.push(' ');
                }
                line.text.push_str(text);
                line.end_ms = word.end_ms;
                continue;
            }
        }
        result.push(LyricLine {
            start_ms: word.start_ms,
            end_ms: word.end_ms,
            text: text.into(),
        });
    }
    result
}

#[cfg(all(feature = "covers", feature = "metal"))]
pub(crate) fn words(words: &[parakeet::Word], range: Range<usize>) -> String {
    lines(words.iter().filter(|word| {
        let middle = (word.start_ms as usize + word.end_ms as usize) * RATE / 2000;
        range.contains(&middle)
    }))
    .into_iter()
    .map(|line| line.text)
    .collect::<Vec<_>>()
    .join("\n")
}

#[cfg(all(feature = "covers", feature = "metal", test))]
#[test]
fn include_words_by_midpoint() {
    let word = |s: &str, start_ms| parakeet::Word {
        text: s.into(),
        start_ms,
        end_ms: start_ms + 200,
    };
    let recognized = [
        word("before", 0),
        word("on", 900),
        word("time", 1200),
        word("after", 1900),
    ];
    assert_eq!(words(&recognized, RATE..2 * RATE), "on time");
    let lyrics = lyric_lines(&[
        word("One", 0),
        word(",", 250),
        word("夜", 500),
        word("空", 800),
        word("Three", 2000),
    ]);
    assert_eq!(lyrics.len(), 3);
    assert_eq!(lyrics[0].text, "One,");
    assert_eq!(
        lyrics[1],
        LyricLine {
            start_ms: 500,
            end_ms: 1000,
            text: "夜空".into()
        }
    );
    assert_eq!(
        lyric_lines(&[word(&"가".repeat(23), 0), word("나", 250)]).len(),
        2
    );
}

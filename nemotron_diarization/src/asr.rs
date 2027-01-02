//! Assign each recognized word to the strongest active speaker over its time span.
use crate::{Frame, Result, Word, probabilities};
use native::invalid;

/// Borrow a loaded recognizer so callers can reuse its weights across recordings.
pub enum Recognizer<'a> {
    #[cfg(feature = "nemotron")]
    Nemotron {
        model: &'a nemotron::Model,
        language: &'a str,
    },
    #[cfg(feature = "parakeet")]
    Parakeet(&'a parakeet::Parakeet),
}

impl Recognizer<'_> {
    pub fn transcribe(&self, audio: &[f32], logits: &[Frame], threshold: f32) -> Result<Vec<Word>> {
        if logits.len() != audio.len() / crate::HOP {
            return Err(invalid("expected one diarization frame per 10 ms of audio"));
        }
        if !(0.0..=1.).contains(&threshold) {
            return Err(invalid("threshold must be between 0 and 1"));
        }
        let word = |text, start, end| Word {
            text,
            start,
            end,
            speaker: assign(logits, start, end, threshold),
        };
        Ok(match self {
            #[cfg(feature = "nemotron")]
            Self::Nemotron { model, language } => model
                .transcribe(audio, language)?
                .words
                .into_iter()
                .map(|w| word(w.text, w.start, w.end))
                .collect(),
            #[cfg(feature = "parakeet")]
            Self::Parakeet(model) => model
                .transcribe(audio)?
                .words
                .into_iter()
                .map(|w| word(w.text, w.start_ms as f64 / 1000., w.end_ms as f64 / 1000.))
                .collect(),
        })
    }
}

fn assign(logits: &[Frame], start: f64, end: f64, threshold: f32) -> Option<usize> {
    let mut scores = [0f64; 8];
    let start = start * 100.;
    let end = end * 100.;
    let first = (start.floor() as usize).min(logits.len());
    let last = (end.ceil() as usize).min(logits.len());
    for (offset, frame) in logits[first..last.max(first)].iter().enumerate() {
        let t = (first + offset) as f64;
        let overlap = (t + 1.).min(end) - t.max(start);
        for (score, p) in scores.iter_mut().zip(probabilities(*frame)) {
            if p > threshold {
                *score += p as f64 * overlap;
            }
        }
    }
    let mut best = None;
    let mut max = 0.;
    for (i, score) in scores.into_iter().enumerate() {
        if score > max {
            best = Some(i);
            max = score;
        }
    }
    best
}

#[test]
fn word_overlap_is_weighted_and_silence_is_unassigned() {
    let mut frames = [[0.; 8]; 4];
    frames[0][2] = 2.;
    frames[1][1] = 1.;
    frames[1][2] = 0.5;
    assert_eq!(assign(&frames, 0., 0.02, 0.5), Some(2));
    assert_eq!(assign(&frames, 0.0099, 0.02, 0.5), Some(1));
    assert_eq!(assign(&frames, 0.02, 0.08, 0.5), None);
}

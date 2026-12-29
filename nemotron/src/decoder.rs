use crate::{Model, math};

// Validated by the frontend (160 samples per hop) and encoder (8x subsampling).
const FRAME_SAMPLES: usize = 160 * 8;
const RATE: f64 = 16000.;

/// A recognized word with frame-based times in seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
}
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Transcript {
    pub text: String,
    pub words: Vec<Word>,
    pub languages: Vec<String>,
    pub tokens: Vec<usize>,
}
#[derive(Default)]
pub(crate) struct Decoder {
    h: Vec<Vec<f32>>,
    c: Vec<Vec<f32>>,
    candidate_h: Vec<Vec<f32>>,
    candidate_c: Vec<Vec<f32>>,
    prev: usize,
    pred: Option<Vec<f32>>,
    result: Transcript,
    word: Option<Word>,
    boundary: bool,
    has_content: bool,
    last_punctuation: bool,
}
impl Decoder {
    pub fn new(m: &Model) -> Self {
        let zero = vec![vec![0.; m.cfg.hidden]; m.cfg.rnn_layers];
        Self {
            h: zero.clone(),
            c: zero.clone(),
            candidate_h: zero.clone(),
            candidate_c: zero,
            prev: m.cfg.blank,
            pred: None,
            ..Default::default()
        }
    }
    fn predict(&mut self, m: &Model) {
        let hidden = m.cfg.hidden;
        let embed = m.w("decoder.prediction.embed.weight");
        let mut input = embed[self.prev * hidden..(self.prev + 1) * hidden].to_vec();
        for l in 0..m.cfg.rnn_layers {
            let base = "decoder.prediction.dec_rnn.lstm";
            let mut gates = m.linear(&format!("{base}.ih_l{l}"), &input);
            let hh = m.linear(&format!("{base}.hh_l{l}"), &self.h[l]);
            math::add(&mut gates, &hh, 1.);
            for c in 0..hidden {
                let i = math::sigmoid(gates[c]);
                let f = math::sigmoid(gates[hidden + c]);
                let g = gates[2 * hidden + c].tanh();
                let o = math::sigmoid(gates[3 * hidden + c]);
                self.candidate_c[l][c] = f * self.c[l][c] + i * g;
                self.candidate_h[l][c] = o * self.candidate_c[l][c].tanh();
            }
            input = self.candidate_h[l].clone();
        }
        self.pred = Some(m.linear("joint.pred", &input));
    }
    pub fn step(&mut self, m: &Model, enc: &[f32], offset: usize) {
        let d = m.cfg.joint;
        let frames = enc.len() / d;
        let mut t = 0;
        let mut symbols = 0;
        while t < frames {
            if self.pred.is_none() {
                self.predict(m);
            }
            // Speculate a modest frame run to turn decoder GEMVs into GEMMs without
            // evaluating the entire utterance again after each emitted symbol.
            let take = (frames - t).min(16);
            let pred = self.pred.as_ref().unwrap();
            let mut act = vec![0.; take * d];
            for i in 0..take {
                for c in 0..d {
                    act[i * d + c] = (enc[(t + i) * d + c] + pred[c]).max(0.);
                }
            }
            let logits = m.linear("joint.joint_net.2", &act);
            let vocab = m.cfg.blank + 1;
            let mut emitted = None;
            for i in 0..take {
                let row = &logits[i * vocab..(i + 1) * vocab];
                let id = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                    .unwrap()
                    .0;
                if id != m.cfg.blank {
                    emitted = Some((i, id));
                    break;
                }
            }
            if let Some((skip, id)) = emitted {
                if skip > 0 {
                    symbols = 0;
                }
                t += skip;
                self.present(&m.vocab[id], id, offset + t);
                std::mem::swap(&mut self.h, &mut self.candidate_h);
                std::mem::swap(&mut self.c, &mut self.candidate_c);
                self.prev = id;
                self.pred = None;
                symbols += 1;
                if symbols >= m.cfg.max_symbols {
                    t += 1;
                    symbols = 0;
                }
            } else {
                t += take;
                symbols = 0;
            }
        }
    }
    fn present(&mut self, piece: &str, id: usize, frame: usize) {
        self.result.tokens.push(id);
        if piece.starts_with('<') && piece.ends_with('>') {
            let tag = &piece[1..piece.len() - 1];
            if tag != "unk" && !self.result.languages.iter().any(|s| s == tag) {
                self.result.languages.push(tag.to_owned());
            }
            return;
        }
        let text = piece.replace('▁', " ");
        let stripped = text.trim();
        if stripped.is_empty() {
            self.boundary = true;
            return;
        }
        let punctuation = (stripped.len() <= 3 && stripped.chars().all(|c| ".,!?;:".contains(c)))
            || matches!(
                stripped,
                "।" | "॥" | "。" | "、" | "！" | "？" | "，" | "،" | "؟"
            );
        if punctuation {
            if !self.has_content || self.last_punctuation {
                return;
            }
            self.last_punctuation = true;
        } else {
            self.has_content = true;
            self.last_punctuation = false;
        }
        let new_word = piece.starts_with('▁') || self.boundary;
        if new_word && !punctuation {
            self.flush_word();
        }
        let seconds = frame as f64 * FRAME_SAMPLES as f64 / RATE;
        if self.word.is_none() {
            self.word = Some(Word {
                text: String::new(),
                start: seconds,
                end: seconds,
            });
        }
        let w = self.word.as_mut().unwrap();
        w.text.push_str(stripped);
        if !punctuation {
            w.end = seconds + FRAME_SAMPLES as f64 / RATE;
            self.boundary = false;
        }
        if !self.result.text.is_empty() && new_word && !punctuation {
            self.result.text.push(' ');
        }
        self.result.text.push_str(stripped);
    }
    fn flush_word(&mut self) {
        if let Some(w) = self.word.take() {
            self.result.words.push(w);
        }
    }
    // Emission only appends to this string, including within a word.
    pub fn text(&self) -> &str {
        &self.result.text
    }
    pub fn partial(&self) -> Transcript {
        let mut r = self.result.clone();
        if let Some(w) = &self.word {
            r.words.push(w.clone());
        }
        r
    }
    pub fn finish(&mut self, samples: usize) -> &Transcript {
        self.flush_word();
        // Padding can emit a final token beyond the audio. Constrain that
        // interval to the last real encoder frame, including partial frames.
        let duration = samples as f64 / RATE;
        let last_frame = (samples.saturating_sub(1) / FRAME_SAMPLES * FRAME_SAMPLES) as f64 / RATE;
        for word in &mut self.result.words {
            word.start = word.start.min(last_frame);
            word.end = word.end.min(duration);
        }
        &self.result
    }
}

#[test]
fn partial_words_tags_and_padding_do_not_duplicate_or_extend_final_words() {
    let mut d = Decoder::default();
    d.present("<en-US>", 1, 0);
    d.present("▁Wel", 2, 0);
    assert_eq!(d.partial().words[0].text, "Wel");
    d.present("come", 3, 1);
    d.present("▁", 4, 1);
    d.present("home", 5, 3);
    d.present(".", 6, 4);
    d.present(".", 6, 4);
    d.present("<en-US>", 1, 4);
    let result = d.finish(3000).clone();
    assert_eq!(result.tokens, [1, 2, 3, 4, 5, 6, 6, 1]);
    assert_eq!(result.text, "Welcome home.");
    assert_eq!(result.languages, ["en-US"]);
    assert_eq!(result.words.len(), 2);
    assert_eq!(result.words[1].text, "home.");
    assert_eq!(result.words[1].start, 0.16);
    assert_eq!(result.words[1].end, 3000. / 16000.);
    assert_eq!(result, d.partial());
}

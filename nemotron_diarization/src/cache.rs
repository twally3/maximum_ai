//! Arrival-order speaker cache. Embeddings are from before the encoder.
use crate::{
    Frame, Result, STACK,
    network::{Network, WIDTH},
    probabilities,
};
use native::tensor::Tensor;
use std::f32::consts::LN_2;

const CAPACITY: usize = 264;
const BUDGET: usize = CAPACITY / 8 - 1; // reserve one silence slot per speaker

pub struct Cache {
    // [speaker cache | FIFO]. A step appends [chunk | lookahead].
    history: Tensor,
    cached: usize,
    compressed: Vec<Frame>,
    fifo: usize,
    period: usize,
}
impl Cache {
    pub fn new(offline: bool) -> Self {
        let (fifo, period) = if offline { (40, 300) } else { (264, 222) };
        Self {
            history: Tensor::zeros(0, WIDTH),
            cached: 0,
            compressed: vec![],
            fifo,
            period,
        }
    }

    fn popped(&self, len: usize) -> usize {
        if len <= self.fifo {
            0
        } else {
            (len - self.fifo).max(self.period).min(len)
        }
    }

    pub fn step(&mut self, model: &Network, chunk: &Tensor, score: usize) -> Result<Vec<Frame>> {
        let start = self.history.rows;
        let end = start + score;
        let popped = self.popped(end - self.cached);
        // Re-evaluate uncompressed history. Compressed frames are grouped by
        // speaker, so retain their original probabilities across steps.
        let first = if popped == 0 {
            start
        } else {
            self.compressed.len()
        };
        let mut input = self.history.clone();
        input.append(chunk);
        let mut logits = model.predict(input, first, end)?;
        self.history
            .data
            .extend_from_slice(&chunk.data[..score * WIDTH]);
        self.history.rows = end;
        if popped > 0 {
            self.cached += popped;
            if self.cached > CAPACITY {
                let mut probs = std::mem::take(&mut self.compressed);
                for group in logits[..(self.cached - first) * STACK]
                    .as_chunks::<STACK>()
                    .0
                {
                    let mut pooled = [0.; 8];
                    for frame in group {
                        for (p, value) in pooled.iter_mut().zip(probabilities(*frame)) {
                            *p += value / STACK as f32;
                        }
                    }
                    probs.push(pooled);
                }
                self.compress(&probs, &model.silence);
            }
        }
        logits.drain(..(start - first) * STACK);
        Ok(logits)
    }

    fn compress(&mut self, probs: &[Frame], silence: &[f32]) {
        let mut history = Tensor::zeros(CAPACITY + self.history.rows - self.cached, WIDTH);
        self.compressed.clear();
        for (slot, index) in select(probs).into_iter().enumerate() {
            let (embedding, p) = if index < self.cached {
                (self.history.row(index), probs[index])
            } else {
                (silence, [0.; 8])
            };
            history.row_mut(slot).copy_from_slice(embedding);
            self.compressed.push(p);
        }
        history.data[CAPACITY * WIDTH..].copy_from_slice(&self.history.data[self.cached * WIDTH..]);
        self.history = history;
        self.cached = CAPACITY;
    }
}

// Rank by log probability of just this speaker being active. The selected
// flat indices sort by speaker, then arrival. Missing slots trail all speakers.
fn select(probs: &[Frame]) -> Vec<usize> {
    let stride = probs.len() + 1;
    let mut candidates = Vec::new();
    for speaker in 0..8 {
        let mut scores = Vec::new();
        for (i, p) in probs.iter().enumerate() {
            if p[speaker] <= 0.5 {
                continue;
            }
            let complements = p.map(|x| (1. - x).max(0.25).ln());
            let score =
                p[speaker].ln() - complements[speaker] + complements.iter().sum::<f32>() + LN_2;
            scores.push((score, i));
        }
        if scores.iter().filter(|(s, _)| *s > 0.).count() >= BUDGET / 2 {
            scores.retain(|(s, _)| *s > 0.);
        }
        for (score, i) in &mut scores {
            if *i >= CAPACITY {
                *score += 0.05;
            }
        }
        scores.sort_by(|a, b| b.0.total_cmp(&a.0));
        // The strong boost preserves the ranking for the subsequent weak boost.
        for (rank, (mut score, i)) in scores.into_iter().enumerate() {
            if rank < BUDGET * 3 / 4 {
                score += 2. * LN_2;
            }
            if rank < BUDGET * 3 / 2 {
                score += LN_2;
            }
            candidates.push((score, speaker * stride + i));
        }
        candidates.push((f32::INFINITY, speaker * stride + probs.len()));
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut indices: Vec<_> = candidates
        .into_iter()
        .take(CAPACITY)
        .map(|(_, i)| i)
        .collect();
    indices.sort_unstable();
    indices.resize(CAPACITY, 8 * stride + probs.len());
    indices.into_iter().map(|i| i % stride).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overflow_policy() {
        let cache = Cache::new(true);
        assert_eq!(
            [40, 41, 340, 380].map(|n| cache.popped(n)),
            [0, 41, 300, 340]
        );
        let cache = Cache::new(false);
        assert_eq!([264, 270, 500].map(|n| cache.popped(n)), [0, 222, 236]);
    }
    #[test]
    fn grouped_chronologically_with_silence_and_fifo() {
        let mut p = vec![[0.; 8]; 300];
        p[1][1] = 0.95;
        p[15][0] = 0.7;
        p[16][0] = 0.99;
        let mut c = Cache::new(true);
        c.cached = 300;
        c.history = Tensor::zeros(302, WIDTH);
        for i in 0..302 {
            c.history.row_mut(i)[0] = i as f32;
        }
        c.compress(&p, &[-1.; WIDTH]);
        assert_eq!(c.history.rows, 266);
        assert_eq!(
            [0, 1, 2, 3, 4, 263, 264, 265].map(|i| c.history.row(i)[0]),
            [15., 16., -1., 1., -1., -1., 300., 301.]
        );
        assert_eq!(c.compressed[3], p[1]);
    }
}

use super::*;
use native::tensor::gemm_cpu;
use qwen3_tts::{
    nn::{self, Matrix},
    transformer::{Cache, Rng, sample},
};
const BOOK: usize = 2051;
const AUDIO: &str = "depth_decoder.model.embed_tokens.weight";
const PROJECT: &str = "depth_decoder.model.inputs_embeds_projector";

pub(super) fn depth_model() -> Result<Transformer> {
    let mut model = Transformer::qwen(
        Config {
            hidden: 1024,
            intermediate: 8192,
            layers: 12,
            heads: 8,
            kv_heads: 2,
            head_dim: 128,
            eps: 1e-5,
            theta: 500000.,
            window: None,
            activation: "silu".into(),
        },
        "depth_decoder.model",
    );
    model.qk_norm = false;
    // Llama 3 schedule with original context 16 and frequency factors 1/512, 1/128.
    model.set_frequencies(
        (0..64)
            .map(|i| {
                let f = 500000f32.powf(-(i as f32) / 64.);
                let wavelength = std::f32::consts::TAU / f;
                let blend =
                    ((16. / wavelength - 1. / 512.) / (1. / 128. - 1. / 512.)).clamp(0., 1.);
                f * ((1. - blend) / 32. + blend)
            })
            .collect(),
    )?;
    Ok(model)
}

fn choose(
    rows: &[f32],
    width: usize,
    g: &Generation,
    rng: &mut Rng,
    history: &[usize],
) -> Result<usize> {
    let mut branches = rows.chunks_exact(width);
    let mut scores = branches.next().unwrap().to_vec();
    if let Some((reference, instruction)) = g.dual_cfg {
        let r = branches.next().unwrap();
        let ins = branches.next().unwrap();
        for (i, v) in scores.iter_mut().enumerate() {
            *v += reference * (r[i] - *v) + instruction * (ins[i] - *v);
        }
    } else if let Some(negative) = branches.next() {
        for (x, n) in scores.iter_mut().zip(negative) {
            *x = n + g.cfg_scale * (*x - n);
        }
    }
    // IDs 2048..2050 are reserved. Only the backbone has an extra EOS class.
    scores[2048..BOOK].fill(f32::NEG_INFINITY);
    sample(
        &scores,
        if width == BOOK { &g.depth } else { &g.backbone },
        history,
        rng,
    )
}
struct Sequence {
    index: usize,
    caches: Vec<Cache>,
    inputs: Vec<Matrix>,
    history: Vec<usize>,
    rng: Rng,
}
fn last(x: &Matrix) -> Matrix {
    x.slice_rows(x.rows() - 1, x.rows())
}
impl Breeze {
    fn frame_embedding(&self, frame: &[usize]) -> Result<Matrix> {
        let table = self.weights.get(AUDIO)?;
        let mut x = vec![0.; 2048];
        for (i, id) in frame.iter().enumerate() {
            for (out, v) in x.iter_mut().zip(table.row(i * BOOK + id)?) {
                *out += v
            }
        }
        Ok(Matrix::vector(x).on_device(self.metal))
    }

    fn text(&self, s: &str) -> Result<Matrix> {
        if s.len() > 131072 {
            return Err(invalid("text too long"));
        }
        let ids = self.tokenizer.encode(s)?;
        if ids.len() > 2046 {
            return Err(invalid("text exceeds context"));
        }
        text::encode(&self.weights, &ids, self.metal)
    }
    fn reference_prefix(&self, r: &Request, reference: &Reference) -> Result<Matrix> {
        let mut prefix = self.text(&r.segment(reference.transcript.trim(), false))?;
        let mut audio = Matrix::zeros(0, 2048);
        for codes in reference
            .codes
            .data
            .as_chunks::<16>()
            .0
            .iter()
            .chain(std::iter::once(&[0; 16]))
        {
            audio.push(self.frame_embedding(codes)?.row(0))?;
        }
        prefix.append(&audio.on_device(self.metal))?;
        Ok(prefix)
    }

    fn prompt(&self, r: &Request, g: &Generation, prefix: &Matrix) -> Result<Vec<Matrix>> {
        let with_reference = |suffix: &Matrix| -> Result<Matrix> {
            let mut result = prefix.clone();
            result.append(suffix)?;
            Ok(result)
        };
        let target = self.text(&r.segment(&r.text, g.cfg_scale != 0.))?;
        let branches = if g.dual_cfg.is_some() {
            let plain = self.text(&r.segment(&r.text, false))?;
            let clone = with_reference(&plain)?;
            vec![plain, clone, target]
        } else if g.cfg_scale != 1. && g.cfg_scale != 0. {
            vec![
                with_reference(&target)?,
                with_reference(&self.text(&r.segment(&r.text, false))?)?,
            ]
        } else {
            vec![with_reference(&target)?]
        };
        if branches.iter().any(|b| b.rows() > 2046) {
            return Err(invalid("prompt exceeds 2048-position context"));
        }
        Ok(branches)
    }

    fn depth_step(
        &self,
        states: &[Matrix],
        frames: &mut [Frame],
        rngs: &mut [&mut Rng],
        g: &Generation,
    ) -> Result<()> {
        let branches = states.len() / frames.len();
        let mut caches: Vec<_> = states.iter().map(|_| Cache::new(12)).collect();
        let mut refs = caches.iter_mut().collect::<Vec<_>>();
        let heads = self
            .weights
            .get("depth_decoder.codebooks_head.weight")?
            .data();
        let mut logits = vec![0.; states.len() * BOOK];
        for book in 1..16 {
            let mut inputs = Vec::with_capacity(states.len());
            for (i, frame) in frames.iter().enumerate() {
                let id = (book - 1) * BOOK + frame[book - 1];
                let embedding =
                    Matrix::vector(self.weights.get(AUDIO)?.row(id)?).on_device(self.metal);
                for j in 0..branches {
                    let x = if book == 1 {
                        let mut x = states[i * branches + j].clone();
                        x.append(&embedding)?;
                        x
                    } else {
                        embedding.clone()
                    };
                    inputs.push(nn::project(&self.weights, PROJECT, &x)?);
                }
            }
            let hidden = self
                .depth
                .forward_batch(&self.weights, &inputs, &mut refs)?;
            // Each head in the checkpoint is [hidden, vocabulary], unlike lm_head.
            let mut h = Vec::with_capacity(1024 * states.len());
            for x in &hidden {
                h.extend_from_slice(x.row(x.rows() - 1));
            }
            let offset = (book - 1) * 1024 * BOOK;
            gemm_cpu(
                &h,
                &heads[offset..],
                &mut logits,
                states.len(),
                BOOK,
                1024,
                false,
                1024,
                BOOK,
                BOOK,
                0.,
            );
            for ((frame, rng), rows) in frames
                .iter_mut()
                .zip(rngs.iter_mut())
                .zip(logits.chunks_exact(branches * BOOK))
            {
                frame[book] = choose(rows, BOOK, g, rng, &[])?;
            }
        }
        Ok(())
    }

    /// Batched projection and per-sequence KV caches. Finished sequences leave
    /// the active batch immediately, without advancing other sampling streams.
    pub fn generate(
        &self,
        requests: &[Request],
        g: &Generation,
        mut emit: impl FnMut(usize, &Frame) -> Result<()>,
    ) -> Result<()> {
        if requests.is_empty() || requests.len() > MAX_BATCH {
            return Err(invalid("expected 1..=128 texts"));
        }
        for r in requests {
            r.validate(g)?;
        }
        // Bound live KV storage for long batches. A full 2048-position
        // branch needs 448 MiB, before attention and projection workspace.
        let branches = if g.dual_cfg.is_some() {
            3
        } else if g.cfg_scale != 1. && g.cfg_scale != 0. {
            2
        } else {
            1
        };
        let lanes = 16 / branches;
        for (group, batch) in requests.chunks(lanes).enumerate() {
            self.generate_group(batch, group * lanes, g, &mut emit)?;
        }
        Ok(())
    }

    fn generate_group(
        &self,
        requests: &[Request],
        base: usize,
        g: &Generation,
        emit: &mut impl FnMut(usize, &Frame) -> Result<()>,
    ) -> Result<()> {
        let mut active = vec![];
        let mut previous: Option<&Request> = None;
        let mut prefix = Matrix::zeros(0, 2048);
        for (offset, r) in requests.iter().enumerate() {
            let i = base + offset;
            if let Some(reference) = &r.reference {
                let shared = previous.is_some_and(|prev| {
                    prev.speaker == r.speaker
                        && prev.reference.as_ref().is_some_and(|v| {
                            v.transcript == reference.transcript
                                && v.codes.data == reference.codes.data
                        })
                });
                if !shared {
                    prefix = self.reference_prefix(r, reference)?;
                }
            } else {
                prefix = Matrix::zeros(0, 2048);
            }
            previous = Some(r);
            let inputs = self.prompt(r, g, &prefix)?;
            active.push(Sequence {
                index: i,
                caches: inputs.iter().map(|_| Cache::new(28)).collect(),
                inputs,
                history: vec![],
                rng: Rng::new(g.seed.wrapping_add(i as u64)),
            });
        }
        let branches = active[0].inputs.len();
        for step in 0..g.max_new_tokens {
            if active.is_empty() {
                break;
            }
            let inputs: Vec<_> = active
                .iter_mut()
                .flat_map(|s| std::mem::take(&mut s.inputs))
                .collect();
            let mut caches = active
                .iter_mut()
                .flat_map(|s| s.caches.iter_mut())
                .collect::<Vec<_>>();
            let outputs = self
                .backbone
                .forward_batch(&self.weights, &inputs, &mut caches)?;
            let mut states = vec![];
            let mut frames = vec![];
            let mut next = vec![];
            for (mut s, hidden) in active.into_iter().zip(outputs.chunks_exact(branches)) {
                let mut logits = Vec::with_capacity(branches * (BOOK + 1));
                for x in hidden {
                    let x = last(x);
                    logits.extend(nn::project(&self.weights, "lm_head", &x)?.into_values());
                }
                let first = choose(&logits, BOOK + 1, g, &mut s.rng, &s.history)?;
                if first == BOOK {
                    continue;
                }
                s.history.push(first);
                let mut frame = [0; 16];
                frame[0] = first;
                frames.push(frame);
                states.extend(hidden.iter().map(last));
                next.push(s);
            }
            if next.is_empty() {
                break;
            }
            let mut rngs = next.iter_mut().map(|s| &mut s.rng).collect::<Vec<_>>();
            self.depth_step(&states, &mut frames, &mut rngs, g)?;
            active = Vec::with_capacity(next.len());
            for (mut s, frame) in next.into_iter().zip(frames) {
                emit(s.index, &frame)?;
                if step + 1 < g.max_new_tokens && s.caches.iter().all(|c| c.position < 2046) {
                    s.inputs = vec![self.frame_embedding(&frame)?; branches];
                    active.push(s);
                }
            }
        }
        Ok(())
    }

    /// Exercise selected shapes and populate persistent device and weight caches.
    pub fn warmup(&self, f: FastStages) -> Result<()> {
        if f.text_encoder {
            let _ = self
                .text("[S0]<ins_bos>Speak naturally and clearly.<ins_eos>The cat sat on the mat.")?
                .into_values();
        }
        for (enabled, n) in [(f.backbone_prefill, 32), (f.backbone_decode, 1)] {
            if enabled {
                let hidden = self.backbone.forward(
                    &self.weights,
                    &Matrix::zeros(n, 2048).on_device(self.metal),
                    &mut Cache::new(28),
                )?;
                let _ = nn::project(&self.weights, "lm_head", &last(&hidden))?.into_values();
            }
        }
        if f.depth_decoder {
            self.depth_step(
                &[Matrix::zeros(1, 2048).on_device(self.metal)],
                &mut [[0; 16]],
                &mut [&mut Rng::new(42)],
                &Generation::default(),
            )?;
        }
        if f.codec {
            self.codec
                .stream()
                .decode(&AudioCodes::new(1, 16, vec![0; 16])?)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn greedy() -> Generation {
        let mut g = Generation::default();
        g.backbone.do_sample = false;
        g.depth.do_sample = false;
        g
    }
    #[test]
    fn reserved_codes_eos_and_history() -> Result<()> {
        let mut rng = Rng::new(42);
        let mut scores = vec![0.; BOOK + 1];
        scores[2048..BOOK].fill(100.);
        scores[0] = 1.;
        scores[1] = 0.94;
        let g = greedy();
        assert_eq!(choose(&scores, BOOK + 1, &g, &mut rng, &[])?, 0);
        assert_eq!(choose(&scores, BOOK + 1, &g, &mut rng, &[0, 0])?, 1);
        scores[1] = 0.85;
        assert_eq!(choose(&scores, BOOK + 1, &g, &mut rng, &[0, 0])?, 0);
        scores[BOOK] = 2.;
        assert_eq!(choose(&scores, BOOK + 1, &g, &mut rng, &[])?, BOOK);
        assert_eq!(choose(&scores[..BOOK], BOOK, &g, &mut rng, &[])?, 0);
        Ok(())
    }
    #[test]
    fn guidance_uses_raw_logits_for_both_decoders() -> Result<()> {
        for width in [BOOK, BOOK + 1] {
            let mut rng = Rng::new(42);
            let mut rows = vec![0.; 3 * width];
            rows[2] = 3.;
            rows[1] = 2.;
            rows[width + 2] = 4.;
            rows[2 * width + 3] = 3.;
            let mut g = greedy();
            g.cfg_scale = 4.;
            assert_eq!(choose(&rows[..width * 2], width, &g, &mut rng, &[])?, 1);
            g.cfg_scale = 1.;
            g.dual_cfg = Some((1., 2.));
            assert_eq!(choose(&rows, width, &g, &mut rng, &[])?, 3);
        }
        Ok(())
    }
}

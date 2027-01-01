use super::*;
use native::tensor::gemm_cpu;
use qwen3_tts::{
    nn::{self, Matrix},
    transformer::{Cache, Rng, sample},
};
const BOOK: usize = 2051;
const CONTEXT: usize = 2048;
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
impl Sequence {
    fn new(index: usize, inputs: Vec<Matrix>, seed: u64) -> Self {
        Self {
            index,
            caches: inputs.iter().map(|_| Cache::new(28)).collect(),
            inputs,
            history: vec![],
            rng: Rng::new(seed.wrapping_add(index as u64)),
        }
    }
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
    fn audio_embeddings(&self, codes: &AudioCodes, append_eos: bool) -> Result<Matrix> {
        let mut audio = Matrix::zeros(0, 2048);
        for frame in codes
            .data
            .as_chunks::<16>()
            .0
            .iter()
            .chain(append_eos.then_some(&[0; 16]))
        {
            audio.push(self.frame_embedding(frame)?.row(0))?;
        }
        Ok(audio.on_device(self.metal))
    }
    fn reference_prefix(&self, speaker: &str, reference: &Reference) -> Result<Matrix> {
        let mut prefix = self.text(&segment(speaker, reference.transcript.trim(), ""))?;
        prefix.append(&self.audio_embeddings(&reference.codes, true)?)?;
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

    fn first_code(
        &self,
        states: &[Matrix],
        g: &Generation,
        rng: &mut Rng,
        history: &[usize],
    ) -> Result<usize> {
        let mut logits = Vec::with_capacity(states.len() * (BOOK + 1));
        for x in states {
            logits.extend(nn::project(&self.weights, "lm_head", x)?.into_values());
        }
        choose(&logits, BOOK + 1, g, rng, history)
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
                    prefix = self.reference_prefix(&r.speaker, reference)?;
                }
            } else {
                prefix = Matrix::zeros(0, 2048);
            }
            previous = Some(r);
            let inputs = self.prompt(r, g, &prefix)?;
            active.push(Sequence::new(i, inputs, g.seed));
        }
        self.sample_group(active, g, emit)
    }

    /// Continue a recording using its transcript and the words in `r.text`.
    /// Each branch sees one full transcript followed by the recorded frames
    /// without audio EOS. Only new frames count toward `g.max_new_tokens`.
    pub fn continue_speech(
        &self,
        r: &Request,
        g: &Generation,
        options: Continuation,
    ) -> Result<Audio> {
        let (full, mut codes) = options.prepare(r, g)?;
        let retained = codes.frames;
        let mut inputs = self.prompt(&full, g, &Matrix::zeros(0, 2048))?;
        if inputs.iter().any(|x| x.rows() + retained > CONTEXT - 2) {
            return Err(invalid("continuation prompt exceeds 2048-position context"));
        }
        let audio = self.audio_embeddings(&codes, false)?;
        for input in &mut inputs {
            input.append(&audio)?;
        }
        let sequence = Sequence::new(0, inputs, g.seed);
        self.sample_group(vec![sequence], g, &mut |_, frame| {
            codes.data.extend_from_slice(frame);
            codes.frames += 1;
            Ok(())
        })?;
        if codes.frames == retained {
            return Err(invalid("model returned no continuation"));
        }
        // Decode before slicing so the first new samples always have the
        // same acoustic context, even in an ending-only render.
        let mut audio = self.codec.decode(&codes)?;
        if options.omit_reference {
            audio.samples.drain(..retained * self.codec.upsample_rate);
        }
        Ok(audio)
    }

    fn sample_group(
        &self,
        mut active: Vec<Sequence>,
        g: &Generation,
        emit: &mut impl FnMut(usize, &Frame) -> Result<()>,
    ) -> Result<()> {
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
                let start = states.len();
                states.extend(hidden.iter().map(last));
                let first = self.first_code(&states[start..], g, &mut s.rng, &s.history)?;
                if first == BOOK {
                    states.truncate(start);
                    continue;
                }
                s.history.push(first);
                let mut frame = [0; 16];
                frame[0] = first;
                frames.push(frame);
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

    // Each branch has its own text length. Reserve all future text and audio
    // separators before sampling so a long first turn can't crowd them out.
    fn dialogue_prompts(&self, d: &Dialogue, g: &Generation) -> Result<(Vec<Vec<Matrix>>, usize)> {
        let guided = d
            .turns
            .iter()
            .any(|t| t.cfg_scale.unwrap_or(g.cfg_scale) != 1.);
        let mut audio_positions = 0;
        for (speaker, reference) in &d.speakers {
            reference
                .validate()
                .map_err(|e| invalid(format!("speaker {speaker}: {e}")))?;
            audio_positions += reference.codes.frames + 1;
        }
        if audio_positions >= CONTEXT {
            return Err(invalid(
                "dialogue reference audio exhausts the 2048-position context",
            ));
        }
        let mut prefix = Matrix::zeros(0, 2048);
        for (speaker, reference) in &d.speakers {
            prefix.append(&self.reference_prefix(speaker, reference)?)?;
            if prefix.rows() >= CONTEXT {
                return Err(invalid(
                    "dialogue references exhaust the 2048-position context",
                ));
            }
        }
        let mut remaining = vec![CONTEXT; if guided { 2 } else { 1 }];
        let mut prompts = Vec::new();
        for (i, turn) in d.turns.iter().enumerate() {
            let start = if i == 0 {
                prefix.clone()
            } else {
                self.frame_embedding(&[0; 16])?
            };
            let mut positive = start.clone();
            positive.append(&self.text(&segment(
                &turn.speaker,
                &turn.text,
                &turn.instruction,
            ))?)?;
            let mut inputs = vec![positive];
            if guided {
                if turn.instruction.trim().is_empty() {
                    inputs.push(inputs[0].clone());
                } else {
                    let mut negative = start;
                    negative.append(&self.text(&segment(&turn.speaker, &turn.text, ""))?)?;
                    inputs.push(negative);
                }
            }
            for (left, input) in remaining.iter_mut().zip(&inputs) {
                *left = left.saturating_sub(input.rows());
                if *left < d.turns.len() {
                    return Err(invalid(format!(
                        "turn {}: dialogue prompts exceed the 2048-position context",
                        i + 1
                    )));
                }
            }
            prompts.push(inputs);
        }
        Ok((prompts, *remaining.iter().min().unwrap()))
    }

    /// Generate a single continuous sequence. The callback receives the zero-based
    /// turn index and each frame. Returns exclusive frame offsets at natural EOS.
    /// A callback error cancels generation. No separator is emitted as audio.
    pub fn generate_dialogue(
        &self,
        d: &Dialogue,
        g: &Generation,
        mut emit: impl FnMut(usize, &Frame) -> Result<()>,
    ) -> Result<Vec<usize>> {
        d.validate(g)?;
        let (prompts, capacity) = self.dialogue_prompts(d, g)?;
        let branches = prompts[0].len();
        // Keep both histories from the first turn, even if guidance starts later.
        let mut caches: Vec<_> = (0..branches).map(|_| Cache::new(28)).collect();
        let mut refs = caches.iter_mut().collect::<Vec<_>>();
        let mut history = Vec::new();
        let mut rng = Rng::new(g.seed);
        let mut ends = Vec::new();
        let mut settings = g.clone();
        for (i, mut inputs) in prompts.into_iter().enumerate() {
            settings.cfg_scale = d.turns[i].cfg_scale.unwrap_or(g.cfg_scale);
            let start = history.len();
            let limit = capacity.min(g.max_new_tokens) - (d.turns.len() - i - 1);
            loop {
                let out = self
                    .backbone
                    .forward_batch(&self.weights, &inputs, &mut refs)?;
                // Only the backbone retains state across frames. At scale 1 the
                // negative branch needs no output projection or depth decoding.
                let active = if settings.cfg_scale == 1. {
                    1
                } else {
                    branches
                };
                let states = out[..active].iter().map(last).collect::<Vec<_>>();
                let first = self.first_code(&states, &settings, &mut rng, &history)?;
                if first == BOOK {
                    if history.len() == start {
                        return Err(invalid(format!("turn {}: model returned no audio", i + 1)));
                    }
                    ends.push(history.len());
                    break;
                }
                // Allow EOS after exactly the last available frame.
                if history.len() >= limit {
                    let reason = if capacity < g.max_new_tokens {
                        "2048-position context"
                    } else {
                        "max_new_tokens"
                    };
                    return Err(invalid(format!(
                        "turn {}: reached dialogue {reason} limit before EOS",
                        i + 1
                    )));
                }
                history.push(first);
                let mut frame = [0; 16];
                frame[0] = first;
                self.depth_step(
                    &states,
                    std::slice::from_mut(&mut frame),
                    &mut [&mut rng],
                    &settings,
                )?;
                emit(i, &frame)?;
                inputs = vec![self.frame_embedding(&frame)?; branches];
            }
        }
        Ok(ends)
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

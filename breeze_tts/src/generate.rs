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

    fn append_example(
        &self,
        prefix: &mut Matrix,
        speaker: &str,
        reference: &Reference,
    ) -> Result<()> {
        if prefix.rows() + reference.codes.frames + 1 >= CONTEXT {
            return Err(invalid("references exhaust the 2048-position context"));
        }
        prefix.append(&self.reference_prefix(speaker, reference)?)?;
        if prefix.rows() >= CONTEXT {
            return Err(invalid("references exhaust the 2048-position context"));
        }
        Ok(())
    }

    // Both instruction branches see the same demonstration unless the caller
    // explicitly supplies a contrasting performance. Examples end in audio EOS.
    fn guided_inputs(
        &self,
        mut prefix: Matrix,
        guide_id: &str,
        positive: Option<&Reference>,
        negative: Option<&Reference>,
        target: &str,
        plain: Option<&str>,
    ) -> Result<Vec<Matrix>> {
        let mut contrasting = negative.map(|_| prefix.clone());
        if let Some(example) = positive {
            self.append_example(&mut prefix, guide_id, example)?;
        }
        if let (Some(other), Some(example)) = (&mut contrasting, negative) {
            self.append_example(other, guide_id, example)?;
            if other.rows() != prefix.rows() {
                return Err(invalid(
                    "contrasting performances need equal encoded prompt lengths (transcript plus audio)",
                ));
            }
        }
        let target_embedding = self.text(target)?;
        let mut inputs = vec![prefix];
        if let Some(plain) = plain {
            let mut second = contrasting.unwrap_or_else(|| inputs[0].clone());
            if plain == target {
                second.append(&target_embedding)?;
            } else {
                second.append(&self.text(plain)?)?;
            }
            inputs.push(second);
        }
        inputs[0].append(&target_embedding)?;
        Ok(inputs)
    }

    fn prompt(&self, r: &Request, g: &Generation, prefix: &Matrix) -> Result<Vec<Matrix>> {
        let target = r.segment(&r.text, g.cfg_scale != 0.);
        let branches = if g.dual_cfg.is_some() {
            let plain = self.text(&r.segment(&r.text, false))?;
            let mut clone = prefix.clone();
            clone.append(&plain)?;
            vec![plain, clone, self.text(&target)?]
        } else {
            let guide = if matches!(r.speaker.as_str(), "S0" | "[S0]") {
                "S1"
            } else {
                "S0"
            };
            let positive = r.performance.as_ref().map(|p| &p.positive);
            let negative = r.performance.as_ref().and_then(|p| p.negative.as_ref());
            let plain = (g.cfg_scale != 1. && g.cfg_scale != 0.).then(|| r.segment(&r.text, false));
            if g.cfg_scale == 0. {
                self.guided_inputs(
                    prefix.clone(),
                    guide,
                    negative.or(positive),
                    None,
                    &target,
                    None,
                )?
            } else {
                self.guided_inputs(
                    prefix.clone(),
                    guide,
                    positive,
                    negative,
                    &target,
                    plain.as_deref(),
                )?
            }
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
            let shared = previous.is_some_and(|prev| {
                fn key(r: &Reference) -> (&str, &[usize]) {
                    (r.transcript.as_str(), r.codes.data.as_slice())
                }
                prev.speaker == r.speaker && prev.references().map(key).eq(r.references().map(key))
            });
            if !shared {
                prefix = Matrix::zeros(0, 2048);
                for reference in r.references() {
                    self.append_example(&mut prefix, &r.speaker, reference)?;
                }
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
    pub(super) fn dialogue_prompts(
        &self,
        d: &Dialogue,
        g: &Generation,
    ) -> Result<(Vec<Vec<Matrix>>, usize)> {
        let guided = d
            .turns
            .iter()
            .any(|t| t.cfg_scale.unwrap_or(g.cfg_scale) != 1.);
        let mut prefix = Matrix::zeros(0, 2048);
        for (id, reference) in d.references() {
            reference
                .validate()
                .map_err(|e| invalid(format!("speaker {id}: {e}")))?;
            self.append_example(&mut prefix, id, reference)?;
        }
        for (name, guide) in &d.performances {
            guide
                .validate()
                .map_err(|e| invalid(format!("performance {name}: {e}")))?;
        }
        let guide_id = d.guide_speaker().unwrap_or_default();
        let mut remaining = vec![CONTEXT; if guided { 2 } else { 1 }];
        let mut prompts = Vec::new();
        for (i, turn) in d.turns.iter().enumerate() {
            let start = if i == 0 {
                prefix.clone()
            } else {
                self.frame_embedding(&[0; 16])?
            };
            let target = segment(&turn.speaker, &turn.text, &turn.instruction);
            let plain = guided.then(|| segment(&turn.speaker, &turn.text, ""));
            let inputs = self
                .guided_inputs(
                    start,
                    &guide_id,
                    turn.performance.as_ref().map(|k| &d.performances[k]),
                    turn.negative_performance
                        .as_ref()
                        .map(|k| &d.performances[k]),
                    &target,
                    plain.as_deref(),
                )
                .map_err(|e| invalid(format!("turn {}: {e}", i + 1)))?;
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
        emit: impl FnMut(usize, &Frame) -> Result<()>,
    ) -> Result<Vec<usize>> {
        self.run_dialogue(d, g, None, emit)
    }

    // Replay prior tokens into the backbone only. Keep the exact cache
    // progression, repetition history and sampler position of a continuous run.
    pub(super) fn run_dialogue(
        &self,
        d: &Dialogue,
        g: &Generation,
        replay: Option<(&DialogueSession, usize)>,
        mut emit: impl FnMut(usize, &Frame) -> Result<()>,
    ) -> Result<Vec<usize>> {
        d.validate(g)?;
        let (prompts, capacity) = self.dialogue_prompts(d, g)?;
        if let Some((s, index)) = replay {
            let start = if index == 0 { 0 } else { s.ends[index - 1] };
            if start + s.codes.frames - s.ends[index] >= capacity.min(g.max_new_tokens) {
                return Err(invalid(
                    "no space for replacement within dialogue token or 2048-position context limit",
                ));
            }
        }
        let branches = prompts[0].len();
        // Keep both histories from the first turn, even if guidance starts later.
        let mut caches: Vec<_> = (0..branches).map(|_| Cache::new(28)).collect();
        let mut refs = caches.iter_mut().collect::<Vec<_>>();
        let mut history = Vec::new();
        let mut rng = Rng::new(g.seed);
        let mut ends = Vec::new();
        let mut settings = g.clone();
        let reserved = replay.map(|(s, idx)| s.codes.frames - s.ends[idx]);
        for (i, mut inputs) in prompts.into_iter().enumerate() {
            settings.cfg_scale = d.turns[i].cfg_scale.unwrap_or(g.cfg_scale);
            let start = history.len();
            if let Some((session, index)) = replay {
                if i > index {
                    break;
                }
                if i < index {
                    self.backbone
                        .forward_batch(&self.weights, &inputs, &mut refs)?;
                    for frame in start..session.ends[i] {
                        let codes = session.codes.frame(frame);
                        history.push(codes[0]);
                        let embedding = self.frame_embedding(codes)?;
                        self.backbone.forward_batch(
                            &self.weights,
                            &vec![embedding; branches],
                            &mut refs,
                        )?;
                    }
                    ends.push(history.len());
                    continue;
                }
                // Sampling consumes one backbone draw per frame and EOS,
                // and fifteen depth draws per frame. Greedy stages consume none.
                for (sampler, count) in [(&g.backbone, start + i), (&g.depth, 15 * start)] {
                    if sampler.do_sample {
                        for _ in 0..count {
                            sample(&[0.], sampler, &[], &mut rng)?;
                        }
                    }
                }
            }
            let limit = capacity
                .min(g.max_new_tokens)
                .saturating_sub(reserved.unwrap_or(d.turns.len() - i - 1));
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

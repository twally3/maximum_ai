//! DSpark proposals and exact rejection sampling. Only a verified prefix
//! enters the recurrent state. The next token becomes the new anchor.
use super::*;
use crate::gpu::{Buf, Kv};
use std::collections::VecDeque;

// All eight positions attend each other, even when a stage requests
// fewer proposals. Only the output head and target verification shrink.
const BLOCK: usize = 8;

struct MarkovCache {
    keys: Buf,
    values: Buf,
    width: usize,
}

impl MarkovCache {
    const SLOTS: usize = 128;
    const SHIFT: usize = 32 - Self::SLOTS.ilog2() as usize;

    fn new(g: &Gpu, width: usize) -> Result<Self> {
        Ok(Self {
            keys: g.ids(&[0; Self::SLOTS])?,
            values: g.scratch(Self::SLOTS * width)?,
            width,
        })
    }

    fn combine(
        &self,
        g: &Gpu,
        w: &Params,
        (tokens, previous): (&Buf, &Buf),
        head: &Buf,
        scores: &Buf,
        [index, offset, n]: [usize; 3],
    ) -> Result<()> {
        let matrix = &w["markov_head.markov_w2.weight"];
        let scales = w.tensors.get("markov_head.markov_w2.scales");
        let biases = w.tensors.get("markov_head.markov_w2.biases");
        let bits = if scales.is_some() { 8 } else { 16 };
        assert!(n <= self.width);
        g.run(
            c"markov_fill",
            self.width.div_ceil(16) * 32,
            &[index, self.width, bits, Self::SHIFT],
            &[
                tokens,
                &self.keys,
                &self.values,
                previous,
                matrix,
                scales.unwrap_or(matrix),
                biases.unwrap_or(matrix),
            ],
        )?;
        g.run(
            c"markov_add",
            n,
            &[index, self.width, offset, Self::SHIFT],
            &[tokens, &self.keys, &self.values, head, scores],
        )
    }
}

pub(super) struct Drafter {
    cache: Option<MarkovCache>,
    w: Params,
    pub text: usize,
    pub music: usize,
}
impl Drafter {
    pub fn load(
        g: &Gpu,
        files: &PinnedFiles,
        text: usize,
        music: usize,
        bits: usize,
    ) -> Result<Self> {
        files.file("drafter/config.json")?;
        let path = files.file("drafter/model.safetensors")?;
        let raw = Weights::open_files(path.parent().unwrap(), ["model.safetensors"])?;
        let mut w = Params::default();
        // The tied vocabulary is already resident in the target.
        for name in raw.names() {
            if matches!(name, "embed_tokens.weight" | "lm_head.weight")
                || name.starts_with("confidence_head.")
            {
                continue;
            }
            let tensor = raw.tensor(name)?;
            if bits < 16
                && tensor.shape.len() == 2
                && let Some(prefix) = name.strip_suffix(".weight")
            {
                w.quantize(g, prefix, tensor.raw_bytes(), bits)?;
            } else {
                w.tensors.insert(name.into(), g.upload(tensor.raw_bytes())?);
            }
        }
        g.wait()?;
        if bits == 16 {
            w.pack(g, true)?;
        }
        // The plan vocabulary contains the entire score vocabulary.
        // One bounded cache serves all text stages and batch rows.
        let cache = if bits != 4 && text != 0 {
            Some(MarkovCache::new(g, MUSIC)?)
        } else {
            None
        };
        Ok(Self {
            w,
            text,
            music,
            cache,
        })
    }
    fn norm(&self, g: &Gpu, x: &Buf, m: usize, name: &str) -> Result<Buf> {
        let result = g.scratch(m * 2048)?;
        g.run(
            if m <= 36 { c"rms_token" } else { c"rms" },
            m * 32,
            &[2048, 0],
            &[x, &self.w[name], &result],
        )?;
        Ok(result)
    }
}

fn candidate_width(k: usize) -> usize {
    match k {
        0..=32 => 32,
        33..=128 => 128,
        129..=256 => 256,
        _ => 1024,
    }
}

fn rank<'a>(g: &Gpu, scores: &'a Buf, partial: &'a Buf, n: usize, width: usize) -> Result<&'a Buf> {
    let mut size = n;
    let (mut src, mut dst) = (scores, partial);
    loop {
        let groups = size.div_ceil(1024);
        if width == 32 {
            g.run(c"rank32", groups * 128, &[size], &[src, dst])?;
        } else {
            g.run(c"rank_draft", groups * 1024, &[size, width], &[src, dst])?;
        }
        if width == 1024 {
            let mut blocks = groups;
            while blocks > 1 {
                std::mem::swap(&mut src, &mut dst);
                g.run(
                    c"merge_draft",
                    blocks.div_ceil(2) * 1024,
                    &[blocks],
                    &[src, dst],
                )?;
                blocks = blocks.div_ceil(2);
            }
            break;
        }
        if groups == 1 {
            break;
        }
        size = groups * width;
        std::mem::swap(&mut src, &mut dst);
    }
    Ok(dst)
}

struct DraftCache<'a> {
    model: &'a Drafter,
    kv: Vec<(Buf, Buf)>,
    pos: usize,
    count: usize,
}

impl DraftCache<'_> {
    fn keys(g: &Gpu, batch: &[&Self], layer: usize, x: &Buf, rows: usize) -> Result<()> {
        let w = &batch[0].model.w;
        let prefix = format!("layers.{layer}.self_attn");
        let total = rows * batch.len();
        let k = w.linear(g, x, total, 2048, 512, &format!("{prefix}.k_proj"))?;
        let v = w.linear(g, x, total, 2048, 512, &format!("{prefix}.v_proj"))?;
        let caches = Self::caches(batch, layer);
        g.rotary(
            rows,
            &caches,
            &k,
            &w[&format!("{prefix}.k_norm.weight")],
            None,
            None,
        )?;
        for (i, c) in caches.iter().enumerate() {
            g.copy(&v, c.value, rows * 512, i * rows * 512, c.pos * 512)?;
        }
        Ok(())
    }
    fn caches<'a>(batch: &[&'a Self], layer: usize) -> Vec<Kv<'a>> {
        batch
            .iter()
            .map(|d| Kv {
                pos: d.pos,
                key: &d.kv[layer].0,
                value: &d.kv[layer].1,
            })
            .collect()
    }
    fn append(&mut self, g: &Gpu, state: &State) -> Result<()> {
        let features = state.taps.as_ref().unwrap();
        while self.pos < state.pos {
            let m = (state.pos - self.pos).min(256);
            let x = self
                .model
                .w
                .project(g, features, [m, 10240, 2048], "fc", 0, self.pos)?;
            let h = self.model.norm(g, &x, m, "hidden_norm.weight")?;
            for layer in 0..5 {
                Self::keys(g, &[self], layer, &h, m)?;
            }
            self.pos += m;
            if self.pos < state.pos {
                g.wait()?;
            }
        }
        Ok(())
    }
    fn propose(g: &Gpu, lm: &Language, batch: &[&Self], anchors: &[usize]) -> Result<Buf> {
        let count = BLOCK * batch.len();
        let model = batch[0].model;
        let w = &model.w;
        let mut ids = vec![MUSIC; count];
        for (row, &token) in ids.as_chunks_mut::<BLOCK>().0.iter_mut().zip(anchors) {
            row[0] = token;
        }
        let x = lm.weights.embed(g, "embed_tokens", &ids, 2048)?;
        for layer in 0..5 {
            let prefix = format!("layers.{layer}");
            let attention = format!("{prefix}.self_attn");
            let h = model.norm(g, &x, count, &format!("{prefix}.input_layernorm.weight"))?;
            // Within the proposed block MLX uses bidirectional attention.
            Self::keys(g, batch, layer, &h, BLOCK)?;
            let q = w.linear(g, &h, count, 2048, 2048, &format!("{attention}.q_proj"))?;
            let query = g.scratch(count * 2048)?;
            let caches = Self::caches(batch, layer);
            g.rotary(
                BLOCK,
                &caches,
                &q,
                &w[&format!("{attention}.q_norm.weight")],
                Some(&query),
                None,
            )?;
            let y = g.attend(BLOCK, &caches, &query, None, true)?;
            let out = w.linear(g, &y, count, 2048, 2048, &format!("{attention}.o_proj"))?;
            g.run(c"add", count * 2048, &[], &[&x, &out])?;
            let post = model.norm(
                g,
                &x,
                count,
                &format!("{prefix}.post_attention_layernorm.weight"),
            )?;
            let gate = w.linear(
                g,
                &post,
                count,
                2048,
                6144,
                &format!("{prefix}.mlp.gate_proj"),
            )?;
            let up = w.linear(
                g,
                &post,
                count,
                2048,
                6144,
                &format!("{prefix}.mlp.up_proj"),
            )?;
            g.run(c"activate", count * 6144, &[1], &[&gate, &up])?;
            let down = w.linear(
                g,
                &gate,
                count,
                6144,
                2048,
                &format!("{prefix}.mlp.down_proj"),
            )?;
            g.run(c"add", count * 2048, &[], &[&x, &down])?;
        }
        model.norm(g, &x, count, "norm.weight")
    }
}

pub(super) struct Generation<'a> {
    lm: &'a Language,
    pub cache: State,
    draft: Option<DraftCache<'a>>,
    pending: VecDeque<usize>,
    stage: Stage,
    settings: Sampling,
    no_end: bool,
    capacity: usize,
}
impl<'a> Generation<'a> {
    pub fn new(
        g: &Gpu,
        lm: &'a Language,
        r: &Request,
        capacity: usize,
        stage: Stage,
    ) -> Result<Self> {
        let settings = match stage {
            Stage::Music => r.music_sampling,
            Stage::Plan => r.plan_sampling,
            _ => r.score_sampling,
        };
        let mut draft = None;
        let mut count = 0;
        if let Some(model) = &lm.drafter {
            count = match stage {
                Stage::Music => model.music,
                Stage::Header => 0,
                _ => model.text,
            };
            if count > 0 {
                let mut kv = Vec::new();
                for _ in 0..5 {
                    kv.push((
                        g.scratch((capacity + BLOCK) * 512)?,
                        g.scratch((capacity + BLOCK) * 512)?,
                    ));
                }
                draft = Some(DraftCache {
                    model,
                    kv,
                    pos: 0,
                    count,
                });
            }
        }
        Ok(Self {
            lm,
            cache: State::allocate(g, r.loop_depth, capacity, count)?,
            draft,
            pending: VecDeque::new(),
            stage,
            settings,
            no_end: r.no_end,
            capacity,
        })
    }
    fn scores(&self, g: &Gpu, buffer: &Buf, rows: usize) -> Result<Vec<Vec<(usize, f32)>>> {
        let music = self.stage == Stage::Music;
        let keep = self.settings.top_k + self.settings.window + if music { 2 } else { 0 };
        let mut scores = g.candidates(buffer, rows, self.stage.range().1, keep)?;
        if music {
            for row in &mut scores {
                row.retain(|&(i, _)| i >= MUSIC - END || !self.no_end && matches!(i, 0 | 2));
            }
        }
        Ok(scores)
    }
    fn device_proposals(
        &self,
        g: &Gpu,
        (head, offset): (&Buf, usize),
        history: &[usize],
        anchor: usize,
        count: usize,
        rng: &mut Random,
    ) -> Result<(Buf, Buf)> {
        let draft = self.draft.as_ref().unwrap().model;
        let w = &draft.w;
        let (base, n) = self.stage.range();
        let past = history.len().min(self.settings.window);
        let mut ids = history[history.len() - past..].to_vec();
        ids.push(anchor);
        ids.resize(past + count + 1, 0);
        let tokens = g.ids(&ids)?;
        let width = candidate_width(self.settings.top_k);
        let distribution = g.scratch(count * width * 4)?;

        let scores = g.scratch(n * 4)?;
        let partial = g.scratch(n.div_ceil(1024) * width * 4)?;
        for i in 0..count {
            let previous = w.lookup(g, "markov_head.markov_w1", &tokens, [past + i, 1, 256])?;
            if base == 0
                && let Some(cache) = &draft.cache
            {
                cache.combine(
                    g,
                    w,
                    (&tokens, &previous),
                    head,
                    &scores,
                    [past + i, (offset + i) * n, n],
                )?;
            } else {
                let markov =
                    w.project(g, &previous, [1, 256, n], "markov_head.markov_w2", base, 0)?;
                g.run(
                    c"combine_draft",
                    n,
                    &[(offset + i) * n, self.no_end as usize, base],
                    &[head, &markov, &scores],
                )?;
            }
            // The anchor is already the last token of history. Keep its
            // duplicate out of the repetition window.
            let len = (past + i).min(self.settings.window);
            if len > 0 && self.settings.penalty > 1. {
                g.run(
                    c"repeat_draft",
                    len,
                    &[
                        past + i - len,
                        len,
                        self.settings.penalty.to_bits() as usize,
                        past,
                        base,
                        n,
                    ],
                    &[&tokens, &scores],
                )?;
            }
            let dst = rank(g, &scores, &partial, n, width)?;
            g.run(
                if width > 256 {
                    c"choose_wide"
                } else {
                    c"choose_draft"
                },
                32,
                &[
                    self.settings.top_k,
                    past + i + 1,
                    self.settings.temperature.to_bits() as usize,
                    self.settings.top_p.to_bits() as usize,
                    rng.uniform().to_bits() as usize,
                    i,
                    base,
                ],
                &[dst, &tokens, &distribution],
            )?;
        }
        Ok((tokens, distribution))
    }
    fn read_proposals(
        &self,
        g: &Gpu,
        tokens: Buf,
        distribution: Buf,
        past: usize,
        count: usize,
    ) -> Result<(Vec<usize>, Vec<options::Distribution>)> {
        let (base, n) = self.stage.range();
        let seq = g.read_u32(&tokens, past + count + 1)?[past..]
            .iter()
            .map(|&x| x as usize)
            .collect::<Vec<_>>();
        let mut proposals = Vec::new();
        let words = candidate_width(self.settings.top_k) * 2;
        for (i, row) in g
            .read_u32(&distribution, count * words)?
            .chunks_exact(words)
            .enumerate()
        {
            let best: Vec<_> = row
                .as_chunks::<2>()
                .0
                .iter()
                .take_while(|v| v[0] != 0)
                .map(|v| (f32::from_bits(v[1]) as usize, f32::from_bits(v[0])))
                .collect();
            if best.is_empty()
                || best.iter().any(|&(id, v)| {
                    id >= n
                        || !v.is_finite()
                        || v <= 0.
                        || (base == END
                            && id < MUSIC - base
                            && (self.no_end || !matches!(id, 0 | 2)))
                })
                || !best.iter().any(|&(id, _)| id + base == seq[i + 1])
                || !(base..base + n).contains(&seq[i + 1])
            {
                return Err(invalid("Invalid speculative distribution"));
            }
            proposals.push(options::Distribution { base, best });
        }
        Ok((seq, proposals))
    }
    pub fn next(
        &mut self,
        g: &Gpu,
        input: &[usize],
        history: &[usize],
        rng: &mut Random,
    ) -> Result<usize> {
        if let Some(id) = self.pending.pop_front() {
            return Ok(id);
        }
        let (base, n) = self.stage.range();
        let pos = self.cache.pos;
        let count = self
            .draft
            .as_ref()
            .map_or(0, |d| d.count)
            .min(self.capacity.saturating_sub(pos + 2));
        if count == 0 || input.len() != 1 || pos == 0 {
            let row = self.lm.scores(g, &mut self.cache, input, self.stage)?;
            let logits = self.scores(g, &row, 1)?.pop().unwrap();
            return Ok(self.settings.sparse(logits, history, base).draw(rng));
        }
        let draft = self.draft.as_mut().unwrap();
        draft.append(g, &self.cache)?;
        g.commit();
        let hidden = DraftCache::propose(g, self.lm, &[draft], &[input[0]])?;
        let rows = count + 1;
        let past = history.len().min(self.settings.window);
        let head =
            self.lm
                .weights
                .project(g, &hidden, [count, 2048, n], "embed_tokens", base, 0)?;
        let (tokens, distribution) =
            self.device_proposals(g, (&head, 0), history, input[0], count, rng)?;
        let embeddings = self
            .lm
            .weights
            .lookup(g, "embed_tokens", &tokens, [past, rows, 2048])?;
        self.cache.verifying = true;
        let h = self.lm.hidden(g, &mut self.cache, embeddings, rows)?;
        let all = self
            .lm
            .weights
            .project(g, &h, [rows, 2048, n], "embed_tokens", base, 0)?;
        let logits = self.scores(g, &all, rows)?;
        let (sequence, proposals) = self.read_proposals(g, tokens, distribution, past, count)?;
        self.verify(g, sequence, proposals, history, rng, logits)?;
        Ok(self.pending.pop_front().unwrap())
    }
    fn verify(
        &mut self,
        g: &Gpu,
        sequence: Vec<usize>,
        proposals: Vec<options::Distribution>,
        history: &[usize],
        rng: &mut Random,
        logits: impl IntoIterator<Item = Vec<(usize, f32)>>,
    ) -> Result<()> {
        let base = self.stage.range().0;
        let mut context = history[history.len().saturating_sub(self.settings.window)..].to_vec();
        let past = context.len();
        context.extend_from_slice(&sequence[1..]);
        let pos = self.cache.pos - sequence.len();
        for (i, scores) in logits.into_iter().enumerate() {
            let p = self.settings.sparse(scores, &context[..past + i], base);
            if let Some(q) = proposals.get(i) {
                if let Some(replacement) = p.verify(q, sequence[i + 1], rng) {
                    self.pending.push_back(replacement);
                    break;
                }
                self.pending.push_back(sequence[i + 1]);
            } else {
                self.pending.push_back(p.draw(rng));
            }
        }
        self.cache.commit_prefix(g, pos, self.pending.len())?;
        Ok(())
    }
}

/// One independent sampling stream. Each round advances by its own verified
/// prefix. Dropping a finished row never renumbers positions in another cache.
pub(super) struct Row<'a> {
    generation: Generation<'a>,
    rng: Random,
    pub ids: Vec<usize>,
    pub limit: usize,
    pub index: usize,
}

impl<'a> Row<'a> {
    pub fn start(
        mut generation: Generation<'a>,
        g: &Gpu,
        prompt: &[usize],
        mut ids: Vec<usize>,
        seed: u64,
        index: usize,
        width: usize,
    ) -> Result<Self> {
        let limit = generation.capacity - prompt.len() + ids.len();
        let mut rng = Random::new(seed);
        if let Some(d) = generation.draft.as_mut() {
            // Use the reference caps for its standard 7/4 preset.
            if width >= 3
                && (generation.stage == Stage::Plan && d.count == 7
                    || generation.stage == Stage::Music && d.count == 4)
            {
                d.count = if generation.stage == Stage::Plan {
                    4
                } else {
                    3
                };
            }
        }
        let token = generation.next(g, prompt, &ids, &mut rng)?;
        ids.reserve(limit - ids.len());
        generation.pending.push_front(token);
        Ok(Self {
            generation,
            rng,
            ids,
            limit,
            index,
        })
    }
    /// Consume all tokens accepted in this round, stopping at the first
    /// stage delimiter. A speculative tail beyond it is never exposed.
    pub fn drain(&mut self, mut stop: impl FnMut(&[usize], usize) -> bool) -> bool {
        while let Some(id) = self.generation.pending.pop_front() {
            if stop(&self.ids, id) {
                return true;
            }
            self.ids.push(id);
            if self.ids.len() == self.limit {
                return true;
            }
        }
        false
    }
    pub fn advance(g: &Gpu, batch: &mut [Self]) -> Result<()> {
        let first = &batch[0].generation;
        let lm = first.lm;
        let stage = first.stage;
        let count = batch
            .iter()
            .map(|r| {
                let s = &r.generation;
                if s.stage != stage || s.cache.depth() != first.cache.depth() {
                    return 0;
                }
                s.draft
                    .as_ref()
                    .map_or(0, |d| d.count)
                    .min((r.limit - r.ids.len()).saturating_sub(1))
            })
            .min()
            .unwrap();
        let plain = batch.iter().all(|r| {
            r.generation.draft.is_none()
                && r.generation.cache.depth() == first.cache.depth()
                && r.generation.stage == stage
        });
        if batch.len() == 1 || count == 0 && !plain {
            for r in batch {
                let next = r
                    .generation
                    .next(g, &r.ids[r.ids.len() - 1..], &r.ids, &mut r.rng)?;
                r.generation.pending.push_front(next);
            }
            return Ok(());
        }
        assert!(batch.len() <= 4);
        let rows = count + 1;
        let total = rows * batch.len();
        let (base, n) = stage.range();
        let anchors: Vec<_> = batch.iter().map(|r| *r.ids.last().unwrap()).collect();
        let keep = batch
            .iter()
            .map(|r| r.generation.settings.top_k + r.generation.settings.window + 2)
            .max()
            .unwrap();
        let mut devices = Vec::new();
        let x = if plain {
            lm.weights.embed(g, "embed_tokens", &anchors, 2048)?
        } else {
            // Prefill can be long. Subsequently only the accepted portion of
            // the last verification needs projecting. Padding never enters the
            // committed context and is overwritten by the following proposal.
            let stride = batch
                .iter()
                .map(|r| r.generation.cache.pos - r.generation.draft.as_ref().unwrap().pos)
                .max()
                .unwrap();
            if stride > BLOCK {
                for r in batch.iter_mut() {
                    let s = &mut r.generation;
                    s.draft.as_mut().unwrap().append(g, &s.cache)?;
                }
            } else {
                let m = stride * batch.len();
                let features = g.scratch(m * 10240)?;
                let mut drafts = Vec::new();
                for (i, r) in batch.iter().enumerate() {
                    let s = &r.generation;
                    let d = s.draft.as_ref().unwrap();
                    g.copy(
                        s.cache.taps.as_ref().unwrap(),
                        &features,
                        (s.cache.pos - d.pos) * 10240,
                        d.pos * 10240,
                        i * stride * 10240,
                    )?;
                    drafts.push(d);
                }
                let model = drafts[0].model;
                let x = model.w.linear(g, &features, m, 10240, 2048, "fc")?;
                let h = model.norm(g, &x, m, "hidden_norm.weight")?;
                for layer in 0..5 {
                    DraftCache::keys(g, &drafts, layer, &h, stride)?;
                }
                for r in batch.iter_mut() {
                    let s = &mut r.generation;
                    s.draft.as_mut().unwrap().pos = s.cache.pos;
                }
            }
            g.commit();
            let drafts: Vec<_> = batch
                .iter()
                .map(|r| r.generation.draft.as_ref().unwrap())
                .collect();
            let hidden = DraftCache::propose(g, lm, &drafts, &anchors)?;
            let x = g.scratch(total * 2048)?;

            let compact = g.scratch(batch.len() * count * 2048)?;
            for i in 0..batch.len() {
                g.copy(
                    &hidden,
                    &compact,
                    count * 2048,
                    i * BLOCK * 2048,
                    i * count * 2048,
                )?;
            }
            let head = lm.weights.project(
                g,
                &compact,
                [count * batch.len(), 2048, n],
                "embed_tokens",
                base,
                0,
            )?;
            for (i, r) in batch.iter_mut().enumerate() {
                let s = &r.generation;
                let past = r.ids.len().min(s.settings.window);
                let (tokens, dist) = s.device_proposals(
                    g,
                    (&head, i * count),
                    &r.ids,
                    anchors[i],
                    count,
                    &mut r.rng,
                )?;
                let embed = lm
                    .weights
                    .lookup(g, "embed_tokens", &tokens, [past, rows, 2048])?;
                g.copy(&embed, &x, rows * 2048, 0, i * rows * 2048)?;
                devices.push((tokens, dist, past));
            }
            x
        };
        let mut caches: Vec<_> = batch
            .iter_mut()
            .map(|r| {
                r.generation.cache.verifying = true;
                &mut r.generation.cache
            })
            .collect();
        let tower = Tower {
            g,
            w: &lm.weights,
            prefix: "",
            width: 2048,
            offset: lm.offset,
            audio: None,
        };
        let h = tower.forward(x, total, "norm.weight", Some((&mut caches, &lm.boundary)))?;
        let scores = lm
            .weights
            .project(g, &h, [total, 2048, n], "embed_tokens", base, 0)?;
        let mut logits = g.candidates(&scores, total, n, keep)?.into_iter();
        // Read every proposal before enqueueing any history writes. A
        // readback after each commit would serialize the Metal queue per song.
        let proposals = if plain {
            anchors.into_iter().map(|a| (vec![a], Vec::new())).collect()
        } else {
            batch
                .iter()
                .zip(devices)
                .map(|(r, (tokens, dist, past))| {
                    r.generation.read_proposals(g, tokens, dist, past, count)
                })
                .collect::<Result<Vec<_>>>()?
        };
        for (r, (seq, q)) in batch.iter_mut().zip(proposals) {
            let s = &mut r.generation;
            let no_end = s.no_end;
            let target = logits
                .by_ref()
                .take(rows)
                .map(|mut scores| {
                    if stage == Stage::Music {
                        scores.retain(|&(i, _)| i >= MUSIC - END || !no_end && matches!(i, 0 | 2));
                    }
                    scores
                })
                .collect::<Vec<_>>();
            s.verify(g, seq, q, &r.ids, &mut r.rng, target)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires Metal"]
fn device_proposals_match_cpu_sampling() -> Result<()> {
    let g = Gpu::new()?;
    let (base, n) = Stage::Music.range();
    let mut logits: Vec<f32> = (0..n).map(|i| ((13 * i) % 109) as f32 / 32. - 2.).collect();
    logits[0] = 9.;
    logits[1] = 11.;
    logits[2] = 6.;
    logits[33] = 5.;
    logits[n - 1] = 4.;
    let head = g.bf(&logits)?;
    let markov = g.bf(&vec![0.; n])?;
    for (k, no_end) in [
        (1, false),
        (30, true),
        (128, false),
        (150, true),
        (256, true),
        (257, false),
        (1000, true),
    ] {
        let s = Sampling {
            top_k: k,
            top_p: 0.93,
            ..Sampling::MUSIC
        };
        let width = candidate_width(k);
        let scores = g.scratch(n * 4)?;
        let partial = g.scratch(n.div_ceil(1024) * width * 4)?;
        let distribution = g.scratch(width * 4)?;
        // History, duplicate anchor and one draft, followed by an output slot.
        let tokens = g.ids(&[MUSIC, MUSIC, MUSIC, MUSIC + 2, 0])?;
        g.run(
            c"combine_draft",
            n,
            &[0, no_end as usize, base],
            &[&head, &markov, &scores],
        )?;
        g.run(
            c"repeat_draft",
            3,
            &[0, 3, s.penalty.to_bits() as usize, 2, base, n],
            &[&tokens, &scores],
        )?;
        let ranked = rank(&g, &scores, &partial, n, width)?;
        let mut rng = Random::new(77);
        g.run(
            if width > 256 {
                c"choose_wide"
            } else {
                c"choose_draft"
            },
            32,
            &[
                k,
                4,
                s.temperature.to_bits() as usize,
                s.top_p.to_bits() as usize,
                rng.uniform().to_bits() as usize,
                0,
                base,
            ],
            &[ranked, &tokens, &distribution],
        )?;
        let expected = s.sparse(
            logits
                .iter()
                .copied()
                .enumerate()
                .filter(|&(i, _)| i >= MUSIC - base || (!no_end && matches!(i, 0 | 2)))
                .collect(),
            &[MUSIC, MUSIC, MUSIC + 2],
            base,
        );
        assert_eq!(
            g.read_u32(&tokens, 5)?[4] as usize,
            expected.draw(&mut Random::new(77))
        );
        let data = g.read_u32(&distribution, width * 2)?;
        let actual: Vec<_> = data
            .as_chunks::<2>()
            .0
            .iter()
            .take_while(|v| v[0] != 0)
            .collect();
        assert_eq!(actual.len(), expected.best.len());
        for (v, (id, cdf)) in actual.iter().zip(expected.best) {
            assert_eq!(f32::from_bits(v[1]) as usize, id);
            assert!((f32::from_bits(v[0]) - cdf).abs() < 1e-4 * cdf);
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires Metal"]
fn cached_markov_matches_projection() -> Result<()> {
    let g = Gpu::new()?;
    // Zero and 89 collide in the 128-slot cache. Include both hits and
    // evictions, different head rows and a shorter score vocabulary.
    let ids = [0, 0, 89, 0, 7, 89, 89];
    let tokens = g.ids(&ids)?;
    let mut rng = Random::new(234);
    let width = 273;
    let head = g.bf(&(0..width * ids.len())
        .map(|_| rng.normal())
        .collect::<Vec<_>>())?;
    let inputs = (0..=89)
        .map(|_| g.bf(&(0..256).map(|_| rng.normal()).collect::<Vec<_>>()))
        .collect::<Result<Vec<_>>>()?;
    let bytes = (0..width * 256)
        .flat_map(|_| {
            let bits = native::tensor::round_bf16(rng.normal()).to_bits();
            ((bits >> 16) as u16).to_ne_bytes()
        })
        .collect::<Vec<_>>();
    let name = "markov_head.markov_w2";
    for bits in [8, 16] {
        let cache = MarkovCache::new(&g, width)?;
        let mut w = Params::default();
        if bits == 8 {
            w.quantize(&g, name, &bytes, bits)?;
        } else {
            w.tensors
                .insert(format!("{name}.weight"), g.upload(&bytes)?);
        }
        for (i, &id) in ids.iter().enumerate() {
            let previous = &inputs[id];
            let n = width - (i % 2) * 33;
            let offset = i * width;
            let expected = g.scratch(n * 4)?;
            let actual = g.scratch(n * 4)?;
            let raw = w.project(&g, previous, [1, 256, n], name, 0, 0)?;
            g.run(
                c"combine_draft",
                n,
                &[offset, 0, 0],
                &[&head, &raw, &expected],
            )?;
            cache.combine(&g, &w, (&tokens, previous), &head, &actual, [i, offset, n])?;
            assert_eq!(
                g.read_u32(&actual, n * 2)?,
                g.read_u32(&expected, n * 2)?,
                "{bits}-bit proposal {i}"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires Metal"]
fn rank32_preserves_ties_across_groups() -> Result<()> {
    let g = Gpu::new()?;
    for n in [32, 33, 1023, 1024, 1025, END, MUSIC] {
        let values: Vec<_> = (0..n)
            .map(|i| native::tensor::round_bf16(((i * 179 + 119) % 1047) as f32 / 32. - 8.))
            .collect();
        let src = g.bf(&values)?;
        let zeros = g.bf(&vec![0.; n])?;
        let scores = g.scratch(n * 4)?;
        g.run(c"combine_draft", n, &[0, 0, 0], &[&src, &zeros, &scores])?;
        let partial = g.scratch(n.div_ceil(1024) * 32 * 4)?;
        let sorted = rank(&g, &scores, &partial, n, 32)?;
        let mut expected: Vec<_> = (0..n).collect();
        expected.sort_by(|&i, &j| values[j].total_cmp(&values[i]));
        for (pair, &i) in g
            .read_u32(sorted, 64)?
            .as_chunks::<2>()
            .0
            .iter()
            .zip(&expected)
        {
            assert_eq!(f32::from_bits(pair[1]) as usize, i);
            assert_eq!(f32::from_bits(pair[0]), values[i]);
        }
    }
    Ok(())
}

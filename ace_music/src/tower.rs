//! Flash shares a Qwen3.5 tower across four roles. The LM repeats its core
//! with independent caches. Only the audio tower reverses alternate scans.
use crate::gpu::{Buf, Gpu, Kv, Params};
use native::Result;

pub struct State {
    pub pos: usize,
    layers: Vec<(Buf, Buf)>,
    pub taps: Option<Buf>,
    pub verifying: bool,
    // See gdn in ace.metal. Each bank fits the anchor and eight proposals.
    accepted: usize,
    bank: usize,
}
impl State {
    pub fn depth(&self) -> usize {
        self.layers.len()
    }
    pub fn new(g: &Gpu, depth: usize, capacity: usize) -> Result<Self> {
        Self::allocate(g, depth, capacity, 0)
    }
    pub fn allocate(g: &Gpu, depth: usize, capacity: usize, draft: usize) -> Result<Self> {
        assert!(draft <= 8);
        let taps = if draft > 0 {
            Some(g.scratch(capacity * 10240)?)
        } else {
            None
        };
        // A plain batched step also appends one anchor before committing.
        let slots = draft + 4;
        let mut layers = Vec::new();
        for i in 0..16 + 8 * depth {
            layers.push(if i % 4 == 3 {
                (g.scratch(capacity * 512)?, g.scratch(capacity * 512)?)
            } else {
                (
                    g.scratch(slots * 6144)?,
                    g.scratch(2 * (2048 * 128 + if draft > 0 { 18 * 4112 } else { 0 }))?,
                )
            });
        }
        Ok(Self {
            pos: 0,
            layers,
            taps,
            verifying: false,
            accepted: 0,
            bank: 0,
        })
    }
    // The cache keeps only the original state and a compact sequence of
    // rank-one updates. The next GDN scan consumes only the accepted ones.
    pub fn commit_prefix(&mut self, g: &Gpu, start: usize, rows: usize) -> Result<()> {
        assert!(self.verifying && rows > 0 && start + rows <= self.pos);
        for (i, (history, _)) in self.layers.iter().enumerate() {
            if i % 4 != 3 {
                g.run(c"draft_history", 6144, &[rows], &[history])?;
            }
        }

        self.accepted = rows;
        self.bank = 1 - self.bank;
        self.verifying = false;
        self.pos = start + rows;
        Ok(())
    }
}
pub struct Tower<'a> {
    pub g: &'a Gpu,
    pub w: &'a Params,
    pub prefix: &'a str,
    pub width: usize,
    pub offset: bool,
    pub audio: Option<usize>,
}
impl Tower<'_> {
    fn fast_decode(&self, m: usize) -> bool {
        m == 1 && self.w.adapters.is_empty() && self.w.q4()
    }
    fn norm(&self, x: &Buf, m: usize, name: &str) -> Result<Buf> {
        let y = self.g.scratch(m * self.width)?;
        self.g.run(
            if m <= 36 && self.prefix.is_empty() {
                c"rms_token"
            } else {
                c"rms"
            },
            m * 32,
            &[self.width, self.offset as usize],
            &[x, &self.w[name], &y],
        )?;
        Ok(y)
    }
    fn delta(
        &self,
        x: &Buf,
        m: usize,
        layer: &str,
        visit: usize,
        states: &[&mut State],
    ) -> Result<(Buf, Buf)> {
        let (g, w) = (self.g, self.w);
        let key = |s: &str| format!("{layer}.linear_attn.{s}");
        let proj = |name: &str, n| w.linear(g, x, m, self.width, n, &key(name));
        let batch = states.len().max(1);
        let pos = states.first().map_or(0, |s| s.pos);
        let verify = states.first().is_some_and(|s| s.verifying);
        let cache = states.first().map(|s| &s.layers[visit]);
        let mut args = [0; 13];
        args[..5].copy_from_slice(&[
            m / batch,
            (self.audio.is_some() && visit % 2 == 1) as usize,
            (pos != 0) as usize,
            cache.is_some() as usize,
            verify as usize,
        ]);
        for (i, s) in states.iter().enumerate() {
            args[5 + i] = if pos == 0 { 0 } else { s.accepted };
            args[9 + i] = s.bank;
        }
        let layer_at = |i: usize| states.get(i).map(|s| &s.layers[visit]);
        let conv = g.scratch(m * 6144)?;
        let (z, a, b) = if self.fast_decode(m)
            && pos > 0
            && let Some((prev, _)) = cache
        {
            let z = g.scratch(2048)?;
            let a = g.scratch(16)?;
            let b = g.scratch(16)?;
            g.run(
                c"q4_delta",
                8224 * 32,
                &[],
                &[
                    x,
                    &w[&key("in_proj_qkv.weight")],
                    &w[&key("in_proj_qkv.scales")],
                    &w[&key("in_proj_qkv.biases")],
                    &w[&key("in_proj_z.weight")],
                    &w[&key("in_proj_z.scales")],
                    &w[&key("in_proj_z.biases")],
                    &w[&key("in_proj_a.weight")],
                    &w[&key("in_proj_a.scales")],
                    &w[&key("in_proj_a.biases")],
                    &w[&key("in_proj_b.weight")],
                    &w[&key("in_proj_b.scales")],
                    &w[&key("in_proj_b.biases")],
                    &conv,
                    &z,
                    &a,
                    &b,
                    &w[&key("conv1d.weight")],
                    prev,
                ],
            )?;
            (z, a, b)
        } else {
            let qkv = proj("in_proj_qkv", 6144)?;
            let prev = |i| layer_at(i).map_or(&qkv, |c| &c.0);
            g.run(
                c"causal_conv",
                m * 6144,
                &args,
                &[
                    &qkv,
                    &w[&key("conv1d.weight")],
                    &conv,
                    prev(0),
                    prev(1),
                    prev(2),
                    prev(3),
                ],
            )?;
            if !verify && cache.is_some() {
                g.run(c"history", 6144, &[m], &[&qkv, prev(0)])?;
            }
            (
                proj("in_proj_z", 2048)?,
                proj("in_proj_a", 16)?,
                proj("in_proj_b", 16)?,
            )
        };
        let gates = g.scratch(m * 16 * 8)?;
        g.run(
            c"gdn_prep",
            m * 16 * 32,
            &args,
            &[
                &conv,
                &a,
                &b,
                &w[&key("A_log")],
                &w[&key("dt_bias")],
                &gates,
            ],
        )?;
        let y = g.scratch(m * 2048)?;
        let state = |i| layer_at(i).map_or(&gates, |c| &c.1);
        g.run(
            c"gdn",
            batch * 2048 * 32,
            &args,
            &[&conv, &gates, state(0), &y, state(1), state(2), state(3)],
        )?;
        g.run(
            c"gated_norm",
            m * 2048 / 4,
            &[],
            &[&y, &w[&key("norm.weight")], &z],
        )?;
        Ok((
            w.linear(g, &y, m, 2048, self.width, &key("out_proj"))?,
            conv,
        ))
    }
    fn attention(
        &self,
        x: &Buf,
        m: usize,
        layer: &str,
        visit: usize,
        states: &[&mut State],
    ) -> Result<(Buf, Buf)> {
        let (g, w) = (self.g, self.w);
        let key = |s: &str| format!("{layer}.self_attn.{s}");
        let proj = |s: &str, n| w.linear(g, x, m, self.width, n, &key(s));
        let q = proj("q_proj", 4096)?;
        let k = proj("k_proj", 512)?;
        let v = proj("v_proj", 512)?;
        let query = g.scratch(m * 2048)?;
        let tmp;
        let mut kv = Vec::new();
        let rows = m / states.len().max(1);
        if states.is_empty() {
            tmp = g.scratch(m * 512)?;
            kv.push(Kv {
                pos: 0,
                key: &tmp,
                value: &v,
            });
        } else {
            for (i, s) in states.iter().enumerate() {
                let (key, value) = &s.layers[visit];
                g.copy(&v, value, rows * 512, i * rows * 512, s.pos * 512)?;
                kv.push(Kv {
                    pos: s.pos,
                    key,
                    value,
                });
            }
        }
        g.rotary(
            rows,
            &kv,
            &q,
            &w[&key("q_norm.weight")],
            Some(&query),
            Some(self.offset),
        )?;
        g.rotary(
            rows,
            &kv,
            &k,
            &w[&key("k_norm.weight")],
            None,
            Some(self.offset),
        )?;
        let y = g.attend(rows, &kv, &query, Some(&q), self.audio.is_some())?;
        Ok((w.linear(g, &y, m, 2048, self.width, &key("o_proj"))?, query))
    }
    pub fn forward(
        &self,
        mut x: Buf,
        m: usize,
        norm: &str,
        lm: Option<(&mut [&mut State], &Params)>,
    ) -> Result<Buf> {
        let (g, w, k) = (self.g, self.w, self.width);
        let ff = if k == 1024 { 3584 } else { 6144 };
        let (states, boundary) = lm.unwrap_or((&mut [], w));
        let visits = states.first().map_or(24, |s| s.layers.len());
        let rows = m / states.len().max(1);
        let mut inject = [0; 6];
        inject[5] = rows;
        for (i, s) in states.iter().enumerate() {
            inject[i + 1] = s.pos;
            assert_eq!(s.layers.len(), visits);
            assert!(states.len() == 1 || (s.verifying && s.pos > 0));
        }
        let mut write = None;
        for visit in 0..visits {
            // Submit the first layers while the CPU encodes the rest of the token.
            if !states.is_empty() && visit > 0 && visit % 4 == 1 {
                g.commit();
            }
            let i = if visit < 8 {
                visit
            } else if visit >= visits - 8 {
                24 + visit - visits
            } else {
                8 + visit % 8
            };
            let layer = format!("{}layers.{i}", self.prefix);
            if i == 8 && !states.is_empty() {
                let weights = boundary;
                inject[0] = (visit == 8) as usize;
                if visit == 8 {
                    write = Some(weights.linear(g, &x, m, k, k, "projection")?);
                }
                g.run(
                    c"inject",
                    m * 32,
                    &inject,
                    &[
                        &x,
                        write.as_ref().unwrap(),
                        &weights["decay"],
                        &weights["scale"],
                        &weights["initial"],
                    ],
                )?;
            }
            let input = self.norm(&x, m, &format!("{layer}.input_layernorm.weight"))?;
            let full = i % 4 == 3;
            let (update, query) = if full {
                self.attention(&input, m, &layer, visit, states)?
            } else {
                self.delta(&input, m, &layer, visit, states)?
            };
            if let Some(start) = self.audio
                && i >= 18
            {
                let (dim, stride) = if full { (256, 2048) } else { (128, 6144) };
                g.run(
                    c"refine",
                    (m - start) * (2048 / dim) * 32,
                    &[dim, start, stride],
                    &[
                        &update,
                        &query,
                        &w[&format!("{layer}.refiner_key")],
                        &w[&format!("{layer}.refiner_value")],
                        &w[&format!("{layer}.refiner_scale")],
                    ],
                )?;
            }
            g.run(c"add", m * k, &[], &[&x, &update])?;
            drop((update, query, input));
            let post = self.norm(&x, m, &format!("{layer}.post_attention_layernorm.weight"))?;
            let gate = if self.fast_decode(m) {
                let gate = g.scratch(ff)?;
                let weight = |name: &str| &w[&format!("{layer}.mlp.{name}")];
                g.run(
                    c"q4_mlp",
                    ff * 32,
                    &[],
                    &[
                        &post,
                        weight("gate_proj.weight"),
                        weight("gate_proj.scales"),
                        weight("gate_proj.biases"),
                        weight("up_proj.weight"),
                        weight("up_proj.scales"),
                        weight("up_proj.biases"),
                        &gate,
                    ],
                )?;
                gate
            } else {
                let gate = w.linear(g, &post, m, k, ff, &format!("{layer}.mlp.gate_proj"))?;
                let up = w.linear(g, &post, m, k, ff, &format!("{layer}.mlp.up_proj"))?;
                g.run(c"activate", m * ff, &[1], &[&gate, &up])?;
                gate
            };
            let name = format!("{layer}.mlp.down_proj");
            if self.fast_decode(m) {
                g.run(
                    c"q4_residual",
                    k * 32,
                    &[ff],
                    &[
                        &gate,
                        &w[&format!("{name}.weight")],
                        &w[&format!("{name}.scales")],
                        &w[&format!("{name}.biases")],
                        &x,
                    ],
                )?;
            } else {
                let down = w.linear(g, &gate, m, ff, k, &name)?;
                g.run(c"add", m * k, &[], &[&x, &down])?;
            }
            if let Some(slot) = [1, 6, visits - 9, visits - 6, visits - 3]
                .iter()
                .position(|&v| v == visit)
            {
                for (index, s) in states.iter().enumerate() {
                    if let Some(taps) = &s.taps {
                        g.run(
                            c"draft_tap",
                            rows * k,
                            &[s.pos, slot, index * rows * k],
                            &[&x, taps],
                        )?;
                    }
                }
            }
        }
        for s in states {
            s.accepted = 0;
            s.pos += rows;
        }
        x = self.norm(&x, m, norm)?;
        Ok(x)
    }
}

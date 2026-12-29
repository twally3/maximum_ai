use crate::{
    gpu::{self, Tensor, bf, fp},
    packed::Block,
    tokenizer::Prompt,
    weights::Weights,
};
use std::cell::OnceCell;

#[derive(Default)]
struct Layout {
    coords: Vec<[i32; 3]>,
    ends: Vec<usize>,
    position: i32,
}
impl Layout {
    fn text(&mut self, n: usize) {
        for _ in 0..n {
            self.coords.push([self.position; 3]);
            self.position += 1;
            self.ends.push(self.coords.len());
        }
    }
    fn image(&mut self, (width, height): (usize, usize)) {
        let end = self.coords.len() + width * height;
        for y in 0..height as i32 {
            for x in 0..width as i32 {
                self.coords
                    .push([self.position, y - height as i32 / 2, x - width as i32 / 2]);
                self.ends.push(end);
            }
        }
        self.position += width.max(height) as i32;
    }
    fn rope(&self) -> Tensor {
        Tensor::phases(self.coords.len(), 128, |i, j| {
            let (axis, f, n) = match j {
                0..8 => (0, j, 8),
                8..36 => (1, j - 8, 28),
                _ => (2, j - 36, 28),
            };
            self.coords[i][axis] as f32 * 10000f32.powf(-(f as f32) / n as f32)
        })
    }
}
fn modulation(w: &Weights, t: f32) -> (Tensor, Tensor) {
    let t = fp(bf(fp(bf(t * 1000.)) / 1000.)) * 1000.;
    let phase: Vec<_> = (0..256)
        .map(|i| {
            let a = t * 10000f32.powf(-((i % 128) as f32) / 128.);
            if i < 128 { a.cos() } else { a.sin() }
        })
        .collect();
    let h = w
        .linear(
            &Tensor::floats(&phase, 256),
            "time_text_embed.timestep_embedder.linear_1",
        )
        .silu();
    let h = w
        .linear(&h, "time_text_embed.timestep_embedder.linear_2")
        .silu();
    (
        w.linear(&h, "modulation.1"),
        w.linear(&h, "norm_out.linear"),
    )
}

use crate::Attention;

enum Pass<'a> {
    Prefix(&'a Tensor),
    Target(Attention, usize),
}

type Cache = Vec<(Tensor, Tensor)>;
pub struct Denoiser {
    weights: Weights,
    layers: [OnceCell<Block>; 32],
    metal_sdpa: bool,
    precision: crate::Precision,
}
impl Denoiser {
    pub fn new(weights: Weights, precision: crate::Precision) -> Self {
        Self {
            weights,
            precision,
            metal_sdpa: std::env::var("QWEN_METAL_SDPA").as_deref() == Ok("1"),
            layers: std::array::from_fn(|_| OnceCell::new()),
        }
    }
    pub fn resident(&self) -> gpu::Residency {
        let projections = self
            .layers
            .iter()
            .filter_map(OnceCell::get)
            .flat_map(Block::tensors);
        gpu::Residency::new(self.weights.loaded().chain(projections))
    }

    fn blocks(
        &self,
        mut x: Tensor,
        m: &Tensor,
        cs: &Tensor,
        pass: Pass,
        cache: &mut Cache,
    ) -> Tensor {
        for (i, layer) in self.layers.iter().enumerate() {
            let name = format!("transformer_blocks.{i}");
            let w = &self.weights;
            let block = layer.get_or_init(|| {
                let block = Block::load(w, &name, self.precision);
                // Overlap packing with the next read and bound staging memory.
                gpu::submit();
                block
            });
            let norm = |part| w.get(&format!("{name}.attn.norm_{part}.weight"));
            let [q, k, v] = block.qkv(
                &x.adaptive(m, 0),
                norm("q"),
                norm("k"),
                cs,
                if matches!(pass, Pass::Target(..)) {
                    Some(&cache[i])
                } else {
                    None
                },
            );
            let a = match pass {
                Pass::Prefix(ends) => {
                    // Only K/V from the last prefix layer are consumed by the target.
                    if i + 1 == self.layers.len() {
                        cache.push((k, v));
                        break;
                    }
                    // Amortize tiling only on long reference sequences.
                    let out = if q.n >= 8192 {
                        q.stream(&k, &v, Some(ends))
                    } else {
                        q.attend(&k, &v, ends, 128)
                    };
                    cache.push((k, v));
                    out
                }
                Pass::Target(Attention::Merge, width) => q.merged_attention(&k, &v, width),
                Pass::Target(Attention::Full, _) if self.metal_sdpa => q.stream(&k, &v, None),
                Pass::Target(Attention::Full, _) => q.dense(&k, &v, 128),
            };
            x = x.gated(&block.output(&a), m, 4096);
            x = x.gated(&block.mlp(&x.adaptive(m, 8192)), m, 12288);
            if x.n >= 8192 || i % 4 == 3 {
                gpu::submit()
            }
        }
        x
    }
}

pub struct Condition {
    cache: Cache,
    rope: Tensor,
    width: usize,
}

// The widest prefix activation is the fused gate and up projection.
const MAX_PREFIX_TOKENS: usize = Tensor::MAX_ELEMENTS / (2 * 12_288);

pub fn prefix_tokens(prompt: &Prompt) -> native::Result<usize> {
    // Each image placeholder covers a 2x2 latent tile. The encoder drops
    // the system prompt, then the DiT replaces each placeholder with four rows.
    let extra = prompt
        .spans
        .iter()
        .map(|span| 3 * span.len())
        .sum::<usize>();
    let tokens = prompt.ids.len() - prompt.drop + extra;
    if tokens > MAX_PREFIX_TOKENS {
        return Err(native::invalid(format!(
            "Diffusion prefix needs {tokens} tokens (maximum {MAX_PREFIX_TOKENS}). Reduce reference resolution, use fewer images or shorten the prompt."
        )));
    }
    Ok(tokens)
}

impl Condition {
    pub fn prepare(
        model: &Denoiser,
        p: &Prompt,
        encoded: &Tensor,
        refs: &[Tensor],
        grids: &[(usize, usize)],
        target: (usize, usize),
        prefix_tokens: usize,
    ) -> Self {
        let w = &model.weights;
        let txt = encoded.zero_rms(w.get("txt_in.text_norm.weight"));
        let z = w.linear(&txt, "txt_in.in_layer");
        let z = z.gelu();
        let txt = w.linear(&z, "txt_in.out_layer");
        let prefix = Tensor::new(prefix_tokens, 4096);
        let mut layout = Layout::default();
        let mut cursor = 0;
        for ((span, latents), &grid) in p.spans.iter().zip(refs).zip(grids) {
            let count = span.start - p.drop - cursor;
            txt.copy_to(cursor, &prefix, layout.coords.len(), count);
            layout.text(count);
            assert_eq!(span.len() * 4, latents.n);
            w.linear(latents, "img_in")
                .copy_to(0, &prefix, layout.coords.len(), latents.n);
            layout.image(grid);
            cursor = span.end - p.drop;
        }
        txt.copy_to(cursor, &prefix, layout.coords.len(), txt.n - cursor);
        layout.text(txt.n - cursor);
        debug_assert_eq!(layout.coords.len(), prefix_tokens);
        let mut cache = Vec::with_capacity(32);
        let (m, _) = modulation(w, 0.);
        model.blocks(
            prefix,
            &m,
            &layout.rope(),
            Pass::Prefix(&Tensor::limits(&layout.ends)),
            &mut cache,
        );
        let mut output = Layout {
            position: layout.position,
            ..Default::default()
        };
        output.image(target);
        Self {
            cache,
            rope: output.rope(),
            width: target.0,
        }
    }
    pub fn predict(
        &mut self,
        model: &Denoiser,
        latents: &Tensor,
        t: f32,
        attention: Attention,
    ) -> Tensor {
        let w = &model.weights;
        let (m, scale) = modulation(w, t);
        let x = model.blocks(
            w.linear(latents, "img_in"),
            &m,
            &self.rope,
            Pass::Target(attention, self.width),
            &mut self.cache,
        );
        w.linear(&x.adaptive(&scale, 0), "proj_out")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefix_limit_counts_only_retained_text_and_expanded_image_tiles() {
        let mut p = Prompt {
            ids: vec![0; 14 + 8 + 6 * 4096],
            drop: 14,
            spans: (0..6).map(|i| 16 + i * 4096..16 + (i + 1) * 4096).collect(),
        };
        let error = prefix_tokens(&p).unwrap_err().to_string();
        assert!(
            error.contains("98312") && error.contains("87381"),
            "{error}"
        );
        p.spans.pop();
        p.ids.truncate(14 + 8 + 5 * 4096);
        assert_eq!(prefix_tokens(&p).unwrap(), 8 + 5 * 16384);
        p.ids.resize(14 + MAX_PREFIX_TOKENS - 5 * 4096 * 3, 0);
        assert_eq!(prefix_tokens(&p).unwrap(), MAX_PREFIX_TOKENS);
        p.ids.push(0);
        assert!(prefix_tokens(&p).is_err());
    }

    #[test]
    fn block_causal_positions() {
        let mut l = Layout::default();
        l.text(2);
        l.image((2, 2));
        l.image((4, 2));
        l.text(2);
        assert_eq!(
            l.ends,
            [1, 2, 6, 6, 6, 6, 14, 14, 14, 14, 14, 14, 14, 14, 15, 16]
        );
        assert_eq!(l.coords[2], [2, -1, -1]);
        assert_eq!(l.coords[6], [4, -1, -2]);
        assert_eq!(l.coords[14], [8; 3]);
    }
}

#[cfg(test)]
#[path = "dit_bench.rs"]
mod bench;

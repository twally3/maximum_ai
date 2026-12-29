//! Lazy Metal uploads from verified memory-mapped component shards.
use crate::gpu::Tensor;
use native::{
    Result,
    checkpoint::{DType, Weight},
    invalid,
};
use std::{cell::OnceCell, collections::HashMap};

struct Entry {
    weight: Weight,
    data: OnceCell<Tensor>,
}

pub struct Weights(HashMap<String, Entry>);
impl Weights {
    pub fn open(snapshot: &checkpoints::Snapshot, component: &str) -> Result<Self> {
        let source = snapshot.open_component(component)?;
        let mut map = HashMap::new();
        for name in source.names() {
            let weight = source.tensor(name)?;
            if !matches!(weight.dtype, DType::BF16 | DType::F32)
                || weight.shape.is_empty()
                || weight.is_empty()
                || weight.len() > i32::MAX as usize
            {
                return Err(invalid(format!("Unsupported {component} tensor {name}")));
            }
            map.insert(
                name.to_owned(),
                Entry {
                    weight,
                    data: OnceCell::new(),
                },
            );
        }
        if map.is_empty() {
            return Err(invalid(format!("Empty {component} weights")));
        }
        Ok(Self(map))
    }
    pub fn has(&self, k: &str) -> bool {
        self.0.contains_key(k)
    }
    pub fn shape(&self, k: &str) -> &[usize] {
        &self.0[k].weight.shape
    }
    pub fn get(&self, k: &str) -> &Tensor {
        let e = self
            .0
            .get(k)
            .unwrap_or_else(|| panic!("Missing weight {k}"));
        e.data.get_or_init(|| self.read_uncached(k))
    }

    // Packed projections keep only their transposed buffer. Metal retains
    // the transient source through completion of the packing command.
    pub fn read_uncached(&self, k: &str) -> Tensor {
        let w = &self.0[k].weight;
        Tensor::upload(w.shape[0], w.shape[1..].iter().product(), |words| {
            if w.dtype == DType::F32 {
                // Bound the temporary storage when rounding the base VAE.
                const CHUNK: usize = 1 << 20;
                let mut buf = vec![0; 4 * CHUNK.min(words.len())];
                for (i, chunk) in words.chunks_mut(CHUNK).enumerate() {
                    let bytes = &mut buf[..chunk.len() * 4];
                    w.read_bytes_at(4 * i * CHUNK, bytes).unwrap();
                    for (word, b) in chunk.iter_mut().zip(bytes.as_chunks::<4>().0) {
                        *word = crate::gpu::bf(f32::from_le_bytes(*b));
                    }
                }
            } else {
                read_bf16(w, 0, words);
            }
        })
    }
    pub fn linear(&self, x: &Tensor, k: &str) -> Tensor {
        let bias = format!("{k}.bias");
        x.linear(
            self.get(&format!("{k}.weight")),
            self.has(&bias).then(|| self.get(&bias)),
        )
    }
    pub fn embeddings(&self, k: &str, ids: &[usize]) -> Tensor {
        let w = &self.0[k].weight;
        assert_eq!(w.dtype, DType::BF16);
        let d = w.shape[1];
        Tensor::upload(ids.len(), d, |data| {
            for (row, &id) in data.chunks_exact_mut(d).zip(ids) {
                assert!(id < w.shape[0]);
                read_bf16(w, d * id, row);
            }
        })
    }
    pub fn loaded(&self) -> impl Iterator<Item = &Tensor> {
        self.0.values().filter_map(|e| e.data.get())
    }
    pub fn resident(&self) -> crate::gpu::Residency {
        crate::gpu::Residency::new(self.loaded())
    }
}

fn read_bf16(weight: &Weight, start: usize, words: &mut [u16]) {
    // Apple silicon is little-endian. Every bit pattern is a valid u16,
    // and this slice exclusively borrows the fresh shared Metal buffer.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), std::mem::size_of_val(words))
    };
    weight.read_bytes_at(2 * start, bytes).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires both official checkpoints"]
    fn all_shards_and_block_shapes() {
        for variant in ["base", "turbo"] {
            let snapshot = crate::releases::cached(variant);
            let text = Weights::open(snapshot, "text_encoder").unwrap();
            let dit = Weights::open(snapshot, "transformer").unwrap();
            let vae = Weights::open(snapshot, "vae").unwrap();
            for i in 0..36 {
                assert_eq!(
                    text.shape(&format!(
                        "model.language_model.layers.{i}.self_attn.k_proj.weight"
                    )),
                    [1024, 4096]
                );
            }
            for i in 0..27 {
                assert_eq!(
                    text.shape(&format!("model.visual.blocks.{i}.attn.qkv.weight")),
                    [3456, 1152]
                );
            }
            for i in 0..32 {
                assert_eq!(
                    dit.shape(&format!("transformer_blocks.{i}.img_mlp.out.weight")),
                    [4096, 12288]
                );
            }
            assert_eq!(vae.shape("decoder.conv_out.weight"), [4, 144, 3, 3]);
            assert_eq!(
                vae.0["decoder.conv_out.weight"].weight.dtype == DType::F32,
                variant == "base"
            );
        }
    }
}

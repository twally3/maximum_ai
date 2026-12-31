use crate::{gpu::Tensor, quant};
#[cfg(h3_cuda)]
#[path = "cuda/stream.rs"]
mod stream;
use std::{
    cell::OnceCell, collections::HashMap, fs::File, os::unix::fs::FileExt, path::Path, rc::Rc,
};
struct Entry {
    f32_storage: bool,
    q8: bool,
    packed: OnceCell<Tensor>,
    #[cfg(h3_cuda)]
    host: OnceCell<crate::gpu::HostProjection>,
    file: Rc<File>,
    offset: u64,
    shape: Vec<usize>,
    data: OnceCell<Tensor>,
}
pub struct Weights {
    #[cfg(h3_cuda)]
    reader: std::cell::RefCell<stream::Stream>,
    #[cfg(h3_cuda)]
    arena: Option<Rc<crate::gpu::HostArena>>,
    #[cfg(h3_cuda)]
    pub(crate) host_bytes: std::cell::Cell<usize>,
    #[cfg(h3_cuda)]
    pub(crate) cache_bytes: std::cell::Cell<usize>,
    entries: HashMap<String, Entry>,
    pub(crate) deltas: HashMap<String, crate::adapter::Delta>,
    pub(crate) metadata: HashMap<String, String>,
}
impl Weights {
    pub fn count(&self, prefix: &str) -> usize {
        self.entries
            .keys()
            .filter(|s| s.starts_with(prefix))
            .count()
    }
    pub fn open(shards: &[std::path::PathBuf]) -> Self {
        Self::files(shards.iter().cloned(), false)
    }
    pub fn adapter(path: &Path) -> Self {
        Self::files(std::iter::once(path.to_owned()), true)
    }
    pub fn matches_bf16(&self, k: &str, shape: &[usize]) -> bool {
        self.entries
            .get(k)
            .is_some_and(|e| !e.q8 && !e.f32_storage && e.shape == shape)
    }
    pub fn scalar_bf16(&self, k: &str) -> Option<f32> {
        if !self.matches_bf16(k, &[1]) {
            return None;
        }
        let e = &self.entries[k];
        let mut bytes = [0; 2];
        e.file.read_exact_at(&mut bytes, e.offset).ok()?;
        Some(crate::gpu::fp(u16::from_le_bytes(bytes)))
    }
    fn files(paths: impl Iterator<Item = std::path::PathBuf>, adapter: bool) -> Self {
        let mut metadata = HashMap::new();
        let mut map = HashMap::new();
        for path in paths {
            let f = Rc::new(File::open(&path).unwrap());
            let mut size = [0; 8];
            f.read_exact_at(&mut size, 0).unwrap();
            let len = u64::from_le_bytes(size);
            assert!(len < 100_000_000, "Invalid safetensors header");
            let mut bytes = vec![0; len as usize];
            f.read_exact_at(&mut bytes, 8).unwrap();
            let header = native::json::parse(std::str::from_utf8(&bytes).unwrap()).unwrap();
            let total = f.metadata().unwrap().len();
            for (name, item) in header.object().unwrap() {
                if name == "__metadata__" {
                    if adapter {
                        for (key, value) in item.object().unwrap() {
                            metadata.insert(key.clone(), value.string().unwrap().to_owned());
                        }
                    }
                    continue;
                }
                let dtype = item.get("dtype").unwrap().string().unwrap();
                let q8 = dtype == "H3Q8";
                let f32_storage = match dtype {
                    "BF16" | "H3Q8" => false,
                    "F32" => true,
                    dtype => panic!("Unsupported {dtype} weight {name}"),
                };
                let mut shape: Vec<_> = item
                    .get("shape")
                    .unwrap()
                    .array()
                    .unwrap()
                    .iter()
                    .map(|v| v.usize().unwrap())
                    .collect();
                if adapter && shape.is_empty() && name.ends_with(".alpha") {
                    shape.push(1);
                }
                let elements = shape
                    .iter()
                    .try_fold(1_usize, |n, d| n.checked_mul(*d))
                    .expect("Weight size overflow");
                assert!(
                    !shape.is_empty() && elements > 0 && elements <= i32::MAX as usize,
                    "Invalid shape for {name}"
                );
                if q8 {
                    assert!(shape.len() == 2 && shape[0] % 32 == 0);
                }
                let off = item.get("data_offsets").unwrap().array().unwrap();
                let offset = (8 + len).checked_add(off[0].u64().unwrap()).unwrap();
                let end = (8 + len).checked_add(off[1].u64().unwrap()).unwrap();
                assert_eq!(
                    if q8 {
                        elements as u64 / 32 * 36
                    } else {
                        (if f32_storage { 4 } else { 2 }) * elements as u64
                    },
                    end.checked_sub(offset).expect("Invalid data range")
                );
                assert!(end <= total, "Incomplete file {}", path.display());
                assert!(
                    map.insert(
                        name.clone(),
                        Entry {
                            f32_storage,
                            q8,
                            packed: OnceCell::new(),
                            #[cfg(h3_cuda)]
                            host: OnceCell::new(),
                            file: f.clone(),
                            offset,
                            shape,
                            data: OnceCell::new()
                        }
                    )
                    .is_none(),
                    "Duplicate weights in {}",
                    path.display()
                );
            }
        }
        assert!(!map.is_empty(), "No checkpoint shards");
        Self {
            #[cfg(h3_cuda)]
            reader: std::cell::RefCell::default(),
            #[cfg(h3_cuda)]
            arena: None,
            #[cfg(h3_cuda)]
            host_bytes: std::cell::Cell::new(0),
            #[cfg(h3_cuda)]
            cache_bytes: std::cell::Cell::new(usize::MAX),
            entries: map,
            deltas: HashMap::new(),
            metadata,
        }
    }
    // The memory probe runs block 0. Count the weights that production
    // retains for blocks 1..49 without making those allocations.
    #[cfg(all(test, h3_metal))]
    pub fn remaining_block_bytes(&self) -> u64 {
        self.entries
            .iter()
            .filter(|(key, _)| {
                key.starts_with("transformer_blocks.")
                    && !key.starts_with("transformer_blocks.0.")
                    && !key.ends_with("adaln_proj.linear.weight")
            })
            .map(|(_, entry)| {
                let elements = entry.shape.iter().product::<usize>() as u64;
                if entry.shape.len() == 2 {
                    // projection() also packs unconverted transformer matrices.
                    elements / 32 * 36
                } else {
                    elements * 2
                }
            })
            .sum()
    }

    pub fn has(&self, k: &str) -> bool {
        self.entries.contains_key(k)
    }
    pub fn shape(&self, k: &str) -> &[usize] {
        &self.entries[k].shape
    }
    pub fn get(&self, k: &str) -> &Tensor {
        let e = self
            .entries
            .get(k)
            .unwrap_or_else(|| panic!("Missing weight {k}"));
        assert!(!e.q8, "Packed weight {k} requires projection");
        e.data.get_or_init(|| self.read_uncached(k))
    }

    pub fn read_uncached(&self, k: &str) -> Tensor {
        #[cfg(test)]
        let _timer = crate::gpu::profile::section("weight loading");
        let e = &self.entries[k];
        Tensor::upload(
            if e.q8 {
                e.shape[0] / 32 * 18
            } else {
                e.shape[0]
            },
            e.shape[1..].iter().product(),
            |words| {
                #[cfg(h3_cuda)]
                if self.reader.borrow_mut().fill(k, words, e.f32_storage) {
                    return;
                }
                if e.f32_storage {
                    let mut buf = vec![0; 4 * words.len().min(1 << 20)];
                    for (i, chunk) in words.chunks_mut(1 << 20).enumerate() {
                        let bytes = &mut buf[..chunk.len() * 4];
                        e.file
                            .read_exact_at(bytes, e.offset + ((i as u64) << 22))
                            .unwrap();
                        for (word, b) in chunk.iter_mut().zip(bytes.as_chunks::<4>().0.iter()) {
                            *word = crate::gpu::bf(f32::from_le_bytes(*b));
                        }
                    }
                    return;
                }
                let buf = unsafe {
                    std::slice::from_raw_parts_mut(
                        words.as_mut_ptr().cast(),
                        std::mem::size_of_val(words),
                    )
                };
                e.file.read_exact_at(buf, e.offset).unwrap();
            },
        )
    }
    pub fn linear(&self, x: &Tensor, k: &str) -> Tensor {
        self.projection(k)(x)
    }
    fn read_packed(&self, key: &str, entry: &Entry) -> Tensor {
        let raw = self.read_uncached(key);
        if entry.q8 { raw } else { quant::pack(raw) }
    }

    fn packed<'a>(&self, key: &str, entry: &'a Entry) -> &'a Tensor {
        entry.packed.get_or_init(|| self.read_packed(key, entry))
    }

    fn expand_projection(&self, key: &str, entry: &Entry) -> Tensor {
        #[cfg(h3_cuda)]
        if entry.packed.get().is_none() {
            let bytes = entry.shape[0] / 32 * 36 * entry.shape[1];
            let Some(left) = self.cache_bytes.get().checked_sub(bytes) else {
                // Keep overflow in CPU memory when possible. A subsequent
                // pass then needs only a DMA, even under file-cache pressure.
                if entry.q8 {
                    let read = |data: &mut [u16]| {
                        if !self.reader.borrow_mut().fill(key, data, false) {
                            let buf = unsafe {
                                std::slice::from_raw_parts_mut(
                                    data.as_mut_ptr().cast(),
                                    std::mem::size_of_val(data),
                                )
                            };
                            entry.file.read_exact_at(buf, entry.offset).unwrap();
                        }
                    };
                    if entry.host.get().is_none() && self.host_bytes.get() < bytes {
                        return Tensor::expand_upload(entry.shape[0], entry.shape[1], read);
                    }
                    let host = entry.host.get_or_init(|| {
                        let left = self.host_bytes.get() - bytes;
                        self.host_bytes.set(left);
                        crate::gpu::HostProjection::new(bytes / 2, self.arena.as_ref(), read)
                    });
                    return host.expand(entry.shape[0], entry.shape[1]);
                }
                // Reserve space for activations. Only the expanded projection
                // survives this call when the packed cache is full.
                return quant::expand(&self.read_packed(key, entry));
            };
            self.cache_bytes.set(left);
        }
        quant::expand(self.packed(key, entry))
    }

    // The ordinary path populates these same caches on first use. The
    // AdaLN matrix streams once during setup and is never a resident weight.
    #[cfg(all(test, h3_metal))]
    pub fn preload_block(&self, index: usize) {
        let prefix = format!("transformer_blocks.{index}.");
        let mut matrices = 0;
        let mut norms = 0;
        for (key, entry) in &self.entries {
            if !key.starts_with(&prefix) || key.ends_with("adaln_proj.linear.weight") {
                continue;
            }
            if entry.shape.len() == 2 {
                self.packed(key, entry);
                matrices += 1;
            } else {
                self.get(key);
                norms += usize::from(key.ends_with(".weight"));
            }
        }
        assert_eq!((matrices, norms), (6, 4), "incomplete block {index}");
    }

    // Keep the expanded matrix alive for the duration of a tiled projection.
    pub fn projection<'a>(&'a self, k: &str) -> impl Fn(&Tensor) -> Tensor + use<'a> {
        self.projector::<false>(k)
    }

    #[cfg(h3_cuda)]
    pub fn gated_projection<'a>(&'a self, k: &str) -> impl Fn(&Tensor) -> Tensor + use<'a> {
        self.projector::<true>(k)
    }

    // The CUDA block can consume the base result in a fused adapter
    // kernel. Keep bias and weight loading identical across both paths.
    pub(crate) fn base_projection<'a>(&'a self, k: &str) -> impl Fn(&Tensor) -> Tensor + use<'a> {
        let bias = format!("{k}.bias");
        let b = self.has(&bias).then(|| self.get(&bias));
        let key = format!("{k}.weight");
        let e = self
            .entries
            .get(&key)
            .unwrap_or_else(|| panic!("Missing {key}"));
        let stream = k.starts_with("model.language_model.layers.") || k.contains("adaln_proj");
        let weight = if stream {
            let w = self.read_uncached(&key);
            if e.q8 { quant::expand(&w) } else { w }
        } else if e.q8 || k.starts_with("transformer_blocks.") {
            self.expand_projection(&key, e)
        } else {
            self.get(&key).clone()
        };
        move |x| x.linear(&weight, b)
    }

    fn projector<'a, const GATED: bool>(
        &'a self,
        k: &str,
    ) -> impl Fn(&Tensor) -> Tensor + use<'a, GATED> {
        let base = self.base_projection(k);
        let delta = self.deltas.get(k);
        move |x| {
            let out = base(x);
            if let Some(d) = delta {
                #[cfg(h3_cuda)]
                if GATED && let Some(y) = d.gated(x, &out) {
                    return y;
                }
                d.apply(x, &out);
            }
            #[cfg(h3_cuda)]
            if GATED {
                assert!(out.d.is_multiple_of(2));
                let y = Tensor::new(out.n, out.d / 2);
                let len = y.n * y.d;
                crate::gpu::map("packed_swiglu", &[&out, &y], &[len, y.d], len);
                return y;
            }
            out
        }
    }
    pub fn embeddings(&self, k: &str, ids: &[usize]) -> Tensor {
        let e = &self.entries[k];
        assert!(!e.f32_storage);
        let d = e.shape[1];
        Tensor::upload(ids.len(), d, |data| {
            for (row, &id) in data.chunks_exact_mut(d).zip(ids) {
                assert!(id < e.shape[0]);
                let bytes =
                    unsafe { std::slice::from_raw_parts_mut(row.as_mut_ptr().cast(), 2 * d) };
                e.file
                    .read_exact_at(bytes, e.offset + (2 * d * id) as u64)
                    .unwrap();
            }
        })
    }
    pub fn floats(&self, k: &str) -> Vec<f32> {
        let e = &self.entries[k];
        assert!(e.f32_storage);
        let mut v = vec![0f32; e.shape.iter().product()];
        let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len() * 4) };
        e.file.read_exact_at(bytes, e.offset).unwrap();
        v
    }
}

// H3 files use a safetensors-like index with a private H3Q8 storage tag.
// Preserve the original shape, F32 layers, embeddings and small tensors.
pub fn convert(input: &Path, output: &Path) -> native::Result<()> {
    use crate::gpu;
    use std::io::Write;
    let w = Weights::files(std::iter::once(input.to_owned()), false);
    let mut names: Vec<_> = w
        .entries
        .keys()
        .filter(|k| {
            if let Some(layer) = k.strip_prefix("model.language_model.layers.") {
                return layer.split('.').next().unwrap().parse::<usize>().unwrap() < 50;
            }
            !k.starts_with("lm_head.")
        })
        .collect();
    names.sort_by_key(|k| w.entries[*k].offset);
    let mut off = 0;
    let mut entries = vec![];
    let mut jobs = vec![];
    for k in names {
        let e = &w.entries[k];
        assert!(
            !e.q8
                && k.chars()
                    .all(|c| c.is_ascii_alphanumeric() || "._".contains(c))
        );
        let n: usize = e.shape.iter().product();
        let q = !e.f32_storage
            && e.shape.len() == 2
            && e.shape[0].is_multiple_of(32)
            && (k.starts_with("transformer_blocks.")
                || k.starts_with("model.language_model.layers."));
        let (dtype, size) = if q {
            ("H3Q8", n / 32 * 36)
        } else if e.f32_storage {
            ("F32", 4 * n)
        } else {
            ("BF16", 2 * n)
        };
        entries.push(format!(
            r#""{k}":{{"dtype":"{dtype}","shape":{:?},"data_offsets":[{off},{}]}}"#,
            e.shape,
            off + size
        ));
        off += size;
        jobs.push((k, q, size));
    }
    let header = format!("{{{}}}", entries.join(","));
    let mut f = File::create_new(output)?;
    f.write_all(&(header.len() as u64).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    for (k, q, size) in jobs {
        if q {
            let mat = quant::pack(w.read_uncached(k));
            let words = mat.read();
            assert_eq!(words.len() * 2, size);
            f.write_all(unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size) })?;
            drop(mat);
            gpu::trim();
        } else {
            let e = &w.entries[k];
            let mut buf = vec![0; size.min(8 << 20)];
            for start in (0..size).step_by(buf.len()) {
                let len = buf.len().min(size - start);
                e.file
                    .read_exact_at(&mut buf[..len], e.offset + start as u64)?;
                f.write_all(&buf[..len])?;
            }
        }
    }
    f.sync_all()?;
    drop(f);
    Weights::files(std::iter::once(output.to_owned()), false);
    Ok(())
}

#[test]
fn text_conversion_keeps_layer_49_and_vision_but_drops_layer_50_and_head() -> native::Result<()> {
    let dir = crate::test_dir::TestDir::new();
    let input = dir.0.join("model.safetensors");
    let output = dir.0.join("model.h3");
    let header = br#"{
        "model.language_model.layers.49.norm.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},
        "model.language_model.layers.50.norm.weight":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]},
        "lm_head.weight":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]},
        "model.visual.patch_embed.weight":{"dtype":"F32","shape":[1],"data_offsets":[6,10]}
    }"#;
    let mut data = (header.len() as u64).to_le_bytes().to_vec();
    data.extend_from_slice(header);
    for value in [1., 2., 3.] {
        data.extend_from_slice(&crate::gpu::bf(value).to_le_bytes());
    }
    data.extend_from_slice(&4.5_f32.to_le_bytes());
    std::fs::write(&input, &data)?;
    convert(&input, &output)?;
    assert_eq!(std::fs::read(&input)?, data);
    let converted = Weights::open(&[output]);
    assert_eq!(converted.count(""), 2);
    assert_eq!(
        converted.scalar_bf16("model.language_model.layers.49.norm.weight"),
        Some(1.)
    );
    assert_eq!(converted.floats("model.visual.patch_embed.weight"), [4.5]);
    Ok(())
}

#[cfg(h3_cuda)]
#[test]
#[ignore = "requires CUDA"]
fn streamed_and_cached_projections_match() -> native::Result<()> {
    let _device = crate::gpu::init();
    let dir = crate::test_dir::TestDir::new();
    let raw = dir.0.join("model.safetensors");
    let packed = dir.0.join("model.h3");
    let header = br#"{"transformer_blocks.0.test.weight":{"dtype":"BF16","shape":[32,8],"data_offsets":[0,512]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    for i in 0..256 {
        bytes.extend(crate::gpu::bf((i as f32).sin()).to_le_bytes());
    }
    std::fs::write(&raw, bytes)?;
    convert(&raw, &packed)?;
    let x = Tensor::floats(&[1.; 16], 8);
    let name = "transformer_blocks.0.test";
    let mut reference = None;
    for file in [raw, packed] {
        let w = Weights::open(&[file]);
        w.cache_bytes.set(0);
        let y = w.linear(&x, name).read();
        let e = &w.entries["transformer_blocks.0.test.weight"];
        assert!(e.packed.get().is_none());
        if e.q8 {
            let size = 8 * 36;
            w.host_bytes.set(size);
            assert_eq!(y, w.linear(&x, name).read());
            assert_eq!(w.host_bytes.get(), 0);
            assert_eq!(e.host.get().unwrap().len() * 2, size);
            assert_eq!(y, w.linear(&x, name).read());
            assert!(e.packed.get().is_none());
        }
        w.cache_bytes.set(8 * 36);
        assert_eq!(y, w.linear(&x, name).read());
        assert_eq!(w.cache_bytes.get(), 0);
        assert!(e.packed.get().is_some());
        assert_eq!(y, w.linear(&x, name).read());
        if let Some(other) = reference {
            assert_eq!(y, other);
        }
        reference = Some(y);
    }
    Ok(())
}

//! A session owns a serial Metal queue. Only immutable uploads and completed
//! readbacks cross the CPU/GPU boundary. Recycled buffers stay on that queue.
use native::{Result, checkpoint::Weights, invalid};
use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{CStr, c_void},
    rc::Rc,
};

type Ptr = *mut c_void;
unsafe extern "C" {
    fn ace_create() -> Ptr;
    fn ace_alloc(s: Ptr, len: usize) -> Ptr;
    fn ace_contents(b: Ptr) -> *mut u8;
    fn ace_release(p: Ptr);
    fn ace_run(
        s: Ptr,
        name: *const i8,
        count: usize,
        width: usize,
        buffers: *const Ptr,
        n: usize,
        params: *const u32,
        bytes: usize,
    ) -> bool;
    fn ace_commit(s: Ptr);
    fn ace_wait(s: Ptr) -> bool;
}
struct Handle(Ptr);
impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { ace_release(self.0) }
    }
}
type Pool = Rc<RefCell<HashMap<usize, Vec<Handle>>>>;
pub struct Buf {
    raw: Option<Handle>,
    bytes: usize,
    pool: Option<Pool>,
}
impl Buf {
    fn ptr(&self) -> Ptr {
        self.raw.as_ref().unwrap().0
    }
}
impl Drop for Buf {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            pool.borrow_mut()
                .entry(self.bytes)
                .or_default()
                .push(self.raw.take().unwrap());
        }
    }
}
pub struct Kv<'a> {
    pub pos: usize,
    pub key: &'a Buf,
    pub value: &'a Buf,
}

pub struct Gpu {
    pub progress: crate::progress::Progress,
    device: Handle,
    pool: Pool,
}
impl Gpu {
    pub fn new() -> Result<Self> {
        let ptr = unsafe { ace_create() };
        if ptr.is_null() {
            return Err(invalid(
                "ACE requires Apple silicon and Metal with BF16 support",
            ));
        }
        Ok(Self {
            progress: Default::default(),
            device: Handle(ptr),
            pool: Pool::default(),
        })
    }
    fn allocate(&self, bytes: usize) -> Result<Handle> {
        let ptr = unsafe { ace_alloc(self.device.0, bytes) };
        if ptr.is_null() {
            return Err(invalid(format!("Metal allocation of {bytes} bytes failed")));
        }
        Ok(Handle(ptr))
    }
    pub fn scratch(&self, elements: usize) -> Result<Buf> {
        let bytes = (elements * 2).next_multiple_of(4096);
        let raw = match self.pool.borrow_mut().entry(bytes).or_default().pop() {
            Some(b) => b,
            None => self.allocate(bytes)?,
        };
        Ok(Buf {
            raw: Some(raw),
            bytes,
            pool: Some(self.pool.clone()),
        })
    }
    pub fn clear(&self) {
        self.pool.borrow_mut().clear()
    }
    pub fn upload(&self, data: &[u8]) -> Result<Buf> {
        let b = self.allocate(data.len())?;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ace_contents(b.0), data.len()) };
        Ok(Buf {
            raw: Some(b),
            bytes: data.len(),
            pool: None,
        })
    }
    pub fn bf(&self, data: &[f32]) -> Result<Buf> {
        let bits: Vec<u16> = data
            .iter()
            .map(|&x| (native::tensor::round_bf16(x).to_bits() >> 16) as u16)
            .collect();
        self.upload(unsafe { bits.align_to::<u8>().1 })
    }
    pub fn ids(&self, data: &[usize]) -> Result<Buf> {
        let ids: Vec<u32> = data.iter().map(|&id| id as u32).collect();
        self.upload(unsafe { ids.align_to::<u8>().1 })
    }
    pub fn run(&self, name: &CStr, count: usize, args: &[usize], bufs: &[&Buf]) -> Result<()> {
        let mut ptrs = [std::ptr::null_mut(); 24];
        let mut params = [0u32; 16];
        for (i, b) in bufs.iter().enumerate() {
            ptrs[i] = b.ptr()
        }
        for (i, &n) in args.iter().enumerate() {
            params[i] = n.try_into()?
        }
        if !unsafe {
            ace_run(
                self.device.0,
                name.as_ptr(),
                count,
                if name == c"rank_draft" {
                    1024
                } else if matches!(
                    name.to_bytes(),
                    b"window4"
                        | b"window8"
                        | b"window9"
                        | b"window16"
                        | b"batch_window"
                        | b"batch_bf"
                ) {
                    256
                } else {
                    128
                },
                ptrs.as_ptr(),
                bufs.len(),
                params.as_ptr(),
                64,
            )
        } {
            return Err(invalid(format!("ACE Metal dispatch failed for {name:?}")));
        }
        Ok(())
    }
    /// Cache keys use absolute positions. Queries stay in the packed input order.
    pub fn rotary(
        &self,
        rows: usize,
        caches: &[Kv<'_>],
        x: &Buf,
        norm: &Buf,
        query: Option<&Buf>,
        offset: Option<bool>,
    ) -> Result<()> {
        let heads = if query.is_some() { 8 } else { 2 };
        let stride = if heads == 8 && offset.is_some() {
            512
        } else {
            256
        };
        let mut args = [0; 8];
        args[..4].copy_from_slice(&[stride, rows, heads, offset.unwrap_or(false) as usize]);
        let mut buffers = [x, norm, x, x, x, x];
        for i in 0..4 {
            let c = &caches[i % caches.len()];
            args[4 + i] = c.pos;
            buffers[2 + i] = query.unwrap_or(c.key);
        }
        self.run(
            if offset.is_some() {
                c"rope"
            } else {
                c"draft_rope"
            },
            rows * caches.len() * heads * 32,
            &args,
            &buffers,
        )
    }
    /// Partition long KV scans across 16 SIMD groups per query. Target
    /// queries see only earlier positions. The drafter attends its full block.
    pub fn attend(
        &self,
        rows: usize,
        caches: &[Kv<'_>],
        query: &Buf,
        gate: Option<&Buf>,
        full: bool,
    ) -> Result<Buf> {
        let Kv {
            pos,
            key: keys,
            value: values,
        } = caches[0];
        let total = rows * caches.len();
        let y = self.scratch(total * 2048)?;
        let ungated = gate.is_none() as usize;
        let gate = gate.unwrap_or(query);
        if caches.len() > 1 || pos >= 64 && (rows <= 9 || pos >= 1024) {
            let count = 16;
            let parts = self.scratch(total * count * 8 * 260 * 2)?;
            let mut args = [rows, count, full as usize, pos, 0, 0, 0];
            let mut buffers = [
                query, keys, values, &parts, keys, values, keys, values, keys, values,
            ];
            for (i, c) in caches.iter().enumerate().skip(1) {
                args[3 + i] = c.pos;
                buffers[2 + i * 2] = c.key;
                buffers[3 + i * 2] = c.value;
            }
            self.run(c"attention_parts", total * count * 8 * 32, &args, &buffers)?;
            self.run(
                c"attention_reduce",
                total * 2048,
                &[count, ungated],
                &[&parts, gate, &y],
            )?;
        } else {
            self.run(
                c"attention",
                rows * 8 * 32,
                &[pos + rows, full as usize, pos, ungated],
                &[query, keys, values, gate, &y],
            )?;
        }
        Ok(y)
    }
    pub fn commit(&self) {
        unsafe { ace_commit(self.device.0) }
    }
    pub fn wait(&self) -> Result<()> {
        if !unsafe { ace_wait(self.device.0) } {
            return Err(invalid("ACE Metal command failed"));
        }
        Ok(())
    }
    pub fn read_u32(&self, b: &Buf, len: usize) -> Result<Vec<u32>> {
        self.wait()?;
        assert!(len * 4 <= b.bytes);
        Ok(
            unsafe { std::slice::from_raw_parts(ace_contents(b.ptr()).cast::<u32>(), len) }
                .to_vec(),
        )
    }
    pub fn read(&self, b: &Buf, offset: usize, len: usize, half: bool) -> Result<Vec<f32>> {
        self.wait()?;
        assert!((offset + len) * 2 <= b.bytes);
        let words = unsafe {
            std::slice::from_raw_parts(ace_contents(b.ptr()).cast::<u16>().add(offset), len)
        };
        let data: Vec<_> = words
            .iter()
            .map(|&w| {
                if half {
                    native::checkpoint::half_to_float(w)
                } else {
                    f32::from_bits((w as u32) << 16)
                }
            })
            .collect();
        if data.iter().any(|x| !x.is_finite()) {
            return Err(invalid("Non-finite ACE model output"));
        }
        Ok(data)
    }
    /// The kth largest block maximum is a lower bound for the kth
    /// largest logit. Include one extra block per possible penalized or
    /// masked token. Scores can only decrease, so this also bounds the
    /// final kth score. Keep ties in increasing token order.
    pub fn candidates(
        &self,
        b: &Buf,
        rows: usize,
        n: usize,
        keep: usize,
    ) -> Result<Vec<Vec<(usize, f32)>>> {
        let block = if keep > 512 && n < 65536 {
            8
        } else if n < 65536 {
            32
        } else {
            128
        };
        let blocks = n.div_ceil(block);
        let peaks = self.scratch(rows * blocks)?;
        assert!(2 * rows * n <= b.bytes && keep > 0);
        self.run(
            if block == 8 { c"peaks8" } else { c"peaks" },
            rows * blocks * block.min(32),
            &[n, blocks, block],
            &[b, &peaks],
        )?;
        let maxima = self.read(&peaks, 0, rows * blocks, false)?;
        // The read above completed all earlier writes to the shared buffer.
        // This borrow ends before the buffer can return to the scratch pool.
        let words =
            unsafe { std::slice::from_raw_parts(ace_contents(b.ptr()).cast::<u16>(), rows * n) };
        let mut result = Vec::with_capacity(rows);
        for (row, peaks) in words.chunks_exact(n).zip(maxima.chunks_exact(blocks)) {
            let mut order = peaks.to_vec();
            let floor = *order
                .select_nth_unstable_by(keep.min(blocks) - 1, |a, b| b.total_cmp(a))
                .1;
            let mut sparse = Vec::new();
            for (i, (&hi, values)) in peaks.iter().zip(row.chunks(block)).enumerate() {
                if hi < floor {
                    continue;
                }
                for (j, &w) in values.iter().enumerate() {
                    let v = f32::from_bits((w as u32) << 16);
                    if v >= floor {
                        sparse.push((i * block + j, v))
                    }
                }
            }
            result.push(sparse)
        }
        Ok(result)
    }
    pub fn copy(&self, x: &Buf, y: &Buf, len: usize, from: usize, to: usize) -> Result<()> {
        assert!(2 * (from + len) <= x.bytes && 2 * (to + len) <= y.bytes);
        self.run(c"copy_words", len, &[from, to], &[x, y])
    }
}

#[derive(Default)]
pub struct Params {
    pub tensors: HashMap<String, Buf>,
    pub adapters: HashMap<String, crate::adapter::Pair>,
}
impl std::ops::Index<&str> for Params {
    type Output = Buf;
    fn index(&self, k: &str) -> &Buf {
        &self.tensors[k]
    }
}
impl Params {
    pub fn quantize(&mut self, g: &Gpu, name: &str, data: &[u8], bits: usize) -> Result<()> {
        let len = data.len() / 2;
        assert!(len.is_multiple_of(64) && matches!(bits, 4 | 8));
        let source = g.upload(data)?;
        let alloc = |bytes| -> Result<Buf> {
            Ok(Buf {
                raw: Some(g.allocate(bytes)?),
                bytes,
                pool: None,
            })
        };
        let packed = alloc(len * bits / 8)?;
        let scale = alloc(len / 32)?;
        let offset = alloc(len / 32)?;
        g.run(
            c"draft_quantize",
            len / 2,
            &[bits],
            &[&source, &packed, &scale, &offset],
        )?;
        self.tensors.insert(format!("{name}.weight"), packed);
        self.tensors.insert(format!("{name}.scales"), scale);
        self.tensors.insert(format!("{name}.biases"), offset);
        Ok(())
    }
    pub fn q4(&self) -> bool {
        self.tensors
            .get("embed_tokens.scales")
            .is_some_and(|s| self["embed_tokens.weight"].bytes == 16 * s.bytes)
    }
    pub fn load(g: &Gpu, weights: &Weights) -> Result<Self> {
        let mut map = HashMap::new();
        for name in weights.names() {
            let t = weights.tensor(name)?;
            map.insert(name.to_owned(), g.upload(t.raw_bytes())?);
        }
        Ok(Self {
            tensors: map,
            ..Default::default()
        })
    }
    pub fn pack(&mut self, g: &Gpu, keep_original: bool) -> Result<()> {
        let keys: Vec<_> = self
            .tensors
            .keys()
            .filter_map(|s| s.strip_suffix(".weight"))
            .filter(|s| {
                s.contains("layers.") && s.ends_with("proj")
                    || s.ends_with("in_proj_qkv")
                    || s.ends_with("in_proj_z")
                    || *s == "fc"
                    || *s == "model.proj_in"
                    || *s == "model.proj_out"
            })
            .map(str::to_owned)
            .collect();
        for (i, name) in keys.iter().enumerate() {
            let key = format!("{name}.weight");
            let w = &self[&key];
            let scales = self.tensors.get(&format!("{name}.scales"));
            let offsets = self.tensors.get(&format!("{name}.biases"));
            let bits = scales.map_or(16, |s| w.bytes * 16 / s.bytes / 64);
            let width =
                if name.starts_with("prompt_encoder.") || name.starts_with("lyrics_encoder.") {
                    1024
                } else {
                    2048
                };
            let k = if name.ends_with("down_proj") {
                if width == 1024 { 3584 } else { 6144 }
            } else if name.ends_with("out_proj") || name.ends_with("o_proj") {
                2048
            } else if name == "fc" {
                10240
            } else if name == "model.proj_in" {
                8192
            } else {
                width
            };
            let n = w.bytes * 8 / bits / k;
            if !n.is_multiple_of(32) {
                continue;
            }
            let packed = Buf {
                raw: Some(g.allocate(k * n * 2)?),
                bytes: k * n * 2,
                pool: None,
            };
            g.run(
                c"pack",
                k * n / 2,
                &[k, n, bits, (name == "model.proj_out") as usize],
                &[w, scales.unwrap_or(w), offsets.unwrap_or(w), &packed],
            )?;
            self.tensors.insert(format!("{name}.packed"), packed);
            if !keep_original {
                self.tensors.remove(&key);
            }
            if i % 16 == 15 {
                g.wait()?;
            }
        }
        g.wait()
    }
    pub fn linear(
        &self,
        g: &Gpu,
        x: &Buf,
        rows: usize,
        k: usize,
        n: usize,
        name: &str,
    ) -> Result<Buf> {
        let y = self.project(g, x, [rows, k, n], name, 0, 0)?;
        if let Some(pair) = self.adapters.get(name) {
            let r = pair.rank;
            let reduced = g.scratch(rows * r)?;
            if rows >= 16 && r.is_multiple_of(8) {
                // Large adapter applications use matrix tiles for both factors.
                let up = g.scratch(rows * n)?;
                for (src, matrix, out, inner, width) in [
                    (x, &pair.down, &reduced, k, r),
                    (&reduced, &pair.up, &up, r, n),
                ] {
                    g.run(
                        c"gemm",
                        rows.div_ceil(32) * width.div_ceil(32) * 32,
                        &[rows, inner, width, 16],
                        &[src, matrix, out, matrix, matrix, matrix],
                    )?;
                }
                g.run(c"add", rows * n, &[], &[&y, &up])?;
                return Ok(y);
            }
            g.run(
                c"lora",
                rows * r * 32,
                &[k, r, 0],
                &[x, &pair.down, &reduced],
            )?;
            g.run(
                c"lora",
                rows * n * 32,
                &[r, n, 1],
                &[&reduced, &pair.up, &y],
            )?;
        }
        Ok(y)
    }
    pub fn project(
        &self,
        g: &Gpu,
        x: &Buf,
        [m, k, n]: [usize; 3],
        name: &str,
        start: usize,
        input_row: usize,
    ) -> Result<Buf> {
        if m > 1
            && m <= 36
            && n >= 128
            && k.is_multiple_of(128)
            && let Some(sc) = self.tensors.get(&format!("{name}.scales"))
            && let Some(w) = self.tensors.get(&format!("{name}.weight"))
        {
            let y = g.scratch(m * n)?;
            let bits = w.bytes * 16 / sc.bytes / 64;
            assert!((start + n) * k * bits <= w.bytes * 8 && (input_row + m) * k * 2 <= x.bytes);
            let pair = m == 2 && bits == 4 && k.is_multiple_of(512);
            g.run(
                if pair {
                    c"q4_pair"
                } else if m > 9 {
                    c"batch_window"
                } else if m == 9 {
                    c"window9"
                } else if bits == 4 {
                    c"window4"
                } else {
                    c"window8"
                },
                if pair {
                    n * 32
                } else {
                    n.div_ceil(8) * 256 * m.div_ceil(16)
                },
                &[m, k, n, bits, 0, start, input_row],
                &[x, w, &y, w, sc, &self[&format!("{name}.biases")]],
            )?;
            return Ok(y);
        }
        if m > 1
            && m <= 36
            && n >= 128
            && k.is_multiple_of(256)
            && let Some(w) = self.tensors.get(&format!("{name}.weight"))
            && !self.tensors.contains_key(&format!("{name}.scales"))
            && (self.tensors.contains_key("embed_tokens.weight")
                || m > 8 && self.tensors.contains_key("fc.packed"))
        {
            assert!((start + n) * k * 2 <= w.bytes && (input_row + m) * k * 2 <= x.bytes);
            let y = g.scratch(m * n)?;
            g.run(
                if m > 8 { c"batch_bf" } else { c"window16" },
                n.div_ceil(16) * 256 * m.div_ceil(16),
                &[m, k, n, 16, 0, start, input_row, 256],
                &[x, w, &y, w, w, w],
            )?;
            return Ok(y);
        }
        if m > 1 && name == "embed_tokens" {
            // Odd vocabulary lengths cannot be stored as pairs of elements.
            let result = g.scratch(m * n)?;
            for i in 0..m {
                let row = self.project(g, x, [1, k, n], name, start, input_row + i)?;
                g.copy(&row, &result, n, 0, i * n)?;
            }
            return Ok(result);
        }
        let bias = self.tensors.get(&format!("{name}.bias"));
        if let Some(packed) = self.tensors.get(&format!("{name}.packed"))
            && (m > 1 || !self.tensors.contains_key(&format!("{name}.weight")))
        {
            assert_eq!(packed.bytes, k * n * 2);
            let y = g.scratch(m * n)?;
            if m <= 8
                && self.tensors.contains_key("fc.packed")
                && bias.is_none()
                && k.is_multiple_of(64)
            {
                let parts = 8;
                let tmp = g.scratch(m * n * parts * 2)?;
                g.run(
                    c"tiny_mm",
                    n * parts,
                    &[m, k, n, parts, 0, 0, input_row],
                    &[x, packed, &tmp, packed],
                )?;
                g.run(c"sum_mm", m * n / 4, &[parts, m * n / 4], &[&tmp, &y])?;
                return Ok(y);
            }
            if (self.q4() || self.tensors.contains_key("embed_tokens.weight"))
                && m <= 128
                && k >= 2048
                && bias.is_none()
            {
                let parts = 4;
                let tmp = g.scratch(m * n * parts * 2)?;
                g.run(
                    c"split_mm",
                    m.div_ceil(32) * n * parts,
                    &[m, k, n, parts, 0, 0, input_row],
                    &[x, packed, &tmp, packed],
                )?;
                g.run(c"sum_mm", m * n / 4, &[parts, m * n / 4], &[&tmp, &y])?;
                return Ok(y);
            }
            // The diffusion and text towers keep only packed weights.
            // Sixteen-row tiles give narrow projections more parallel work
            // and avoid computing sixteen padded rows on a short final tile.
            let short = m <= 128
                || (n <= 2048 || (1..=16).contains(&(m % 32)))
                    && !self.tensors.contains_key(&format!("{name}.weight"));
            g.run(
                if short { c"packed_short" } else { c"packed_mm" },
                m.div_ceil(if short { 16 } else { 32 }) * n,
                &[m, k, n, 0, bias.is_some() as usize, 0, input_row],
                &[x, packed, &y, bias.unwrap_or(packed)],
            )?;
            return Ok(y);
        }
        let w = &self[&format!("{name}.weight")];
        let scales = self.tensors.get(&format!("{name}.scales"));
        let offsets = self.tensors.get(&format!("{name}.biases"));
        let bits = if let Some(s) = scales {
            w.bytes * 16 / s.bytes / 64
        } else {
            16
        };
        assert!(w.bytes * 8 >= (start + n) * k * bits && x.bytes >= (input_row + m) * k * 2);
        let y = g.scratch(m * n)?;
        let transpose = name == "model.proj_out";
        let args = [
            m,
            k,
            n,
            bits,
            usize::from(bias.is_some()),
            start,
            input_row,
            usize::from(transpose),
        ];
        let bufs = [
            x,
            w,
            &y,
            bias.unwrap_or(w),
            scales.unwrap_or(w),
            offsets.unwrap_or(w),
        ];
        if bits != 4 && k.is_multiple_of(256) && !transpose && bias.is_none() && (n == 16 || m == 1)
        {
            g.run(c"vector_rows", m * n * 32, &args, &bufs)?;
        } else if bits == 4 && m > 1 && n == 16 {
            g.run(c"gate_rows", m * n * 32, &args, &bufs)?;
        } else if m == 1 && !transpose {
            g.run(
                if bits == 4 { c"q4_mv" } else { c"gemv" },
                n * 32,
                &args,
                &bufs,
            )?;
        } else {
            g.run(c"gemm", m.div_ceil(32) * n.div_ceil(32) * 32, &args, &bufs)?;
        }
        Ok(y)
    }
    pub fn embed(&self, g: &Gpu, name: &str, ids: &[usize], width: usize) -> Result<Buf> {
        let w = &self[&format!("{name}.weight")];
        let bits = self
            .tensors
            .get(&format!("{name}.scales"))
            .map_or(16, |s| w.bytes * 16 / s.bytes / 64);
        assert!(ids.iter().all(|id| (id + 1) * width * bits <= w.bytes * 8));
        self.lookup(g, name, &g.ids(ids)?, [0, ids.len(), width])
    }

    pub fn lookup(
        &self,
        g: &Gpu,
        name: &str,
        ids: &Buf,
        [offset, count, width]: [usize; 3],
    ) -> Result<Buf> {
        assert!(ids.bytes >= 4 * (offset + count));
        let y = g.scratch(count * width)?;
        let w = &self[&format!("{name}.weight")];
        let scales = self.tensors.get(&format!("{name}.scales"));
        let offsets = self.tensors.get(&format!("{name}.biases"));
        let bits = scales.map_or(16, |s| w.bytes * 16 / s.bytes / 64);
        let limit = w.bytes * 8 / bits / width;
        g.run(
            c"lookup",
            count * width,
            &[width, bits, offset, limit],
            &[ids, w, &y, scales.unwrap_or(w), offsets.unwrap_or(w)],
        )?;
        Ok(y)
    }
}

// End any outstanding encoder even on early returns from a failed dispatch.
impl Drop for Gpu {
    fn drop(&mut self) {
        let _ = self.wait();
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires cached DSpark checkpoint and Metal"]
fn draft_affine_matches_mlx() -> Result<()> {
    use crate::releases;
    let g = Gpu::new()?;
    let files = checkpoints::Cache::workspace(true)?
        .pinned_files(&releases::RELEASE, std::path::Path::new(releases::ID))?;
    let path = files.file("drafter/model.safetensors")?;
    let raw = Weights::open_files(path.parent().unwrap(), ["model.safetensors"])?;
    let x = raw.tensor("layers.0.self_attn.q_proj.weight")?;
    for (bits, words, scale) in [
        (
            4,
            [
                1940546703u32,
                3626511466,
                2235471285,
                1906991725,
                3329612302,
                881547436,
            ],
            -0.009_399_414_f32,
        ),
        (
            8,
            [
                1648198143u32,
                2033889961,
                516976293,
                3615827840,
                2555557466,
                2404726507,
            ],
            -0.000_553_131_1_f32,
        ),
    ] {
        let mut w = Params::default();
        w.quantize(&g, "first", &x.raw_bytes()[..4096], bits)?;
        assert_eq!(g.read(&w["first.scales"], 0, 1, false)?[0], scale);
        assert_eq!(g.read(&w["first.biases"], 0, 1, false)?[0], 0.075_195_31);
        // Both readbacks waited for the quantizer. The output has 2048
        // packed values in shared memory, at least 256 aligned u32 words.
        let actual = unsafe {
            std::slice::from_raw_parts(
                ace_contents(w["first.weight"].ptr()).cast::<u32>(),
                words.len(),
            )
        };
        assert_eq!(actual, words);
    }
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires Metal"]
fn verification_tiles_match_single_rows() -> Result<()> {
    let g = Gpu::new()?;
    let k = 2048;
    let mut rng = crate::Random::new(147);
    let values: Vec<_> = (0..k * 130)
        .map(|_| (native::tensor::round_bf16(rng.normal()).to_bits() >> 16) as u16)
        .collect();
    let bytes = unsafe { values.align_to::<u8>().1 };
    let x = g.bf(&(0..37 * k).map(|_| rng.normal()).collect::<Vec<_>>())?;
    for bits in [4, 8, 16] {
        let mut w = Params::default();
        if bits != 16 {
            w.quantize(&g, "embed_tokens", bytes, bits)?;
        } else {
            w.tensors
                .insert("embed_tokens.weight".into(), g.upload(bytes)?);
        }
        for n in [16, 129] {
            let mut reference = Vec::new();
            for row in 1..=36 {
                let y = w.project(&g, &x, [1, k, n], "embed_tokens", 1, row)?;
                reference.extend(g.read(&y, 0, n, false)?);
            }
            for m in 2..=36 {
                let y = w.project(&g, &x, [m, k, n], "embed_tokens", 1, 1)?;
                let out = g.read(&y, 0, n * m, false)?;
                let error: f32 = out
                    .iter()
                    .zip(&reference)
                    .map(|(v, r)| (v - r).powi(2))
                    .sum();
                let power: f32 = out.iter().map(|v| v * v).sum();
                assert!(
                    error < power * 1e-5,
                    "{bits}-bit {m}x{n} error {}",
                    error / power
                );
            }
        }
    }
    Ok(())
}

//! CUDA-specific operations on the shared tensor storage.
use super::{Id, Tensor};
use std::{cell::Cell, ffi::c_char, ptr};

unsafe extern "C" {
    fn h3_gpu_start() -> bool;
    pub(super) fn h3_cuda_stop();
    fn h3_stage(bytes: usize) -> *mut u16;
    fn h3_upload_new(bytes: usize) -> Id;
    fn h3_host_cache(bytes: usize) -> *mut u16;
    fn h3_host_release(data: *mut u16);
    fn h3_expand_upload(dest: Id, groups: u32, d: u32, source: *const u16) -> bool;
    pub(super) fn h3_clear_spill();
    #[cfg(test)]
    fn h3_upload(dest: Id, offset: usize, bytes: usize) -> bool;
    fn h3_read(dest: *mut u16, src: Id, bytes: usize) -> bool;
    fn h3_cuda_project(
        input: bool,
        x: Id,
        w: Id,
        b: Id,
        y: Id,
        offset: usize,
        m: i32,
        n: i32,
        k: i32,
    ) -> bool;
    fn h3_cuda_linear(x: Id, w: Id, b: Id, out: Id, m: i32, n: i32, k: i32) -> bool;
    fn h3_cuda_attention(
        q: Id,
        k: Id,
        v: Id,
        out: Id,
        limits: Id,
        n: i32,
        m: i32,
        h: i32,
        g: i32,
        d: i32,
        batch: i32,
    ) -> bool;
    pub(super) fn h3_cuda_run(
        name: *const c_char,
        buffers: *const Id,
        count: usize,
        params: *const u32,
        bytes: usize,
        groups: usize,
        threads: usize,
    ) -> bool;
}

pub(super) fn start() -> native::Result<()> {
    if !unsafe { h3_gpu_start() } {
        return Err(native::invalid(
            "H3 requires a CUDA GPU with SM 80+ and memory pool support",
        ));
    }
    Ok(())
}

thread_local! { static STAGING: Cell<bool> = const {Cell::new(false)}; }

// Allocate once before sampling. Pinning another host buffer between
// projections would serialize ongoing GPU work on some drivers.
#[derive(Debug)]
pub(crate) struct HostArena {
    data: *mut u16,
    len: usize,
    used: Cell<usize>,
}
impl HostArena {
    pub(crate) fn new(bytes: usize) -> Option<std::rc::Rc<Self>> {
        if bytes == 0 || bytes > isize::MAX as usize {
            return None;
        }
        let data = unsafe { h3_host_cache(bytes) };
        (!data.is_null()).then(|| {
            std::rc::Rc::new(Self {
                data,
                len: bytes / 2,
                used: Cell::new(0),
            })
        })
    }
}
impl Drop for HostArena {
    fn drop(&mut self) {
        // The native release drains DMA before freeing the pinned storage.
        unsafe { h3_host_release(self.data) };
    }
}

#[derive(Debug)]
pub(crate) enum HostProjection {
    Pageable(Vec<u16>),
    Pinned(std::rc::Rc<HostArena>, usize, usize),
}
impl HostProjection {
    pub(crate) fn new(
        len: usize,
        arena: Option<&std::rc::Rc<HostArena>>,
        fill: impl FnOnce(&mut [u16]),
    ) -> Self {
        if let Some(a) = arena
            && len <= a.len - a.used.get()
        {
            let start = a.used.get();
            // Assign a disjoint range before invoking fill. No range can
            // be written again for the lifetime of this initialized arena.
            a.used.set(start + len);
            fill(unsafe { std::slice::from_raw_parts_mut(a.data.add(start), len) });
            Self::Pinned(a.clone(), start, len)
        } else {
            let mut words = vec![0; len];
            fill(&mut words);
            Self::Pageable(words)
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Pageable(v) => v.len(),
            Self::Pinned(_, _, len) => *len,
        }
    }

    pub(crate) fn expand(&self, n: usize, d: usize) -> Tensor {
        match self {
            Self::Pageable(words) => Tensor::expand_upload(n, d, |dst| dst.copy_from_slice(words)),
            Self::Pinned(a, start, len) => {
                assert!(n.is_multiple_of(32));
                let out = Tensor::new(n, d);
                let groups = n / 32 * d;
                assert_eq!(groups * 18, *len);
                assert!(*start <= a.len && *len <= a.len - start && !STAGING.get());
                assert!(
                    unsafe {
                        h3_expand_upload(out.id(), groups as u32, d as u32, a.data.add(*start))
                    },
                    "CUDA cached upload failed"
                );
                out
            }
        }
    }
}

impl Tensor {
    fn stage(len: usize, fill: impl FnOnce(&mut [u16])) {
        // Do not allow nested uploads to recycle a borrowed staging slot.
        assert!(!STAGING.replace(true));
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                STAGING.set(false);
            }
        }
        let _reset = Reset;
        let p = unsafe { h3_stage(len * 2) };
        assert!(!p.is_null(), "CUDA pinned host allocation failed");
        // h3_stage returns initialized storage after its previous DMA completes.
        unsafe {
            fill(std::slice::from_raw_parts_mut(p, len));
        }
    }

    // Stream a packed projection through the two reusable device slots.
    // Only the expanded BF16 tensor needs to outlive the expansion kernel.
    pub(crate) fn expand_upload(n: usize, d: usize, fill: impl FnOnce(&mut [u16])) -> Self {
        assert!(n.is_multiple_of(32));
        let out = Self::new(n, d);
        let groups = n / 32 * d;
        Self::stage(groups * 18, fill);
        assert!(
            unsafe { h3_expand_upload(out.id(), groups as u32, d as u32, ptr::null()) },
            "CUDA projection upload failed"
        );
        out
    }

    pub fn upload(n: usize, d: usize, fill: impl FnOnce(&mut [u16])) -> Self {
        let len = n.checked_mul(d).unwrap();
        assert!(len > 0 && len <= i32::MAX as usize);
        Self::stage(len, fill);
        let ptr = unsafe { h3_upload_new(len * 2) };
        assert!(!ptr.is_null(), "CUDA upload failed ({} bytes)", len * 2);
        #[cfg(test)]
        super::allocator::request(ptr, len * 2, len * 2, false, false);
        Self {
            offset: 0,
            data: std::rc::Rc::new(super::Storage {
                buffer: Some(super::Buffer(ptr, len)),
                len,
                temporary: false,
            }),
            n,
            d,
        }
    }

    #[cfg(test)]
    pub(super) fn upload_words(&self, offset: usize, len: usize, fill: impl FnOnce(&mut [u16])) {
        assert!(offset <= self.n * self.d && len <= self.n * self.d - offset);
        if len > 0 {
            Self::stage(len, fill);
            assert!(
                unsafe { h3_upload(self.id(), offset, len * 2) },
                "CUDA upload failed"
            );
        }
    }

    // A tile holds its parent allocation until the last view is dropped.
    pub(crate) fn rows(&self, start: usize, count: usize) -> Self {
        assert!(count > 0 && start < self.n && count <= self.n - start);
        let offset = self.offset + start * self.d;
        assert!(offset + count * self.d <= self.data.len);
        Self {
            offset,
            data: self.data.clone(),
            n: count,
            d: self.d,
        }
    }

    // FP32 storage uses two contiguous words per value.
    pub(crate) fn fp32(values: &[f32], d: usize) -> Self {
        assert!(values.len().is_multiple_of(d));
        Self::upload(values.len() / d, d * 2, |dst| {
            // Copy the native representation without imposing f32 alignment on Rust slices.
            unsafe {
                ptr::copy_nonoverlapping(
                    values.as_ptr().cast::<u16>(),
                    dst.as_mut_ptr(),
                    dst.len(),
                );
            }
        })
    }

    fn project(&self, proj: &crate::math::Linear, out: &Self, start: Option<usize>) {
        let (w, b) = proj.device_params();
        let k = proj.input_dim();
        let n = w.n;
        let offset = start.unwrap_or(0);
        let input = start.is_some();
        assert_eq!(self.d, if input { k * 2 } else { k });
        assert_eq!(out.d, if input { n } else { n * 2 });
        assert!(offset <= out.n && self.n <= out.n - offset);
        assert!(
            unsafe {
                h3_cuda_project(
                    input,
                    self.id(),
                    w.id(),
                    b.id(),
                    out.id(),
                    offset * out.d,
                    self.n as i32,
                    n as i32,
                    k as i32,
                )
            },
            "CUDA diffusion projection failed"
        );
    }
    pub fn project_input(&mut self, start: usize, values: &[f32], proj: &crate::math::Linear) {
        Self::fp32(values, proj.input_dim()).project(proj, self, Some(start));
    }
    pub fn project_output(&self, proj: &crate::math::Linear) -> Vec<f32> {
        let n = proj.device_params().0.n;
        let out = Self::new(self.n, 2 * n);
        self.project(proj, &out, None);
        let mut data = vec![0f32; self.n * n];
        assert!(
            unsafe { h3_read(data.as_mut_ptr().cast(), out.id(), data.len() * 4) },
            "CUDA velocity read failed"
        );
        data
    }
    pub fn read(&self) -> Vec<u16> {
        let mut data = vec![0; self.n * self.d];
        assert!(
            unsafe { h3_read(data.as_mut_ptr(), self.id(), data.len() * 2) },
            "CUDA read failed"
        );
        data
    }

    pub(crate) fn read_pixels(&self, pixels: &mut [u8]) {
        assert_eq!(pixels.len(), self.n * self.d * 2);
        assert!(
            unsafe { h3_read(pixels.as_mut_ptr().cast(), self.id(), pixels.len()) },
            "CUDA video read failed"
        );
    }

    pub(super) fn cuda_linear(&self, w: &Self, b: Option<&Self>, out: &Self) {
        assert!(b.is_none_or(|bias| bias.n * bias.d == w.n));
        assert!(
            unsafe {
                h3_cuda_linear(
                    self.id(),
                    w.id(),
                    b.map_or(ptr::null_mut(), Self::id),
                    out.id(),
                    self.n as i32,
                    w.n as i32,
                    self.d as i32,
                )
            },
            "CUDA matrix multiplication failed"
        );
    }

    fn attention(&self, k: &Self, v: &Self, limits: Option<&Self>, d: usize, batch: usize) -> Self {
        #[cfg(test)]
        let _timer = super::profile::section("attention");
        assert!(matches!(d, 64 | 72 | 128) && k.d.is_multiple_of(d) && self.d.is_multiple_of(k.d));
        assert_eq!((k.n, k.d), (v.n, v.d));
        assert!(self.n.is_multiple_of(batch) && k.n.is_multiple_of(batch));
        if let Some(mask) = limits {
            assert_eq!(batch, 1);
            assert_eq!((mask.n, mask.d), (self.n, 2));
        }
        let out = self.like();
        assert!(
            unsafe {
                h3_cuda_attention(
                    self.id(),
                    k.id(),
                    v.id(),
                    out.id(),
                    limits.map_or(ptr::null_mut(), Self::id),
                    (self.n / batch) as i32,
                    (k.n / batch) as i32,
                    (self.d / d) as i32,
                    (k.d / d) as i32,
                    d as i32,
                    batch as i32,
                )
            },
            "CUDA attention failed"
        );
        out
    }

    pub fn attend(&self, k: &Self, v: &Self, limits: &Self, d: usize) -> Self {
        self.attention(k, v, Some(limits), d, 1)
    }
    pub fn joint_attention(&self, k: &Self, v: &Self, d: usize) -> Self {
        self.dense(k, v, d)
    }
    pub fn dense(&self, k: &Self, v: &Self, d: usize) -> Self {
        self.batched_attention(k, v, d, 1)
    }
    pub fn batched_attention(&self, k: &Self, v: &Self, d: usize, batch: usize) -> Self {
        self.attention(k, v, None, d, batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{self, bf, fp};

    #[test]
    #[ignore = "requires CUDA"]
    fn concurrent_workers_use_independent_staging_and_pools() {
        let guard = gpu::init();
        let parent = Tensor::upload(13, 512, |s| s.fill(bf(2.)));
        for _ in 0..2 {
            std::thread::scope(|scope| {
                let worker = scope.spawn(|| {
                    let _worker = guard.worker().unwrap();
                    let x = Tensor::upload(13, 512, |s| s.fill(bf(3.)));
                    x.add(&x).read()
                });
                let output = parent.add(&parent);
                assert!(worker.join().unwrap().iter().all(|&x| x == bf(6.)));
                assert!(output.read().iter().all(|&x| x == bf(4.)));
            });
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn queued_uploads_keep_row_views_alive() {
        let _guard = gpu::init();
        // Cycle both host slots repeatedly and free each input as soon as
        // its last consumer is submitted. Read back only after the loop.
        let out = Tensor::new(64, 512);
        for i in 0..32 {
            let src = Tensor::upload(4 + i % 7, 512, |data| {
                for (j, word) in data.iter_mut().enumerate() {
                    *word = bf((i * 10 + j / 512) as f32);
                }
            });
            let tile = src.rows(1, 3).view(256).rows(2, 4).view(512);
            drop(src);
            let y = tile.add(&tile);
            y.copy_to(0, &out.rows(2 * i, 2), 0, 2);
        }
        let values = out.read();
        for (i, row) in values.as_chunks::<512>().0.iter().enumerate() {
            let want = bf(2. * fp(bf((i / 2 * 10 + 2 + i % 2) as f32)));
            assert!(row.iter().all(|&value| value == want));
        }
        assert_eq!(out.rows(3, 2).read(), values[1536..2560]);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn fused_h3_norms_preserve_intermediate_rounding() {
        let _guard = gpu::init();
        let data = |n, d| {
            Tensor::upload(n, d, |words| {
                for (i, v) in words.iter_mut().enumerate() {
                    *v = bf((i * 13 % 97) as f32 / 32. - 1.);
                }
            })
        };
        for (d, op) in [(64, "head_rope64"), (128, "head_rope128")] {
            let x = data(33, 3 * d);
            let scale = data(1, d);
            let cs = Tensor::phases(11, 3 * d / 4, |i, j| (i + j) as f32 * 0.03125);
            let normalized = x.view(d).rms_h3(&scale).view(x.d);
            let expected = x.like();
            let len = x.n * x.d / 2;
            gpu::map(
                "partial_rope",
                &[&normalized, &cs, &expected],
                &[len, d, x.d / 2, cs.n],
                len,
            );
            let result = x.like();
            let heads = x.n * 3;
            gpu::run(
                op,
                &[&x, &scale, &cs, &result],
                &[heads, 3, cs.n],
                heads.div_ceil(8),
                1,
                256,
            );
            assert!(expected.read() == result.read(), "rotary head {d}");
        }
        let (n, d) = (13, 5376);
        let x = data(n, d);
        let scale = data(1, d);
        let rows = Tensor::limits(&(0..n).map(|i| i % 3).collect::<Vec<_>>());
        let table = data(4, 6 * d);
        let expected = x.like();
        let result = x.like();
        let normalized = x.rms_h3(&scale);
        gpu::map(
            "modulation",
            &[&normalized, &normalized, &table, &rows, &expected],
            &[n * d, d, 9 * d, 6 * d, 0],
            n * d,
        );
        gpu::run(
            "adaptive_norm",
            &[&x, &scale, &table, &rows, &result],
            &[n, d, 9 * d, 6 * d],
            n.div_ceil(8),
            1,
            256,
        );
        assert!(expected.read() == result.read(), "adaptive modulation");
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn tiled_attention_against_fp32() {
        let _guard = gpu::init();
        let mut seed = 42u32;
        let mut values = |len: usize| {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    bf(seed as i32 as f32 / 1.5e9)
                })
                .collect::<Vec<_>>()
        };
        // Multiple stages, partial tiles, two independent decoder batches,
        // vision heads, grouped query and different limits in every warp.
        for (d, batch, h, g, masked) in [
            (64, 2, 2, 2, false),
            (72, 1, 3, 3, false),
            (128, 1, 4, 2, true),
            (128, 1, 2, 2, false),
        ] {
            let (n, m) = (71, 139);
            let q = values(batch * n * h * d);
            let k = values(batch * m * g * d);
            let v = values(batch * m * g * d);
            let ends = (0..n)
                .map(|i| if masked { 1 + i * 13 % m } else { m })
                .collect::<Vec<_>>();
            let mask = masked.then(|| Tensor::limits(&ends));
            let y = Tensor::from(&q, h * d)
                .attention(
                    &Tensor::from(&k, g * d),
                    &Tensor::from(&v, g * d),
                    mask.as_ref(),
                    d,
                    batch,
                )
                .read();
            for (i, query) in q.chunks_exact(d).enumerate() {
                let base = (i / h / n * m * g + i % h / (h / g)) * d;
                let scores = (0..ends[i / h % n])
                    .map(|j| {
                        let idx = base + j * g * d;
                        (query
                            .iter()
                            .zip(&k[idx..idx + d])
                            .map(|(&a, &b)| fp(a) * fp(b))
                            .sum::<f32>()
                            / (d as f32).sqrt())
                        .exp()
                    })
                    .collect::<Vec<_>>();
                let sum = scores.iter().sum::<f32>();
                for c in 0..d {
                    let value = scores
                        .iter()
                        .enumerate()
                        .map(|(j, s)| s * fp(v[base + j * g * d + c]))
                        .sum::<f32>()
                        / sum;
                    let got = fp(y[i * d + c]);
                    assert!(
                        (value - got).abs() < 0.006,
                        "d={d} row={i} col={c}: {got} vs {value}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn device_projection_preserves_prefix_and_fp32_bias() {
        use crate::math::Linear;
        let _guard = gpu::init();
        let input = Linear::new(vec![1., 2., 3., 4., 5., 6.], vec![0.25, -0.25, 0.5]);
        let output = Linear::new(vec![2., 1., -1., 0., -2., 1.], vec![0.001, 0.003]);
        let mut x = Tensor::floats(&[1.; 9], 3);
        let values = [2., 3., 1., -1.];
        x.project_input(1, &values, &input);
        let mut expected = vec![1.; 3];
        expected.extend(input.apply(&values).into_iter().map(|v| fp(bf(v))));
        assert_eq!(
            x.read(),
            expected.iter().copied().map(bf).collect::<Vec<_>>()
        );
        assert_eq!(x.project_output(&output), output.apply(&expected));
    }
    #[test]
    #[ignore = "requires CUDA"]
    fn vae_and_vision_operations() {
        let _guard = gpu::init();
        let x = Tensor::floats(&[1., 2., 3., 4., 5., 6.], 6);
        let [q, k, v] = x.split3();
        assert_eq!(q.read(), [1., 2.].map(bf));
        assert_eq!(k.read(), [3., 4.].map(bf));
        assert_eq!(v.read(), [5., 6.].map(bf));
        assert_eq!(
            q.linear(&k, Some(&Tensor::floats(&[2.], 1))).read(),
            [bf(13.)]
        );
        let x = Tensor::floats(&(0..54).map(|i| i as f32).collect::<Vec<_>>(), 54);
        let y = Tensor::new(1, 18);
        gpu::map("final_plane", &[&x, &y], &[18], 18);
        assert_eq!(
            y.read(),
            (18..27)
                .chain(45..54)
                .map(|v| bf(v as f32))
                .collect::<Vec<_>>()
        );
        let x = Tensor::floats(&[1., 2., 3., 4.], 1);
        let y = Tensor::new(4, 27);
        gpu::map("voxels", &[&x, &y], &[108, 2, 2, 1, 1, 1, 3, 0], 108);
        let data = y.read();
        assert_eq!(data[..18], [0; 18]);
        assert_eq!(data[18..27], [4., 3., 4., 2., 1., 2., 4., 3., 4.].map(bf));
        let x = Tensor::floats(&[vec![-1.; 32], vec![1.; 32]].concat(), 32);
        let w = Tensor::floats(&[1.; 32], 32);
        let b = Tensor::floats(&[0.; 32], 32);
        let y = x.like();
        gpu::run("group_silu", &[&x, &w, &b, &y], &[1, 2], 32, 1, 256);
        assert_eq!(
            y.read(),
            [vec![bf(-0.26894); 32], vec![bf(0.73106); 32]].concat()
        );
        assert_eq!(x.layer_h3(&w, &b).read(), [0; 64]);
    }
}

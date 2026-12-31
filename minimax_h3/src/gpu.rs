#[cfg(test)]
#[cfg_attr(h3_cuda, allow(dead_code))]
pub(crate) mod allocator;
#[cfg(h3_cuda)]
mod cuda;
#[cfg(h3_cuda)]
pub(crate) use cuda::{HostArena, HostProjection};
#[cfg(test)]
#[cfg_attr(h3_cuda, allow(dead_code))]
pub(crate) mod profile;

use std::{
    cell::RefCell,
    collections::BTreeMap,
    ffi::{CString, c_void},
    rc::Rc,
};
type Id = *mut c_void;
unsafe extern "C" {
    #[cfg(h3_metal)]
    fn h3_gpu_start(source: *const std::ffi::c_char) -> bool;
    fn h3_gpu_submit(sync: bool) -> bool;
    fn h3_gpu_bytes() -> usize;
    #[cfg(h3_metal)]
    fn h3_gpu_long_sdpa() -> bool;
    #[cfg(h3_metal)]
    fn h3_gpu_split_projections() -> bool;
    fn h3_gpu_alloc(n: usize) -> Id;
    #[cfg(h3_metal)]
    fn h3_gpu_ptr(b: Id) -> *mut u8;
    fn h3_release_obj(b: Id);
    #[cfg(h3_metal)]
    fn h3_gpu_run(
        name: *const std::ffi::c_char,
        buffers: *const Id,
        count: usize,
        params: *const u32,
        bytes: usize,
        x: usize,
        y: usize,
        threads: usize,
    );
    #[cfg(h3_metal)]
    fn h3_gpu_graph(op: i32, buffers: *const Id, p: *const u32);
}
// The native bridge has a single device and queue. Serialize Metal tests too.
pub struct DeviceGuard {
    _lock: Option<std::sync::MutexGuard<'static, ()>>,
}

#[cfg(h3_cuda)]
impl DeviceGuard {
    // The parent owns the process-wide lock. A scoped encoding thread
    // owns its own streams, staging slots and pool. Only host data crosses
    // the join. Never let a worker outlive the parent guard.
    pub(crate) fn worker(&self) -> native::Result<impl Drop + '_> {
        cuda::start()?;
        Ok(DeviceGuard { _lock: None })
    }
}

impl Drop for DeviceGuard {
    fn drop(&mut self) {
        // Drain outstanding work before releasing the queue on early returns.
        // The bridge logs errors. Never panic while unwinding.
        unsafe { h3_gpu_submit(true) };
        FREE.with_borrow_mut(|m| m.clear());
        #[cfg(h3_cuda)]
        unsafe {
            cuda::h3_cuda_stop()
        };
    }
}

#[cfg(test)]
pub fn recycled_bytes() -> usize {
    FREE.with_borrow(|m| m.iter().map(|(len, buffers)| len * 2 * buffers.len()).sum())
}

#[cfg(test)]
pub fn init() -> DeviceGuard {
    try_init().unwrap()
}
pub fn try_init() -> native::Result<DeviceGuard> {
    static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = DEVICE.lock().unwrap();
    FREE.with_borrow_mut(|m| m.clear());
    #[cfg(h3_cuda)]
    cuda::start()?;
    #[cfg(h3_metal)]
    {
        let code = CString::new(concat!(
            include_str!("kernels.metal"),
            "\n",
            include_str!("attention.metal"),
            "\n",
            include_str!("quant.metal")
        ))
        .unwrap();
        if !unsafe { h3_gpu_start(code.as_ptr()) } {
            return Err(native::invalid(
                "H3 needs a Metal device, MPS and Metal 3.2 shader support",
            ));
        }
        let split =
            unsafe { h3_gpu_split_projections() } && std::env::var_os("H3_GPU_ONLY").is_none();
        SPLIT.set(split);
    }
    Ok(DeviceGuard { _lock: Some(guard) })
}
#[cfg(h3_metal)]
const EXECUTION_FAILURE: &str = "Metal execution failed";
#[cfg(h3_cuda)]
const EXECUTION_FAILURE: &str = "CUDA execution failed";

pub fn submit() {
    assert!(unsafe { h3_gpu_submit(false) }, "{EXECUTION_FAILURE}")
}
pub fn wait() {
    assert!(unsafe { h3_gpu_submit(true) }, "{EXECUTION_FAILURE}")
}
pub fn bf(x: f32) -> u16 {
    let b = x.to_bits();
    ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
}
pub fn fp(w: u16) -> f32 {
    f32::from_bits((w as u32) << 16)
}

// Capacity is in u16 words. A smaller tensor borrows the entire allocation
// and returns it at its original capacity when the final view is dropped.
struct Buffer(Id, usize);
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe { h3_release_obj(self.0) }
    }
}
// Recycled storage may still be in use on the serial Metal queue. Host
// writes require either a fresh allocation or an explicit wait first.
thread_local! {
    static FREE: RefCell<BTreeMap<usize, Vec<Buffer>>> = RefCell::default();
    static BEST_FIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    #[cfg(test)]
    static EXACT_SIZE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SPLIT: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
}
#[cfg(all(test, h3_metal))]
pub(crate) fn set_exact_size(exact: bool) {
    assert_eq!(recycled_bytes(), 0);
    EXACT_SIZE.set(exact);
}

// Scope best-fit to short-lived denoising scratch. A small setup tensor
// must not pin a much larger weight expansion for the rest of generation.
#[must_use]
pub(super) fn best_fit() -> impl Drop {
    struct Restore(bool, std::marker::PhantomData<Rc<()>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            BEST_FIT.set(self.0);
        }
    }
    #[cfg(test)]
    let enabled = !EXACT_SIZE.get();
    #[cfg(not(test))]
    let enabled = true;
    Restore(BEST_FIT.replace(enabled), std::marker::PhantomData)
}

// Keep only nonempty buckets, so the first suitable key always has a buffer.
fn take_buffer<T>(pool: &mut BTreeMap<usize, Vec<T>>, len: usize) -> Option<T> {
    let (&capacity, bucket) = pool.range_mut(len..).next()?;
    if capacity != len && !BEST_FIT.get() {
        return None;
    }
    let buffer = bucket.pop().unwrap();
    if bucket.is_empty() {
        pool.remove(&capacity);
    }
    Some(buffer)
}

pub fn split_projections() -> bool {
    SPLIT.get()
}
pub fn set_split_projections(enabled: bool) -> bool {
    SPLIT.replace(enabled)
}
pub fn trim() {
    wait();
    #[cfg(h3_cuda)]
    unsafe {
        cuda::h3_clear_spill();
    }
    FREE.with_borrow_mut(|m| m.clear());
    if std::env::var_os("MEM").is_some() {
        log_memory()
    }
}
pub fn log_memory() {
    eprintln!(
        "{} {:.2}GB",
        if cfg!(h3_cuda) {
            "CUDA device usage"
        } else {
            "Metal allocated"
        },
        unsafe { h3_gpu_bytes() } as f32 / 1e9
    )
}
struct Storage {
    buffer: Option<Buffer>,
    len: usize,
    temporary: bool,
}
impl Drop for Storage {
    fn drop(&mut self) {
        if self.temporary {
            let buffer = self.buffer.take().unwrap();
            #[cfg(test)]
            allocator::recycle(buffer.0);
            FREE.with_borrow_mut(|m| m.entry(buffer.1).or_default().push(buffer))
        }
    }
}
#[derive(Clone)]
pub struct Tensor {
    data: Rc<Storage>,
    #[cfg(h3_cuda)]
    offset: usize,
    pub n: usize,
    pub d: usize,
}
impl Tensor {
    fn alloc(n: usize, d: usize, temporary: bool) -> Self {
        let len = n.checked_mul(d).unwrap();
        assert!(len > 0 && len <= i32::MAX as usize);
        let b = if temporary {
            FREE.with_borrow_mut(|m| take_buffer(m, len))
        } else {
            None
        };
        #[cfg(test)]
        let reused = b.is_some();
        let b = b.unwrap_or_else(|| {
            #[cfg(test)]
            let _timer = profile::section("buffer allocation");
            Buffer(unsafe { h3_gpu_alloc(len * 2) }, len)
        });
        assert!(!b.0.is_null(), "Cannot allocate {} MB", len >> 19);
        #[cfg(test)]
        allocator::request(b.0, len * 2, b.1 * 2, temporary, reused);
        Self {
            #[cfg(h3_cuda)]
            offset: 0,
            data: Rc::new(Storage {
                buffer: Some(b),
                len,
                temporary,
            }),
            n,
            d,
        }
    }
    pub fn new(n: usize, d: usize) -> Self {
        Self::alloc(n, d, true)
    }
    #[cfg(h3_cuda)]
    pub fn persistent(n: usize, d: usize) -> Self {
        Self::alloc(n, d, false)
    }
    fn id(&self) -> Id {
        let ptr = self.data.buffer.as_ref().unwrap().0;
        #[cfg(h3_cuda)]
        let ptr = ptr.wrapping_byte_add(2 * self.offset);
        ptr
    }
    #[cfg(h3_metal)]
    pub fn upload(n: usize, d: usize, fill: impl FnOnce(&mut [u16])) -> Self {
        let t = Self::alloc(n, d, false);
        fill(unsafe { std::slice::from_raw_parts_mut(h3_gpu_ptr(t.id()).cast(), n * d) });
        t
    }
    #[cfg(test)]
    pub fn from(data: &[u16], d: usize) -> Self {
        Self::upload(data.len() / d, d, |s| s.copy_from_slice(data))
    }
    pub fn floats(data: &[f32], d: usize) -> Self {
        Self::upload(data.len() / d, d, |s| {
            for (a, &x) in s.iter_mut().zip(data) {
                *a = bf(x)
            }
        })
    }
    // A pooled buffer may still have queued GPU work, including a prefix
    // copy. Fence it and require unique ownership before a host write.
    #[cfg(h3_metal)]
    pub fn rows_mut(&mut self, start: usize, rows: usize) -> &mut [u16] {
        assert!(start <= self.n && rows <= self.n - start);
        assert_eq!(self.n.checked_mul(self.d), Some(self.data.len));
        assert!(Rc::get_mut(&mut self.data).is_some(), "shared tensor");
        wait();
        // SAFETY: alloc checks n*d. The slice is in bounds, and the
        // exclusive borrow prevents submission of new work on this tensor.
        unsafe {
            let ptr = h3_gpu_ptr(self.id()).cast::<u16>().add(start * self.d);
            std::slice::from_raw_parts_mut(ptr, rows * self.d)
        }
    }

    #[cfg(h3_metal)]
    pub fn read(&self) -> Vec<u16> {
        // No GPU writes may be pending during the host copy.
        wait();
        unsafe {
            std::slice::from_raw_parts(h3_gpu_ptr(self.id()).cast(), self.n * self.d).to_vec()
        }
    }
    pub fn view(&self, d: usize) -> Self {
        assert_eq!(self.n * self.d % d, 0);
        Self {
            data: self.data.clone(),
            #[cfg(h3_cuda)]
            offset: self.offset,
            n: self.n * self.d / d,
            d,
        }
    }
    pub fn like(&self) -> Self {
        Self::new(self.n, self.d)
    }
    pub fn linear(&self, w: &Self, b: Option<&Self>) -> Self {
        #[cfg(test)]
        let _timer = profile::section(match (self.d, w.n) {
            (5376, 7168) => "Q/K/V projections",
            (7168, 5376) => "attention output projection",
            (5376, 28672) => "FFN up/gate projection",
            (14336, 5376) => "FFN down projection",
            _ => "other matrix multiplication",
        });
        assert_eq!(self.d, w.d);
        let out = Self::new(self.n, w.n);
        #[cfg(h3_cuda)]
        self.cuda_linear(w, b, &out);
        #[cfg(h3_metal)]
        {
            // Only these bias-free H3 projections matched Metal's BF16 results
            // in the split tests. In particular, leave the 14336-wide FFN down
            // projection on Metal because Accelerate sums it in a different order.
            if SPLIT.get()
                && b.is_none()
                && self.n >= 2048
                && matches!((self.d, w.n), (5376, 7168) | (7168, 5376) | (5376, 28672))
            {
                self.split_linear(w, &out);
                return out;
            }
            let mut args = vec![self, w];
            if let Some(b) = b {
                assert_eq!(b.n * b.d, w.n);
                args.push(b)
            }
            args.push(&out);
            graph(0, &args, [self.n, self.d, w.n, b.is_some() as usize, 0, 0]);
        }
        out
    }

    #[cfg(h3_metal)]
    fn split_linear(&self, w: &Self, out: &Self) {
        // Round the CPU portion down to a BLAS tile. Keep both engines
        // busy without making the GPU wait for the end of a long CPU job.
        let rows = (self.n * 15 / 100) / 64 * 64;
        let head = self.n - rows;
        let widen = |x: &Self, start: usize| {
            let len = (x.n - start) * x.d;
            let y = Self::new(x.n - start, x.d * 2);
            map("widen_rows", &[x, &y], &[len, start * x.d], len);
            y
        };
        let a = widen(self, head);
        let b = widen(w, 0);
        let tail = Self::new(rows, w.n * 2);
        // Fence all previous uses of the three recycled shared buffers,
        // then submit an independent matmul that touches none of them.
        wait();
        graph(0, &[self, w, out], [head, self.d, w.n, 0, 0, 0]);
        submit();
        // SAFETY: these are distinct, aligned Metal allocations, two u16
        // words per float. The queue is done with them until narrow_rows.
        unsafe {
            crate::math::matmul_into(
                std::slice::from_raw_parts(h3_gpu_ptr(a.id()).cast(), rows * self.d),
                std::slice::from_raw_parts(h3_gpu_ptr(b.id()).cast(), w.n * w.d),
                self.d,
                std::slice::from_raw_parts_mut(h3_gpu_ptr(tail.id()).cast(), rows * w.n),
            );
        }
        map(
            "narrow_rows",
            &[&tail, out],
            &[rows * w.n, head * w.n],
            rows * w.n,
        );
    }
}
#[cfg(h3_metal)]
pub fn graph(op: i32, args: &[&Tensor], p: [usize; 6]) {
    #[cfg(test)]
    let _timer = profile::section(match op {
        4 => "grouped SDPA",
        3 => "dense SDPA",
        _ => "other graph",
    });
    let ids: Vec<_> = args.iter().map(|t| t.id()).collect();
    unsafe {
        h3_gpu_graph(
            op,
            ids.as_ptr(),
            p.map(|v| u32::try_from(v).unwrap()).as_ptr(),
        )
    }
}
pub(super) fn run(
    name: &str,
    args: &[&Tensor],
    params: &[usize],
    groups: usize,
    y: usize,
    threads: usize,
) {
    #[cfg(test)]
    let _timer = profile::section(name);
    let ids: Vec<_> = args.iter().map(|t| t.id()).collect();
    let params: Vec<_> = params.iter().map(|&v| u32::try_from(v).unwrap()).collect();
    let name = CString::new(name).unwrap();
    #[cfg(h3_cuda)]
    {
        assert_eq!(y, 1);
        assert!(
            unsafe {
                cuda::h3_cuda_run(
                    name.as_ptr(),
                    ids.as_ptr(),
                    ids.len(),
                    params.as_ptr(),
                    params.len() * 4,
                    groups,
                    threads,
                )
            },
            "CUDA dispatch failed for {name:?}"
        );
    }
    #[cfg(h3_metal)]
    unsafe {
        h3_gpu_run(
            name.as_ptr(),
            ids.as_ptr(),
            ids.len(),
            params.as_ptr(),
            params.len() * 4,
            groups,
            y,
            threads,
        )
    }
}
pub fn map(name: &str, args: &[&Tensor], params: &[usize], len: usize) {
    run(name, args, params, len.div_ceil(256), 1, 256)
}
impl Tensor {
    pub fn copy_to(&self, src: usize, to: &Self, dst: usize, rows: usize) {
        assert!(src + rows <= self.n && dst + rows <= to.n && self.d == to.d);
        if rows > 0 {
            map(
                "copy_rows",
                &[self, to],
                &[rows * self.d, src * self.d, dst * self.d],
                rows * self.d,
            )
        }
    }
    pub fn split3(&self) -> [Self; 3] {
        assert_eq!(self.d % 3, 0);
        let d = self.d / 3;
        let parts = std::array::from_fn(|_| Self::new(self.n, d));
        map(
            "split3",
            &[self, &parts[0], &parts[1], &parts[2]],
            &[self.n * d, d],
            self.n * d,
        );
        parts
    }
    fn element(&self, mode: usize, b: &Self, c: &Self, arg: usize) -> Self {
        assert_eq!((self.n, self.d), (b.n, b.d));
        let out = self.like();
        let len = self.n * self.d;
        map(
            "element",
            &[self, b, c, &out],
            &[len, mode, self.d, arg],
            len,
        );
        out
    }
    pub fn add(&self, x: &Self) -> Self {
        self.element(0, x, self, 0)
    }
    pub fn gelu(&self) -> Self {
        self.element(2, self, self, 0)
    }
    pub fn swiglu(&self, x: &Self) -> Self {
        self.element(3, x, self, 0)
    }
    fn norm(&self, w: &Self, b: Option<&Self>, mode: usize, offset: usize) -> Self {
        assert!(offset + self.d <= w.n * w.d);
        if let Some(b) = b {
            assert_eq!(b.n * b.d, self.d)
        }
        let y = self.like();
        run(
            "norm_rows",
            &[self, w, b.unwrap_or(w), &y],
            &[self.n, self.d, mode, offset],
            self.n.div_ceil(8),
            1,
            256,
        );
        y
    }
    pub fn rms(&self, w: &Self) -> Self {
        self.norm(w, None, 0, 0)
    }
    pub fn layer(&self, w: &Self, b: &Self) -> Self {
        self.norm(w, Some(b), 1, 0)
    }
    pub fn rms_h3(&self, w: &Self) -> Self {
        self.norm(w, None, 4, 0)
    }
    pub fn layer_h3(&self, w: &Self, b: &Self) -> Self {
        self.norm(w, Some(b), 5, 0)
    }
    pub fn norm_rope(&self, w: &Tensor, cs: &Tensor, adjacent: bool) -> Tensor {
        assert_eq!(cs.n, self.n);
        assert_eq!((cs.d, w.n * w.d), (256, 128));
        assert!(self.d.is_multiple_of(128));
        let y = self.like();
        let heads = self.d / 128;
        run(
            "norm_rope",
            &[self, w, cs, &y],
            &[self.n * heads, heads, adjacent as usize],
            (self.n * heads).div_ceil(8),
            1,
            256,
        );
        y
    }
    pub fn rope(&self, cs: &Self, adjacent: bool) -> Self {
        let d = cs.d / 2;
        assert_eq!(cs.n, self.n);
        assert_eq!(self.d % d, 0);
        let y = self.like();
        let pairs = self.n * self.d / 2;
        map(
            "rotate_pairs",
            &[self, cs, &y],
            &[pairs, d, self.d / 2, adjacent as usize],
            pairs,
        );
        y
    }
    #[cfg(h3_metal)]
    pub fn stream(&self, k: &Tensor, v: &Tensor, limits: Option<&Tensor>) -> Self {
        let qh = self.d / 128;
        let kh = k.d / 128;
        assert!(self.d.is_multiple_of(128) && k.d.is_multiple_of(128) && qh.is_multiple_of(kh));
        assert_eq!((k.n, k.d), (v.n, v.d));
        if let Some(mask) = limits {
            assert_eq!((mask.n, mask.d), (self.n, 2));
        }
        let pad = k.n.next_multiple_of(16);
        let tk = Self::new(pad, k.d);
        let tv = tk.like();
        run(
            "tile_kv",
            &[k, v, &tk, &tv],
            &[k.n, kh, pad / 8],
            pad / 4,
            kh,
            256,
        );
        let y = self.like();
        run(
            if limits.is_some() {
                "stream_mask"
            } else {
                "stream_full"
            },
            &[self, &tk, &tv, &y, limits.unwrap_or(self)],
            &[self.n, qh, kh, k.n, pad / 8],
            self.n.div_ceil(32),
            qh,
            128,
        );
        y
    }
    #[cfg(h3_metal)]
    pub fn attend(&self, k: &Self, v: &Self, limits: &Self, d: usize) -> Self {
        assert!(
            matches!(d, 72 | 128)
                && self.d.is_multiple_of(k.d)
                && k.d.is_multiple_of(d)
                && k.d == v.d
                && k.n == v.n
                && limits.n == self.n
                && limits.d == 2
        );
        let out = self.like();
        run(
            if d == 128 { "attn128" } else { "attn72" },
            &[self, k, v, &out, limits],
            &[self.n, self.d / d, k.d / d, k.n],
            self.n.div_ceil(8),
            self.d / d,
            32,
        );
        out
    }
    pub fn limits(values: &[usize]) -> Self {
        Self::upload(values.len(), 2, |s| {
            for (a, &x) in s.as_chunks_mut::<2>().0.iter_mut().zip(values) {
                a[0] = x as u16;
                a[1] = (x >> 16) as u16
            }
        })
    }
    pub fn phases(n: usize, d: usize, angle: impl Fn(usize, usize) -> f32) -> Self {
        Self::upload(n, d * 2, |s| {
            for (i, p) in s.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let (sin, cos) = angle(i / (d / 2), i % (d / 2)).sin_cos();
                for (pair, f) in p.as_chunks_mut::<2>().0.iter_mut().zip([cos, sin]) {
                    pair[0] = f.to_bits() as u16;
                    pair[1] = (f.to_bits() >> 16) as u16;
                }
            }
        })
    }
}

#[cfg(h3_metal)]
impl Tensor {
    pub fn joint_attention(&self, k: &Tensor, v: &Tensor, d: usize) -> Self {
        if d != 128 || self.n < 5120 {
            return self.dense(k, v, d);
        }
        if !unsafe { h3_gpu_long_sdpa() } {
            return if self.n <= 8192 {
                self.dense(k, v, d)
            } else {
                self.stream(k, v, None)
            };
        }

        // Each head still sees every token. Keep the head-major working set
        // small and bound long commands by subdividing the 56 H3 heads.
        let heads = self.d / 128;
        let limit = match self.n {
            ..=8192 => 28,
            8193..=24576 => 14,
            _ => 7,
        };
        let group = (1..=limit)
            .rev()
            .find(|g| heads.is_multiple_of(*g))
            .unwrap();
        self.grouped(k, v, group)
    }

    fn grouped(&self, k: &Self, v: &Self, heads: usize) -> Self {
        assert_eq!((self.n, self.d), (k.n, k.d));
        assert_eq!((self.n, self.d), (v.n, v.d));
        assert!(self.d.is_multiple_of(heads * 128));
        let out = self.like();
        let q_group = Self::new(self.n, heads * 128);
        let k_group = q_group.like();
        let v_group = q_group.like();
        let y = q_group.like();
        let len = y.n * y.d;
        for start in (0..self.d / 128).step_by(heads) {
            let p = [len, self.n, self.d, start];
            map(
                "gather_heads",
                &[self, k, v, &q_group, &k_group, &v_group],
                &p,
                len,
            );
            graph(
                4,
                &[&q_group, &k_group, &v_group, &y],
                [self.n, self.n, heads, 128, 0, 0],
            );
            map("scatter_heads", &[&y, &out], &p, len);
            if self.n > 24_576 {
                submit();
            }
        }
        out
    }
    pub fn dense(&self, k: &Tensor, v: &Tensor, d: usize) -> Self {
        self.batched_attention(k, v, d, 1)
    }
    pub fn batched_attention(&self, k: &Tensor, v: &Tensor, d: usize, batch: usize) -> Self {
        assert!(self.d == k.d && k.d == v.d && self.d.is_multiple_of(d) && k.n == v.n);
        assert!(batch > 0 && self.n.is_multiple_of(batch) && k.n.is_multiple_of(batch));
        let out = self.like();
        graph(
            3,
            &[self, k, v, &out],
            [self.n / batch, k.n / batch, self.d / d, d, batch, 0],
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a GPU"]
    fn smaller_views_return_the_original_metal_buffer() {
        let _pool = crate::Pool::new();
        let _device = init();
        let _reuse = best_fit();
        let large = Tensor::new(128, 64);
        let id = large.id();
        drop(large);
        #[cfg_attr(h3_cuda, allow(unused_mut))]
        let mut small = Tensor::new(8, 16);
        assert_eq!(small.id(), id);
        #[cfg(h3_cuda)]
        small.upload_words(0, 128, |s| s.fill(bf(3.)));
        #[cfg(h3_metal)]
        small.rows_mut(0, 8).fill(bf(3.));
        let view = small.view(32);
        drop(small);
        assert_eq!(recycled_bytes(), 0);
        assert_eq!(view.read(), vec![bf(3.); 128]);
        drop(view);
        assert_eq!(recycled_bytes(), 128 * 64 * 2);
        assert_eq!(Tensor::new(128, 64).id(), id);
    }

    #[test]
    fn smallest_sufficient_buffer_wins() {
        let mut pool = BTreeMap::from([(4, vec![1]), (8, vec![2, 3]), (16, vec![4])]);
        assert_eq!(take_buffer(&mut pool, 17), None);
        assert_eq!(take_buffer(&mut pool, 5), None);
        let reuse = best_fit();
        assert_eq!(take_buffer(&mut pool, 5), Some(3));
        assert_eq!(take_buffer(&mut pool, 8), Some(2));
        assert_eq!(take_buffer(&mut pool, 8), Some(4));
        drop(reuse);
        assert_eq!(take_buffer(&mut pool, 3), None);
        assert_eq!(take_buffer(&mut pool, 4), Some(1));
        assert!(pool.is_empty());
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn early_return_clears_recycled_buffers() {
        fn interrupted() -> native::Result<()> {
            let _device = try_init()?;
            drop(Tensor::new(8, 16));
            assert_eq!(recycled_bytes(), 256);
            Err(native::invalid("interrupted"))
        }
        let _pool = crate::Pool::new();
        assert_eq!(interrupted().unwrap_err().to_string(), "interrupted");
        assert_eq!(recycled_bytes(), 0);
    }

    #[test]
    #[ignore = "requires a GPU"]
    #[cfg(h3_metal)]
    fn long_attention() {
        let _device = init();
        if !unsafe { h3_gpu_long_sdpa() } {
            eprintln!("Skipping long MPSGraph test on the streaming backend");
            return;
        }
        // Two heads exercise long sequences at low cost in the hardware tests.
        // The optional timing run uses all 56 heads at real T2VA lengths.
        let bench = std::env::var_os("H3_ATTENTION_BENCH").is_some();
        let cases: &[(usize, usize)] = if bench {
            &[(5784, 56), (19326, 56), (37752, 56)]
        } else {
            &[(38003, 2)]
        };
        for &(n, heads) in cases {
            let mut seed = 42u32;
            let mut values = || {
                Tensor::upload(n, heads * 128, |s| {
                    for w in s {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        *w = bf((seed as i32 as f32) / 1.25e9);
                    }
                })
            };
            let (q, k, v) = (values(), values(), values());
            let run = |reference: bool| {
                let out = if !reference {
                    q.joint_attention(&k, &v, 128)
                } else if bench {
                    q.dense(&k, &v, 128)
                } else {
                    q.stream(&k, &v, None)
                };
                wait();
                out
            };
            let a = run(false).read();
            let b = run(true).read();
            let (mut error, mut norm) = (0., 0.);
            for (x, y) in a.into_iter().zip(b) {
                error += ((fp(x) - fp(y)) as f64).powi(2);
                norm += (fp(y) as f64).powi(2);
            }
            eprintln!(
                "{n} tokens, {heads} heads, relative L2 {}",
                (error / norm).sqrt()
            );
            assert!((error / norm).sqrt() < 0.01);
            if bench {
                let mut times = [Vec::new(), Vec::new()];
                for i in 0..3 {
                    for j in [i % 2, 1 - i % 2] {
                        let start = std::time::Instant::now();
                        run(j == 1);
                        times[j].push(start.elapsed().as_secs_f64());
                    }
                }
                for (name, mut trials) in ["grouped", "original"].into_iter().zip(times) {
                    trials.sort_by(f64::total_cmp);
                    eprintln!("{name} median {:.3}s {trials:?}", trials[1]);
                }
            }
            trim();
        }
    }
    #[test]
    #[ignore = "requires a GPU"]
    #[cfg(h3_metal)]
    fn grouped_attention_matches_dense() {
        let _device = init();
        let mut seed = 123u32;
        let mut make = || {
            Tensor::upload(137, 6 * 128, |s| {
                for v in s {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *v = bf(seed as i32 as f32 / 2e9);
                }
            })
        };
        let (q, k, v) = (make(), make(), make());
        let expected = q.dense(&k, &v, 128).read();
        for heads in [1, 2, 3] {
            let got = q.grouped(&k, &v, heads).read();
            for (&a, b) in expected.iter().zip(got) {
                assert!((fp(a) - fp(b)).abs() < 0.006, "{} vs {}", fp(a), fp(b));
            }
        }
    }
    #[test]
    #[ignore = "requires a GPU"]
    #[cfg(h3_metal)]
    fn streamed_attention_matches_reference() {
        let _device = init();
        let mut seed = 42u32;
        let mut values = |n, d| {
            Tensor::upload(n, d, |s| {
                for w in s {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *w = bf((seed as i32 as f32) / 2e9);
                }
            })
        };
        for (n, m, h, g) in [
            (17, 29, 4, 1),
            (75, 128, 2, 2),
            (121, 133, 2, 1),
            (257, 273, 4, 4),
        ] {
            let q = values(n, h * 128);
            let k = values(m, g * 128);
            let v = values(m, g * 128);
            let ends = Tensor::limits(
                &(0..n)
                    .map(|i| if i % 3 == 0 { i + 1 } else { m })
                    .collect::<Vec<_>>(),
            );
            let expected = q.attend(&k, &v, &ends, 128).read();
            let actual = q.stream(&k, &v, Some(&ends)).read();
            assert!(actual == expected, "Tiling changed masked attention");
            if h == g {
                let expected = q.dense(&k, &v, 128).read();
                let actual = q.stream(&k, &v, None).read();
                for (&a, b) in expected.iter().zip(actual) {
                    assert!((fp(a) - fp(b)).abs() < 0.006, "{} vs {}", fp(a), fp(b));
                }
            }
        }
    }
    #[test]
    #[ignore = "requires a GPU"]
    fn metal_math() {
        let _device = init();
        let a = Tensor::floats(&[1., 2., 3., 4.], 2);
        assert_eq!(a.linear(&a, None).read(), [5., 11., 11., 25.].map(bf));
        for adjacent in [false, true] {
            let x = Tensor::floats(&(0..768).map(|i| (i as f32).sin()).collect::<Vec<_>>(), 256);
            let w = Tensor::floats(&[2.; 128], 128);
            let cs = Tensor::phases(3, 128, |i, j| (i + j) as f32);
            let expected = x.view(128).rms(&w).view(256).rope(&cs, adjacent).read();
            let got = x.norm_rope(&w, &cs, adjacent).read();
            for (a, b) in expected.into_iter().zip(got) {
                assert!((fp(a) - fp(b)).abs() <= 0.016);
            }
        }
        // Fast Metal tanh can overflow on the cubic GELU approximation.
        let extreme = Tensor::floats(&[-60., 60.], 2).gelu().read();
        assert_eq!(fp(extreme[0]), 0.);
        assert_eq!(fp(extreme[1]), 60.);
        for d in [128, 72] {
            let data = |n: usize| {
                (0..n)
                    .map(|i| bf((i as f32 * 0.218).sin()))
                    .collect::<Vec<_>>()
            };
            let q = data(19 * d * 2);
            let k = data(23 * d);
            let v = data(23 * d);
            let ends: Vec<_> = (5..=23).collect();
            let actual = Tensor::from(&q, d * 2)
                .attend(
                    &Tensor::from(&k, d),
                    &Tensor::from(&v, d),
                    &Tensor::limits(&ends),
                    d,
                )
                .read();
            for (i, row) in q.chunks_exact(d).enumerate() {
                let scores: Vec<_> = k
                    .chunks_exact(d)
                    .take(ends[i / 2])
                    .map(|r| {
                        (row.iter().zip(r).map(|(&x, &y)| fp(x) * fp(y)).sum::<f32>()
                            / (d as f32).sqrt())
                        .exp()
                    })
                    .collect();
                for j in 0..d {
                    let expected = scores
                        .iter()
                        .enumerate()
                        .map(|(t, &s)| s * fp(v[t * d + j]))
                        .sum::<f32>()
                        / scores.iter().sum::<f32>();
                    let got = fp(actual[i * d + j]);
                    assert!(
                        (got - expected).abs() < 0.004,
                        "row {i} col {j}: {got} vs {expected}"
                    );
                }
            }
        }
    }
}

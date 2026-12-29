use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{CString, c_char, c_void},
    rc::Rc,
};
type Id = *mut c_void;
unsafe extern "C" {
    fn gpu_start(source: *const c_char) -> bool;
    fn gpu_submit(sync: bool) -> bool;
    fn gpu_bytes() -> usize;
    fn gpu_alloc(n: usize) -> Id;
    fn gpu_ptr(b: Id) -> *mut u8;
    fn release_obj(b: Id);
    fn gpu_run(
        name: *const c_char,
        buffers: *const Id,
        count: usize,
        params: *const u32,
        bytes: usize,
        x: usize,
        y: usize,
        threads: usize,
    );
    fn gpu_graph(op: i32, buffers: *const Id, p: *const u32);
}
// The native bridge has a single device and queue. Serialize Metal tests too.
pub fn init() -> native::Result<std::sync::MutexGuard<'static, ()>> {
    static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    #[cfg(test)]
    let guard = DEVICE.lock().unwrap();
    #[cfg(not(test))]
    let guard = DEVICE
        .try_lock()
        .map_err(|_| native::invalid("Only one Qwen Image session may be open at a time"))?;
    FREE.with_borrow_mut(|m| m.clear());
    let code = CString::new(concat!(
        include_str!("kernels.metal"),
        "\n",
        include_str!("attention.metal"),
        "\n",
        include_str!("quant.metal")
    ))
    .unwrap();
    if !unsafe { gpu_start(code.as_ptr()) } {
        return Err(native::invalid(
            "Metal unavailable or shader compilation failed",
        ));
    }
    Ok(guard)
}
pub fn submit() {
    assert!(unsafe { gpu_submit(false) }, "Metal execution failed")
}
pub fn wait() {
    assert!(unsafe { gpu_submit(true) }, "Metal execution failed")
}
pub fn bf(x: f32) -> u16 {
    (native::tensor::round_bf16(x).to_bits() >> 16) as u16
}
pub fn fp(w: u16) -> f32 {
    f32::from_bits((w as u32) << 16)
}

struct Buffer(Id);
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe { release_obj(self.0) }
    }
}
// Only GPU-produced temporaries may be recycled before a command completes.
// All writes to them are ordered on the same queue. Host writes use fresh buffers.
thread_local! {static FREE:RefCell<HashMap<usize,Vec<Buffer>>>=RefCell::default();}
#[cfg(test)]
pub fn recycled_bytes() -> usize {
    FREE.with_borrow(|pool| {
        pool.iter()
            .map(|(len, buffers)| 2 * len * buffers.len())
            .sum()
    })
}

pub fn trim() {
    wait();
    FREE.with_borrow_mut(|m| m.clear());
    if std::env::var_os("MEM").is_some() {
        eprintln!(
            "Metal allocated {:.2}GB",
            unsafe { gpu_bytes() } as f32 / 1e9
        )
    }
}
struct Storage {
    buffer: Option<Buffer>,
    len: usize,
    temporary: bool,
}
impl Drop for Storage {
    fn drop(&mut self) {
        if self.temporary {
            FREE.with_borrow_mut(|m| {
                m.entry(self.len)
                    .or_default()
                    .push(self.buffer.take().unwrap())
            })
        }
    }
}
#[derive(Clone)]
pub struct Tensor {
    data: Rc<Storage>,
    pub n: usize,
    pub d: usize,
}
impl Tensor {
    pub const MAX_ELEMENTS: usize = i32::MAX as usize;

    fn alloc(n: usize, d: usize, temporary: bool) -> Self {
        let len = n.checked_mul(d).unwrap();
        assert!(len > 0 && len <= Self::MAX_ELEMENTS);
        let b = if temporary {
            FREE.with_borrow_mut(|m| m.get_mut(&len).and_then(Vec::pop))
        } else {
            None
        };
        let b = b.unwrap_or_else(|| Buffer(unsafe { gpu_alloc(len * 2) }));
        assert!(!b.0.is_null(), "Cannot allocate {} MB", len >> 19);
        Self {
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
    /// Model storage must be released with its last owner, even after the
    /// session's final trim and even if this thread never runs inference again.
    pub fn persistent(n: usize, d: usize) -> Self {
        Self::alloc(n, d, false)
    }
    fn id(&self) -> Id {
        self.data.buffer.as_ref().unwrap().0
    }
    pub fn upload(n: usize, d: usize, fill: impl FnOnce(&mut [u16])) -> Self {
        let t = Self::persistent(n, d);
        // A newly allocated shared buffer is zeroed and not yet in use by Metal.
        fill(unsafe { std::slice::from_raw_parts_mut(gpu_ptr(t.id()).cast(), n * d) });
        t
    }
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
    pub fn read(&self) -> Vec<u16> {
        // No GPU writes may be pending during the host copy.
        wait();
        unsafe { std::slice::from_raw_parts(gpu_ptr(self.id()).cast(), self.n * self.d).to_vec() }
    }
    pub fn view(&self, d: usize) -> Self {
        assert_eq!(self.n * self.d % d, 0);
        Self {
            data: self.data.clone(),
            n: self.n * self.d / d,
            d,
        }
    }
    pub fn like(&self) -> Self {
        Self::new(self.n, self.d)
    }
    pub fn linear(&self, w: &Self, b: Option<&Self>) -> Self {
        assert_eq!(self.d, w.d);
        let out = Self::new(self.n, w.n);
        let mut args = vec![self, w];
        if let Some(b) = b {
            assert_eq!(b.n * b.d, w.n);
            args.push(b)
        }
        args.push(&out);
        graph(0, &args, [self.n, self.d, w.n, b.is_some() as usize, 0, 0]);
        out
    }
}
pub fn graph(op: i32, args: &[&Tensor], p: [usize; 6]) {
    let ids: Vec<_> = args.iter().map(|t| t.id()).collect();
    unsafe {
        gpu_graph(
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
    let ids: Vec<_> = args.iter().map(|t| t.id()).collect();
    let params: Vec<_> = params.iter().map(|&v| u32::try_from(v).unwrap()).collect();
    let name = CString::new(name).unwrap();
    unsafe {
        gpu_run(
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
    pub fn silu(&self) -> Self {
        self.element(1, self, self, 0)
    }
    pub fn gelu(&self) -> Self {
        self.element(2, self, self, 0)
    }
    pub fn swiglu(&self, x: &Self) -> Self {
        self.element(3, x, self, 0)
    }
    pub fn gated(&self, x: &Self, m: &Self, offset: usize) -> Self {
        assert!(offset + self.d <= m.d);
        self.element(4, x, m, offset)
    }
    pub fn step(&self, x: &Self, dt: f32) -> Self {
        self.element(5, x, self, dt.to_bits() as usize)
    }
    pub fn extrapolate(&self, older: &Self, ratio: f32) -> Self {
        self.element(6, older, self, ratio.to_bits() as usize)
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
    pub fn adaptive(&self, w: &Self, offset: usize) -> Self {
        self.norm(w, None, 2, offset)
    }
    pub fn zero_rms(&self, w: &Self) -> Self {
        self.norm(w, None, 3, 0)
    }
    pub fn vae_norm(&self, w: &Self, act: bool) -> Self {
        self.norm(w, None, 4 + act as usize, 0)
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

impl Tensor {
    /// Merge the closest pair of queries in each 2x2 tile independently
    /// per head. Only target queries have a spatial grid and uniform limits.
    pub fn merged_attention(&self, k: &Self, v: &Self, width: usize) -> Self {
        assert!(width > 0 && width.is_multiple_of(2) && self.n.is_multiple_of(width * 2));
        assert!(self.d.is_multiple_of(128));
        let tiles = self.n / 4;
        let heads = self.d / 128;
        let params = [tiles * heads, heads, width];
        let groups = (tiles * heads).div_ceil(8);
        let reduced = Self::new(tiles * 3, self.d);
        let routes = Self::new(tiles, heads);
        run(
            "merge_queries",
            &[self, &reduced, &routes],
            &params,
            groups,
            1,
            256,
        );
        let attention = reduced.dense(k, v, 128);
        let out = self.like();
        run(
            "expand_attention",
            &[&attention, &routes, &out],
            &params,
            groups,
            1,
            256,
        );
        out
    }

    pub fn dense(&self, k: &Tensor, v: &Tensor, d: usize) -> Self {
        assert!(self.d == k.d && k.d == v.d && self.d.is_multiple_of(d) && k.n == v.n);
        let out = self.like();
        graph(3, &[self, k, v, &out], [self.n, k.n, self.d / d, d, 0, 0]);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires Metal"]
    fn merged_attention_tracks_each_head_and_tile() {
        let _device = init().unwrap();
        // Six tiles, three heads and a partial threadgroup. Vary the nearest
        // pair by tile and head and compare against an uncompressed query
        // matrix with that pair replaced by its mean.
        let (width, height, heads) = (6, 4, 3);
        let (n, d) = (width * height, heads * 128);
        let mut q = vec![0; n * d];
        let mut reference = q.clone();
        let pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        for tile in 0..n / 4 {
            for h in 0..heads {
                let (a, b) = pairs[(tile + h) % 6];
                for r in 0..4 {
                    let row =
                        (tile / (width / 2) * 2 + r / 2) * width + tile % (width / 2) * 2 + r % 2;
                    let index = row * d + h * 128;
                    let x = if r == a {
                        -0.5
                    } else if r == b {
                        -0.375
                    } else {
                        r as f32 * 0.5 + 0.5
                    };
                    let y = if r == a || r == b { -0.4375 } else { x };
                    q[index..index + 128].fill(bf(x));
                    reference[index..index + 128].fill(bf(y));
                }
            }
        }
        let k = Tensor::upload(n + 5, d, |s| {
            for (i, w) in s.iter_mut().enumerate() {
                *w = bf((i / d) as f32 / 128.);
            }
        });
        let v = Tensor::upload(n + 5, d, |s| {
            for (i, w) in s.iter_mut().enumerate() {
                *w = bf(((i / d) as f32 - 14.) / 16.);
            }
        });
        let expected = Tensor::from(&reference, d).dense(&k, &v, 128).read();
        let actual = Tensor::from(&q, d).merged_attention(&k, &v, width).read();
        for (a, b) in actual.into_iter().zip(expected) {
            assert!((fp(a) - fp(b)).abs() < 0.004, "{} vs {}", fp(a), fp(b));
        }
    }

    #[test]
    #[ignore = "requires Metal"]
    fn streamed_attention_matches_reference() {
        let _device = init().unwrap();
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
    #[ignore = "requires Metal and about 1 GB of GPU memory"]
    fn benchmark_attention_2k() {
        use std::time::Instant;
        let _device = init().unwrap();
        let (n, m, d) = (16512, 16536, 4096);
        let mut seed = 1u32;
        let mut input = |rows| {
            Tensor::upload(rows, d, |s| {
                for w in s {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *w = bf((seed as i32 as f32) / 2e9);
                }
            })
        };
        let (q, k, v) = (input(n), input(m), input(m));
        let ends = Tensor::limits(&vec![m; n]);
        let bench = |name: &str, eval: &dyn Fn() -> Tensor| {
            eval();
            wait();
            let mut times = [0.; 3];
            for t in &mut times {
                let start = Instant::now();
                eval();
                wait();
                *t = start.elapsed().as_secs_f64() * 1000.;
            }
            times.sort_by(f64::total_cmp);
            eprintln!("{name} median {:.2} ms", times[1]);
        };
        bench("MPS dense", &|| q.dense(&k, &v, 128));
        bench("Merged queries", &|| q.merged_attention(&k, &v, 172));
        bench("Metal dense", &|| q.stream(&k, &v, None));
        bench("Metal tiled mask", &|| q.stream(&k, &v, Some(&ends)));
        bench("Metal direct mask", &|| q.attend(&k, &v, &ends, 128));
        trim();
    }

    #[test]
    #[ignore = "requires Metal"]
    fn metal_math() {
        let _device = init().unwrap();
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
unsafe extern "C" {
    fn gpu_resident(buffers: *const Id, count: usize) -> Id;
    fn gpu_unpin(ptr: Id);
}
pub struct Residency(Id);
impl Residency {
    pub fn new<'a>(tensors: impl Iterator<Item = &'a Tensor>) -> Self {
        let ids: Vec<_> = tensors.map(Tensor::id).collect();
        Self(unsafe { gpu_resident(ids.as_ptr(), ids.len()) })
    }
}
impl Drop for Residency {
    fn drop(&mut self) {
        unsafe { gpu_unpin(self.0) }
    }
}

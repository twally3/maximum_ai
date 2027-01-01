use super::*;
use native::tensor::{gemm_cpu, softmax_row};
use std::ffi::CStr;
pub struct Buf {
    pub len: usize,
    data: Vec<f32>,
    #[cfg(feature = "metal")]
    pub gpu: Option<metal::Storage>,
}
impl Buf {
    pub fn into_vec(self) -> Vec<f32> {
        #[cfg(feature = "metal")]
        if let Some(b) = self.gpu {
            return b.read(self.len);
        }
        self.data
    }
}
pub struct Device {
    #[cfg(feature = "metal")]
    pub gpu: Option<metal::Metal>,
}
unsafe extern "C" {
    fn erff(v: f32) -> f32;
}
fn gelu(v: f32) -> f32 {
    0.5 * v * (1. + unsafe { erff(v * std::f32::consts::FRAC_1_SQRT_2) })
}
pub const LINEAR: usize = 0;
pub const GELU: usize = 1;
pub const GLU: usize = 2;
impl Device {
    pub fn new(backend: Backend) -> Result<Self> {
        let compute = native::runtime::ComputeConfig {
            backend,
            ..Default::default()
        }
        .resolve(cfg!(feature = "metal"))?;
        #[cfg(not(feature = "metal"))]
        let _ = compute;
        Ok(Self {
            #[cfg(feature = "metal")]
            gpu: compute
                .metal_enabled()
                .then(metal::Metal::new)
                .transpose()?,
        })
    }
    fn alloc(&self, len: usize, data: Option<Vec<f32>>) -> Result<Buf> {
        #[cfg(feature = "metal")]
        if let Some(g) = &self.gpu {
            return Ok(Buf {
                len,
                data: vec![],
                gpu: Some(g.alloc(len, data.as_deref())?),
            });
        }
        Ok(Buf {
            len,
            data: data.unwrap_or_else(|| vec![0.; len]),
            #[cfg(feature = "metal")]
            gpu: None,
        })
    }
    pub fn input(&self, data: Vec<f32>) -> Result<Buf> {
        self.alloc(data.len(), Some(data))
    }
    fn map(
        &self,
        name: &CStr,
        p: &[usize],
        x: &[&Buf],
        len: usize,
        f: impl FnOnce(&mut [f32]),
    ) -> Result<Buf> {
        let mut y = self.alloc(len, None)?;
        #[cfg(feature = "metal")]
        if let Some(g) = &self.gpu {
            g.kernel(name, len, p, x, &y)?;
            return Ok(y);
        }
        let _ = (name, p, x);
        f(&mut y.data);
        Ok(y)
    }
    pub fn matmul(&self, x: &Buf, w: &Buf, k: usize) -> Result<Buf> {
        let (m, n) = (x.len / k, w.len / k);
        assert_eq!((x.len, w.len), (m * k, n * k));
        let mut y = self.alloc(m * n, None)?;
        #[cfg(feature = "metal")]
        if let Some(g) = &self.gpu {
            g.linear(x, w, &y, [m, k, n]);
            return Ok(y);
        }
        gemm_cpu(&x.data, &w.data, &mut y.data, m, n, k, true, k, k, n, 0.);
        Ok(y)
    }
    pub fn point(&self, x: &Buf, b: &Buf, act: usize) -> Result<Buf> {
        let factor = if act == GLU { 2 } else { 1 };
        let c = b.len / factor;
        self.map(c"point", &[c, act], &[x, b], x.len / factor, |y| {
            for (row, dst) in x.data.chunks_exact(b.len).zip(y.chunks_exact_mut(c)) {
                for j in 0..c {
                    let v = row[j] + b.data[j];
                    dst[j] = match act {
                        GELU => gelu(v),
                        GLU => v / (1. + (-row[j + c] - b.data[j + c]).exp()),
                        _ => v,
                    };
                }
            }
        })
    }
    pub fn add(&self, x: &Buf, y: &Buf) -> Result<Buf> {
        assert_eq!(x.len, y.len);
        self.map(c"add", &[0], &[x, y], x.len, |z| {
            for ((a, b), v) in x.data.iter().zip(&y.data).zip(z) {
                *v = a + b
            }
        })
    }
    pub fn residual(&self, x: &Buf, y: &Buf, s: &Buf) -> Result<Buf> {
        assert_eq!(x.len, y.len);
        self.map(c"residual", &[s.len], &[x, y, s], x.len, |z| {
            for (i, v) in z.iter_mut().enumerate() {
                *v = x.data[i] + y.data[i] * s.data[i % s.len]
            }
        })
    }
    pub fn frequency(&self, x: &Buf, e: &Buf) -> Result<Buf> {
        self.map(c"frequency", &[FRAMES], &[x, e], x.len, |y| {
            for (i, v) in y.iter_mut().enumerate() {
                *v = x.data[i] + 2. * e.data[i / (FRAMES * 48) * 48 + i % 48]
            }
        })
    }
    pub fn patches(
        &self,
        x: &Buf,
        [f, t]: [usize; 2],
        [h, w]: [usize; 2],
        d: usize,
    ) -> Result<Buf> {
        let c = x.len / (f * t);
        let (sf, st) = (if h == 8 { 4 } else { 1 }, if w == 8 { 4 } else { 1 });
        let nt = t.div_ceil(st);
        let len = f.div_ceil(sf) * nt * c * h * w;
        self.map(c"patches", &[f, t, c, h, w, 4, d], &[x], len, |out| {
            for (i, patch) in out.chunks_exact_mut(c).enumerate() {
                let r = i / (h * w);
                let u = (r / nt * sf + i / w % h).wrapping_sub(if h == 8 { 2 } else { h / 2 });
                let v = (r % nt * st + i % w * d).wrapping_sub(if w == 8 { 2 } else { w / 2 * d });
                if u < f && v < t {
                    let a = (u * t + v) * c;
                    patch.copy_from_slice(&x.data[a..a + c])
                }
            }
        })
    }
    pub fn upsample(
        &self,
        x: &Buf,
        b: &Buf,
        step: usize,
        rows: usize,
        activate: bool,
    ) -> Result<Buf> {
        let c = b.len;
        let size = x.len / (step * 8 * c);
        self.map(
            c"upsample",
            &[step, size, c, activate as usize],
            &[x, b],
            rows * c,
            |out| {
                for (r, dst) in out.chunks_exact_mut(c).enumerate() {
                    let j = r / step + 2;
                    let a = j / 4;
                    let off = (a * step + r % step) * 8 * c + (j % 4) * c;
                    for i in 0..c {
                        let mut v = b.data[i];
                        if a < size {
                            v += x.data[off + i]
                        }
                        if a > 0 {
                            v += x.data[off + 4 * c + i - step * 8 * c]
                        }
                        dst[i] = if activate { gelu(v) } else { v };
                    }
                }
            },
        )
    }
    pub fn norm(&self, x: &Buf, w: &Buf, b: &Buf, groups: usize, activate: bool) -> Result<Buf> {
        let n = x.len / groups;
        let c = w.len;
        assert_eq!(x.len, groups * n);
        #[cfg(feature = "metal")]
        if let Some(g) = &self.gpu {
            let parts = n.div_ceil(512);
            let partial = self.alloc(groups * parts * 2, None)?;
            let stats = self.alloc(groups * 2, None)?;
            g.kernel(c"moments", groups * parts * 32, &[n, parts], &[x], &partial)?;
            g.kernel(c"stats", groups * 32, &[n, parts], &[&partial], &stats)?;
            let y = self.alloc(x.len, None)?;
            g.kernel(
                c"norm",
                x.len,
                &[c, n, activate as usize],
                &[x, w, b, &stats],
                &y,
            )?;
            return Ok(y);
        }
        let mut y = vec![0.; x.len];
        for (src, dst) in x.data.chunks_exact(n).zip(y.chunks_exact_mut(n)) {
            let mean = src.iter().map(|&a| a as f64).sum::<f64>() / n as f64;
            let var = src.iter().map(|&a| (a as f64 - mean).powi(2)).sum::<f64>() / n as f64;
            let scale = (var as f32 + 1e-5).sqrt().recip();
            for (i, v) in dst.iter_mut().enumerate() {
                let z = (src[i] - mean as f32) * scale * w.data[i % c] + b.data[i % c];
                *v = if activate { gelu(z) } else { z }
            }
        }
        self.input(y)
    }
    pub fn glu(&self, x: &Buf, c: usize) -> Result<Buf> {
        self.map(c"glu", &[c], &[x], x.len / 2, |y| {
            for (a, b) in x.data.chunks_exact(2 * c).zip(y.chunks_exact_mut(c)) {
                for j in 0..c {
                    b[j] = a[j] / (1. + (-a[j + c]).exp())
                }
            }
        })
    }
    pub fn attention(&self, q: &Buf, k: &Buf, v: &Buf, c: usize) -> Result<Buf> {
        let (m, n, d) = (q.len / c, k.len / c, c / 8);
        assert_eq!(k.len, v.len);
        let mut y = self.alloc(q.len, None)?;
        #[cfg(feature = "metal")]
        if let Some(g) = &self.gpu {
            let pk = self.alloc(k.len, None)?;
            let pv = self.alloc(v.len, None)?;
            g.kernel(c"pack_heads", k.len, &[d, n], &[k], &pk)?;
            g.kernel(c"pack_heads", v.len, &[d, n], &[v], &pv)?;
            g.attention(q, &pk, &pv, &y, [m, n, d])?;
            return Ok(y);
        }
        let mut scores = vec![0.; 128 * n];
        let mut scratch = vec![0.; n];
        for h in (0..c).step_by(d) {
            for a in (0..m).step_by(128) {
                let rows = (m - a).min(128);
                gemm_cpu(
                    &q.data[a * c + h..],
                    &k.data[h..],
                    &mut scores,
                    rows,
                    n,
                    d,
                    true,
                    c,
                    c,
                    n,
                    0.,
                );
                for s in scores.chunks_exact_mut(n).take(rows) {
                    softmax_row(s, &mut scratch, n, (d as f32).sqrt().recip())
                }
                gemm_cpu(
                    &scores,
                    &v.data[h..],
                    &mut y.data[a * c + h..],
                    rows,
                    d,
                    n,
                    false,
                    n,
                    c,
                    c,
                    0.,
                );
            }
        }
        Ok(y)
    }
}

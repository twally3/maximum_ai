use super::*;
use native::tensor::{gemm_cpu, softmax_row};
use std::ffi::CStr;
pub struct Buf {
    pub len: usize,
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    half: bool,
    pub data: Vec<f32>,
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
                half: false,
                len,
                data: vec![],
                gpu: Some(g.alloc(len, data.as_deref())?),
            });
        }
        Ok(Buf {
            half: false,
            len,
            data: data.unwrap_or_else(|| vec![0.; len]),
            #[cfg(feature = "metal")]
            gpu: None,
        })
    }
    pub fn input(&self, data: Vec<f32>) -> Result<Buf> {
        self.alloc(data.len(), Some(data))
    }
    // Wait before returning any data to the host. Dropping an unfinished
    // batch abandons encoded work and releases the shared MPS lock.
    pub fn batch<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        #[cfg(feature = "metal")]
        let pass = self.gpu.as_ref().map(|g| g.begin());
        let result = f()?;
        #[cfg(feature = "metal")]
        if let Some(p) = pass {
            p.finish()?;
        }
        Ok(result)
    }
    pub fn map(
        &self,
        name: &CStr,
        p: &[usize],
        x: &[&Buf],
        len: usize,
        f: impl FnOnce(&mut [f32]),
    ) -> Result<Buf> {
        #[cfg(feature = "metal")]
        if let Some(g) = &self.gpu {
            // GELU and both forms of layer norm feed half-input MPS
            // matrices directly. RMSNorm is also used for RoPE in f32.
            let half = match name.to_bytes() {
                b"norm" => p[1] != 0,
                b"activate" => p[1] == 1,
                _ => false,
            };
            let count = match name.to_bytes() {
                b"norm" => len / p[0] * 32,
                b"apply_rope" => len / 2,
                _ => len,
            };
            let mut y = self.alloc(if half { len.div_ceil(2) } else { len }, None)?;
            y.half = half;
            y.len = len;
            g.kernel(name, count, p, x, &y)?;
            return Ok(y);
        }
        let _ = (name, p, x);
        let mut y = self.alloc(len, None)?;
        f(&mut y.data);
        Ok(y)
    }
    pub fn weight(&self, kind: u32, raw: Vec<u8>, len: usize, half: bool) -> Result<Buf> {
        #[cfg(feature = "metal")]
        if let Some(g) = &self.gpu
            && half
        {
            let source = Buf {
                len,
                half: true,
                data: vec![],
                gpu: Some(g.bytes(&raw)?),
            };
            if kind == 1 {
                return Ok(source);
            }
            let mut y = self.alloc(len.div_ceil(2), None)?;
            y.len = len;
            y.half = true;
            g.kernel(c"pack", len, &[kind as usize], &[&source], &y)?;
            return Ok(y);
        }
        let _ = (half, len);
        self.input(native::gguf::decode(kind, &raw)?)
    }
    pub fn mm(&self, x: &Buf, w: &Buf, k: usize) -> Result<Buf> {
        let (m, n) = (x.len / k, w.len / k);
        assert_eq!((m * k, n * k), (x.len, w.len));
        let mut y = self.alloc(m * n, None)?;
        #[cfg(feature = "metal")]
        if let Some(g) = &self.gpu {
            let scratch;
            assert!(!x.half || w.half);
            let a = if w.half && !x.half {
                scratch = self.alloc(x.len.div_ceil(2), None)?;
                g.kernel(c"cast16", x.len, &[0], &[x], &scratch)?;
                &scratch
            } else {
                x
            };
            g.linear(a, w, &y, [m, k, n], w.half);
            return Ok(y);
        }
        gemm_cpu(&x.data, &w.data, &mut y.data, m, n, k, true, k, k, n, 0.);
        Ok(y)
    }
    pub fn attention(&self, q: &Buf, k: &Buf, v: &Buf, causal: bool, repeat: usize) -> Result<Buf> {
        let (heads, kv) = if causal { (16, 8) } else { (12, 12) };
        let (d, dk) = (heads * 128, kv * 128);
        let (m, n) = (q.len / d, k.len / dk);
        let mut out = self.alloc(q.len, None)?;
        #[cfg(feature = "metal")]
        if let Some(g) = &self.gpu {
            let tiles = n.div_ceil(16) * 2;
            let rows = m.div_ceil(8);
            let tk;
            let tv;
            let (keys, values) = if !causal {
                tk = self.alloc(tiles * 8 * dk / 2, None)?;
                tv = self.alloc(tiles * 8 * dk / 2, None)?;
                g.kernel(
                    c"tile_kv",
                    tiles * 16 * 32 * kv,
                    &[n, kv, tiles],
                    &[k, v, &tk],
                    &tv,
                )?;
                (&tk, &tv)
            } else {
                (k, v)
            };
            g.kernel(
                if causal {
                    c"attend_text"
                } else {
                    c"attend_audio"
                },
                rows * 32 * heads,
                &[m, heads, kv, n, tiles, repeat, rows],
                &[q, keys, values],
                &out,
            )?;
            return Ok(out);
        }
        let mut scores = vec![0.; m * n];
        let mut temp = vec![0.; n];
        for h in 0..heads {
            let offset = h * kv / heads * 128;
            gemm_cpu(
                &q.data[h * 128..],
                &k.data[offset..],
                &mut scores,
                m,
                n,
                128,
                true,
                d,
                dk,
                n,
                0.,
            );
            let scale = 128f32.sqrt().recip();
            for (i, row) in scores.chunks_exact_mut(n).enumerate() {
                row[n - 1] += (repeat as f32).ln() / scale;
                softmax_row(row, &mut temp, if causal { i + 1 } else { n }, scale);
            }
            gemm_cpu(
                &scores,
                &v.data[offset..],
                &mut out.data[h * 128..],
                m,
                128,
                n,
                false,
                n,
                dk,
                d,
                0.,
            );
        }
        Ok(out)
    }

    // mode 0: RMS, 1: learned LayerNorm, 2: adaptive LayerNorm.
    pub fn norm(
        &self,
        x: &Buf,
        d: usize,
        mode: usize,
        w: &Buf,
        b: &Buf,
        offset: usize,
    ) -> Result<Buf> {
        self.map(c"norm", &[d, mode, offset], &[x, w, b], x.len, |y| {
            for (row, out) in x.data.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
                let mean = if mode == 0 {
                    0.
                } else {
                    row.iter().sum::<f32>() / d as f32
                };
                let scale = (row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32
                    + 1e-6)
                    .sqrt()
                    .recip();
                for j in 0..d {
                    let a = (row[j] - mean) * scale;
                    out[j] = match mode {
                        0 => a * w.data[j],
                        1 => a * w.data[j] + b.data[j],
                        _ => a * (1. + w.data[offset + d + j]) + w.data[offset + j],
                    };
                }
            }
        })
    }
    pub fn rope(&self, x: &Buf, freq: &Buf, heads: usize, split: bool) -> Result<Buf> {
        self.map(
            c"apply_rope",
            &[heads, split as usize],
            &[x, freq],
            x.len,
            |y| {
                for (i, row) in x.data.as_chunks::<128>().0.iter().enumerate() {
                    for j in 0..64 {
                        let a = if split { j } else { j * 2 };
                        let b = if split { j + 64 } else { a + 1 };
                        let z = i / heads * 128 + j * 2;
                        let (c, s) = (freq.data[z], freq.data[z + 1]);
                        y[i * 128 + a] = row[a] * c - row[b] * s;
                        y[i * 128 + b] = row[b] * c + row[a] * s;
                    }
                }
            },
        )
    }
    pub fn add(&self, x: &Buf, b: &Buf) -> Result<Buf> {
        self.map(c"add", &[b.len], &[x, b], x.len, |y| {
            for (i, v) in y.iter_mut().enumerate() {
                *v = x.data[i] + b.data[i % b.len];
            }
        })
    }
    pub fn residual(&self, x: &Buf, v: &Buf, bias: &Buf, gate: &Buf, offset: usize) -> Result<Buf> {
        self.map(
            c"residual",
            &[bias.len, offset],
            &[x, v, bias, gate],
            x.len,
            |y| {
                for (i, o) in y.iter_mut().enumerate() {
                    let j = i % bias.len;
                    *o = x.data[i]
                        + (v.data[i] + bias.data[j])
                            * if offset == 0 {
                                1.
                            } else {
                                gate.data[offset + j]
                            };
                }
            },
        )
    }
    pub fn activate(&self, x: &Buf, b: &Buf, op: usize) -> Result<Buf> {
        self.map(c"activate", &[b.len, op], &[x, b], x.len, |y| {
            for (i, v) in y.iter_mut().enumerate() {
                let a = x.data[i] + if op == 2 { 0. } else { b.data[i % b.len] };
                *v = match op {
                    1 => 0.5 * a * (1. + (0.7978846 * a * (1. + 0.044715 * a * a)).tanh()),
                    2 => a / (1. + (-a).exp()) * b.data[i],
                    3 => a / (1. + (-a).exp()),
                    _ => a,
                };
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Use unaligned sequence lengths to exercise both tile boundaries.
    fn attention(device: &Device, causal: bool, compact: bool) -> Result<Vec<f32>> {
        let (d, dk) = if causal { (2048, 1024) } else { (1536, 1536) };
        let keys = if causal || compact { 19 } else { 512 };
        let repeat = if !causal && compact { 512 - 18 } else { 1 };
        let query = device.input((0..19 * d).map(|i| ((i % 41) as f32 - 20.) / 23.).collect())?;
        let vector = |period: usize| {
            device.input(
                (0..keys * dk)
                    .map(|i| {
                        let j = i.min(18 * dk + i % dk);
                        (j % period) as f32 / period as f32 - 0.5
                    })
                    .collect(),
            )
        };
        let key = vector(43)?;
        let value = vector(53)?;
        device
            .batch(|| device.attention(&query, &key, &value, causal, repeat))
            .map(Buf::into_vec)
    }
    fn close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (&x, &y) in a.iter().zip(b) {
            assert!((x - y).abs() < tol, "{x} vs {y}");
        }
    }
    #[test]
    fn padded_rows_keep_their_probability_mass() -> Result<()> {
        let cpu = Device::new(Backend::Cpu)?;
        close(
            &attention(&cpu, false, false)?,
            &attention(&cpu, false, true)?,
            1e-5,
        );
        let text = attention(&cpu, true, false)?;
        // The first token sees only itself. Qwen shares one KV head between two queries.
        for (j, &v) in text[..2048].iter().enumerate() {
            let offset = (j / 256) * 128 + j % 128;
            assert!((v - ((offset % 53) as f32 / 53. - 0.5)).abs() < 1e-6);
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "requires a Metal GPU"]
    fn tiled_attention_matches_accelerate() -> Result<()> {
        let cpu = Device::new(Backend::Cpu)?;
        let gpu = Device::new(Backend::Metal)?;
        for causal in [false, true] {
            close(
                &attention(&cpu, causal, false)?,
                &attention(&gpu, causal, true)?,
                0.001,
            );
        }
        Ok(())
    }
}

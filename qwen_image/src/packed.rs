//! Projection packing for the repeatedly evaluated diffusion blocks.
//! The checkpoint's [out, in] matrices are streamed once, directly into
//! [in, out] layout. No second persistent copy or on-disk cache is needed.
use crate::gpu::{self, Tensor};
use crate::weights::Weights;
use crate::{Precision, quant::Matrix};

pub struct Block {
    qkv: Matrix,
    out: Matrix,
    gate_up: Matrix,
    down: Matrix,
}

impl Block {
    pub fn load(w: &Weights, prefix: &str, precision: Precision) -> Self {
        let pack = |names: &[&str]| {
            let keys: Vec<_> = names
                .iter()
                .map(|name| format!("{prefix}.{name}.weight"))
                .collect();
            let input = w.shape(&keys[0])[1];
            let output = keys.iter().map(|k| w.shape(k)[0]).sum();
            // Only the BF16 path retains the transposed matrix. Quantization
            // can recycle this staging buffer after the compression command.
            let packed = match precision {
                Precision::Bf16 => Tensor::persistent(input, output),
                Precision::Q8 | Precision::Q4 => Tensor::new(input, output),
            };
            let mut offset = 0;
            for key in keys {
                let matrix = w.read_uncached(&key);
                matrix.transpose_into(&packed, offset);
                offset += matrix.n;
            }
            Matrix::pack(packed, precision)
        };
        Self {
            qkv: pack(&["attn.to_q", "attn.to_k", "attn.to_v"]),
            out: pack(&["attn.to_out.0"]),
            gate_up: pack(&["img_mlp.gate_layer", "img_mlp.proj"]),
            down: pack(&["img_mlp.out"]),
        }
    }
    pub fn tensors(&self) -> [&Tensor; 4] {
        [
            &self.qkv.storage,
            &self.out.storage,
            &self.gate_up.storage,
            &self.down.storage,
        ]
    }
    pub fn qkv(
        &self,
        x: &Tensor,
        qw: &Tensor,
        kw: &Tensor,
        cs: &Tensor,
        prefix: Option<&(Tensor, Tensor)>,
    ) -> [Tensor; 3] {
        x.packed_linear(&self.qkv.expand())
            .unpack_qkv(qw, kw, cs, prefix)
    }
    pub fn output(&self, x: &Tensor) -> Tensor {
        x.packed_linear(&self.out.expand())
    }
    pub fn mlp(&self, x: &Tensor) -> Tensor {
        x.packed_linear(&self.gate_up.expand())
            .packed_swiglu()
            .packed_linear(&self.down.expand())
    }
}

impl Tensor {
    fn transpose_into(&self, dst: &Tensor, offset: usize) {
        assert_eq!(self.d, dst.n);
        assert!(self.d.is_multiple_of(32) && self.n.is_multiple_of(32));
        assert!(offset + self.n <= dst.d);
        gpu::run(
            "pack_weight",
            &[self, dst],
            &[self.d, dst.d, offset],
            self.d / 32,
            self.n / 32,
            256,
        );
    }
    fn packed_linear(&self, w: &Tensor) -> Tensor {
        assert_eq!(self.d, w.n);
        let y = Tensor::new(self.n, w.d);
        gpu::graph(4, &[self, w, &y], [self.n, self.d, w.d, 0, 0, 0]);
        y
    }
    fn packed_swiglu(&self) -> Tensor {
        assert!(self.d.is_multiple_of(2));
        let y = Tensor::new(self.n, self.d / 2);
        gpu::map("packed_swiglu", &[self, &y], &[y.n * y.d, y.d], y.n * y.d);
        y
    }
    fn unpack_qkv(
        &self,
        qw: &Tensor,
        kw: &Tensor,
        cs: &Tensor,
        prefix: Option<&(Tensor, Tensor)>,
    ) -> [Tensor; 3] {
        assert!(self.d.is_multiple_of(3 * 128));
        assert_eq!(
            (qw.n * qw.d, kw.n * kw.d, cs.n, cs.d),
            (128, 128, self.n, 256)
        );
        let d = self.d / 3;
        let offset = prefix.map_or(0, |(k, _)| k.n);
        let q = Tensor::new(self.n, d);
        let k = Tensor::new(self.n + offset, d);
        let v = k.like();
        if let Some((pk, pv)) = prefix {
            assert_eq!(pk.n, pv.n);
            pk.copy_to(0, &k, 0, offset);
            pv.copy_to(0, &v, 0, offset);
        }
        let heads = d / 128;
        gpu::run(
            "unpack_qkv",
            &[self, qw, kw, cs, &q, &k, &v],
            &[self.n * heads, heads, offset],
            (self.n * heads).div_ceil(8),
            1,
            256,
        );
        [q, k, v]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{bf, fp};

    fn values(n: usize, d: usize, seed: usize) -> Tensor {
        Tensor::upload(n, d, |s| {
            for (i, v) in s.iter_mut().enumerate() {
                *v = bf(((i * 13 + seed) % 97) as f32 / 64. - 0.75)
            }
        })
    }

    // Exercise enough heads with varying exponents to catch changes to
    // the RMS reduction order at BF16 rounding boundaries.
    #[test]
    #[ignore = "requires Metal"]
    fn fused_norm_preserves_rounding() {
        let _device = gpu::init().unwrap();
        let mut seed = 321u32;
        let mut random = |n, d| {
            Tensor::upload(n, d, |data| {
                for word in data {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *word = (seed >> 16) as u16 & 0x83ff | 0x3c00;
                }
            })
        };
        let n = 1024;
        let x = random(n, 4096 * 3);
        let w = random(1, 128);
        let cs = Tensor::phases(n, 128, |i, j| (i + j) as f32);
        let [q, k, v] = x.split3();
        let [a, b, c] = x.unpack_qkv(&w, &w, &cs, None);
        for (actual, expected) in [
            (a, q.norm_rope(&w, &cs, true)),
            (b, k.norm_rope(&w, &cs, true)),
            (c, v),
        ] {
            assert!(actual.read() == expected.read());
        }
    }

    #[test]
    #[ignore = "requires Metal"]
    fn packing_and_fused_projections() {
        let _device = gpu::init().unwrap();
        let (n, d) = (13, 256);
        let x = values(n, d, 4);
        let w = [values(d, d, 7), values(d, d, 15), values(d, d, 83)];
        let packed = Tensor::new(d, 3 * d);
        for (i, t) in w.iter().enumerate() {
            t.transpose_into(&packed, i * d);
        }
        let data = packed.read();
        for (i, t) in w.iter().enumerate() {
            let source = t.read();
            for (j, &v) in source.iter().enumerate() {
                assert_eq!(v, data[(j % d) * packed.d + i * d + j / d]);
            }
        }
        let [q, k, v] = w.map(|w| x.linear(&w, None));
        let cs = Tensor::phases(n, 128, |i, j| (i + j) as f32);
        let qw = values(1, 128, 13);
        let kw = values(1, 128, 49);
        let compare = |a: &Tensor, b: &Tensor| {
            assert_eq!((a.n, a.d), (b.n, b.d));
            for (u, v) in a.read().into_iter().zip(b.read()) {
                assert!((fp(u) - fp(v)).abs() <= 0.016, "{} vs {}", fp(u), fp(v))
            }
        };
        let joined = |prefix: &Tensor, y: &Tensor| {
            let result = Tensor::new(prefix.n + y.n, d);
            prefix.copy_to(0, &result, 0, prefix.n);
            y.copy_to(0, &result, prefix.n, y.n);
            result
        };
        let prefix = (values(5, d, 2), values(5, d, 89));
        let qkv = x.packed_linear(&packed);
        let [a, b, c] = qkv.unpack_qkv(&qw, &kw, &cs, Some(&prefix));
        compare(&a, &q.norm_rope(&qw, &cs, true));
        compare(&b, &joined(&prefix.0, &k.norm_rope(&kw, &cs, true)));
        compare(&c, &joined(&prefix.1, &v));
        let gates = Tensor::new(d, 2 * d);
        let left = values(d, d, 7);
        let right = values(d, d, 15);
        left.transpose_into(&gates, 0);
        right.transpose_into(&gates, d);
        compare(&x.packed_linear(&gates).packed_swiglu(), &q.swiglu(&k));
    }
}

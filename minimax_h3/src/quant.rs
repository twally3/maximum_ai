//! Groupwise affine weight-only quantization along the output axis.
//! Two bfloat16 endpoints plus 32 unsigned bytes per group (9 bits/weight).
use crate::gpu::{self, Tensor};

pub fn pack(x: Tensor) -> Tensor {
    assert!(x.n.is_multiple_of(32));
    let dest = Tensor::new(x.n / 32 * 18, x.d);
    let count = x.n / 32 * x.d;
    gpu::map("compress8", &[&x, &dest], &[count, x.d], count);
    dest
}
pub fn expand(x: &Tensor) -> Tensor {
    assert!(x.n.is_multiple_of(18));
    let dest = Tensor::new(x.n / 18 * 32, x.d);
    let count = x.n / 18 * x.d;
    gpu::map("expand8", &[x, &dest], &[count, x.d], count);
    dest
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{bf, fp};
    #[test]
    #[ignore = "requires Metal"]
    fn packed_groups_round_trip() {
        let _guard = gpu::init();
        let d = 37;
        let src = Tensor::upload(96, d, |s| {
            for (i, w) in s.iter_mut().enumerate() {
                *w = bf(if i % d == 0 {
                    -0.75
                } else {
                    ((i * 13) % 97) as f32 / 32. - 2. + (i / d / 32) as f32
                });
            }
        });
        let data = src.read();
        let matrix = pack(src);
        assert_eq!((matrix.n, matrix.d), (3 * 18, d));
        let result = expand(&matrix).read();
        assert_eq!(result.len(), data.len());
        for (i, &v) in result.iter().enumerate() {
            if i % d == 0 {
                assert_eq!(v, data[i]);
                continue;
            }
            let group = (i / d / 32) * 32 * d + i % d;
            let (lo, hi) = (0..32)
                .map(|j| fp(data[group + j * d]))
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), x| {
                    (a.min(x), b.max(x))
                });
            let x = fp(data[i]);
            let error = (x - fp(v)).abs();
            assert!(
                error <= (hi - lo) / (510.) + x.abs() * 0.004 + 0.001,
                "{i} {error}"
            );
        }
    }
}

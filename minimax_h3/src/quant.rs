//! Groupwise affine weight-only quantization along the output axis.
//! Two bfloat16 endpoints plus 32 unsigned bytes per group (9 bits/weight).
use crate::gpu::{self, Tensor};

pub fn pack(x: Tensor) -> Tensor {
    assert!(x.n.is_multiple_of(32));
    // A cached matrix must occupy exactly its budgeted size, even inside
    // a block where temporary outputs can borrow larger recycled storage.
    #[cfg(h3_cuda)]
    let dest = Tensor::persistent(x.n / 32 * 18, x.d);
    #[cfg(h3_metal)]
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
    #[ignore = "requires a GPU"]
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
        #[cfg(h3_cuda)]
        {
            let packed = matrix.read();
            let arena = gpu::HostArena::new(packed.len() * 2).unwrap();
            let pinned = gpu::HostProjection::new(packed.len(), Some(&arena), |dst| {
                dst.copy_from_slice(&packed)
            });
            let queued = [0..1, 1..2, 0..3, 1..3, 2..3, 0..2].map(|r| {
                let input = &packed[r.start * 18 * d..r.end * 18 * d];
                let out = Tensor::expand_upload(r.len() * 32, d, |dst| dst.copy_from_slice(input));
                (out, &result[r.start * 32 * d..r.end * 32 * d])
            });
            let direct = [(); 5].map(|_| pinned.expand(96, d));
            drop(arena);
            drop(pinned);
            gpu::trim();
            for out in direct {
                assert_eq!(out.read(), result);
            }
            for (out, expected) in queued {
                assert_eq!(out.read(), expected);
            }
        }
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

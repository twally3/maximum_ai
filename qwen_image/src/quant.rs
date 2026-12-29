//! Optional in-memory compression of the four packed DiT projections.
//! Each 32-value group stores two BF16 endpoints plus 32 integer codes.
//! Only the currently executing projection needs its expanded BF16 buffer.
use crate::{
    Precision,
    gpu::{self, Tensor},
};

pub struct Matrix {
    pub storage: Tensor,
    precision: Precision,
    rows: usize,
}

impl Matrix {
    pub fn pack(x: Tensor, precision: Precision) -> Self {
        let rows = x.n;
        let storage = match precision {
            Precision::Bf16 => x,
            Precision::Q8 | Precision::Q4 => {
                assert!(rows.is_multiple_of(32));
                let (kernel, words) = if precision == Precision::Q8 {
                    ("compress8", 18)
                } else {
                    ("compress4", 10)
                };
                let dest = Tensor::persistent(rows / 32 * words, x.d);
                let count = rows / 32 * x.d;
                gpu::map(kernel, &[&x, &dest], &[count, x.d], count);
                dest
            }
        };
        Self {
            storage,
            precision,
            rows,
        }
    }
    pub fn expand(&self) -> Tensor {
        let kernel = match self.precision {
            Precision::Bf16 => return self.storage.clone(),
            Precision::Q8 => "expand8",
            Precision::Q4 => "expand4",
        };
        let x = &self.storage;
        let dest = Tensor::new(self.rows, x.d);
        let count = self.rows / 32 * x.d;
        gpu::map(kernel, &[x, &dest], &[count, x.d], count);
        dest
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{bf, fp};
    #[test]
    #[ignore = "requires Metal"]
    fn packed_groups_round_trip() {
        let _guard = gpu::init().unwrap();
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
        for (mode, words, levels) in [
            (Precision::Bf16, 32, 0.),
            (Precision::Q8, 18, 255.),
            (Precision::Q4, 10, 15.),
        ] {
            let matrix = Matrix::pack(src.clone(), mode);
            assert_eq!((matrix.storage.n, matrix.storage.d), (3 * words, d));
            let result = matrix.expand().read();
            if mode != Precision::Bf16 {
                assert_eq!(gpu::recycled_bytes(), data.len() * 2);
            }
            gpu::trim();
            drop(matrix);
            assert_eq!(gpu::recycled_bytes(), 0, "{mode:?} weights were recycled");
            assert_eq!(result.len(), data.len());
            for (i, &v) in result.iter().enumerate() {
                if levels == 0. || i % d == 0 {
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
                    error <= (hi - lo) / (2. * levels) + x.abs() * 0.004 + 0.001,
                    "{mode:?} {i} {error}"
                );
            }
        }
    }
}

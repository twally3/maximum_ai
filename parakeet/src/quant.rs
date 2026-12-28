// Packed Q8_0 predictor and joint matvecs. Integer products and FP16 scales
// follow GGML's native CPU arithmetic, without expanding weights per token.
use crate::math::half_round;
use native::checkpoint::half_to_float;
pub(crate) struct Matrix {
    values: Vec<i8>,
    scales: Vec<f32>,
}
impl Matrix {
    pub fn new(raw: Vec<u8>) -> Self {
        let mut values = Vec::with_capacity(raw.len() / 34 * 32);
        let mut scales = Vec::with_capacity(raw.len() / 34);
        for block in raw.as_chunks::<34>().0 {
            scales.push(half_to_float(u16::from_le_bytes([block[0], block[1]])));
            values.extend(block[2..].iter().map(|v| *v as i8));
        }
        Self { values, scales }
    }
    pub fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        assert_eq!(x.len() % 32, 0);
        assert_eq!(self.values.len(), x.len() * rows);
        let mut values = Vec::with_capacity(x.len());
        let mut scales = Vec::with_capacity(x.len() / 32);
        for block in x.as_chunks::<32>().0 {
            let max = block.iter().fold(0.0_f32, |a, v| a.max(v.abs()));
            let scale = max / 127.0;
            let inv = if max == 0.0 {
                0.0
            } else if cfg!(target_arch = "aarch64") {
                1.0 / scale
            } else {
                127.0 / max
            };
            scales.push(half_round(scale));
            values.extend(block.iter().map(|v| (v * inv).round_ties_even() as i8));
        }
        let blocks = scales.len();
        let mut out = vec![0.0; rows];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            for (r, y) in out.iter_mut().enumerate() {
                // All slices contain exactly the blocks read by the kernel.
                *y = unsafe {
                    dot_x86(
                        &self.values[r * x.len()..][..x.len()],
                        &self.scales[r * blocks..][..blocks],
                        &values,
                        &scales,
                    )
                };
            }
            return out;
        }
        #[cfg(target_arch = "aarch64")]
        {
            for (r, y) in out.iter_mut().enumerate() {
                *y = unsafe {
                    dot_arm(
                        &self.values[r * x.len()..][..x.len()],
                        &self.scales[r * blocks..][..blocks],
                        &values,
                        &scales,
                    )
                };
            }
            out
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for (r, y) in out.iter_mut().enumerate() {
                for (b, scale) in scales.iter().enumerate() {
                    let start = b * 32;
                    let dot: i32 = self.values[r * x.len() + start..][..32]
                        .iter()
                        .zip(&values[start..][..32])
                        .map(|(a, b)| *a as i32 * *b as i32)
                        .sum();
                    *y += dot as f32 * (self.scales[r * blocks + b] * scale);
                }
            }
            out
        }
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_x86(w: &[i8], ws: &[f32], x: &[i8], xs: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc = _mm256_setzero_ps();
        for b in 0..xs.len() {
            let a = _mm256_loadu_si256(w.as_ptr().add(b * 32).cast());
            let v = _mm256_loadu_si256(x.as_ptr().add(b * 32).cast());
            let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(v, a));
            let dot = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(ws[b] * xs[b]), dot, acc);
        }
        let mut sum = _mm_add_ps(_mm256_extractf128_ps(acc, 1), _mm256_castps256_ps128(acc));
        sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
        sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
        _mm_cvtss_f32(sum)
    }
}
#[cfg(target_arch = "aarch64")]
unsafe fn dot_arm(w: &[i8], ws: &[f32], x: &[i8], xs: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    unsafe {
        // Widening NEON works on every Apple Silicon CPU. Group four products
        // per lane, matching GGML's dot-product intrinsic (including fallback).
        unsafe fn products(a: int8x16_t, b: int8x16_t) -> int32x4_t {
            unsafe {
                let lo = vpaddlq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b)));
                let hi = vpaddlq_s16(vmull_high_s8(a, b));
                vpaddq_s32(lo, hi)
            }
        }
        let mut even = vdupq_n_f32(0.0);
        let mut odd = vdupq_n_f32(0.0);
        let paired = xs.len() / 2 * 2;
        for b in 0..paired {
            let a = w.as_ptr().add(b * 32);
            let v = x.as_ptr().add(b * 32);
            let dot = vaddq_s32(
                products(vld1q_s8(a), vld1q_s8(v)),
                products(vld1q_s8(a.add(16)), vld1q_s8(v.add(16))),
            );
            let acc = if b % 2 == 0 { &mut even } else { &mut odd };
            *acc = vfmaq_n_f32(*acc, vcvtq_f32_s32(dot), ws[b] * xs[b]);
        }
        let mut sum = vaddvq_f32(even) + vaddvq_f32(odd);
        if paired < xs.len() {
            let b = paired;
            let dot: i32 = w[b * 32..]
                .iter()
                .zip(&x[b * 32..])
                .map(|(a, b)| *a as i32 * *b as i32)
                .sum();
            sum += dot as f32 * (ws[b] * xs[b]);
        }
        sum
    }
}

#[test]
fn packed_matvec_preserves_signed_blocks_and_scales() {
    let mut raw = Vec::new();
    for (scale, value) in [(0x3c00u16, -2i8), (0x3800, 3), (0x4000, 1), (0x3c00, 0)] {
        raw.extend(scale.to_le_bytes());
        raw.extend([value as u8; 32]);
    }
    let matrix = Matrix::new(raw);
    let mut input = [0.0; 64];
    input[0] = 127.;
    input[32] = -254.;
    assert_eq!(matrix.forward(&input, 2), [-635., 254.]);
    assert_eq!(matrix.forward(&[0.; 64], 2), [0., 0.]);
}

use native::tensor::{gemm_cpu, normalize_row, silu_slice};

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sdot(n: i32, x: *const f32, incx: i32, y: *const f32, incy: i32) -> f32;
}

pub fn dot(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    unsafe { cblas_sdot(x.len().try_into().unwrap(), x.as_ptr(), 1, y.as_ptr(), 1) }
}

// Preserve the standalone kernel's GEMV reduction for up to four frames.
pub fn linear(x: &[f32], w: &[f32], input: usize, output: usize) -> Vec<f32> {
    let frames = x.len() / input;
    let mut y = vec![0.; frames * output];
    let batch = if frames <= 4 { 1 } else { frames };
    for (src, dst) in x
        .chunks_exact(batch * input)
        .zip(y.chunks_exact_mut(batch * output))
    {
        gemm_cpu(
            src, w, dst, batch, output, input, true, input, input, output, 0.,
        );
    }
    y
}

pub fn silu(x: &mut [f32]) {
    silu_slice(x, false);
}
pub fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
pub fn norm(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut y = x.to_vec();
    for row in y.chunks_exact_mut(w.len()) {
        normalize_row(row);
        for (i, value) in row.iter_mut().enumerate() {
            *value = *value * w[i] + b[i];
        }
    }
    y
}
pub fn add(x: &mut [f32], y: &[f32], scale: f32) {
    assert_eq!(x.len(), y.len());
    for (a, b) in x.iter_mut().zip(y) {
        *a += scale * b;
    }
}

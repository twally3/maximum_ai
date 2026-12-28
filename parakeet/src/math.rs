use native::{checkpoint::half_to_float, tensor::gemm_cpu};

#[repr(C)]
struct ImageBuffer {
    data: *mut std::ffi::c_void,
    height: usize,
    width: usize,
    row_bytes: usize,
}
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vDSP_sve(x: *const f32, stride: isize, sum: *mut f32, count: usize);
    fn vDSP_vsadd(
        x: *const f32,
        stride: isize,
        add: *const f32,
        y: *mut f32,
        y_stride: isize,
        count: usize,
    );
    fn vDSP_measqv(x: *const f32, stride: isize, mean_square: *mut f32, count: usize);
    fn vDSP_vsmul(
        x: *const f32,
        stride: isize,
        scale: *const f32,
        y: *mut f32,
        y_stride: isize,
        count: usize,
    );
    fn vImageConvert_PlanarFtoPlanar16F(
        source: *const ImageBuffer,
        target: *const ImageBuffer,
        flags: u32,
    ) -> isize;
    fn vImageConvert_Planar16FtoPlanarF(
        source: *const ImageBuffer,
        target: *const ImageBuffer,
        flags: u32,
    ) -> isize;
    fn vvexpf(y: *mut f32, x: *const f32, count: *const i32);
}
pub(crate) fn exp_inplace(x: &mut [f32]) {
    let count = i32::try_from(x.len()).expect("vector length exceeds Accelerate limit");
    unsafe {
        vvexpf(x.as_mut_ptr(), x.as_ptr(), &count);
    }
}
pub(crate) fn linear(x: &[f32], weight: &[f32], input: usize, output: usize) -> Vec<f32> {
    assert_eq!(weight.len(), input * output);
    assert_eq!(x.len() % input, 0);
    let rows = x.len() / input;
    let mut y = vec![0.0; rows * output];
    gemm_cpu(
        x, weight, &mut y, rows, output, input, true, input, input, output, 0.0,
    );
    y
}
// Row-major strided heads: A[m,k] * B[n,k]^T.
pub(crate) fn scores(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    strides: (usize, usize),
    out: &mut [f32],
) {
    gemm_cpu(a, b, out, m, n, k, true, strides.0, strides.1, n, 0.0);
}
pub(crate) fn attention_values(
    p: &[f32],
    v: &[f32],
    t: usize,
    k: usize,
    stride: usize,
    outstride: usize,
    out: &mut [f32],
) {
    gemm_cpu(p, v, out, t, k, t, false, t, stride, outstride, 0.0);
}
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
pub(crate) fn silu(x: &mut [f32]) {
    let mut exponent: Vec<f32> = x.iter().map(|v| -*v).collect();
    exp_inplace(&mut exponent);
    for (v, e) in x.iter_mut().zip(exponent) {
        *v *= 1.0 / (1.0 + e);
    }
}
pub(crate) fn glu(gate: &[f32], d: usize) -> Vec<f32> {
    let mut output: Vec<f32> = gate
        .chunks_exact(2 * d)
        .flat_map(|row| row[d..].iter().map(|v| -*v))
        .collect();
    exp_inplace(&mut output);
    for (row, out) in gate.chunks_exact(2 * d).zip(output.chunks_exact_mut(d)) {
        for (a, b) in row[..d].iter().zip(out) {
            *b = *a * (1.0 / (1.0 + *b));
        }
    }
    output
}
pub(crate) fn residual(x: &mut [f32], y: &[f32], scale: f32) {
    assert_eq!(x.len(), y.len());
    for (x, y) in x.iter_mut().zip(y) {
        *x += scale * y;
    }
}

// GGML's CPU Q8 vector path quantizes each 32-value activation block before
// the dot product. Preserve that arithmetic for the predictor and joint tail.
pub(crate) fn q8_activations(x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len() % 32, 0);
    let mut out = Vec::with_capacity(x.len());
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
        let scale = half_round(scale);
        out.extend(block.iter().map(|v| (v * inv).round_ties_even() * scale));
    }
    out
}
// IEEE round-to-nearest-even, matching GGML's F16 im2col and Metal half casts.
pub(crate) fn half_round(x: f32) -> f32 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = (bits >> 23) & 255;
    if exponent == 255 {
        return x;
    }
    let exp = exponent as i32 - 127;
    if exp > 15 {
        return half_to_float(sign | 0x7c00);
    }
    if exp < -25 {
        return half_to_float(sign);
    }
    let shift = if exp < -14 { (-exp - 1) as u32 } else { 13 };
    let significand = (bits & 0x7fffff) | 0x800000;
    let truncated = significand >> shift;
    let remainder = significand & ((1 << shift) - 1);
    let halfway = 1 << (shift - 1);
    let rounded =
        truncated + u32::from(remainder > halfway || (remainder == halfway && truncated & 1 != 0));
    let half = if exp < -14 {
        rounded as u16
    } else {
        (((exp + 15) as u32 * 1024) + rounded - 1024) as u16
    };
    half_to_float(sign | half)
}

// Round a complete activation buffer through native IEEE binary16 conversion.
// vImage uses the appropriate SIMD conversion on both macOS architectures.
pub(crate) fn half_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut half = vec![0_u16; x.len()];
    let floats = ImageBuffer {
        data: x.as_mut_ptr().cast(),
        height: 1,
        width: x.len(),
        row_bytes: std::mem::size_of_val(x),
    };
    let halves = ImageBuffer {
        data: half.as_mut_ptr().cast(),
        height: 1,
        width: half.len(),
        row_bytes: std::mem::size_of_val(half.as_slice()),
    };
    unsafe {
        assert_eq!(
            vImageConvert_PlanarFtoPlanar16F(&floats, &halves, 0),
            0,
            "Accelerate F16 conversion failed"
        );
        assert_eq!(
            vImageConvert_Planar16FtoPlanarF(&halves, &floats, 0),
            0,
            "Accelerate F32 conversion failed"
        );
    }
}

// Match ggml's Accelerate normalization, including F32 reduction and scaling.
pub(crate) fn normalize(row: &mut [f32]) {
    let mut sum = 0.0;
    let mut variance = 0.0;
    unsafe {
        vDSP_sve(row.as_ptr(), 1, &mut sum, row.len());
        let shift = -sum / row.len() as f32;
        vDSP_vsadd(row.as_ptr(), 1, &shift, row.as_mut_ptr(), 1, row.len());
        vDSP_measqv(row.as_ptr(), 1, &mut variance, row.len());
        let scale = 1.0 / (variance + 1e-5).sqrt();
        vDSP_vsmul(row.as_ptr(), 1, &scale, row.as_mut_ptr(), 1, row.len());
    }
}

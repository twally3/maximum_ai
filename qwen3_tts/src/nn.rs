//! Time-major float32 inference kernels using Metal and Accelerate.
use crate::{
    Result,
    checkpoint::{Weight, Weights},
    invalid,
};

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    pub(crate) fn vvsinf(out: *mut f32, input: *const f32, n: *const i32);
}
unsafe extern "C" {
    fn erff(value: f32) -> f32;
}

#[derive(Clone, Debug)]
pub struct Matrix {
    pub(crate) metal: bool,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    #[cfg(feature = "metal")]
    pub(crate) data: crate::metal::Data,
    #[cfg(not(feature = "metal"))]
    pub(crate) data: Vec<f32>,
}
// CPU storage is already a Vec. Metal builds wrap the same input in Data.
#[cfg_attr(not(feature = "metal"), allow(clippy::useless_conversion))]
impl Matrix {
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(invalid("matrix shape mismatch"));
        }
        Ok(Self {
            metal: false,
            rows,
            cols,
            data: data.into(),
        })
    }
    pub fn on_device(mut self, metal: bool) -> Self {
        self.metal = metal;
        self
    }
    pub fn into_values(self) -> Vec<f32> {
        #[cfg(feature = "metal")]
        {
            self.data.into_vec()
        }
        #[cfg(not(feature = "metal"))]
        {
            self.data
        }
    }
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::zeros_on(rows, cols, false)
    }
    pub(crate) fn zeros_on(rows: usize, cols: usize, metal: bool) -> Self {
        #[cfg(feature = "metal")]
        if metal {
            let count = rows.checked_mul(cols).expect("matrix shape overflow");
            let b = crate::metal::Buffer::allocate(count * 4).expect("Metal allocation failed");
            crate::metal::run(
                "fill_zero",
                &crate::metal::Params::ints(&[count]),
                &[&b],
                [count, 1, 1],
                [256, 1, 1],
            )
            .expect("Metal zero failed");
            return Self::device(rows, cols, b);
        }
        Self {
            metal,
            rows,
            cols,
            data: vec![0.; rows.checked_mul(cols).expect("matrix shape overflow")].into(),
        }
    }
    pub fn vector(data: Vec<f32>) -> Self {
        Self {
            metal: false,
            rows: 1,
            cols: data.len(),
            data: data.into(),
        }
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }
    pub fn push(&mut self, row: &[f32]) -> Result<()> {
        if row.len() != self.cols {
            return Err(invalid("row dimension mismatch"));
        }
        self.data.extend_from_slice(row);
        self.rows += 1;
        Ok(())
    }
    pub fn add(&mut self, other: &Self) -> Result<()> {
        if self.cols != other.cols || !(other.rows == self.rows || other.rows == 1) {
            return Err(invalid("residual shape mismatch"));
        }
        #[cfg(feature = "metal")]
        if self.metal {
            self.data = crate::metal::Data::device(crate::metal::binary(
                self.data.gpu()?,
                other.data.gpu()?,
                0,
            )?);
            return Ok(());
        }
        for (i, x) in self.data.iter_mut().enumerate() {
            *x += other.data[i % other.data.len()];
        }
        Ok(())
    }
    pub fn scale_channels(&mut self, weight: &[f32]) -> Result<()> {
        if self.cols != weight.len() {
            return Err(invalid("channel scale mismatch"));
        }
        #[cfg(feature = "metal")]
        if self.metal {
            let w = crate::metal::Buffer::floats(weight)?;
            self.data = crate::metal::Data::device(crate::metal::binary(self.data.gpu()?, &w, 1)?);
            return Ok(());
        }
        for (i, x) in self.data.iter_mut().enumerate() {
            *x *= weight[i % self.cols];
        }
        Ok(())
    }
    pub(crate) fn scale_weight(&mut self, weight: &Weight) -> Result<()> {
        if weight.shape.iter().product::<usize>() != self.cols {
            return Err(invalid("channel scale mismatch"));
        }
        #[cfg(feature = "metal")]
        if self.metal {
            let (w, d) = weight.gpu()?;
            let out = crate::metal::Buffer::allocate(self.data.len() * 4)?;
            crate::metal::run(
                "channel_scale",
                &crate::metal::Params::ints(&[self.data.len(), self.cols, d]),
                &[self.data.gpu()?, w, &out],
                [self.data.len(), 1, 1],
                [256, 1, 1],
            )?;
            self.data = crate::metal::Data::device(out);
            return Ok(());
        }
        self.scale_channels(weight.data())
    }
    pub fn slice_rows(&self, start: usize, end: usize) -> Self {
        assert!(start <= end && end <= self.rows);
        #[cfg(feature = "metal")]
        if self.metal {
            return Self::device(
                end - start,
                self.cols,
                self.data
                    .gpu()
                    .expect("Metal upload failed")
                    .view(start * self.cols * 4, (end - start) * self.cols * 4),
            );
        }
        Self {
            metal: false,
            rows: end - start,
            cols: self.cols,
            data: self.data[start * self.cols..end * self.cols]
                .to_vec()
                .into(),
        }
    }
    #[cfg(feature = "metal")]
    pub(crate) fn device(rows: usize, cols: usize, buffer: crate::metal::Buffer) -> Self {
        assert_eq!(rows * cols * 4, buffer.bytes);
        Self {
            metal: true,
            rows,
            cols,
            data: crate::metal::Data::device(buffer),
        }
    }
    pub(crate) fn multiply(&mut self, other: &Self) -> Result<()> {
        if (self.rows != other.rows && other.rows != 1) || self.cols != other.cols {
            return Err(invalid("elementwise shape mismatch"));
        }
        #[cfg(feature = "metal")]
        if self.metal {
            self.data = crate::metal::Data::device(crate::metal::binary(
                self.data.gpu()?,
                other.data.gpu()?,
                1,
            )?);
            return Ok(());
        }
        for (i, a) in self.data.iter_mut().enumerate() {
            *a *= other.data[i % other.data.len()];
        }
        Ok(())
    }
    pub fn append(&mut self, other: &Self) -> Result<()> {
        if self.cols != other.cols {
            return Err(invalid("append shape mismatch"));
        }
        if other.rows == 0 {
            return Ok(());
        }
        if self.rows == 0 {
            *self = other.clone();
            return Ok(());
        }
        #[cfg(feature = "metal")]
        if self.metal {
            let b = crate::metal::Buffer::allocate((self.rows + other.rows) * self.cols * 4)?;
            crate::metal::copy(self.data.gpu()?, &b.view(0, self.rows * self.cols * 4))?;
            crate::metal::copy(
                other.data.gpu()?,
                &b.view(self.rows * self.cols * 4, other.rows * self.cols * 4),
            )?;
            self.data = crate::metal::Data::device(b);
            self.rows += other.rows;
            return Ok(());
        }
        self.data.extend_from_slice(&other.data);
        self.rows += other.rows;
        Ok(())
    }
    pub(crate) fn slice_channels(&self, start: usize, end: usize) -> Result<Self> {
        if start > end || end > self.cols {
            return Err(invalid("channel slice mismatch"));
        }
        let cols = end - start;
        #[cfg(feature = "metal")]
        if self.metal {
            let b = crate::metal::Buffer::allocate(self.rows * cols * 4)?;
            crate::metal::run(
                "extract_channels",
                &crate::metal::Params::ints(&[self.rows, cols, self.cols, start]),
                &[self.data.gpu()?, &b],
                [self.rows * cols, 1, 1],
                [256, 1, 1],
            )?;
            return Ok(Self::device(self.rows, cols, b));
        }
        let data = (0..self.rows)
            .flat_map(|t| self.row(t)[start..end].iter().copied())
            .collect();
        Self::new(self.rows, cols, data)
    }
    pub(crate) fn pad_rows(&self, left: usize, right: usize, reflect: bool) -> Result<Self> {
        if self.rows == 0 || (reflect && (left >= self.rows || right >= self.rows)) {
            return Err(invalid("row padding mismatch"));
        }
        let rows = self.rows + left + right;
        #[cfg(feature = "metal")]
        if self.metal {
            let b = crate::metal::Buffer::allocate(rows * self.cols * 4)?;
            crate::metal::run(
                "pad_rows",
                &crate::metal::Params::ints(&[
                    rows,
                    self.cols,
                    self.rows,
                    left,
                    usize::from(reflect),
                ]),
                &[self.data.gpu()?, &b],
                [rows * self.cols, 1, 1],
                [256, 1, 1],
            )?;
            return Ok(Self::device(rows, self.cols, b));
        }
        let mut data = Vec::with_capacity(rows * self.cols);
        for t in 0..rows {
            let s = if t < left {
                if reflect { left - t } else { 0 }
            } else if t >= left + self.rows {
                if reflect {
                    2 * self.rows - 2 - (t - left)
                } else {
                    self.rows - 1
                }
            } else {
                t - left
            };
            data.extend_from_slice(self.row(s));
        }
        Self::new(rows, self.cols, data)
    }
}
pub(crate) fn concatenate_channels(parts: &[Matrix]) -> Result<Matrix> {
    let rows = parts.first().ok_or_else(|| invalid("empty features"))?.rows;
    if parts.iter().any(|p| p.rows != rows && p.rows != 1) {
        return Err(invalid("feature length mismatch"));
    }
    let cols = parts.iter().map(|p| p.cols).sum();
    #[cfg(feature = "metal")]
    if parts[0].metal {
        let b = crate::metal::Buffer::allocate(rows * cols * 4)?;
        let mut offset = 0;
        for part in parts {
            crate::metal::run(
                "insert_channels",
                &crate::metal::Params::ints(&[rows, part.cols, cols, offset, part.rows]),
                &[part.data.gpu()?, &b],
                [rows * part.cols, 1, 1],
                [256, 1, 1],
            )?;
            offset += part.cols;
        }
        return Ok(Matrix::device(rows, cols, b));
    }
    let mut data = Vec::with_capacity(rows * cols);
    for t in 0..rows {
        for p in parts {
            data.extend_from_slice(p.row(t % p.rows));
        }
    }
    Matrix::new(rows, cols, data)
}

pub fn linear(x: &Matrix, w: &Weight, bias: Option<&Weight>) -> Result<Matrix> {
    if w.shape.len() != 2 || w.shape[1] != x.cols {
        return Err(invalid(format!(
            "linear {:?} versus input {}",
            w.shape, x.cols
        )));
    }
    if bias.is_some_and(|b| b.shape.iter().product::<usize>() != w.shape[0]) {
        return Err(invalid("linear bias shape mismatch"));
    }
    #[cfg(feature = "metal")]
    if x.metal {
        let (weight, dtype) = w.gpu()?;
        let b = bias.map(Weight::gpu).transpose()?;
        let buffer =
            crate::metal::linear(x.data.gpu()?, weight, dtype, x.rows, w.shape[0], x.cols, b)?;
        return Ok(Matrix::device(x.rows, w.shape[0], buffer));
    }
    linear_raw(x, w.data(), w.shape[0], bias.map(Weight::data))
}
pub fn linear_raw(x: &Matrix, weight: &[f32], out: usize, bias: Option<&[f32]>) -> Result<Matrix> {
    if x.rows.checked_mul(x.cols) != Some(x.data.len())
        || out.checked_mul(x.cols) != Some(weight.len())
        || bias.is_some_and(|b| b.len() != out)
    {
        return Err(invalid("linear weight shape mismatch"));
    }
    #[cfg(feature = "metal")]
    if x.metal {
        let weight = crate::metal::Buffer::floats(weight)?;
        let b = bias.map(crate::metal::Buffer::floats).transpose()?;
        let buffer = crate::metal::linear(
            x.data.gpu()?,
            &weight,
            0,
            x.rows,
            out,
            x.cols,
            b.as_ref().map(|b| (b, 0)),
        )?;
        return Ok(Matrix::device(x.rows, out, buffer));
    }
    let mut y = Matrix::zeros(x.rows, out);
    if x.cols == 0 {
        return Err(invalid("Empty projection width"));
    }
    native::tensor::gemm_cpu(
        &x.data,
        weight,
        &mut y.data,
        x.rows,
        out,
        x.cols,
        true,
        x.cols,
        x.cols,
        out,
        0.,
    );
    if let Some(b) = bias {
        for row in y.data.chunks_mut(out) {
            for (v, b) in row.iter_mut().zip(b) {
                *v += b;
            }
        }
    }
    Ok(y)
}
pub fn project(weights: &Weights, prefix: &str, x: &Matrix) -> Result<Matrix> {
    linear(
        x,
        weights.get(&format!("{prefix}.weight"))?,
        weights.optional(&format!("{prefix}.bias")),
    )
}
pub fn embedding(weights: &Weights, name: &str, ids: &[usize]) -> Result<Matrix> {
    let weight = weights.get(name)?;
    if weight.shape.len() != 2 {
        return Err(invalid("embedding requires rank two"));
    }
    #[cfg(feature = "metal")]
    if weights.metal
        && ids.len() > 1
        && weight.shape[0].saturating_mul(weight.shape[1]) <= 8_388_608
    {
        use crate::metal::{Buffer, Params, run};
        if ids.iter().any(|&id| id >= weight.shape[0]) {
            return Err(invalid("embedding index exceeds vocabulary"));
        }
        let indices: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        let indices = Buffer::upload(unsafe {
            std::slice::from_raw_parts(indices.as_ptr().cast(), indices.len() * 4)
        })?;
        let (w, d) = weight.gpu()?;
        let cols = weight.shape[1];
        let output = Buffer::allocate(ids.len() * cols * 4)?;
        run(
            "gather_embedding",
            &Params::ints(&[ids.len(), cols, d]),
            &[w, &indices, &output],
            [ids.len() * cols, 1, 1],
            [256, 1, 1],
        )?;
        return Ok(Matrix::device(ids.len(), cols, output));
    }
    let mut data = Vec::with_capacity(ids.len() * weight.shape[1]);
    for &id in ids {
        data.extend_from_slice(&weight.row(id)?);
    }
    Ok(Matrix::new(ids.len(), weight.shape[1], data)?.on_device(weights.metal))
}
#[cfg(feature = "metal")]
pub(crate) fn embedding_device(
    weights: &Weights,
    name: &str,
    ids: &crate::metal::Buffer,
    slot: usize,
) -> Result<Matrix> {
    use crate::metal::{Buffer, Params, run};
    let w = weights.get(name)?;
    let (buffer, dtype) = w.gpu()?;
    let cols = w.shape[1];
    let out = Buffer::allocate(cols * 4)?;
    run(
        "gather_weight",
        &Params::ints(&[cols, slot, dtype, w.shape[0]]),
        &[buffer, ids, &out],
        [cols, 1, 1],
        [256, 1, 1],
    )?;
    Ok(Matrix::device(1, cols, out))
}
pub fn rms_norm(x: &Matrix, weight: &[f32], eps: f32) -> Result<Matrix> {
    if weight.len() != x.cols || x.cols == 0 {
        return Err(invalid("RMSNorm dimension mismatch"));
    }
    #[cfg(feature = "metal")]
    if x.metal {
        let w = crate::metal::Buffer::floats(weight)?;
        return Ok(Matrix::device(
            x.rows,
            x.cols,
            crate::metal::norm(x.data.gpu()?, &w, 0, None, x.cols, eps)?,
        ));
    }
    let mut y = x.clone();
    for row in y.data.chunks_mut(x.cols) {
        let scale = (row.iter().map(|v| v * v).sum::<f32>() / x.cols as f32 + eps)
            .sqrt()
            .recip();
        for (v, w) in row.iter_mut().zip(weight) {
            *v *= scale * w;
        }
    }
    Ok(y)
}
pub fn layer_norm(x: &Matrix, weight: &[f32], bias: &[f32], eps: f32) -> Result<Matrix> {
    if weight.len() != x.cols || bias.len() != x.cols || x.cols == 0 {
        return Err(invalid("LayerNorm dimension mismatch"));
    }
    #[cfg(feature = "metal")]
    if x.metal {
        let w = crate::metal::Buffer::floats(weight)?;
        let b = crate::metal::Buffer::floats(bias)?;
        return Ok(Matrix::device(
            x.rows,
            x.cols,
            crate::metal::norm(x.data.gpu()?, &w, 0, Some((&b, 0)), x.cols, eps)?,
        ));
    }
    let mut y = x.clone();
    for row in y.data.chunks_mut(x.cols) {
        let mean = row.iter().sum::<f32>() / x.cols as f32;
        let inv = (row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / x.cols as f32 + eps)
            .sqrt()
            .recip();
        for ((v, w), b) in row.iter_mut().zip(weight).zip(bias) {
            *v = (*v - mean) * inv * w + b;
        }
    }
    Ok(y)
}
pub fn silu(x: &mut Matrix) {
    if gpu_activation(x, 0) {
        return;
    }
    for v in &mut x.data {
        *v /= 1. + (-*v).exp();
    }
}
pub fn relu(x: &mut Matrix) {
    if gpu_activation(x, 2) {
        return;
    }
    for v in &mut x.data {
        *v = v.max(0.);
    }
}
pub fn gelu(x: &mut Matrix) {
    if gpu_activation(x, 1) {
        return;
    }
    for v in &mut x.data {
        *v *= 0.5 * (1. + unsafe { erff(*v * std::f32::consts::FRAC_1_SQRT_2) });
    }
}
pub fn activation(x: &mut Matrix, name: &str) -> Result<()> {
    match name {
        "silu" => silu(x),
        "gelu" => gelu(x),
        "relu" => relu(x),
        "elu" => {
            if gpu_activation(x, 3) {
                return Ok(());
            }
            for v in &mut x.data {
                if *v < 0. {
                    *v = v.exp_m1();
                }
            }
        }
        _ => return Err(invalid(format!("unsupported activation {name}"))),
    }
    Ok(())
}
#[cfg(not(feature = "metal"))]
pub(crate) fn gpu_activation(_: &mut Matrix, _: usize) -> bool {
    false
}
#[cfg(feature = "metal")]
pub(crate) fn gpu_activation(x: &mut Matrix, op: usize) -> bool {
    if !x.metal {
        return false;
    }
    x.data = crate::metal::Data::device(
        crate::metal::unary(x.data.gpu().expect("Metal upload failed"), op)
            .expect("Metal activation failed"),
    );
    true
}
pub(crate) fn norm_weight(
    x: &Matrix,
    w: &Weight,
    b: Option<&Weight>,
    eps: f32,
    cols: usize,
) -> Result<Matrix> {
    if cols == 0
        || !x.cols.is_multiple_of(cols)
        || w.shape.iter().product::<usize>() != cols
        || b.is_some_and(|b| b.shape.iter().product::<usize>() != cols)
    {
        return Err(invalid("normalization shape mismatch"));
    }
    #[cfg(feature = "metal")]
    if x.metal {
        let (w, d) = w.gpu()?;
        let b = b.map(Weight::gpu).transpose()?;
        return Ok(Matrix::device(
            x.rows,
            x.cols,
            crate::metal::norm(x.data.gpu()?, w, d, b, cols, eps)?,
        ));
    }
    let reshaped = Matrix {
        metal: false,
        rows: x.rows * x.cols / cols,
        cols,
        data: x.data.clone(),
    };
    let mut y = if let Some(b) = b {
        layer_norm(&reshaped, w.data(), b.data(), eps)?
    } else {
        rms_norm(&reshaped, w.data(), eps)?
    };
    y.rows = x.rows;
    y.cols = x.cols;
    Ok(y)
}
pub fn softmax(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for v in values.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in values {
        *v /= sum;
    }
}

/// Conv1d on [time, channels], with explicit padding and grouped kernels.
#[allow(clippy::too_many_arguments)]
pub fn conv(
    x: &Matrix,
    weight: &Weight,
    bias: Option<&Weight>,
    stride: usize,
    dilation: usize,
    groups: usize,
    left: usize,
    right: usize,
) -> Result<Matrix> {
    if weight.shape.len() != 3 || groups == 0 || stride == 0 || dilation == 0 {
        return Err(invalid("invalid convolution parameters"));
    }
    let (out, input, kernel) = (weight.shape[0], weight.shape[1], weight.shape[2]);
    if x.cols != input * groups || out % groups != 0 {
        return Err(invalid(format!(
            "conv shape {:?}, input {} groups {groups}",
            weight.shape, x.cols
        )));
    }
    let effective = (kernel - 1) * dilation + 1;
    let padded = x.rows + left + right;
    if padded < effective {
        return Err(invalid("convolution input too short"));
    }
    let rows = (padded - effective) / stride + 1;
    #[cfg(feature = "metal")]
    if x.metal {
        use crate::metal::{Buffer, Params, run};
        let (w, d) = weight.gpu()?;
        let b = bias.map(Weight::gpu).transpose()?;
        let mut p = Params::ints(&[
            rows,
            out,
            x.rows,
            x.cols,
            input,
            kernel,
            stride,
            dilation,
            left,
            groups,
            d,
            b.map_or(0, |(_, d)| d),
            usize::from(b.is_some()),
        ]);
        if groups == x.cols || input == 1 || out == 1 {
            let y = Buffer::allocate(rows * out * 4)?;
            run(
                "conv_direct",
                &p,
                &[x.data.gpu()?, w, b.map_or(w, |(b, _)| b), &y],
                [out, rows, 1],
                [out.min(32), 8, 1],
            )?;
            return Ok(Matrix::device(rows, out, y));
        }
        if groups == 1 && kernel == 1 && stride == 1 && left == 0 && right == 0 {
            return Ok(Matrix::device(
                rows,
                out,
                crate::metal::linear(x.data.gpu()?, w, d, rows, out, input, b)?,
            ));
        }
        let y = Buffer::allocate(rows * out * 4)?;
        let width = input * kernel;
        let group_out = out / groups;
        let block = (2 * 1024 * 1024 / width).clamp(32, 4096);
        let bytes = if d == 0 { 4 } else { 2 };
        for group in 0..groups {
            for start in (0..rows).step_by(block) {
                let count = (rows - start).min(block);
                let columns = Buffer::allocate(count * width * 4)?;
                p.u[13] = group as u32;
                p.u[14] = start as u32;
                p.u[15] = count as u32;
                run(
                    "im2col",
                    &p,
                    &[x.data.gpu()?, &columns],
                    [count * width, 1, 1],
                    [256, 1, 1],
                )?;
                let w = w.view(group * group_out * width * bytes, group_out * width * bytes);
                let bias = b.map(|(b, d)| {
                    (
                        b.view(
                            group * group_out * if d == 0 { 4 } else { 2 },
                            group_out * if d == 0 { 4 } else { 2 },
                        ),
                        d,
                    )
                });
                let values = crate::metal::linear(
                    &columns,
                    &w,
                    d,
                    count,
                    group_out,
                    width,
                    bias.as_ref().map(|(b, d)| (b, *d)),
                )?;
                run(
                    "conv_store",
                    &p,
                    &[&values, &y],
                    [count * group_out, 1, 1],
                    [256, 1, 1],
                )?;
            }
        }
        return Ok(Matrix::device(rows, out, y));
    }
    let w = weight.data();
    let b = bias.map(Weight::data);
    if b.is_some_and(|v| v.len() != out) {
        return Err(invalid("conv bias mismatch"));
    }
    let mut y = Matrix::zeros(rows, out);
    if groups == x.cols && input == 1 && out == x.cols {
        for t in 0..rows {
            for c in 0..out {
                let mut sum = b.map_or(0., |b| b[c]);
                for k in 0..kernel {
                    let index = (t * stride + k * dilation) as isize - left as isize;
                    if index >= 0 && (index as usize) < x.rows {
                        sum += x.data[index as usize * x.cols + c] * w[c * kernel + k];
                    }
                }
                y.data[t * out + c] = sum;
            }
        }
        return Ok(y);
    }
    let group_out = out / groups;
    let width = input * kernel;
    // Bound im2col scratch space for long waveform stages.
    for group in 0..groups {
        for start in (0..rows).step_by(256) {
            let end = (start + 256).min(rows);
            let mut columns = Matrix::zeros(end - start, width);
            for t in start..end {
                for c in 0..input {
                    for k in 0..kernel {
                        let index = (t * stride + k * dilation) as isize - left as isize;
                        if index >= 0 && (index as usize) < x.rows {
                            columns.data[(t - start) * width + c * kernel + k] =
                                x.data[index as usize * x.cols + group * input + c];
                        }
                    }
                }
            }
            let output = linear_raw(
                &columns,
                &w[group * group_out * width..(group + 1) * group_out * width],
                group_out,
                b.map(|b| &b[group * group_out..(group + 1) * group_out]),
            )?;
            for t in start..end {
                y.data[t * out + group * group_out..t * out + (group + 1) * group_out]
                    .copy_from_slice(output.row(t - start));
            }
        }
    }
    Ok(y)
}
pub fn causal_conv(
    weights: &Weights,
    prefix: &str,
    x: &Matrix,
    stride: usize,
    dilation: usize,
    groups: usize,
) -> Result<Matrix> {
    let w = weights.get(&format!("{prefix}.weight"))?;
    if w.shape.len() != 3 {
        return Err(invalid("causal convolution requires rank three"));
    }
    let kernel = (w.shape[2] - 1) * dilation + 1;
    let left = kernel
        .checked_sub(stride)
        .ok_or_else(|| invalid("conv stride exceeds kernel"))?;
    let right = (stride - x.rows % stride) % stride;
    conv(
        x,
        w,
        weights.optional(&format!("{prefix}.bias")),
        stride,
        dilation,
        groups,
        left,
        right,
    )
}
/// ConvTranspose1d; PyTorch weights are [input, output/groups, kernel].
pub fn transposed_conv(
    weights: &Weights,
    prefix: &str,
    x: &Matrix,
    stride: usize,
    groups: usize,
    left_trim: usize,
    right_trim: usize,
) -> Result<Matrix> {
    let w = weights.get(&format!("{prefix}.weight"))?;
    if w.shape.len() != 3
        || w.shape[0] != x.cols
        || groups == 0
        || !x.cols.is_multiple_of(groups)
        || stride == 0
        || x.rows == 0
    {
        return Err(invalid("transposed convolution shape mismatch"));
    }
    let kernel = w.shape[2];
    let out_per_group = w.shape[1];
    let out = out_per_group * groups;
    let full = (x.rows - 1) * stride + kernel;
    if left_trim + right_trim > full {
        return Err(invalid("transposed convolution trim overflow"));
    }
    let rows = full - left_trim - right_trim;
    #[cfg(feature = "metal")]
    if x.metal {
        use crate::metal::{Buffer, Params, run};
        let y = Matrix::zeros_on(rows, out, true);
        let packed = w.transpose_kernel(groups)?;
        let group_in = x.cols / groups;
        for group in 0..groups {
            let input = if groups == 1 {
                x.data.gpu()?.clone()
            } else {
                let b = Buffer::allocate(x.rows * group_in * 4)?;
                run(
                    "extract_channels",
                    &Params::ints(&[x.rows, group_in, x.cols, group * group_in]),
                    &[x.data.gpu()?, &b],
                    [x.rows * group_in, 1, 1],
                    [256, 1, 1],
                )?;
                b
            };
            for tap in 0..kernel {
                let w = packed.view(
                    (group * kernel + tap) * out_per_group * group_in * 4,
                    out_per_group * group_in * 4,
                );
                let values =
                    crate::metal::linear(&input, &w, 0, x.rows, out_per_group, group_in, None)?;
                run(
                    "transpose_store",
                    &Params::ints(&[
                        x.rows,
                        out_per_group,
                        rows,
                        out,
                        stride,
                        tap,
                        left_trim,
                        group * out_per_group,
                    ]),
                    &[&values, y.data.gpu()?],
                    [x.rows * out_per_group, 1, 1],
                    [256, 1, 1],
                )?;
            }
        }
        if let Some(b) = weights.optional(&format!("{prefix}.bias")) {
            let (b, d) = b.gpu()?;
            run(
                "bias_add",
                &Params::ints(&[rows * out, out, d]),
                &[y.data.gpu()?, b],
                [rows * out, 1, 1],
                [256, 1, 1],
            )?;
        }
        return Ok(y);
    }
    let mut y = Matrix::zeros(rows, out);
    let weight = w.data();
    let group_in = x.cols / groups;
    let mut packed = vec![0.; out_per_group * group_in];
    for group in 0..groups {
        let mut input = Matrix::zeros(x.rows, group_in);
        for t in 0..x.rows {
            input.data[t * group_in..(t + 1) * group_in]
                .copy_from_slice(&x.row(t)[group * group_in..(group + 1) * group_in]);
        }
        for k in 0..kernel {
            for o in 0..out_per_group {
                for i in 0..group_in {
                    packed[o * group_in + i] =
                        weight[((group * group_in + i) * out_per_group + o) * kernel + k];
                }
            }
            let values = linear_raw(&input, &packed, out_per_group, None)?;
            for t in 0..x.rows {
                let pos = (t * stride + k) as isize - left_trim as isize;
                if pos >= 0 && (pos as usize) < rows {
                    for o in 0..out_per_group {
                        y.data[pos as usize * out + group * out_per_group + o] +=
                            values.data[t * out_per_group + o];
                    }
                }
            }
        }
    }
    if let Some(b) = weights.optional(&format!("{prefix}.bias")) {
        if b.data().len() != out {
            return Err(invalid("transposed conv bias mismatch"));
        }
        for row in y.data.chunks_mut(out) {
            for (v, b) in row.iter_mut().zip(b.data()) {
                *v += b;
            }
        }
    }
    Ok(y)
}

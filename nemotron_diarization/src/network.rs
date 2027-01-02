//! FP32 Sortformer for the pinned Transformers checkpoint.
#[cfg(feature = "metal")]
mod gpu;
use crate::{Frame, MELS, Result, STACK};
use native::{
    checkpoint::{Weight, Weights},
    invalid,
    runtime::ComputeConfig,
    tensor::{self, Tensor},
};

pub const WIDTH: usize = 512;
const HEADS: usize = 8;
const DIM: usize = WIDTH / HEADS;
const HIDDEN: usize = 192;
const FF: usize = 2048;

fn weight(w: &Weights, name: &str, shape: &[usize]) -> Result<Weight> {
    let a = w.checked(name, shape)?;
    a.as_f32_slice()
        .ok_or_else(|| invalid(format!("expected FP32 {name}")))?;
    Ok(a)
}

struct Norm {
    scale: Vec<f32>,
    bias: Vec<f32>,
}
impl Norm {
    fn load(w: &Weights, name: &str) -> Result<Self> {
        Ok(Self {
            scale: w.checked(&format!("{name}.weight"), &[WIDTH])?.values(),
            bias: w.checked(&format!("{name}.bias"), &[WIDTH])?.values(),
        })
    }
    fn apply(&self, x: &mut Tensor) {
        for row in x.data.as_chunks_mut::<WIDTH>().0 {
            tensor::normalize_row(row);
            for i in 0..WIDTH {
                row[i] = row[i] * self.scale[i] + self.bias[i];
            }
        }
    }
}

struct Linear {
    matrix: Weight,
    bias: Vec<f32>,
}
impl Linear {
    fn load(w: &Weights, name: &str, input: usize, output: usize) -> Result<Self> {
        Ok(Self {
            matrix: weight(w, &format!("{name}.weight"), &[output, input])?,
            bias: w.checked(&format!("{name}.bias"), &[output])?.values(),
        })
    }
    fn apply(&self, c: ComputeConfig, x: &Tensor) -> Tensor {
        let mut y = project(c, x, &self.matrix);
        for row in y.data.chunks_exact_mut(y.cols) {
            for (v, b) in row.iter_mut().zip(&self.bias) {
                *v += b;
            }
        }
        y
    }
}

fn project(c: ComputeConfig, x: &Tensor, matrix: &Weight) -> Tensor {
    let n = matrix.len() / x.cols;
    let mut y = Tensor::zeros(x.rows, n);
    tensor::gemm(
        c,
        &x.data,
        matrix.as_f32_slice().unwrap(),
        &mut y.data,
        x.rows,
        n,
        x.cols,
        true,
        x.cols,
        x.cols,
        n,
        0.,
    );
    y
}

// The position counter restarts at the beginning of each cache + FIFO + input window.
fn rotary_table(rows: usize) -> Vec<[[f32; 2]; DIM / 2]> {
    let freq: [f32; DIM / 2] =
        std::array::from_fn(|i| 10000f32.powf(2. * i as f32 / DIM as f32).recip());
    (0..rows)
        .map(|t| freq.map(|f| Into::<[f32; 2]>::into((t as f32 * f).sin_cos())))
        .collect()
}

fn rotate(x: &mut Tensor, table: &[[[f32; 2]; DIM / 2]]) {
    for (row, angles) in x.data.as_chunks_mut::<WIDTH>().0.iter_mut().zip(table) {
        for head in row.as_chunks_mut::<DIM>().0 {
            let (left, right) = head.split_at_mut(DIM / 2);
            for i in 0..DIM / 2 {
                let [s, c] = angles[i];
                (left[i], right[i]) = (left[i] * c - right[i] * s, right[i] * c + left[i] * s);
            }
        }
    }
}

fn attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Tensor {
    let n = q.rows;
    let mut out = Tensor::zeros(n, WIDTH);
    let mut scores = vec![0.; n * n];
    let mut scratch = vec![0.; n];
    for h in (0..WIDTH).step_by(DIM) {
        tensor::gemm_cpu(
            &q.data[h..],
            &k.data[h..],
            &mut scores,
            n,
            n,
            DIM,
            true,
            WIDTH,
            WIDTH,
            n,
            0.,
        );
        for row in scores.chunks_exact_mut(n) {
            tensor::softmax_row(row, &mut scratch, n, 1. / 8.);
        }
        tensor::gemm_cpu(
            &scores,
            &v.data[h..],
            &mut out.data[h..],
            n,
            DIM,
            n,
            false,
            n,
            WIDTH,
            WIDTH,
            0.,
        );
    }
    out
}

struct Layer {
    norm1: Norm,
    q: Weight,
    k: Weight,
    v: Weight,
    out: Linear,
    norm2: Norm,
    up: Linear,
    down: Linear,
}

impl Layer {
    fn load(w: &Weights, i: usize) -> Result<Self> {
        let name = |suffix: &str| format!("model.audio_tower.layers.{i}.{suffix}");
        let projection = |which: &str| {
            weight(
                w,
                &name(&format!("self_attn.{which}_proj.weight")),
                &[WIDTH, WIDTH],
            )
        };
        Ok(Self {
            norm1: Norm::load(w, &name("layer_norm1"))?,
            q: projection("q")?,
            k: projection("k")?,
            v: projection("v")?,
            out: Linear::load(w, &name("self_attn.o_proj"), WIDTH, WIDTH)?,
            norm2: Norm::load(w, &name("layer_norm2"))?,
            up: Linear::load(w, &name("mlp.fc1"), WIDTH, FF)?,
            down: Linear::load(w, &name("mlp.fc2"), FF, WIDTH)?,
        })
    }
    fn apply(&self, c: ComputeConfig, x: &mut Tensor, table: &[[[f32; 2]; DIM / 2]]) {
        let mut norm = x.clone();
        self.norm1.apply(&mut norm);
        let mut q = project(c, &norm, &self.q);
        let mut k = project(c, &norm, &self.k);
        let v = project(c, &norm, &self.v);
        rotate(&mut q, table);
        rotate(&mut k, table);
        let a = attention(&q, &k, &v);
        x.add(&self.out.apply(c, &a), false);
        norm.data.copy_from_slice(&x.data);
        self.norm2.apply(&mut norm);
        let mut hidden = self.up.apply(c, &norm);
        gelu(&mut hidden.data);
        x.add(&self.down.apply(c, &hidden), false);
    }
}

// Vectorize the same erf approximation as the Metal kernel. Keep the
// exponential scratch small enough to stay in cache for long windows.
fn gelu(x: &mut [f32]) {
    let mut input = [0.; 1024];
    let mut exp = [0.; 1024];
    for chunk in x.chunks_mut(1024) {
        let n = chunk.len();
        for (a, &v) in input.iter_mut().zip(chunk.iter()) {
            *a = -0.5 * v * v;
        }
        tensor::exp_to(&input[..n], &mut exp[..n]);
        for (v, e) in chunk.iter_mut().zip(&exp[..n]) {
            let a = v.abs() * std::f32::consts::FRAC_1_SQRT_2;
            let t = 1. / (1. + 0.3275911 * a);
            let p = ((((1.0614054 * t - 1.4531521) * t + 1.4214138) * t - 0.28449672) * t
                + 0.2548296)
                * t;
            *v *= 0.5 * (1. + (1. - p * e).copysign(*v));
        }
    }
}

#[test]
fn gelu_matches_erf() {
    unsafe extern "C" {
        fn erff(x: f32) -> f32;
    }
    let mut values: Vec<_> = (-10000..=10000).map(|i| i as f32 / 1000.).collect();
    let original = values.clone();
    gelu(&mut values);
    for (x, y) in original.into_iter().zip(values) {
        let expected = x * 0.5 * (1. + unsafe { erff(x * std::f32::consts::FRAC_1_SQRT_2) });
        assert!((expected - y).abs() < 1e-6, "{x}: {expected} vs {y}");
    }
}

pub struct Network {
    c: ComputeConfig,
    embed: Weight,
    input: Norm,
    layers: Vec<Layer>,
    #[cfg(feature = "metal")]
    gpu: Option<gpu::Encoder>,
    output: Norm,
    projection: Linear,
    conv: Linear,
    dense: Linear,
    classifier: Linear,
    pub silence: Vec<f32>,
}
impl Network {
    pub fn load(w: &Weights, c: ComputeConfig) -> Result<Self> {
        let layers = (0..31)
            .map(|i| Layer::load(w, i))
            .collect::<Result<Vec<_>>>()?;
        #[cfg(feature = "metal")]
        let gpu = if c.metal_enabled() {
            gpu::Encoder::new(&layers)
        } else {
            None
        };
        #[cfg(feature = "metal")]
        if c.backend == native::runtime::Backend::Metal && gpu.is_none() {
            return Err(invalid("Metal encoder initialization failed"));
        }
        Ok(Self {
            #[cfg(feature = "metal")]
            gpu,
            c,
            embed: weight(
                w,
                "model.audio_tower.embedder.projection.weight",
                &[WIDTH, MELS * STACK],
            )?,
            input: Norm::load(w, "model.audio_tower.input_layer_norm")?,
            layers,
            output: Norm::load(w, "model.audio_tower.layer_norm")?,
            projection: Linear::load(w, "model.proj", WIDTH, HIDDEN)?,
            conv: Linear {
                matrix: weight(
                    w,
                    "model.upsampler.conv.weight",
                    &[HIDDEN * STACK, HIDDEN, 3],
                )?,
                bias: w
                    .checked("model.upsampler.conv.bias", &[HIDDEN * STACK])?
                    .values(),
            },
            dense: Linear::load(w, "classifier.dense", HIDDEN, HIDDEN)?,
            classifier: Linear::load(w, "classifier.out_proj", HIDDEN, 8)?,
            silence: w.checked("silence_embeds", &[WIDTH])?.values(),
        })
    }
    pub fn embed(&self, mut mel: Vec<f32>) -> Tensor {
        let cols = MELS * STACK;
        let rows = mel.len().div_ceil(cols);
        mel.resize(rows * cols, 0.);
        project(
            self.c,
            &Tensor {
                rows,
                cols,
                data: mel,
            },
            &self.embed,
        )
    }

    // Cached positions participate in attention. Only score them on steps that
    // move frames to the speaker cache, preserving the convolution's halo.
    pub fn predict(&self, mut x: Tensor, first: usize, end: usize) -> Result<Vec<Frame>> {
        self.input.apply(&mut x);
        let table = rotary_table(x.rows);
        #[cfg(feature = "metal")]
        let encoded = self
            .gpu
            .as_ref()
            .is_some_and(|gpu| gpu.encode(&mut x, &table));
        #[cfg(not(feature = "metal"))]
        let encoded = false;
        if !encoded {
            if self.c.backend == native::runtime::Backend::Metal {
                return Err(invalid("Metal encoder execution failed"));
            }
            for layer in &self.layers {
                layer.apply(ComputeConfig::CPU, &mut x, &table);
            }
        }
        let offset = first.saturating_sub(1);
        let mut halo = x.slice(offset, (end + 1).min(x.rows));
        self.output.apply(&mut halo);
        let proj = self.projection.apply(self.c, &halo);
        let windows = conv_windows(&proj, first - offset, end - offset);
        let mut up = self.conv.apply(self.c, &windows);
        up.rows *= STACK;
        up.cols = HIDDEN;
        for v in &mut up.data {
            *v = v.max(0.);
        }
        let mut dense = self.dense.apply(self.c, &up);
        for v in &mut dense.data {
            *v = v.max(0.);
        }
        let logits = self.classifier.apply(self.c, &dense);
        if !logits.finite() {
            return Err(invalid("non-finite speaker logits"));
        }
        Ok(logits.data.as_chunks::<8>().0.to_vec())
    }
}

// PyTorch Conv1d weights are [out, in, kernel]. Flatten each input in that order.
fn conv_windows(x: &Tensor, first: usize, end: usize) -> Tensor {
    let mut windows = Tensor::zeros(end - first, x.cols * 3);
    for t in first..end {
        let row = windows.row_mut(t - first);
        for i in 0..x.cols {
            if t > 0 {
                row[i * 3] = x.row(t - 1)[i];
            }
            row[i * 3 + 1] = x.row(t)[i];
            if t + 1 < x.rows {
                row[i * 3 + 2] = x.row(t + 1)[i];
            }
        }
    }
    windows
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn convolution_halo_and_padding() {
        let x = Tensor::from_vec(3, 2, vec![1., 2., 3., 4., 5., 6.]).unwrap();
        assert_eq!(conv_windows(&x, 1, 2).data, [1., 3., 5., 2., 4., 6.]);
        assert_eq!(conv_windows(&x, 0, 3).row(0), [0., 1., 3., 0., 2., 4.]);
        assert_eq!(conv_windows(&x, 2, 3).data, [3., 5., 0., 4., 6., 0.]);
    }

    #[test]
    fn bidirectional_attention_and_rope() {
        let mut x = Tensor::zeros(2, WIDTH);
        x.row_mut(1)[0] = 1.;
        rotate(&mut x, &rotary_table(2));
        assert_eq!(x.row(1)[0], 1f32.cos());
        assert_eq!(x.row(1)[32], 1f32.sin());
        let zeros = Tensor::zeros(2, WIDTH);
        let y = attention(&zeros, &zeros, &x);
        assert_eq!(y.row(0), y.row(1));
        assert_eq!(y.row(0)[0], x.row(1)[0] * 0.5);
    }
}

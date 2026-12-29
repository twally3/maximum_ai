use crate::{
    Result,
    features::Features,
    gguf::{Gguf, Value},
    invalid, math,
};
use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
#[cfg(feature = "metal")]
mod gpu;

#[derive(Debug, Clone)]
pub struct Token {
    pub id: usize,
    pub piece: String,
    /// Nearest encoder frame on the recording timeline. Word times retain sub-frame window offsets.
    pub start_frame: usize,
    pub duration_frames: usize,
}
#[derive(Debug, Clone)]
pub struct Word {
    pub text: String,
    pub start_ms: u32,
    pub end_ms: u32,
}
#[derive(Debug, Clone, Default)]
pub struct Timings {
    pub features: Duration,
    pub encoder: Duration,
    pub decoder: Duration,
}
#[derive(Debug, Clone, Default)]
pub struct Transcript {
    pub text: String,
    pub words: Vec<Word>,
    pub tokens: Vec<Token>,
    pub timings: Timings,
}

struct Linear {
    input: usize,
    output: usize,
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    quantized: bool,
    packed: Option<crate::quant::Matrix>,
}
impl Linear {
    fn load(g: &mut Gguf, name: &str, input: usize, output: usize) -> Result<Self> {
        let w = g.take(&format!("{name}.weight"))?;
        if w.dims != [input, output]
            && w.dims != [1, input, output]
            && w.dims != [1, 1, input, output]
        {
            return Err(invalid(format!(
                "{name}: expected weight [{input}, {output}], got {:?}",
                w.dims
            )));
        }
        let bias = if g.tensors.contains_key(&format!("{name}.bias")) {
            let b = g.take(&format!("{name}.bias"))?;
            if b.data.len() != output {
                return Err(invalid(format!("{name}: invalid bias")));
            }
            Some(b.data)
        } else {
            None
        };
        Ok(Self {
            input,
            output,
            quantized: w.kind == 8,
            packed: w.q8.map(crate::quant::Matrix::new),
            weight: w.data,
            bias,
        })
    }
    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut y = if x.len() == self.input
            && let Some(packed) = &self.packed
        {
            packed.forward(x, self.output)
        } else {
            let quantized;
            let x = if self.quantized && x.len() / self.input < 32 {
                quantized = math::q8_activations(x);
                &quantized
            } else {
                x
            };
            math::linear(x, &self.weight, self.input, self.output)
        };
        if let Some(b) = &self.bias {
            for row in y.chunks_exact_mut(self.output) {
                for (v, b) in row.iter_mut().zip(b) {
                    *v += b;
                }
            }
        }
        y
    }
}
struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}
impl Norm {
    fn load(g: &mut Gguf, name: &str, d: usize) -> Result<Self> {
        let w = g.take(&format!("{name}.weight"))?;
        let b = g.take(&format!("{name}.bias"))?;
        if w.data.len() != d || b.data.len() != d {
            return Err(invalid(format!("{name}: invalid normalization shape")));
        }
        Ok(Self {
            w: w.data,
            b: b.data,
        })
    }
    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut y = x.to_vec();
        self.inplace(&mut y);
        y
    }
    fn inplace(&self, x: &mut [f32]) {
        let d = self.w.len();
        for row in x.chunks_exact_mut(d) {
            math::normalize(row);
            for (i, v) in row.iter_mut().enumerate() {
                *v = *v * self.w[i] + self.b[i];
            }
        }
    }
}
struct FeedForward {
    norm: Norm,
    first: Linear,
    second: Linear,
}
impl FeedForward {
    fn load(g: &mut Gguf, p: &str, number: usize, d: usize, ff: usize) -> Result<Self> {
        Ok(Self {
            norm: Norm::load(g, &format!("{p}.norm_feed_forward{number}"), d)?,
            first: Linear::load(g, &format!("{p}.feed_forward{number}.linear1"), d, ff)?,
            second: Linear::load(g, &format!("{p}.feed_forward{number}.linear2"), ff, d)?,
        })
    }
    fn forward(&self, x: &mut [f32]) {
        let mut y = self.first.forward(&self.norm.forward(x));
        math::silu(&mut y);
        math::residual(x, &self.second.forward(&y), 0.5);
    }
}
struct Conv2d {
    w: Vec<f32>,
    b: Vec<f32>,
    kernel: usize,
    input: usize,
    output: usize,
    depthwise: bool,
    stride: usize,
    half_input: bool,
}
impl Conv2d {
    fn load(
        g: &mut Gguf,
        p: &str,
        input: usize,
        output: usize,
        kernel: usize,
        stride: usize,
        depthwise: bool,
    ) -> Result<Self> {
        let w = g.take(&format!("{p}.weight"))?;
        let b = g.take(&format!("{p}.bias"))?;
        let stored_in = if depthwise { 1 } else { input };
        if w.dims != [kernel, kernel, stored_in, output] || b.data.len() != output {
            return Err(invalid(format!("{p}: invalid convolution shape")));
        }
        Ok(Self {
            half_input: w.kind != 30,
            w: w.data,
            b: b.data,
            kernel,
            input,
            output,
            depthwise,
            stride,
        })
    }
    // Activations use [time, frequency, channel], with channel contiguous.
    fn forward(&self, x: &[f32], t: usize, f: usize) -> (Vec<f32>, usize, usize) {
        let mut rounded;
        let x = if self.half_input {
            rounded = x.to_vec();
            math::half_inplace(&mut rounded);
            &rounded
        } else {
            x
        };
        let ot = t.div_ceil(self.stride);
        let of = f.div_ceil(self.stride);
        let pad = self.kernel / 2;
        let mut y;
        if self.depthwise {
            y = vec![0.0; ot * of * self.output];
            for a in 0..ot {
                for b in 0..of {
                    let dst = &mut y[(a * of + b) * self.output..(a * of + b + 1) * self.output];
                    for kt in 0..self.kernel {
                        for kf in 0..self.kernel {
                            let it = (a * self.stride + kt) as isize - pad as isize;
                            let iff = (b * self.stride + kf) as isize - pad as isize;
                            if it < 0 || it >= t as isize || iff < 0 || iff >= f as isize {
                                continue;
                            }
                            let src = &x[(it as usize * f + iff as usize) * self.input..];
                            for c in 0..self.output {
                                dst[c] +=
                                    src[c] * self.w[(c * self.kernel + kt) * self.kernel + kf];
                            }
                        }
                    }
                }
            }
            for row in y.chunks_exact_mut(self.output) {
                for (v, b) in row.iter_mut().zip(&self.b) {
                    *v += b;
                }
            }
        } else if self.kernel == 1 {
            y = math::linear(x, &self.w, self.input, self.output);
            for row in y.chunks_exact_mut(self.output) {
                for (v, b) in row.iter_mut().zip(&self.b) {
                    *v += b;
                }
            }
        } else {
            let k = self.kernel * self.kernel * self.input;
            let mut columns = vec![0.0; ot * of * k];
            for a in 0..ot {
                for b in 0..of {
                    for c in 0..self.input {
                        for kt in 0..self.kernel {
                            for kf in 0..self.kernel {
                                let it = (a * self.stride + kt) as isize - pad as isize;
                                let iff = (b * self.stride + kf) as isize - pad as isize;
                                if it >= 0 && it < t as isize && iff >= 0 && iff < f as isize {
                                    columns[(a * of + b) * k
                                        + (c * self.kernel + kt) * self.kernel
                                        + kf] =
                                        x[(it as usize * f + iff as usize) * self.input + c];
                                }
                            }
                        }
                    }
                }
            }
            y = math::linear(&columns, &self.w, k, self.output);
            for row in y.chunks_exact_mut(self.output) {
                for (v, b) in row.iter_mut().zip(&self.b) {
                    *v += b;
                }
            }
        }
        (y, ot, of)
    }
}
struct Subsampling {
    conv: Vec<Conv2d>,
    projection: Linear,
    channels: usize,
    mels: usize,
}
impl Subsampling {
    fn load(g: &mut Gguf, d: usize, channels: usize, mels: usize) -> Result<Self> {
        let p = "encoder.pre_encode";
        Ok(Self {
            channels,
            mels,
            conv: vec![
                Conv2d::load(g, &format!("{p}.conv.0"), 1, channels, 3, 2, false)?,
                Conv2d::load(g, &format!("{p}.conv.2"), channels, channels, 3, 2, true)?,
                Conv2d::load(g, &format!("{p}.conv.3"), channels, channels, 1, 1, false)?,
                Conv2d::load(g, &format!("{p}.conv.5"), channels, channels, 3, 2, true)?,
                Conv2d::load(g, &format!("{p}.conv.6"), channels, channels, 1, 1, false)?,
            ],
            projection: Linear::load(g, &format!("{p}.out"), channels * mels.div_ceil(8), d)?,
        })
    }
    fn forward(&self, features: Vec<f32>) -> Vec<f32> {
        let mut t = features.len() / self.mels;
        let mut f = self.mels;
        let mut x = features;
        for (i, conv) in self.conv.iter().enumerate() {
            (x, t, f) = conv.forward(&x, t, f);
            if i == 0 || i == 2 || i == 4 {
                for v in &mut x {
                    *v = v.max(0.0);
                }
            }
        }
        let mut flat = vec![0.0; x.len()];
        for a in 0..t {
            for c in 0..self.channels {
                for b in 0..f {
                    flat[(a * self.channels + c) * f + b] = x[(a * f + b) * self.channels + c];
                }
            }
        }
        self.projection.forward(&flat)
    }
}
struct Attention {
    norm: Norm,
    qkv: Linear,
    pos: Linear,
    out: Linear,
    u: Vec<f32>,
    v: Vec<f32>,
    heads: usize,
    left: i64,
    right: i64,
}
impl Attention {
    fn load(g: &mut Gguf, p: &str, d: usize, heads: usize) -> Result<Self> {
        let a = format!("{p}.self_attn");
        let mut w = Vec::with_capacity(3 * d * d);
        let mut bias = Vec::new();
        let mut quantized = true;
        for label in ["q", "k", "v"] {
            let lin = Linear::load(g, &format!("{a}.linear_{label}"), d, d)?;
            quantized &= lin.quantized;
            w.extend(lin.weight);
            if let Some(b) = lin.bias {
                bias.extend(b);
            }
        }
        if !bias.is_empty() && bias.len() != 3 * d {
            return Err(invalid("inconsistent attention biases"));
        }
        let u = g.take(&format!("{a}.pos_bias_u"))?;
        let v = g.take(&format!("{a}.pos_bias_v"))?;
        if u.data.len() != d || v.data.len() != d {
            return Err(invalid("invalid relative attention bias"));
        }
        let signed = |name: &str| -> Result<i64> {
            match g.get(name)? {
                Value::Integer(n) => Ok(*n),
                _ => Err(invalid("invalid attention context")),
            }
        };
        let left = signed("asr.encoder.offline_left_ctx")?;
        let right = signed("asr.encoder.offline_right_ctx")?;
        Ok(Self {
            norm: Norm::load(g, &format!("{p}.norm_self_att"), d)?,
            qkv: Linear {
                packed: None,
                quantized,
                input: d,
                output: 3 * d,
                weight: w,
                bias: if bias.is_empty() { None } else { Some(bias) },
            },
            pos: Linear::load(g, &format!("{a}.linear_pos"), d, d)?,
            out: Linear::load(g, &format!("{a}.linear_out"), d, d)?,
            u: u.data,
            v: v.data,
            heads,
            left,
            right,
        })
    }
    fn forward(&self, x: &mut [f32], pe: &[f32], projected: Option<&[f32]>) {
        let d = self.qkv.input;
        let t = x.len() / d;
        let k = d / self.heads;
        let plen = 2 * t - 1;
        let qkv = self.qkv.forward(&self.norm.forward(x));
        let computed;
        let pos = if let Some(projected) = projected {
            projected
        } else {
            computed = self.pos.forward(pe);
            &computed
        };
        let mut qu = vec![0.0; t * d];
        let mut qv = vec![0.0; t * d];
        for a in 0..t {
            for c in 0..d {
                qu[a * d + c] = qkv[a * 3 * d + c] + self.u[c];
                qv[a * d + c] = qkv[a * 3 * d + c] + self.v[c];
            }
        }
        let mut context = vec![0.0; t * d];
        let scale = 1.0 / (k as f32).sqrt();
        // One head at a time bounds workspace to O(T²), independent of head count.
        let mut scores = vec![0.0; t * t];
        let mut relative = vec![0.0; t * plen];
        for h in 0..self.heads {
            let offset = h * k;
            math::scores(
                &qu[offset..],
                &qkv[d + offset..],
                t,
                t,
                k,
                (d, 3 * d),
                &mut scores,
            );
            math::scores(
                &qv[offset..],
                &pos[offset..],
                t,
                plen,
                k,
                (d, d),
                &mut relative,
            );
            for a in 0..t {
                let row = &mut scores[a * t..(a + 1) * t];
                let mut max = f32::NEG_INFINITY;
                for (b, v) in row.iter_mut().enumerate() {
                    *v = (*v + relative[a * plen + t - 1 - a + b]) * scale;
                    if (self.left >= 0 && b as i64 + self.left < a as i64)
                        || (self.right >= 0 && b as i64 > a as i64 + self.right)
                    {
                        *v = f32::NEG_INFINITY;
                    }
                    max = max.max(*v);
                }
                for v in row.iter_mut() {
                    *v -= max;
                }
                math::exp_inplace(row);
                let inv_sum = (1.0 / row.iter().map(|v| *v as f64).sum::<f64>()) as f32;
                for v in row {
                    *v *= inv_sum;
                }
            }
            math::attention_values(
                &scores,
                &qkv[2 * d + offset..],
                t,
                k,
                3 * d,
                d,
                &mut context[offset..],
            );
        }
        math::residual(x, &self.out.forward(&context), 1.0);
    }
}
struct Convolution {
    norm: Norm,
    first: Linear,
    second: Linear,
    dw: Vec<f32>,
    dw_bias: Option<Vec<f32>>,
    bn_scale: Vec<f32>,
    bn_bias: Vec<f32>,
    kernel: usize,
    half_input: bool,
}
impl Convolution {
    fn load(g: &mut Gguf, p: &str, d: usize, kernel: usize) -> Result<Self> {
        let c = format!("{p}.conv");
        let dw = g.take(&format!("{c}.depthwise_conv.weight"))?;
        if dw.dims != [kernel, 1, d] {
            return Err(invalid("invalid depthwise convolution shape"));
        }
        let dw_bias = if g.tensors.contains_key(&format!("{c}.depthwise_conv.bias")) {
            Some(g.take(&format!("{c}.depthwise_conv.bias"))?.data)
        } else {
            None
        };
        if dw_bias.as_ref().is_some_and(|b| b.len() != d) {
            return Err(invalid("invalid depthwise bias"));
        }
        let bn = Norm::load(g, &format!("{c}.batch_norm"), d)?;
        let mean = g.take(&format!("{c}.batch_norm.running_mean"))?.data;
        let var = g.take(&format!("{c}.batch_norm.running_var"))?.data;
        if mean.len() != d || var.len() != d {
            return Err(invalid("invalid batch normalization statistics"));
        }
        let bn_scale: Vec<_> = (0..d).map(|i| bn.w[i] / (var[i] + 1e-5).sqrt()).collect();
        let bn_bias = (0..d).map(|i| bn.b[i] - mean[i] * bn_scale[i]).collect();
        Ok(Self {
            norm: Norm::load(g, &format!("{p}.norm_conv"), d)?,
            first: Linear::load(g, &format!("{c}.pointwise_conv1"), d, 2 * d)?,
            second: Linear::load(g, &format!("{c}.pointwise_conv2"), d, d)?,
            half_input: dw.kind != 30,
            dw: dw.data,
            dw_bias,
            bn_scale,
            bn_bias,
            kernel,
        })
    }
    fn forward(&self, x: &mut [f32]) {
        let d = self.first.input;
        let t = x.len() / d;
        let gate = self.first.forward(&self.norm.forward(x));
        let mut glu = math::glu(&gate, d);
        if self.half_input {
            math::half_inplace(&mut glu);
        }
        let mut out = vec![0.0; t * d];
        for a in 0..t {
            let row = &mut out[a * d..(a + 1) * d];
            for j in 0..self.kernel {
                let it = (a + j) as isize - (self.kernel / 2) as isize;
                if it < 0 || it >= t as isize {
                    continue;
                }
                for c in 0..d {
                    row[c] += glu[it as usize * d + c] * self.dw[c * self.kernel + j];
                }
            }
            for (c, value) in row.iter_mut().enumerate() {
                *value += self.dw_bias.as_ref().map_or(0.0, |b| b[c]);
                *value = *value * self.bn_scale[c] + self.bn_bias[c];
            }
        }
        math::silu(&mut out);
        math::residual(x, &self.second.forward(&out), 1.0);
    }
}
struct Layer {
    ff1: FeedForward,
    attention: Attention,
    conv: Convolution,
    ff2: FeedForward,
    norm: Norm,
}
impl Layer {
    fn load(
        g: &mut Gguf,
        index: usize,
        d: usize,
        ff: usize,
        heads: usize,
        kernel: usize,
    ) -> Result<Self> {
        let p = format!("encoder.layers.{index}");
        Ok(Self {
            ff1: FeedForward::load(g, &p, 1, d, ff)?,
            attention: Attention::load(g, &p, d, heads)?,
            conv: Convolution::load(g, &p, d, kernel)?,
            ff2: FeedForward::load(g, &p, 2, d, ff)?,
            norm: Norm::load(g, &format!("{p}.norm_out"), d)?,
        })
    }
    fn forward(&self, x: &mut [f32], pe: &[f32], projected: Option<&[f32]>) {
        self.ff1.forward(x);
        self.attention.forward(x, pe, projected);
        self.conv.forward(x);
        self.ff2.forward(x);
        self.norm.inplace(x);
    }
}
struct Lstm {
    ih: Linear,
    hh: Linear,
}
struct Predictor {
    embedding: Vec<f32>,
    embed_dim: usize,
    hidden: usize,
    layers: Vec<Lstm>,
    projection: Linear,
}
struct State {
    h: Vec<Vec<f32>>,
    c: Vec<Vec<f32>>,
}
impl Predictor {
    fn load(g: &mut Gguf, vocab_size: usize, joint: usize) -> Result<Self> {
        let embed_dim = g.get("asr.rnnt.pred_embed_dim")?.integer()?;
        let hidden = g.get("asr.rnnt.pred_hidden")?.integer()?;
        let n = g.get("asr.rnnt.pred_num_layers")?.integer()?;
        if hidden == 0 || n == 0 || n > 8 {
            return Err(invalid("invalid LSTM geometry"));
        }
        let embedding = g.take("decoder.prediction.embed.weight")?;
        if embedding.dims != [embed_dim, vocab_size] {
            return Err(invalid("invalid predictor embedding shape"));
        }
        let mut layers = Vec::new();
        for l in 0..n {
            layers.push(Lstm {
                ih: Linear::load(
                    g,
                    &format!("decoder.prediction.dec_rnn.lstm.ih_l{l}"),
                    if l == 0 { embed_dim } else { hidden },
                    4 * hidden,
                )?,
                hh: Linear::load(
                    g,
                    &format!("decoder.prediction.dec_rnn.lstm.hh_l{l}"),
                    hidden,
                    4 * hidden,
                )?,
            });
        }
        Ok(Self {
            embedding: embedding.data,
            embed_dim,
            hidden,
            layers,
            projection: Linear::load(g, "joint.pred", hidden, joint)?,
        })
    }
    fn zero_state(&self) -> State {
        State {
            h: vec![vec![0.0; self.hidden]; self.layers.len()],
            c: vec![vec![0.0; self.hidden]; self.layers.len()],
        }
    }
    fn forward(&self, token: usize, state: &State) -> (Vec<f32>, State) {
        let mut x = self.embedding[token * self.embed_dim..(token + 1) * self.embed_dim].to_vec();
        let mut next = self.zero_state();
        let h = self.hidden;
        for (i, layer) in self.layers.iter().enumerate() {
            let mut gates = layer.ih.forward(&x);
            math::residual(&mut gates, &layer.hh.forward(&state.h[i]), 1.0);
            for c in 0..h {
                next.c[i][c] = math::sigmoid(gates[h + c]) * state.c[i][c]
                    + math::sigmoid(gates[c]) * gates[2 * h + c].tanh();
                next.h[i][c] = math::sigmoid(gates[3 * h + c]) * next.c[i][c].tanh();
            }
            x = next.h[i].clone();
        }
        (self.projection.forward(&x), next)
    }
}

/// A reusable full-utterance recognizer. Model weights are loaded once; decoder state resets for every call.
pub struct Parakeet {
    encoder: Encoder,
    fe: Features,
    pe: Vec<f32>,
    d: usize,
    max_frames: usize,
    xscaling: bool,
    predictor: Predictor,
    joint: Linear,
    vocab: Vec<String>,
    blank: usize,
    durations: Vec<usize>,
    max_symbols: usize,
}

enum Encoder {
    Cpu(CpuEncoder),
    #[cfg(feature = "metal")]
    Metal(gpu::GpuEncoder),
}

struct CpuEncoder {
    subsampling: Subsampling,
    layers: Vec<Layer>,
    enc_projection: Linear,
    position_cache: Mutex<Option<PositionCache>>,
}

#[derive(Clone)]
struct PositionCache {
    frames: usize,
    projected: Arc<Vec<Vec<f32>>>,
}
impl Parakeet {
    #[cfg(feature = "metal")]
    pub(crate) fn into_metal(self) -> Result<Self> {
        match self.encoder {
            Encoder::Cpu(cpu) => Ok(Self {
                encoder: Encoder::Metal(gpu::GpuEncoder::new(cpu)?),
                ..self
            }),
            Encoder::Metal(_) => Ok(self),
        }
    }

    pub(crate) fn from_verified_file(path: &std::path::Path) -> Result<Self> {
        let g = &mut Gguf::load(
            path,
            |g| {
                if g.get("asr.head_type")?.string()? != "tdt" {
                    return Err(invalid("this runtime requires a Parakeet TDT v3 GGUF"));
                }
                if let Some(v) = g.meta.get("asr.encoder.q8_layout")
                    && v.string()? != "block_q8_0"
                {
                    return Err(invalid(
                        "CUDA planar GGUF weights are unsupported; use block_q8_0",
                    ));
                }
                Ok(())
            },
            |name| {
                name.starts_with("decoder.prediction.dec_rnn.lstm.")
                    || name == "joint.pred.weight"
                    || name == "joint.joint_net.2.weight"
            },
        )?;
        let d = g.get("asr.encoder.d_model")?.integer()?;
        let ff = g.get("asr.encoder.d_ff")?.integer()?;
        let n = g.get("asr.encoder.n_layers")?.integer()?;
        let heads = g.get("asr.encoder.n_heads")?.integer()?;
        let kernel = g.get("asr.encoder.conv_kernel_size")?.integer()?;
        let channels = g.get("asr.encoder.subsampling_conv_channels")?.integer()?;
        let max_frames = g.get("asr.encoder.pos_emb_max_len")?.integer()?;
        if d != 1024
            || ff != 4096
            || n != 24
            || heads != 8
            || kernel != 9
            || channels != 256
            || g.get("asr.encoder.subsampling_factor")?.integer()? != 8
        {
            return Err(invalid("expected Parakeet TDT 0.6B v3 encoder geometry"));
        }
        if g.get("asr.encoder.conv_norm")?.string()? != "batch_norm" {
            return Err(invalid("expected batch-normalized Parakeet v3 encoder"));
        }
        let xscaling = g.get("asr.encoder.xscaling")?.boolean()?;
        let vocab_size = g.get("asr.rnnt.vocab_size")?.integer()?;
        let blank = g.get("asr.rnnt.blank_id")?.integer()?;
        let joint_dim = g.get("asr.rnnt.joint_dim")?.integer()?;
        let max_symbols = g.get("asr.rnnt.max_symbols_per_step")?.integer()?;
        if blank >= vocab_size || max_symbols == 0 || max_frames == 0 {
            return Err(invalid("invalid TDT decoder geometry"));
        }
        let vocab = g.strings("asr.tokenizer.vocab")?;
        if vocab.len() + 1 != vocab_size || blank != vocab.len() {
            return Err(invalid("invalid TDT vocabulary"));
        }
        let durations = match g.get("asr.tdt.durations")? {
            Value::Array(a) => a.iter().map(Value::integer).collect::<Result<Vec<_>>>()?,
            _ => return Err(invalid("missing TDT durations")),
        };
        if durations.is_empty() {
            return Err(invalid("empty TDT durations"));
        }
        let fe = Features::load(g)?;
        if g.get("asr.encoder.feat_in")?.integer()? != fe.mels {
            return Err(invalid("encoder / frontend feature mismatch"));
        }
        // The segmentation search assumes a window of at least one second.
        if (fe.sample_rate.saturating_add(1) / fe.hop + 1).div_ceil(8) > max_frames {
            return Err(invalid(
                "Parakeet positional window is shorter than one second",
            ));
        }
        let subsampling = Subsampling::load(g, d, channels, fe.mels)?;
        let pe = g.take("encoder.pos_enc.pe")?;
        if pe.dims != [d, max_frames * 2 - 1] {
            return Err(invalid("invalid positional embedding shape"));
        }
        let mut layers = Vec::with_capacity(n);
        for i in 0..n {
            layers.push(Layer::load(g, i, d, ff, heads, kernel)?);
        }
        let predictor = Predictor::load(g, vocab_size, joint_dim)?;
        let enc_projection = Linear::load(g, "joint.enc", d, joint_dim)?;
        let joint = Linear::load(
            g,
            "joint.joint_net.2",
            joint_dim,
            vocab_size + durations.len(),
        )?;
        Ok(Self {
            encoder: Encoder::Cpu(CpuEncoder {
                subsampling,
                layers,
                enc_projection,
                position_cache: Mutex::new(None),
            }),
            fe,
            pe: pe.data,
            d,
            max_frames,
            xscaling,
            predictor,
            joint,
            vocab,
            blank,
            durations,
            max_symbols,
        })
    }
    pub fn backend_name(&self) -> String {
        match &self.encoder {
            Encoder::Cpu(_) => "Accelerate CPU".into(),
            #[cfg(feature = "metal")]
            Encoder::Metal(gpu) => format!("Metal ({})", gpu.name()),
        }
    }
    pub fn sample_rate(&self) -> usize {
        self.fe.sample_rate
    }
    pub fn transcribe(&self, audio: &[f32]) -> Result<Transcript> {
        if audio.iter().any(|x| !x.is_finite()) {
            return Err(invalid("audio contains non-finite samples"));
        }
        if audio.is_empty() {
            return Ok(Transcript::default());
        }
        let mut result = Transcript::default();
        for (offset, len) in segments(audio, self.fe.sample_rate, self.fe.hop, self.max_frames) {
            let segment = &audio[offset..offset + len];
            let start = Instant::now();
            let mel = self.fe.compute(segment);
            result.timings.features += start.elapsed();
            let start = Instant::now();
            let enc = self.encode(mel)?;
            result.timings.encoder += start.elapsed();
            let start = Instant::now();
            result.append_window(
                self.decode(&enc),
                offset..offset + len,
                self.fe.hop * 8,
                self.fe.sample_rate,
            );
            result.timings.decoder += start.elapsed();
        }
        let start = Instant::now();
        result.finish();
        result.timings.decoder += start.elapsed();
        Ok(result)
    }
    fn encode(&self, mel: Vec<f32>) -> Result<Vec<f32>> {
        let frames = (mel.len() / self.fe.mels).div_ceil(8);
        let pe_start = (self.max_frames - frames) * self.d;
        let pe = &self.pe[pe_start..pe_start + (2 * frames - 1) * self.d];
        match &self.encoder {
            Encoder::Cpu(cpu) => cpu.forward(mel, pe, frames, self.xscaling),
            #[cfg(feature = "metal")]
            Encoder::Metal(gpu) => gpu.forward(&mel, pe, self.xscaling),
        }
    }
    fn decode(&self, enc: &[f32]) -> Vec<Token> {
        let mut tokens = Vec::new();
        // Windows have independent acoustic context. A predictor carried over a
        // cut can suppress the start of the next window or even its entire output.
        let mut base = self.predictor.zero_state();
        let mut previous = self.blank;
        let mut prediction = None;
        let dim = self.joint.input;
        let t = enc.len() / dim;
        let mut frame = 0;
        while frame < t {
            let mut added = 0;
            let mut skip = 0;
            while added < self.max_symbols {
                // Blank steps reuse the candidate. Only emitted symbols advance the LSTM.
                let (pred, _) =
                    prediction.get_or_insert_with(|| self.predictor.forward(previous, &base));
                let mut activation = vec![0.0; dim];
                for c in 0..dim {
                    activation[c] = (enc[frame * dim + c] + pred[c]).max(0.0);
                }
                let logits = self.joint.forward(&activation);
                let token = argmax(&logits[..self.blank + 1]);
                let duration = argmax(&logits[self.blank + 1..]);
                skip = self.durations[duration];
                if token == self.blank && skip == 0 {
                    skip = 1;
                }
                if token != self.blank {
                    tokens.push(Token {
                        id: token,
                        piece: self.vocab[token].clone(),
                        start_frame: frame,
                        duration_frames: skip,
                    });
                    previous = token;
                    base = prediction.take().unwrap().1;
                }
                frame += skip;
                added += 1;
                if skip != 0 {
                    break;
                }
            }
            if added == self.max_symbols && skip == 0 {
                frame += 1;
            }
        }
        tokens
    }
}

impl CpuEncoder {
    fn forward(
        &self,
        mel: Vec<f32>,
        pe: &[f32],
        frames: usize,
        xscaling: bool,
    ) -> Result<Vec<f32>> {
        let d = self.enc_projection.input;
        let positions = self.positions(frames, pe)?;
        let mut x = self.subsampling.forward(mel);
        if xscaling {
            for v in &mut x {
                *v *= (d as f32).sqrt();
            }
        }
        let verbose = std::env::var_os("PARAKEET_TIMING").is_some();
        for (i, layer) in self.layers.iter().enumerate() {
            let layer_start = Instant::now();
            let projected = positions.as_ref().map(|cache| {
                let offset = (cache.frames - frames) * d;
                &cache.projected[i][offset..offset + (2 * frames - 1) * d]
            });
            layer.forward(&mut x, pe, projected);
            if verbose {
                eprintln!(
                    "encoder layer {i}: {:.2} ms",
                    layer_start.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
        Ok(self.enc_projection.forward(&x))
    }
    // Position projections depend on relative offsets alone, never on audio.
    // A cached larger window also serves shorter utterances; keep it bounded
    // to 256 MiB so long recordings do not grow the resident weight footprint.
    fn positions(&self, frames: usize, pe: &[f32]) -> Result<Option<PositionCache>> {
        let d = self.enc_projection.input;
        let mut cache = self
            .position_cache
            .lock()
            .map_err(|_| invalid("position cache lock poisoned"))?;
        if let Some(existing) = &*cache
            && existing.frames >= frames
            && (2 * existing.frames - 1 < 32) == (2 * frames - 1 < 32)
        {
            return Ok(Some(existing.clone()));
        }
        if (2 * frames - 1) * d * self.layers.len() * 4 > 256 * 1024 * 1024 {
            return Ok(None);
        }
        let projected = self
            .layers
            .iter()
            .map(|l| l.attention.pos.forward(pe))
            .collect();
        let next = PositionCache {
            frames,
            projected: Arc::new(projected),
        };
        *cache = Some(next.clone());
        Ok(Some(next))
    }
}

fn segments(
    audio: &[f32],
    sample_rate: usize,
    frame_hop: usize,
    max_frames: usize,
) -> Vec<(usize, usize)> {
    // Mirror OfflineRunner's conservative positional-budget check and
    // binary search to select the same quiet cuts.
    let exceeds =
        |samples: usize| (samples.saturating_add(1) / frame_hop + 1).div_ceil(8) > max_frames;
    if !exceeds(audio.len()) {
        return vec![(0, audio.len())];
    }
    let mut lo = sample_rate;
    let mut hi = audio.len();
    while hi - lo > frame_hop {
        let mid = lo + (hi - lo) / 2;
        if exceeds(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let limit = lo;
    let span = limit / 10;
    let win = sample_rate / 10;
    let hop = win / 2;
    let mut segments = Vec::new();
    let mut offset = 0;
    while audio.len() - offset > limit {
        let target = offset + limit;
        let mut cut = target;
        if target > span && span >= 2 * win {
            let mut best_energy = f64::MAX;
            for start in (target - span..=target - win).step_by(hop) {
                let energy: f64 = audio[start..start + win]
                    .iter()
                    .map(|x| (*x * *x) as f64)
                    .sum();
                if energy < best_energy {
                    best_energy = energy;
                    cut = start + win / 2;
                }
            }
        }
        cut = cut.max(offset + limit / 2);
        segments.push((offset, cut - offset));
        offset = cut;
    }
    segments.push((offset, audio.len() - offset));
    segments
}

impl Transcript {
    fn append_window(
        &mut self,
        mut tokens: Vec<Token>,
        samples: std::ops::Range<usize>,
        frame_samples: usize,
        sample_rate: usize,
    ) {
        // Quiet cuts need not fall on the encoder grid. Only round after
        // mapping a local frame to an absolute sample, including partial tails.
        let timestamp = |frame: usize| {
            let sample = (samples.start + frame * frame_samples).min(samples.end);
            (sample as f64 * 1000.0 / sample_rate as f64).round() as u32
        };
        let frame_offset = (samples.start + frame_samples / 2) / frame_samples;
        for token in &mut tokens {
            let boundary = token.piece.starts_with('▁');
            let piece = token.piece.strip_prefix('▁').unwrap_or(&token.piece);
            let terminator = matches!(piece, "." | "?" | "!" | "।" | "॥");
            if boundary && !terminator {
                self.text.push(' ');
            }
            self.text.push_str(&piece.replace('▁', " "));
            if boundary || self.words.is_empty() {
                self.words.push(Word {
                    text: String::new(),
                    start_ms: timestamp(token.start_frame),
                    end_ms: 0,
                });
            }
            let word = self.words.last_mut().unwrap();
            word.text.push_str(piece);
            word.end_ms = timestamp(token.start_frame + token.duration_frames.max(1));
            token.start_frame += frame_offset;
        }
        self.tokens.append(&mut tokens);
    }

    fn finish(&mut self) {
        self.words.retain(|w| !w.text.is_empty());
        self.text = punctuation_spacing(self.text.trim_start_matches(' '));
    }
}

fn punctuation_spacing(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii() && ".,?!;:%)]}-".contains(c) {
            while out.ends_with(' ') {
                out.pop();
            }
        }
        out.push(c);
        if c.is_ascii() && "([{-".contains(c) {
            while chars.peek() == Some(&' ') {
                chars.next();
            }
        }
    }
    out
}
fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..x.len() {
        if x[i] > x[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_join_subwords_and_keep_frame_boundaries() {
        let tokens = [("▁Hel", 2, 1), ("lo", 3, 0), ("▁world", 5, 2), ("!", 7, 0)]
            .into_iter()
            .map(|(piece, start_frame, duration_frames)| Token {
                id: 0,
                piece: piece.into(),
                start_frame,
                duration_frames,
            })
            .collect::<Vec<_>>();
        let mut result = Transcript::default();
        result.append_window(tokens, 0..16000, 1280, 16000);
        result.finish();
        assert_eq!(result.text, "Hello world!");
        assert_eq!(
            result
                .words
                .iter()
                .map(|w| (w.text.as_str(), w.start_ms, w.end_ms))
                .collect::<Vec<_>>(),
            [("Hello", 160, 320), ("world!", 400, 640)]
        );
        assert_eq!(punctuation_spacing("Hi , ( wow ) !"), "Hi, (wow)!");
    }

    #[test]
    fn timestamps_use_absolute_samples_and_clip_partial_frames() {
        let mut result = Transcript::default();
        // Each cut is off the 1,280-sample frame grid. Rounding window
        // lengths up to whole frames would instead start at 0, 160 and 320 ms.
        for window in [0..1601, 1601..3210, 3210..4831] {
            result.append_window(
                vec![Token {
                    id: 1,
                    piece: "▁word".into(),
                    start_frame: 0,
                    duration_frames: 2,
                }],
                window,
                1280,
                16000,
            );
        }
        result.finish();
        assert_eq!(
            result
                .words
                .iter()
                .map(|word| (word.start_ms, word.end_ms))
                .collect::<Vec<_>>(),
            [(0, 100), (100, 201), (201, 302)]
        );
        assert_eq!(
            result
                .tokens
                .iter()
                .map(|token| token.start_frame)
                .collect::<Vec<_>>(),
            [0, 1, 3]
        );
    }

    #[test]
    fn quiet_cuts_cover_every_sample_within_the_position_budget() {
        let mut samples = vec![1.0; 16000 * 11];
        samples[60_000..62_400].fill(0.0);
        let chunks = segments(&samples, 16000, 160, 50);
        assert_eq!(chunks.len(), 3);
        assert!((60_800..=61_600).contains(&chunks[0].1));
        let mut end = 0;
        for (offset, len) in chunks {
            assert_eq!(offset, end);
            assert!(len > 0 && (len / 160 + 1).div_ceil(8) <= 50);
            end += len;
        }
        assert_eq!(end, samples.len());
        assert_eq!(segments(&samples[..16_000], 16000, 160, 50), [(0, 16_000)]);
    }
}

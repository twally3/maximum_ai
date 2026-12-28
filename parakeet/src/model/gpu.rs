use super::{CpuEncoder, Linear, Norm};
use crate::{
    Result,
    metal::{Buffer, Command, Matrix, Metal, Pool},
};

struct GLinear {
    weight: Buffer,
    bias: Option<Buffer>,
    input: usize,
    output: usize,
}
impl GLinear {
    fn new(m: &Metal, x: &Linear) -> Result<Self> {
        Ok(Self {
            weight: m.upload(&x.weight)?,
            bias: x.bias.as_ref().map(|b| m.upload(b)).transpose()?,
            input: x.input,
            output: x.output,
        })
    }
    #[allow(clippy::too_many_arguments)] // Mirrors the native encoder operation and its activation epilogue.
    fn forward(
        &self,
        m: &Metal,
        cb: &Command,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
        dummy: &Buffer,
        activation: u32,
    ) -> Result<()> {
        m.matmul(
            cb,
            x.matrix(rows, self.input),
            self.weight.matrix(self.output, self.input),
            y.matrix(rows, self.output),
            true,
        )?;
        if self.bias.is_some() || activation != 0 {
            m.elementwise(
                cb,
                "activation",
                &[y, self.bias.as_ref().unwrap_or(dummy)],
                &[
                    (rows * self.output) as u32,
                    self.output as u32,
                    u32::from(self.bias.is_some()),
                    activation,
                ],
                rows * self.output,
            )?;
        }
        Ok(())
    }
}
struct GNorm {
    w: Buffer,
    b: Buffer,
    d: usize,
}
impl GNorm {
    fn new(m: &Metal, x: &Norm) -> Result<Self> {
        Ok(Self {
            w: m.upload(&x.w)?,
            b: m.upload(&x.b)?,
            d: x.w.len(),
        })
    }
    fn forward(&self, m: &Metal, cb: &Command, x: &Buffer, y: &Buffer, t: usize) -> Result<()> {
        m.kernel(
            cb,
            "norm",
            &[x, &self.w, &self.b, y],
            &[self.d as u32],
            t,
            256,
        )
    }
}
struct GLayer {
    norm_ff1: GNorm,
    ff11: GLinear,
    ff12: GLinear,
    norm_attn: GNorm,
    qkv: GLinear,
    pos: GLinear,
    attn_out: GLinear,
    u: Buffer,
    v: Buffer,
    norm_conv: GNorm,
    pw1: GLinear,
    pw2: GLinear,
    dw: Buffer,
    dw_bias: Option<Buffer>,
    bn_scale: Buffer,
    bn_bias: Buffer,
    norm_ff2: GNorm,
    ff21: GLinear,
    ff22: GLinear,
    norm_out: GNorm,
    left: i64,
    right: i64,
    half_input: bool,
}
struct GConv2d {
    weight: Buffer,
    bias: Buffer,
    input: usize,
    output: usize,
    kernel: usize,
    stride: usize,
    depthwise: bool,
    half_input: bool,
}
pub(super) struct GpuEncoder {
    m: Metal,
    layers: Vec<GLayer>,
    conv: Vec<GConv2d>,
    pre_projection: GLinear,
    enc_projection: GLinear,
    dummy: Buffer,
    d: usize,
    ff: usize,
    heads: usize,
    kernel: usize,
    mels: usize,
}
impl GpuEncoder {
    pub fn new(cpu: CpuEncoder) -> Result<Self> {
        let _pool = Pool::new();
        let m = Metal::new()?;
        let ff = cpu.layers[0].ff1.first.output;
        let heads = cpu.layers[0].attention.heads;
        let kernel = cpu.layers[0].conv.kernel;
        let mut layers = Vec::with_capacity(cpu.layers.len());
        // Upload owns its buffers. Consume each layer so its FP32 vectors
        // are freed before allocating the next layer's Metal buffers.
        for l in cpu.layers {
            layers.push(GLayer {
                norm_ff1: GNorm::new(&m, &l.ff1.norm)?,
                ff11: GLinear::new(&m, &l.ff1.first)?,
                ff12: GLinear::new(&m, &l.ff1.second)?,
                norm_attn: GNorm::new(&m, &l.attention.norm)?,
                qkv: GLinear::new(&m, &l.attention.qkv)?,
                pos: GLinear::new(&m, &l.attention.pos)?,
                attn_out: GLinear::new(&m, &l.attention.out)?,
                u: m.upload(&l.attention.u)?,
                v: m.upload(&l.attention.v)?,
                norm_conv: GNorm::new(&m, &l.conv.norm)?,
                pw1: GLinear::new(&m, &l.conv.first)?,
                pw2: GLinear::new(&m, &l.conv.second)?,
                dw: m.upload(&l.conv.dw)?,
                dw_bias: l.conv.dw_bias.as_ref().map(|b| m.upload(b)).transpose()?,
                bn_scale: m.upload(&l.conv.bn_scale)?,
                bn_bias: m.upload(&l.conv.bn_bias)?,
                norm_ff2: GNorm::new(&m, &l.ff2.norm)?,
                ff21: GLinear::new(&m, &l.ff2.first)?,
                ff22: GLinear::new(&m, &l.ff2.second)?,
                norm_out: GNorm::new(&m, &l.norm)?,
                left: l.attention.left,
                right: l.attention.right,
                half_input: l.conv.half_input,
            });
        }
        let conv = cpu
            .subsampling
            .conv
            .iter()
            .map(|c| {
                Ok(GConv2d {
                    weight: m.upload(&c.w)?,
                    bias: m.upload(&c.b)?,
                    input: c.input,
                    output: c.output,
                    kernel: c.kernel,
                    stride: c.stride,
                    depthwise: c.depthwise,
                    half_input: c.half_input,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let pre_projection = GLinear::new(&m, &cpu.subsampling.projection)?;
        let enc_projection = GLinear::new(&m, &cpu.enc_projection)?;
        let dummy = m.upload(&[0.0])?;
        Ok(Self {
            m,
            layers,
            conv,
            pre_projection,
            enc_projection,
            dummy,
            d: cpu.enc_projection.input,
            ff,
            heads,
            kernel,
            mels: cpu.subsampling.mels,
        })
    }
    pub fn name(&self) -> String {
        self.m.name()
    }
    pub fn forward(&self, features: &[f32], pe: &[f32], xscaling: bool) -> Result<Vec<f32>> {
        let _pool = Pool::new();
        let m = &self.m;
        let cb = m.command()?;
        let mut t = features.len() / self.mels;
        let mut f = self.mels;
        let mut input = m.upload(features)?;
        // Keep intermediate buffers alive until the single command buffer has completed.
        let mut subsampling_buffers = Vec::new();
        for (i, conv) in self.conv.iter().enumerate() {
            if conv.half_input {
                m.elementwise(
                    &cb,
                    "activation",
                    &[&input, &self.dummy],
                    &[input.len as u32, conv.input as u32, 0, 3],
                    input.len,
                )?;
            }
            let ot = t.div_ceil(conv.stride);
            let of = f.div_ceil(conv.stride);
            let out = m.buffer(ot * of * conv.output)?;
            let relu = i == 0 || i == 2 || i == 4;
            if conv.kernel == 1 && !conv.depthwise {
                m.matmul(
                    &cb,
                    input.matrix(t * f, conv.input),
                    conv.weight.matrix(conv.output, conv.input),
                    out.matrix(t * f, conv.output),
                    true,
                )?;
                m.elementwise(
                    &cb,
                    "activation",
                    &[&out, &conv.bias],
                    &[
                        (ot * of * conv.output) as u32,
                        conv.output as u32,
                        1,
                        if relu { 2 } else { 0 },
                    ],
                    ot * of * conv.output,
                )?;
            } else {
                m.elementwise(
                    &cb,
                    "conv2d",
                    &[&input, &conv.weight, &conv.bias, &out],
                    &[
                        ot as u32,
                        of as u32,
                        t as u32,
                        f as u32,
                        conv.input as u32,
                        conv.output as u32,
                        conv.kernel as u32,
                        conv.stride as u32,
                        u32::from(conv.depthwise),
                        u32::from(relu),
                    ],
                    ot * of * conv.output,
                )?;
            }
            subsampling_buffers.push(input);
            input = out;
            t = ot;
            f = of;
        }
        let flat = m.buffer(input.len)?;
        m.elementwise(
            &cb,
            "flatten",
            &[&input, &flat],
            &[
                input.len as u32,
                f as u32,
                self.conv.last().unwrap().output as u32,
            ],
            input.len,
        )?;
        let d = self.d;
        let plen = 2 * t - 1;
        let count = t * d;
        let x = m.buffer(count)?;
        self.pre_projection
            .forward(m, &cb, &flat, &x, t, &self.dummy, 0)?;
        if xscaling {
            return Err(crate::invalid("Metal Parakeet v3 expects xscaling=false"));
        }
        let pe = m.upload(pe)?;
        let normalized = m.buffer(count)?;
        // MPS descriptors include the complete final row stride. Add a row
        // for head views that begin at a nonzero offset within a backing buffer.
        let wide = m.buffer(t * self.ff + 3 * d)?;
        let output = m.buffer(count)?;
        let context = m.buffer(count + d)?;
        let pos = m.buffer((plen + 1) * d)?;
        let qu = m.buffer(count + d)?;
        let qv = m.buffer(count + d)?;
        let astride = t.div_ceil(4) * 4;
        let bstride = plen.div_ceil(4) * 4;
        let ac = m.buffer(t * astride)?;
        let bd = m.buffer(t * bstride)?;
        let residual = |source: &Buffer, scale: f32| {
            m.elementwise(
                &cb,
                "residual",
                &[&x, source],
                &[count as u32, scale.to_bits()],
                count,
            )
        };
        for l in &self.layers {
            l.norm_ff1.forward(m, &cb, &x, &normalized, t)?;
            l.ff11
                .forward(m, &cb, &normalized, &wide, t, &self.dummy, 1)?;
            l.ff12.forward(m, &cb, &wide, &output, t, &self.dummy, 0)?;
            residual(&output, 0.5)?;

            l.norm_attn.forward(m, &cb, &x, &normalized, t)?;
            l.qkv
                .forward(m, &cb, &normalized, &wide, t, &self.dummy, 0)?;
            l.pos.forward(m, &cb, &pe, &pos, plen, &self.dummy, 0)?;
            m.elementwise(
                &cb,
                "queries",
                &[&wide, &l.u, &l.v, &qu, &qv],
                &[count as u32, d as u32],
                count,
            )?;
            let k = d / self.heads;
            for head in 0..self.heads {
                let offset = head * k;
                m.matmul(
                    &cb,
                    Matrix {
                        buffer: &qu,
                        rows: t,
                        cols: k,
                        stride: d,
                        offset,
                    },
                    Matrix {
                        buffer: &wide,
                        rows: t,
                        cols: k,
                        stride: 3 * d,
                        offset: d + offset,
                    },
                    Matrix {
                        buffer: &ac,
                        rows: t,
                        cols: t,
                        stride: astride,
                        offset: 0,
                    },
                    true,
                )?;
                m.matmul(
                    &cb,
                    Matrix {
                        buffer: &qv,
                        rows: t,
                        cols: k,
                        stride: d,
                        offset,
                    },
                    Matrix {
                        buffer: &pos,
                        rows: plen,
                        cols: k,
                        stride: d,
                        offset,
                    },
                    Matrix {
                        buffer: &bd,
                        rows: t,
                        cols: plen,
                        stride: bstride,
                        offset: 0,
                    },
                    true,
                )?;
                m.kernel(
                    &cb,
                    "relative_softmax",
                    &[&ac, &bd],
                    &[
                        t as u32,
                        astride as u32,
                        bstride as u32,
                        (1.0 / (k as f32).sqrt()).to_bits(),
                        l.left as i32 as u32,
                        l.right as i32 as u32,
                    ],
                    t,
                    256,
                )?;
                m.matmul(
                    &cb,
                    Matrix {
                        buffer: &ac,
                        rows: t,
                        cols: t,
                        stride: astride,
                        offset: 0,
                    },
                    Matrix {
                        buffer: &wide,
                        rows: t,
                        cols: k,
                        stride: 3 * d,
                        offset: 2 * d + offset,
                    },
                    Matrix {
                        buffer: &context,
                        rows: t,
                        cols: k,
                        stride: d,
                        offset,
                    },
                    false,
                )?;
            }
            l.attn_out
                .forward(m, &cb, &context, &output, t, &self.dummy, 0)?;
            residual(&output, 1.0)?;

            l.norm_conv.forward(m, &cb, &x, &normalized, t)?;
            l.pw1
                .forward(m, &cb, &normalized, &wide, t, &self.dummy, 0)?;
            m.elementwise(
                &cb,
                "glu",
                &[&wide, &context],
                &[count as u32, d as u32, u32::from(l.half_input)],
                count,
            )?;
            m.elementwise(
                &cb,
                "depthwise",
                &[
                    &context,
                    &l.dw,
                    l.dw_bias.as_ref().unwrap_or(&self.dummy),
                    &l.bn_scale,
                    &l.bn_bias,
                    &normalized,
                ],
                &[
                    count as u32,
                    d as u32,
                    t as u32,
                    self.kernel as u32,
                    u32::from(l.dw_bias.is_some()),
                ],
                count,
            )?;
            l.pw2
                .forward(m, &cb, &normalized, &output, t, &self.dummy, 0)?;
            residual(&output, 1.0)?;

            l.norm_ff2.forward(m, &cb, &x, &normalized, t)?;
            l.ff21
                .forward(m, &cb, &normalized, &wide, t, &self.dummy, 1)?;
            l.ff22.forward(m, &cb, &wide, &output, t, &self.dummy, 0)?;
            residual(&output, 0.5)?;
            l.norm_out.forward(m, &cb, &x, &x, t)?;
        }
        let enc = m.buffer(t * self.enc_projection.output)?;
        self.enc_projection
            .forward(m, &cb, &x, &enc, t, &self.dummy, 0)?;
        m.finish(cb)?;
        m.download(&enc, enc.len)
    }
}

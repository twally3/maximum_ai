//! The two encoder branches use [frequency, time, channel]. Keeping frequency
//! major through attention also permutes its positional embeddings and keys.
use super::{ops::*, *};
use std::{collections::HashMap, path::Path};

pub struct Network {
    device: Device,
    weights: HashMap<String, Buf>,
    width: usize,
}
fn position(width: usize, freq: bool) -> Vec<f32> {
    let mut data = vec![];
    if freq {
        for f in 0..8 {
            for t in 0..FRAMES {
                for p in [t, f] {
                    for i in 0..width / 4 {
                        let a = p as f32 * (-10000f32.ln() * (4 * i) as f32 / width as f32).exp();
                        data.extend([a.sin(), a.cos()]);
                    }
                }
            }
        }
    } else {
        for t in 0..SEGMENT.div_ceil(256) {
            for j in 0..width {
                let a = t as f32 / 10000f32.powf((j % (width / 2)) as f32 / (width / 2 - 1) as f32);
                data.push(if j < width / 2 { a.cos() } else { a.sin() })
            }
        }
    }
    data
}
impl Network {
    pub fn load(path: &Path, variant: Variant, backend: Backend) -> Result<Self> {
        let device = Device::new(backend)?;
        let model = native::gguf::Gguf::load(path, |_| Ok(()), |_| false)?;
        let aliases = model.strings("audiocpp.tensor_names")?;
        let mut weights = HashMap::new();
        let width = if variant == Variant::Four { 512 } else { 384 };
        for (key, tensor) in model.tensors {
            let key = if let Some(index) = key.strip_prefix("_audiocpp.") {
                &aliases[index.parse::<usize>()?]
            } else {
                &key
            };
            let key = key
                .strip_prefix("submodel_weights/")
                .ok_or_else(|| invalid("Invalid HTDemucs weight name"))?;
            let mut data = tensor.data;
            if key.ends_with("in_proj_weight") || key.ends_with("in_proj_bias") {
                let (prefix, suffix) = key.split_once("in_proj_").unwrap();
                for (part, name) in data.chunks_exact(data.len() / 3).zip(["q", "k", "v"]) {
                    weights.insert(
                        format!("{prefix}{name}.{suffix}"),
                        device.input(part.to_vec())?,
                    );
                }
                continue;
            }
            // GGUF kernels have their spatial axes innermost. Repack once so each
            // input patch and each transpose-convolution output has contiguous channels.
            let dims = tensor.dims;
            if dims.len() >= 3 {
                let d = dims.len();
                let k = dims[..d - 2].iter().product::<usize>();
                let (a, b) = (dims[d - 1], dims[d - 2]);
                if k > 1 {
                    let mut packed = vec![0.; data.len()];
                    let up = key.ends_with("conv_tr.weight");
                    for i in 0..a {
                        for j in 0..b {
                            for l in 0..k {
                                let at = if up {
                                    (l * b + j) * a + i
                                } else {
                                    (i * k + l) * b + j
                                };
                                packed[at] = data[(i * b + j) * k + l];
                            }
                        }
                    }
                    data = packed;
                }
            }
            weights.insert(key.into(), device.input(data)?);
        }
        weights.insert("freq_pos".into(), device.input(position(width, true))?);
        weights.insert("time_pos".into(), device.input(position(width, false))?);
        Ok(Self {
            device,
            weights,
            width,
        })
    }
    fn linear(&self, x: &Buf, name: &str, act: usize) -> Result<Buf> {
        let w = &self.weights[&format!("{name}.weight")];
        let b = &self.weights[&format!("{name}.bias")];
        let y = self.device.matmul(x, w, w.len / b.len)?;
        self.device.point(&y, b, act)
    }
    fn norm(&self, x: &Buf, name: &str, groups: usize, gelu: bool) -> Result<Buf> {
        self.device.norm(
            x,
            &self.weights[&format!("{name}.weight")],
            &self.weights[&format!("{name}.bias")],
            groups,
            gelu,
        )
    }
    fn dconv(&self, mut x: Buf, shape: [usize; 2], name: &str) -> Result<Buf> {
        let g = &self.device;
        for i in 0..2 {
            let prefix = format!("{name}.dconv.layers.{i}");
            let patches = g.patches(&x, shape, [1, 3], 1 << i)?;
            let y = self.linear(&patches, &format!("{prefix}.0"), LINEAR)?;
            drop(patches);
            let y = self.norm(&y, &format!("{prefix}.1"), shape[0], true)?;
            let y = self.linear(&y, &format!("{prefix}.3"), LINEAR)?;
            let y = self.norm(&y, &format!("{prefix}.4"), shape[0], false)?;
            let scale = &self.weights[&format!("{prefix}.6.scale")];
            x = g.residual(&x, &g.glu(&y, scale.len)?, scale)?;
        }
        Ok(x)
    }
    fn encode(&self, x: &Buf, freq: bool) -> Result<Vec<Buf>> {
        let g = &self.device;
        let mut saved = vec![];
        let mut shape = if freq { [2048, FRAMES] } else { [1, SEGMENT] };
        for i in 0..4 {
            let name = format!("{}encoder.{i}", if freq { "" } else { "t" });
            let p = g.patches(
                saved.last().unwrap_or(x),
                shape,
                if freq { [8, 1] } else { [1, 8] },
                1,
            )?;
            let axis = usize::from(!freq);
            shape[axis] = shape[axis].div_ceil(4);
            let h = self.linear(&p, &format!("{name}.conv"), GELU)?;
            drop(p);
            let h = self.dconv(h, shape, &name)?;
            let mut y = self.linear(&h, &format!("{name}.rewrite"), GLU)?;
            if freq && i == 0 {
                y = g.frequency(&y, &self.weights["freq_emb.embedding.weight"])?
            }
            saved.push(y)
        }
        Ok(saved)
    }
    fn decode(&self, mut x: Buf, mut saved: Vec<Buf>, freq: bool) -> Result<Buf> {
        let g = &self.device;
        for i in 0..4 {
            let name = format!("{}decoder.{i}", if freq { "" } else { "t" });
            let stride = 4usize.pow(4 - i);
            let shape = if freq {
                [2048 / stride, FRAMES]
            } else {
                [1, SEGMENT.div_ceil(stride)]
            };
            let input = g.add(&x, &saved.pop().unwrap())?;
            let p = g.patches(&input, shape, if freq { [3, 3] } else { [1, 3] }, 1)?;
            let h = self.linear(&p, &format!("{name}.rewrite"), GLU)?;
            drop(p);
            let h = self.dconv(h, shape, &name)?;
            let y = g.matmul(
                &h,
                &self.weights[&format!("{name}.conv_tr.weight")],
                h.len / (shape[0] * shape[1]),
            )?;
            let rows = if freq {
                shape[0] * 4 * FRAMES
            } else {
                SEGMENT.div_ceil(stride / 4)
            };
            x = g.upsample(
                &y,
                &self.weights[&format!("{name}.conv_tr.bias")],
                if freq { FRAMES } else { 1 },
                rows,
                i != 3,
            )?;
        }
        Ok(x)
    }
    fn transformer_input(&self, x: &Buf, suffix: &str, pos: &str) -> Result<Buf> {
        let up;
        let v = if self.width == 512 {
            up = self.linear(x, &format!("channel_upsampler{suffix}"), LINEAR)?;
            &up
        } else {
            x
        };
        let y = self.norm(
            v,
            &format!("crosstransformer.norm_in{suffix}"),
            v.len / self.width,
            false,
        )?;
        self.device.add(&y, &self.weights[pos])
    }
    fn layer(&self, x: &Buf, memory: &Buf, i: usize, suffix: &str) -> Result<Buf> {
        let g = &self.device;
        let p = format!("crosstransformer.layers{suffix}.{i}");
        let norm = |v: &Buf, n| self.norm(v, &format!("{p}.norm{n}"), v.len / self.width, false);
        let cross = i % 2 == 1;
        let attn = if cross { "cross_attn" } else { "self_attn" };
        let project = |v: &Buf, name: &str| self.linear(v, &format!("{p}.{attn}.{name}"), LINEAR);
        let a = norm(x, 1)?;
        let m;
        let kv = if cross {
            m = norm(memory, 2)?;
            &m
        } else {
            &a
        };
        let h = g.attention(
            &project(&a, "q")?,
            &project(kv, "k")?,
            &project(kv, "v")?,
            self.width,
        )?;
        let x = g.residual(
            x,
            &project(&h, "out_proj")?,
            &self.weights[&format!("{p}.gamma_1.scale")],
        )?;
        let f = norm(&x, if cross { 3 } else { 2 })?;
        let f = self.linear(&f, &format!("{p}.linear1"), GELU)?;
        let f = self.linear(&f, &format!("{p}.linear2"), LINEAR)?;
        let y = g.residual(&x, &f, &self.weights[&format!("{p}.gamma_2.scale")])?;
        self.norm(&y, &format!("{p}.norm_out"), 1, false)
    }
    pub fn forward(&self, freq: Vec<f32>, time: Vec<f32>) -> Result<(Vec<f32>, Vec<f32>)> {
        let g = &self.device;
        let freq = g.input(freq)?;
        let time = g.input(time)?;
        #[cfg(feature = "metal")]
        let pass = g.gpu.as_ref().map(|m| m.begin());
        let sf = self.encode(&freq, true)?;
        let st = self.encode(&time, false)?;
        let mut x = self.transformer_input(sf.last().unwrap(), "", "freq_pos")?;
        let mut t = self.transformer_input(st.last().unwrap(), "_t", "time_pos")?;
        for i in 0..5 {
            // Each branch attends to the other branch's input at the same depth.
            (x, t) = (self.layer(&x, &t, i, "")?, self.layer(&t, &x, i, "_t")?);
        }
        if self.width == 512 {
            x = self.linear(&x, "channel_downsampler", LINEAR)?;
            t = self.linear(&t, "channel_downsampler_t", LINEAR)?;
        }
        let y = self.decode(x, sf, true)?;
        let z = self.decode(t, st, false)?;
        #[cfg(feature = "metal")]
        if let Some(p) = pass {
            p.finish()?;
        }
        Ok((y.into_vec(), z.into_vec()))
    }
}

use crate::{Result, audio::Frontend, math};
use native::{gguf::Gguf, invalid};
use std::{collections::HashMap, path::Path};

pub(crate) struct Config {
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub kernel: usize,
    pub left: usize,
    pub right: usize,
    pub hidden: usize,
    pub rnn_layers: usize,
    pub joint: usize,
    pub blank: usize,
    pub max_symbols: usize,
    pub prompts: usize,
    pub sub: usize,
}
pub struct Model {
    pub(crate) weights: Gguf,
    pub(crate) cfg: Config,
    pub(crate) fe: Frontend,
    pub(crate) vocab: Vec<String>,
    languages: HashMap<String, usize>,
    #[cfg(feature = "metal")]
    pub(crate) metal: Option<crate::metal::Metal>,
}
impl Model {
    pub(crate) fn from_verified_file(path: &Path) -> Result<Self> {
        let weights = Gguf::load(
            path,
            |g| {
                if g.get("asr.head_type")?.string()? != "rnnt" {
                    return Err(invalid("Expected Nemotron 3.5 RNNT weights"));
                }
                for k in ["asr.encoder.q8_layout", "asr.encoder.qkv_q8_layout"] {
                    if let Some(layout) = g.meta.get(k)
                        && layout.string()? != "block_q8_0"
                    {
                        return Err(invalid(
                            "CUDA planar weights are unsupported; use standard Q8_0",
                        ));
                    }
                }
                Ok(())
            },
            |_| true,
        )?;
        let cfg = Config {
            d: weights.int("asr.encoder.d_model")?,
            layers: weights.int("asr.encoder.n_layers")?,
            heads: weights.int("asr.encoder.n_heads")?,
            kernel: weights.int("asr.encoder.conv_kernel_size")?,
            left: weights.int("asr.encoder.train_left_ctx")?,
            right: weights.int("asr.encoder.train_right_ctx")?,
            hidden: weights.int("asr.rnnt.pred_hidden")?,
            rnn_layers: weights.int("asr.rnnt.pred_num_layers")?,
            joint: weights.int("asr.rnnt.joint_dim")?,
            blank: weights.int("asr.rnnt.blank_id")?,
            max_symbols: weights.int("asr.rnnt.max_symbols_per_step")?,
            prompts: weights.int("asr.rnnt.num_prompts")?,
            sub: weights.int("asr.encoder.subsampling_factor")?,
        };
        if cfg.d != 1024
            || cfg.heads != 8
            || cfg.sub != 8
            || cfg.layers != 24
            || cfg.kernel != 9
            || cfg.left != 56
            || !crate::recognizer::CONTEXTS.contains(&cfg.right)
            || cfg.hidden != 640
            || cfg.joint != 640
            || cfg.rnn_layers != 2
            || cfg.prompts != 128
            || cfg.max_symbols == 0
        {
            return Err("Unsupported Nemotron encoder architecture".into());
        }
        let fe = Frontend::new(&weights)?;
        let vocab = weights.strings("asr.tokenizer.vocab")?;
        if vocab.is_empty() || cfg.blank != vocab.len() {
            return Err(invalid("Invalid RNNT vocabulary or blank ID"));
        }
        cfg.validate_tensors(&weights)?;
        let mut languages = HashMap::new();
        for v in weights.strings("asr.rnnt.prompt_dictionary")? {
            let (k, v) = v.rsplit_once(':').ok_or("Invalid language prompt")?;
            let id = v.parse()?;
            if id >= cfg.prompts {
                return Err(invalid("Invalid language prompt index"));
            }
            languages.insert(k.to_owned(), id);
        }
        if !languages.contains_key("auto") {
            return Err(invalid("Missing automatic language prompt"));
        }
        Ok(Self {
            weights,
            cfg,
            fe,
            vocab,
            languages,
            #[cfg(feature = "metal")]
            metal: None,
        })
    }
    #[cfg(feature = "metal")]
    pub(crate) fn into_metal(mut self, mut metal: crate::metal::Metal) -> Result<Self> {
        metal.upload_encoder(&mut self.weights)?;
        self.metal = Some(metal);
        Ok(self)
    }
    pub fn languages(&self) -> Vec<&str> {
        let mut a: Vec<_> = self.languages.keys().map(String::as_str).collect();
        a.sort_unstable();
        a
    }
    pub(crate) fn prompt(&self, lang: &str) -> usize {
        *self
            .languages
            .get(lang)
            .or_else(|| self.languages.get("auto"))
            .expect("validated auto prompt")
    }
    pub(crate) fn w(&self, name: &str) -> &[f32] {
        &self
            .weights
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("Missing tensor {name}"))
            .data
    }
    pub(crate) fn linear(&self, name: &str, x: &[f32]) -> Vec<f32> {
        let t = self
            .weights
            .tensors
            .get(&format!("{name}.weight"))
            .unwrap_or_else(|| panic!("Missing linear {name}"));
        let input = t.dims[0];
        let output = t.data.len() / input;
        let mut y = if x.len() / input < 32 {
            if let Some(q8) = &t.q8 {
                crate::quant::linear(x, q8, input, output)
            } else {
                math::linear(x, &t.data, input, output)
            }
        } else {
            math::linear(x, &t.data, input, output)
        };
        if let Some(b) = self.weights.tensors.get(&format!("{name}.bias")) {
            for frame in y.chunks_exact_mut(output) {
                math::add(frame, &b.data, 1.);
            }
        }
        y
    }
    fn norm(&self, name: &str, x: &[f32]) -> Vec<f32> {
        math::norm(
            x,
            self.w(&format!("{name}.weight")),
            self.w(&format!("{name}.bias")),
        )
    }
    fn ff(&self, name: &str, x: &[f32]) -> Vec<f32> {
        let mut h = self.linear(&format!("{name}.linear1"), x);
        math::silu(&mut h);
        self.linear(&format!("{name}.linear2"), &h)
    }
    pub(crate) fn subsample(&self, mel: &[f32]) -> Vec<f32> {
        let mut image = Image {
            t: mel.len() / self.fe.mels,
            f: self.fe.mels,
            c: 1,
            data: mel.to_vec(),
        };
        image = self.conv2d("encoder.pre_encode.conv.0", &image, true, false);
        for x in &mut image.data {
            *x = x.max(0.);
        }
        for (dw, pw) in [(2, 3), (5, 6)] {
            image = self.conv2d(&format!("encoder.pre_encode.conv.{dw}"), &image, true, true);
            image = self.conv2d(
                &format!("encoder.pre_encode.conv.{pw}"),
                &image,
                false,
                false,
            );
            for x in &mut image.data {
                *x = x.max(0.);
            }
        }
        // NeMo flattens channel then frequency, with frequency contiguous.
        let mut flat = vec![0.; image.data.len()];
        for t in 0..image.t {
            for c in 0..image.c {
                for f in 0..image.f {
                    flat[t * image.c * image.f + c * image.f + f] =
                        image.data[(t * image.f + f) * image.c + c];
                }
            }
        }
        self.linear("encoder.pre_encode.out", &flat)
    }
    fn conv2d(&self, name: &str, x: &Image, strided: bool, dw: bool) -> Image {
        let wt = &self.weights.tensors[&format!("{name}.weight")];
        let k = if strided { 3 } else { 1 };
        let stride = if strided { 2 } else { 1 };
        let out_c = wt.dims[3];
        let out_t = if strided { x.t / 2 + 1 } else { x.t };
        let out_f = if strided { x.f / 2 + 1 } else { x.f };
        let bias = self.w(&format!("{name}.bias"));
        let pad = if strided { 2 } else { 0 };
        let mut data = vec![0.; out_t * out_f * out_c];
        if !strided {
            data = math::linear(&x.data, &wt.data, x.c, out_c);
            for p in data.chunks_exact_mut(out_c) {
                math::add(p, bias, 1.);
            }
        } else {
            for t in 0..out_t {
                for f in 0..out_f {
                    for c in 0..out_c {
                        let mut sum = bias[c];
                        for df in 0..k {
                            for dt in 0..k {
                                let it = (t * stride + dt) as isize - pad;
                                let iff = (f * stride + df) as isize - pad;
                                if it < 0 || iff < 0 || it as usize >= x.t || iff as usize >= x.f {
                                    continue;
                                }
                                let base = (it as usize * x.f + iff as usize) * x.c;
                                if dw {
                                    sum += x.data[base + c] * wt.data[c * k * k + dt * k + df];
                                } else {
                                    for ic in 0..x.c {
                                        sum += x.data[base + ic]
                                            * wt.data[((c * x.c + ic) * k + dt) * k + df];
                                    }
                                }
                            }
                        }
                        data[(t * out_f + f) * out_c + c] = sum;
                    }
                }
            }
        }
        Image {
            t: out_t,
            f: out_f,
            c: out_c,
            data,
        }
    }
    pub(crate) fn encode(
        &self,
        mel: &[f32],
        prompt: usize,
        right: usize,
        mut cache: Option<&mut EncoderCache>,
    ) -> Result<Vec<f32>> {
        #[cfg(feature = "metal")]
        if let Some(metal) = &self.metal {
            return metal.encode(self, mel, prompt, right, cache);
        }
        let d = self.cfg.d;
        let mut x = self.subsample(mel);
        if cache.is_some() {
            x.drain(..2 * d);
        }
        let frames = x.len() / d;
        let pos_max = if cache.is_some() {
            self.cfg.left + frames - 1
        } else {
            self.cfg.left + right
        };
        let pos_min = if cache.is_some() { frames - 1 } else { right };
        let pe = self.position(pos_max, pos_min);
        for layer in 0..self.cfg.layers {
            let name = format!("encoder.layers.{layer}");
            let n = self.norm(&format!("{name}.norm_feed_forward1"), &x);
            math::add(&mut x, &self.ff(&format!("{name}.feed_forward1"), &n), 0.5);
            let n = self.norm(&format!("{name}.norm_self_att"), &x);
            let c = cache.as_deref_mut().map(|a| &mut a.layers[layer]);
            let att = self.attention(&format!("{name}.self_attn"), &n, &pe, pos_max, right, c);
            math::add(&mut x, &att, 1.);
            let n = self.norm(&format!("{name}.norm_conv"), &x);
            let c = cache.as_deref_mut().map(|a| &mut a.layers[layer]);
            let conv = self.conv1d(&format!("{name}.conv"), &n, c);
            math::add(&mut x, &conv, 1.);
            let n = self.norm(&format!("{name}.norm_feed_forward2"), &x);
            math::add(&mut x, &self.ff(&format!("{name}.feed_forward2"), &n), 0.5);
            x = self.norm(&format!("{name}.norm_out"), &x);
        }
        if let Some(c) = cache {
            c.filled = (c.filled + frames).min(self.cfg.left);
        }
        let mut cat = vec![0.; frames * (d + self.cfg.prompts)];
        for t in 0..frames {
            cat[t * (d + self.cfg.prompts)..t * (d + self.cfg.prompts) + d]
                .copy_from_slice(&x[t * d..(t + 1) * d]);
            cat[t * (d + self.cfg.prompts) + d + prompt] = 1.;
        }
        let mut h = self.linear("prompt_kernel.0", &cat);
        for a in &mut h {
            *a = a.max(0.);
        }
        Ok(self.linear("joint.enc", &self.linear("prompt_kernel.2", &h)))
    }
    fn position(&self, max: usize, min: usize) -> Vec<f32> {
        let pe = &self.weights.tensors["encoder.pos_enc.pe"];
        let center = pe.dims[1] / 2;
        let start = center - max;
        let end = center + min + 1;
        pe.data[start * self.cfg.d..end * self.cfg.d].to_vec()
    }
    fn attention(
        &self,
        name: &str,
        x: &[f32],
        pe: &[f32],
        pos_max: usize,
        right: usize,
        cache: Option<&mut LayerCache>,
    ) -> Vec<f32> {
        let d = self.cfg.d;
        let dk = d / self.cfg.heads;
        let t = x.len() / d;
        let mut q = self.linear(&format!("{name}.linear_q"), x);
        let k = self.linear(&format!("{name}.linear_k"), x);
        let v = self.linear(&format!("{name}.linear_v"), x);
        let mut projected = None;
        if let Some(ref c) = cache {
            if c.pos.is_empty() {
                projected = Some(self.linear(&format!("{name}.linear_pos"), pe));
            }
        } else {
            projected = Some(self.linear(&format!("{name}.linear_pos"), pe));
        }
        let u = self.w(&format!("{name}.pos_bias_u"));
        let vb = self.w(&format!("{name}.pos_bias_v"));
        let mut qp = q.clone();
        for ti in 0..t {
            for c in 0..d {
                q[ti * d + c] += u[c];
                qp[ti * d + c] += vb[c];
            }
        }
        let cached = cache.is_some();
        let left = if cached { self.cfg.left } else { 0 };
        let kv = left + t;
        let mut saved = None;
        let (keys, values, valid) = if let Some(c) = cache {
            if let Some(p) = projected.take() {
                c.pos = p;
            }
            saved = Some(&c.pos);
            let valid = c.filled;
            let mut kk = c.k.clone();
            kk.extend_from_slice(&k);
            let mut vv = c.v.clone();
            vv.extend_from_slice(&v);
            c.k.copy_from_slice(&kk[t * d..(t + left) * d]);
            c.v.copy_from_slice(&vv[t * d..(t + left) * d]);
            c.filled = (valid + t).min(left);
            (kk, vv, valid)
        } else {
            (k, v, 0)
        };
        let p = saved.unwrap_or_else(|| projected.as_ref().unwrap());
        let mut context = vec![0.; t * d];
        let scale = (dk as f32).sqrt().recip();
        let width = if cached {
            kv
        } else {
            ((self.cfg.left / (right + 1) + 1) * (right + 1)).min(t)
        };
        let mut scores = vec![0.; width];
        for ti in 0..t {
            let (first, last) = if cached {
                (left - valid, kv)
            } else {
                let chunk = right + 1;
                let qc = ti / chunk;
                (
                    qc.saturating_sub(self.cfg.left / chunk) * chunk,
                    ((qc + 1) * chunk).min(t),
                )
            };
            let scores = &mut scores[..last - first];
            for h in 0..self.cfg.heads {
                let hs = h * dk;
                let mut max = f32::NEG_INFINITY;
                for j in first..last {
                    let pi = pos_max + j - left - ti;
                    let qi = ti * d + hs;
                    let ki = j * d + hs;
                    let pp = pi * d + hs;
                    let s = math::dot(&q[qi..qi + dk], &keys[ki..ki + dk])
                        + math::dot(&qp[qi..qi + dk], &p[pp..pp + dk]);
                    scores[j - first] = s * scale;
                    max = max.max(scores[j - first]);
                }
                let mut sum = 0.;
                for s in scores.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                for j in first..last {
                    let w = scores[j - first] / sum;
                    for a in 0..dk {
                        context[ti * d + hs + a] += w * values[j * d + hs + a];
                    }
                }
            }
        }
        self.linear(&format!("{name}.linear_out"), &context)
    }
    fn conv1d(&self, name: &str, x: &[f32], cache: Option<&mut LayerCache>) -> Vec<f32> {
        let d = self.cfg.d;
        let t = x.len() / d;
        let kernel = self.cfg.kernel;
        let gates = self.linear(&format!("{name}.pointwise_conv1"), x);
        let mut glu = vec![0.; t * d];
        for i in 0..t {
            for c in 0..d {
                glu[i * d + c] = gates[i * 2 * d + c] * math::sigmoid(gates[i * 2 * d + d + c]);
            }
        }
        let mut past = if let Some(ref c) = cache {
            c.conv.clone()
        } else {
            vec![0.; (kernel - 1) * d]
        };
        past.extend_from_slice(&glu);
        if let Some(c) = cache {
            c.conv.copy_from_slice(&past[t * d..(t + kernel - 1) * d]);
        }
        let w = self.w(&format!("{name}.depthwise_conv.weight"));
        let mut y = vec![0.; t * d];
        for i in 0..t {
            for c in 0..d {
                for k in 0..kernel {
                    y[i * d + c] += past[(i + k) * d + c] * w[c * kernel + k];
                }
            }
        }
        if let Some(b) = self
            .weights
            .tensors
            .get(&format!("{name}.depthwise_conv.bias"))
        {
            for frame in y.chunks_exact_mut(d) {
                math::add(frame, &b.data, 1.);
            }
        }
        y = self.norm(&format!("{name}.batch_norm"), &y);
        math::silu(&mut y);
        self.linear(&format!("{name}.pointwise_conv2"), &y)
    }
}
struct Image {
    t: usize,
    f: usize,
    c: usize,
    data: Vec<f32>,
}
pub(crate) struct LayerCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub conv: Vec<f32>,
    pub filled: usize,
    pub pos: Vec<f32>,
}
pub(crate) struct EncoderCache {
    layers: Vec<LayerCache>,
    filled: usize,
    #[cfg(feature = "metal")]
    pub metal: Option<crate::metal::MetalCache>,
}
impl EncoderCache {
    pub fn new(c: &Config) -> Self {
        Self {
            layers: (0..c.layers)
                .map(|_| LayerCache {
                    k: vec![0.; c.left * c.d],
                    v: vec![0.; c.left * c.d],
                    conv: vec![0.; (c.kernel - 1) * c.d],
                    filled: 0,
                    pos: Vec::new(),
                })
                .collect(),
            filled: 0,
            #[cfg(feature = "metal")]
            metal: None,
        }
    }
}

// Both the CPU and Metal paths index these tensors directly. Check every
// layout once, before any data can reach BLAS, SIMD or a GPU command buffer.
impl Config {
    fn validate_tensors(&self, g: &Gguf) -> Result<()> {
        let shape = |name: &str, dims: &[usize]| -> Result<()> {
            let tensor = g.tensor(name)?;
            if tensor.dims != dims {
                return Err(invalid(format!(
                    "{name}: expected {dims:?}, got {:?}",
                    tensor.dims
                )));
            }
            Ok(())
        };
        let layer = |name: &str, dims: &[usize], bias: bool| -> Result<()> {
            shape(&format!("{name}.weight"), dims)?;
            let key = format!("{name}.bias");
            if bias || g.tensors.contains_key(&key) {
                shape(&key, &[dims[dims.len() - 1]])?;
            }
            Ok(())
        };
        let d = self.d;
        shape("encoder.pos_enc.pe", &[d, 9999])?;
        for i in [0, 2, 5] {
            layer(
                &format!("encoder.pre_encode.conv.{i}"),
                &[3, 3, 1, 256],
                true,
            )?;
        }
        for i in [3, 6] {
            layer(
                &format!("encoder.pre_encode.conv.{i}"),
                &[1, 1, 256, 256],
                true,
            )?;
        }
        layer("encoder.pre_encode.out", &[17 * 256, d], true)?;
        for i in 0..self.layers {
            let base = format!("encoder.layers.{i}");
            for name in [
                "norm_feed_forward1",
                "norm_feed_forward2",
                "norm_self_att",
                "norm_conv",
                "norm_out",
                "conv.batch_norm",
            ] {
                layer(&format!("{base}.{name}"), &[d], true)?;
            }
            for j in [1, 2] {
                layer(
                    &format!("{base}.feed_forward{j}.linear1"),
                    &[d, 4 * d],
                    false,
                )?;
                layer(
                    &format!("{base}.feed_forward{j}.linear2"),
                    &[4 * d, d],
                    false,
                )?;
            }
            for name in ["q", "k", "v", "pos", "out"] {
                layer(&format!("{base}.self_attn.linear_{name}"), &[d, d], false)?;
            }
            for name in ["u", "v"] {
                shape(
                    &format!("{base}.self_attn.pos_bias_{name}"),
                    &[d / self.heads, self.heads],
                )?;
            }
            layer(&format!("{base}.conv.pointwise_conv1"), &[d, 2 * d], false)?;
            layer(
                &format!("{base}.conv.depthwise_conv"),
                &[self.kernel, 1, d],
                false,
            )?;
            layer(&format!("{base}.conv.pointwise_conv2"), &[d, d], false)?;
        }
        layer("prompt_kernel.0", &[d + self.prompts, 2 * d], true)?;
        layer("prompt_kernel.2", &[2 * d, d], true)?;
        let h = self.hidden;
        shape("decoder.prediction.embed.weight", &[h, self.blank + 1])?;
        for i in 0..self.rnn_layers {
            for name in ["ih", "hh"] {
                layer(
                    &format!("decoder.prediction.dec_rnn.lstm.{name}_l{i}"),
                    &[h, 4 * h],
                    true,
                )?;
            }
        }
        layer("joint.pred", &[h, self.joint], true)?;
        layer("joint.enc", &[d, self.joint], true)?;
        layer("joint.joint_net.2", &[self.joint, self.blank + 1], true)
    }
}

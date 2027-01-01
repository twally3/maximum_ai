//! Qwen grouped-query attention, RoPE, and cached autoregressive transformers.
use crate::{
    Result,
    checkpoint::Weights,
    invalid,
    json::Value,
    nn::{self, Matrix},
};

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub theta: f32,
    pub window: Option<usize>,
    pub activation: String,
}
impl Config {
    pub fn read(value: &Value) -> Result<Self> {
        let hidden = value.get("hidden_size")?.usize()?;
        let heads = value.get("num_attention_heads")?.usize()?;
        if heads == 0 {
            return Err(invalid("zero attention heads"));
        }
        let kv_heads = value.size_or("num_key_value_heads", heads)?;
        let head_dim = value.size_or("head_dim", hidden / heads)?;
        if kv_heads == 0 || heads % kv_heads != 0 || head_dim == 0 || head_dim % 2 != 0 {
            return Err(invalid("invalid attention dimensions"));
        }
        if let Some(rope) = value.optional("rope_scaling")
            && let Some(kind) = rope.optional("rope_type").or_else(|| rope.optional("type"))
            && kind.string()? != "default"
        {
            return Err(invalid(
                "this checkpoint requires a non-default RoPE scaling algorithm",
            ));
        }
        let window = match value.optional("sliding_window") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.usize()?),
        };
        Ok(Self {
            hidden,
            intermediate: value.get("intermediate_size")?.usize()?,
            layers: value.get("num_hidden_layers")?.usize()?,
            heads,
            kv_heads,
            head_dim,
            eps: value.float_or("rms_norm_eps", value.float_or("norm_eps", 1e-5)?)? as f32,
            theta: value.float_or("rope_theta", 10000.)? as f32,
            window,
            activation: value.get("hidden_act")?.string()?.to_owned(),
        })
    }
}

#[derive(Default)]
struct LayerCache {
    keys: Vec<f32>,
    values: Vec<f32>,
    start: usize,
    position: usize,
    #[cfg(feature = "metal")]
    gpu: Option<GpuCache>,
}
#[cfg(feature = "metal")]
struct GpuCache {
    keys: crate::metal::Buffer,
    values: crate::metal::Buffer,
    capacity: usize,
}
pub struct Cache {
    layers: Vec<LayerCache>,
    pub position: usize,
}
impl Cache {
    pub fn new(layers: usize) -> Self {
        Self {
            layers: (0..layers).map(|_| LayerCache::default()).collect(),
            position: 0,
        }
    }
}

pub struct Transformer {
    pub config: Config,
    pub prefix: String,
    pub qk_norm: bool,
    pub layer_scale: bool,
    pub gated_mlp: bool,
    pub layer_norm: bool,
    frequencies: Option<Vec<f32>>,
}
impl Transformer {
    pub fn qwen(config: Config, prefix: impl Into<String>) -> Self {
        Self {
            config,
            prefix: prefix.into(),
            qk_norm: true,
            layer_scale: false,
            gated_mlp: true,
            layer_norm: false,
            frequencies: None,
        }
    }
    /// Override the default RoPE schedule for a model sharing Qwen layers.
    pub fn set_frequencies(&mut self, values: Vec<f32>) -> Result<()> {
        if values.len() != self.config.head_dim / 2 || !values.iter().all(|x| x.is_finite()) {
            return Err(invalid("invalid rotary frequencies"));
        }
        self.frequencies = Some(values);
        Ok(())
    }
    fn frequencies(&self) -> Vec<f32> {
        let dim = self.config.head_dim;
        self.frequencies.clone().unwrap_or_else(|| {
            (0..dim / 2)
                .map(|i| self.config.theta.powf(-((2 * i) as f32) / dim as f32))
                .collect()
        })
    }
    fn normalize(&self, weights: &Weights, prefix: &str, x: &Matrix) -> Result<Matrix> {
        nn::norm_weight(
            x,
            weights.get(&format!("{prefix}.weight"))?,
            if self.layer_norm {
                Some(weights.get(&format!("{prefix}.bias"))?)
            } else {
                None
            },
            self.config.eps,
            x.cols,
        )
    }
    pub fn forward(&self, weights: &Weights, input: &Matrix, cache: &mut Cache) -> Result<Matrix> {
        if input.cols != self.config.hidden || cache.layers.len() != self.config.layers {
            return Err(invalid("transformer input/cache mismatch"));
        }
        let mut hidden = input.clone();
        let start_position = cache.position;
        #[cfg(feature = "metal")]
        let angles = if weights.metal {
            let dim = self.config.head_dim;
            let frequencies = self.frequencies();
            let mut table = Vec::with_capacity(input.rows * dim);
            for t in 0..input.rows {
                for &f in &frequencies {
                    let (s, c) = ((start_position + t) as f32 * f).sin_cos();
                    table.push(s);
                    table.push(c);
                }
            }
            Some(crate::metal::Buffer::floats(&table)?)
        } else {
            None
        };
        for (layer, layer_cache) in cache.layers.iter_mut().enumerate() {
            let prefix = format!("{}.layers.{layer}", self.prefix);
            let normalized =
                self.normalize(weights, &format!("{prefix}.input_layernorm"), &hidden)?;
            let attention = self.attention(
                weights,
                &format!("{prefix}.self_attn"),
                &normalized,
                layer_cache,
                start_position,
                #[cfg(feature = "metal")]
                angles.as_ref(),
            )?;
            self.finish_layer(weights, &prefix, &mut hidden, attention)?;
        }
        cache.position += input.rows;
        // Mimi's transformer has no final norm; Qwen's transformers do.
        if weights
            .optional(&format!("{}.norm.weight", self.prefix))
            .is_some()
        {
            self.normalize(weights, &format!("{}.norm", self.prefix), &hidden)
        } else {
            Ok(hidden)
        }
    }
    pub fn forward_batch(
        &self,
        weights: &Weights,
        inputs: &[Matrix],
        caches: &mut [&mut Cache],
    ) -> Result<Vec<Matrix>> {
        if inputs.is_empty()
            || inputs.len() != caches.len()
            || inputs.iter().any(|x| x.cols != self.config.hidden)
            || caches.iter().any(|c| c.layers.len() != self.config.layers)
        {
            return Err(invalid("transformer batch/cache mismatch"));
        }
        if inputs.len() == 1 {
            return Ok(vec![self.forward(weights, &inputs[0], caches[0])?]);
        }
        let mut hidden = Matrix::zeros(0, self.config.hidden);
        for x in inputs {
            hidden.append(x)?;
        }
        let positions: Vec<_> = caches.iter().map(|c| c.position).collect();
        #[cfg(feature = "metal")]
        let mut angles = Vec::with_capacity(inputs.len());
        #[cfg(feature = "metal")]
        for (x, &position) in inputs.iter().zip(&positions) {
            if weights.metal {
                let dim = self.config.head_dim;
                let mut table = Vec::with_capacity(x.rows * dim);
                let frequencies = self.frequencies();
                for t in 0..x.rows {
                    for &f in &frequencies {
                        let (s, c) = ((position + t) as f32 * f).sin_cos();
                        table.extend_from_slice(&[s, c]);
                    }
                }
                angles.push(Some(crate::metal::Buffer::floats(&table)?));
            } else {
                angles.push(None);
            }
        }
        // Each sequence owns a separate cache for the same layer.
        #[allow(clippy::needless_range_loop)]
        for layer in 0..self.config.layers {
            let prefix = format!("{}.layers.{layer}", self.prefix);
            let normalized =
                self.normalize(weights, &format!("{prefix}.input_layernorm"), &hidden)?;
            let attention_prefix = format!("{prefix}.self_attn");
            let q = nn::project(weights, &format!("{attention_prefix}.q_proj"), &normalized)?;
            let k = nn::project(weights, &format!("{attention_prefix}.k_proj"), &normalized)?;
            let v = nn::project(weights, &format!("{attention_prefix}.v_proj"), &normalized)?;
            let mut attention = Matrix::zeros(0, q.cols);
            let mut offset = 0;
            for index in 0..inputs.len() {
                let end = offset + inputs[index].rows;
                let part = self.attend(
                    weights,
                    &attention_prefix,
                    q.slice_rows(offset, end),
                    k.slice_rows(offset, end),
                    v.slice_rows(offset, end),
                    &mut caches[index].layers[layer],
                    positions[index],
                    #[cfg(feature = "metal")]
                    angles[index].as_ref(),
                )?;
                attention.append(&part)?;
                offset = end;
            }
            let attention =
                nn::project(weights, &format!("{attention_prefix}.o_proj"), &attention)?;
            self.finish_layer(weights, &prefix, &mut hidden, attention)?;
        }
        for (cache, input) in caches.iter_mut().zip(inputs) {
            cache.position += input.rows;
        }
        if weights
            .optional(&format!("{}.norm.weight", self.prefix))
            .is_some()
        {
            hidden = self.normalize(weights, &format!("{}.norm", self.prefix), &hidden)?;
        }
        let mut offset = 0;
        Ok(inputs
            .iter()
            .map(|x| {
                let out = hidden.slice_rows(offset, offset + x.rows);
                offset += x.rows;
                out
            })
            .collect())
    }
    fn finish_layer(
        &self,
        weights: &Weights,
        prefix: &str,
        hidden: &mut Matrix,
        mut attention: Matrix,
    ) -> Result<()> {
        if self.layer_scale {
            attention
                .scale_weight(weights.get(&format!("{prefix}.self_attn_layer_scale.scale"))?)?;
        }
        hidden.add(&attention)?;
        let normalized = self.normalize(
            weights,
            &format!("{prefix}.post_attention_layernorm"),
            hidden,
        )?;
        let mut mlp = if self.gated_mlp {
            let mut gate = nn::project(weights, &format!("{prefix}.mlp.gate_proj"), &normalized)?;
            nn::activation(&mut gate, &self.config.activation)?;
            let up = nn::project(weights, &format!("{prefix}.mlp.up_proj"), &normalized)?;
            if gate.data.len() != up.data.len() {
                return Err(invalid("MLP shape mismatch"));
            }
            gate.multiply(&up)?;
            nn::project(weights, &format!("{prefix}.mlp.down_proj"), &gate)?
        } else {
            let mut up = nn::project(weights, &format!("{prefix}.mlp.fc1"), &normalized)?;
            nn::activation(&mut up, &self.config.activation)?;
            nn::project(weights, &format!("{prefix}.mlp.fc2"), &up)?
        };
        if self.layer_scale {
            mlp.scale_weight(weights.get(&format!("{prefix}.mlp_layer_scale.scale"))?)?;
        }
        hidden.add(&mlp)?;
        Ok(())
    }
    fn attention(
        &self,
        weights: &Weights,
        prefix: &str,
        x: &Matrix,
        cache: &mut LayerCache,
        position: usize,
        #[cfg(feature = "metal")] angles: Option<&crate::metal::Buffer>,
    ) -> Result<Matrix> {
        let q = nn::project(weights, &format!("{prefix}.q_proj"), x)?;
        let k = nn::project(weights, &format!("{prefix}.k_proj"), x)?;
        let v = nn::project(weights, &format!("{prefix}.v_proj"), x)?;
        let output = self.attend(
            weights,
            prefix,
            q,
            k,
            v,
            cache,
            position,
            #[cfg(feature = "metal")]
            angles,
        )?;
        nn::project(weights, &format!("{prefix}.o_proj"), &output)
    }
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        weights: &Weights,
        prefix: &str,
        mut q: Matrix,
        mut k: Matrix,
        v: Matrix,
        cache: &mut LayerCache,
        position: usize,
        #[cfg(feature = "metal")] angles: Option<&crate::metal::Buffer>,
    ) -> Result<Matrix> {
        let c = &self.config;
        if q.cols != c.heads * c.head_dim
            || k.cols != c.kv_heads * c.head_dim
            || v.cols != k.cols
            || cache.position != position
        {
            return Err(invalid("attention/cache shape mismatch"));
        }
        if self.qk_norm {
            q = nn::norm_weight(
                &q,
                weights.get(&format!("{prefix}.q_norm.weight"))?,
                None,
                c.eps,
                c.head_dim,
            )?;
            k = nn::norm_weight(
                &k,
                weights.get(&format!("{prefix}.k_norm.weight"))?,
                None,
                c.eps,
                c.head_dim,
            )?;
        }
        #[cfg(feature = "metal")]
        if let Some(angles) = angles {
            use crate::metal::{Buffer, Data, Params, run};
            for tensor in [&mut q, &mut k] {
                let out = Buffer::allocate(tensor.data.len() * 4)?;
                run(
                    "rotary",
                    &Params::ints(&[tensor.data.len(), tensor.cols, c.head_dim]),
                    &[tensor.data.gpu()?, angles, &out],
                    [tensor.data.len(), 1, 1],
                    [256, 1, 1],
                )?;
                tensor.data = Data::device(out);
            }
            let width = k.cols;
            let length = position + q.rows;
            if cache.gpu.as_ref().is_none_or(|g| g.capacity < length) {
                let capacity = length.max(16).next_power_of_two();
                let keys = Buffer::allocate(capacity * width * 4)?;
                let values = Buffer::allocate(capacity * width * 4)?;
                if let Some(old) = &cache.gpu {
                    crate::metal::copy(&old.keys.view(0, position * width * 4), &keys)?;
                    crate::metal::copy(&old.values.view(0, position * width * 4), &values)?;
                }
                cache.gpu = Some(GpuCache {
                    keys,
                    values,
                    capacity,
                });
            }
            let gpu = cache.gpu.as_ref().unwrap();
            crate::metal::copy(
                k.data.gpu()?,
                &gpu.keys.view(position * width * 4, q.rows * width * 4),
            )?;
            crate::metal::copy(
                v.data.gpu()?,
                &gpu.values.view(position * width * 4, q.rows * width * 4),
            )?;
            cache.position = length;
            let scores = Buffer::allocate(q.rows * c.heads * length * 4)?;
            let output = Buffer::allocate(q.rows * q.cols * 4)?;
            let p = Params::ints(&[
                q.rows,
                c.heads,
                c.kv_heads,
                c.head_dim,
                length,
                position,
                c.window.unwrap_or(0),
            ]);
            let lanes = crate::metal::width("attention_scores")?;
            // Each SIMD group computes four scores. Pack several groups
            // together to avoid a threadgroup per key on long prompts.
            let tiles = length.div_ceil(4);
            run(
                "attention_scores",
                &p,
                &[q.data.gpu()?, &gpu.keys, &scores],
                [lanes, tiles, q.rows * c.heads],
                [lanes, tiles.min(256 / lanes), 1],
            )?;
            run(
                "attention_softmax",
                &p,
                &[&scores],
                [lanes, q.rows * c.heads, 1],
                [lanes, 1, 1],
            )?;
            run(
                "attention_values",
                &p,
                &[&scores, &gpu.values, &output],
                [c.head_dim, q.rows * c.heads, 1],
                [c.head_dim, 1, 1],
            )?;
            return Ok(Matrix::device(q.rows, q.cols, output));
        }
        let freq = self.frequencies();
        rope(&mut q, c.head_dim, &freq, position);
        rope(&mut k, c.head_dim, &freq, position);
        let width = k.cols;
        cache.keys.extend_from_slice(&k.data);
        cache.values.extend_from_slice(&v.data);
        cache.position += q.rows;
        let mut output = Matrix::zeros(q.rows, q.cols);
        let mut scores = Vec::new();
        for t in 0..q.rows {
            let end = position + t + 1;
            let start = c
                .window
                .map_or(cache.start, |w| end.saturating_sub(w).max(cache.start));
            for head in 0..c.heads {
                let kv = head / (c.heads / c.kv_heads);
                let query = &q.row(t)[head * c.head_dim..(head + 1) * c.head_dim];
                scores.clear();
                for s in start..end {
                    let key = &cache.keys[(s - cache.start) * width + kv * c.head_dim
                        ..(s - cache.start) * width + (kv + 1) * c.head_dim];
                    scores.push(
                        query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>()
                            / (c.head_dim as f32).sqrt(),
                    );
                }
                nn::softmax(&mut scores);
                let out = &mut output.data
                    [t * q.cols + head * c.head_dim..t * q.cols + (head + 1) * c.head_dim];
                for (index, &probability) in scores.iter().enumerate() {
                    let s = start + index;
                    let value = &cache.values[(s - cache.start) * width + kv * c.head_dim
                        ..(s - cache.start) * width + (kv + 1) * c.head_dim];
                    for (o, v) in out.iter_mut().zip(value) {
                        *o += probability * v;
                    }
                }
            }
        }
        if let Some(window) = c.window {
            let retain_from = cache.position.saturating_sub(window);
            if retain_from > cache.start {
                let remove = (retain_from - cache.start) * width;
                cache.keys.drain(..remove);
                cache.values.drain(..remove);
                cache.start = retain_from;
            }
        }
        Ok(output)
    }
}
fn rope(x: &mut Matrix, dim: usize, frequencies: &[f32], position: usize) {
    let half = dim / 2;
    for t in 0..x.rows {
        for head in x.data[t * x.cols..(t + 1) * x.cols].chunks_mut(dim) {
            for i in 0..half {
                let angle = (position + t) as f32 * frequencies[i];
                let (sin, cos) = angle.sin_cos();
                let a = head[i];
                let b = head[i + half];
                head[i] = a * cos - b * sin;
                head[i + half] = b * cos + a * sin;
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Sampling {
    pub do_sample: bool,
    pub top_k: usize,
    pub top_p: f32,
    pub temperature: f32,
    pub repetition_penalty: f32,
}
impl Default for Sampling {
    fn default() -> Self {
        Self {
            do_sample: true,
            top_k: 50,
            top_p: 1.,
            temperature: 0.9,
            repetition_penalty: 1.05,
        }
    }
}
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e3779b97f4a7c15 } else { seed })
    }
    pub(crate) fn uniform(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        ((x.wrapping_mul(2685821657736338717) >> 11) as f64) * (1. / 9007199254740992.)
    }
}
#[cfg(feature = "metal")]
pub(crate) fn sample_device(
    logits: &Matrix,
    settings: &Sampling,
    rng: &mut Rng,
    ids: &crate::metal::Buffer,
    slot: usize,
) -> Result<()> {
    if settings.temperature <= 0.
        || settings.repetition_penalty <= 0.
        || !(0. < settings.top_p && settings.top_p <= 1.)
    {
        return Err(invalid("invalid sampling settings"));
    }
    use crate::metal::{Buffer, Params, run};
    let count = logits.data.len();
    if !settings.do_sample {
        let width = crate::metal::width("sample_greedy")?;
        run(
            "sample_greedy",
            &Params::ints(&[count, slot]),
            &[logits.data.gpu()?, ids],
            [width, 1, 1],
            [width, 1, 1],
        )?;
        return Ok(());
    }
    let sorted = Buffer::allocate(count * 4)?;
    let ranked = Buffer::allocate(count * 4)?;
    let probabilities = Buffer::allocate(count * 4)?;
    let mut p = Params::ints(&[count, settings.top_k, usize::from(settings.do_sample), slot]);
    p.f[0] = settings.temperature;
    p.f[1] = settings.top_p;
    p.u[8] = count.next_power_of_two() as u32;
    if settings.do_sample {
        let u = rng.uniform().to_bits();
        p.u[16] = u as u32;
        p.u[17] = (u >> 32) as u32;
    }
    run(
        if count <= 4096 {
            "sample_sort"
        } else {
            "sample_rank"
        },
        &p,
        &[logits.data.gpu()?, &sorted, &ranked],
        [if count <= 4096 { 256 } else { count }, 1, 1],
        [256, 1, 1],
    )?;
    let lanes = crate::metal::width("sample_choose")?;
    run(
        "sample_choose",
        &p,
        &[logits.data.gpu()?, &sorted, &ranked, &probabilities, ids],
        [lanes, 1, 1],
        [lanes, 1, 1],
    )
}
pub fn sample(
    logits: &[f32],
    settings: &Sampling,
    history: &[usize],
    rng: &mut Rng,
) -> Result<usize> {
    if settings.temperature <= 0.
        || settings.repetition_penalty <= 0.
        || !(0. < settings.top_p && settings.top_p <= 1.)
    {
        return Err(invalid("invalid sampling settings"));
    }
    let mut scores = logits.to_vec();
    let unique: std::collections::BTreeSet<_> = history.iter().copied().collect();
    for id in unique {
        if let Some(value) = scores.get_mut(id) {
            if *value < 0. {
                *value *= settings.repetition_penalty;
            } else {
                *value /= settings.repetition_penalty;
            }
        }
    }
    if scores.iter().any(|x| x.is_nan() || *x == f32::INFINITY) {
        return Err(invalid("nonfinite model logits"));
    }
    let mut ranked: Vec<_> = scores
        .into_iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if ranked.is_empty() {
        return Err(invalid("all tokens suppressed"));
    }
    if !settings.do_sample {
        return Ok(ranked[0].0);
    }
    if settings.top_k > 0 && ranked.len() > settings.top_k {
        let threshold = ranked[settings.top_k - 1].1;
        ranked.retain(|(_, v)| *v >= threshold);
    }
    let mut probabilities: Vec<_> = ranked
        .iter()
        .map(|(_, s)| s / settings.temperature)
        .collect();
    nn::softmax(&mut probabilities);
    if settings.top_p < 1. {
        // HF removes the lowest-probability tail whose cumulative mass <= 1-p.
        let mut low_mass = 0.;
        let mut retain = probabilities.len();
        for index in (1..probabilities.len()).rev() {
            if low_mass + probabilities[index] <= 1. - settings.top_p {
                low_mass += probabilities[index];
                retain = index;
            } else {
                break;
            }
        }
        ranked.truncate(retain);
        probabilities.truncate(retain);
    }
    let total = probabilities.iter().sum::<f32>() as f64;
    let mut target = rng.uniform() * total;
    for ((id, _), p) in ranked.iter().zip(probabilities) {
        target -= p as f64;
        if target <= 0. {
            return Ok(*id);
        }
    }
    Ok(ranked.last().unwrap().0)
}

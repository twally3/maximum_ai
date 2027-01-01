//! Qwen3-TTS 12 Hz Mimi encoder, residual quantizers, and waveform decoder.
use crate::{
    Result,
    audio::Audio,
    checkpoint::Weights,
    invalid,
    json::Value,
    nn::{self, Matrix},
    transformer::{Cache, Config, Transformer},
};

// Left context used by both streaming and offline waveform decoding.
const DECODE_CONTEXT: usize = 25;
const DECODE_CHUNK: usize = 300;

#[derive(Clone, Debug)]
pub struct AudioCodes {
    pub frames: usize,
    pub quantizers: usize,
    pub data: Vec<usize>,
}
impl AudioCodes {
    pub fn new(frames: usize, quantizers: usize, data: Vec<usize>) -> Result<Self> {
        if quantizers == 0 || frames.checked_mul(quantizers) != Some(data.len()) {
            return Err(invalid("audio code shape mismatch"));
        }
        Ok(Self {
            frames,
            quantizers,
            data,
        })
    }
    pub fn frame(&self, index: usize) -> &[usize] {
        &self.data[index * self.quantizers..(index + 1) * self.quantizers]
    }
    pub fn slice(&self, start: usize, end: usize) -> Self {
        Self {
            frames: end - start,
            quantizers: self.quantizers,
            data: self.data[start * self.quantizers..end * self.quantizers].to_vec(),
        }
    }
    /// Prepend up to DECODE_CONTEXT prior frames to the newly generated
    /// frames. Only the first windows need any of the reference audio.
    pub(crate) fn decode_window(&self, reference: Option<&Self>, start: usize) -> Result<Self> {
        let codes = self.slice(start.saturating_sub(DECODE_CONTEXT), self.frames);
        if let Some(reference) = reference.filter(|_| start < DECODE_CONTEXT) {
            let from = reference.frames.saturating_sub(DECODE_CONTEXT - start);
            let mut window = reference.slice(from, reference.frames);
            window.append(&codes)?;
            Ok(window)
        } else {
            Ok(codes)
        }
    }
    pub fn append(&mut self, other: &Self) -> Result<()> {
        if self.quantizers != other.quantizers {
            return Err(invalid("audio code group mismatch"));
        }
        self.frames += other.frames;
        self.data.extend_from_slice(&other.data);
        Ok(())
    }
    pub fn from_json(value: &Value) -> Result<Self> {
        let value = value.optional("audio_codes").unwrap_or(value);
        let rows = value.array()?;
        let quantizers = rows
            .first()
            .ok_or_else(|| invalid("empty audio codes"))?
            .array()?
            .len();
        let mut data = Vec::new();
        for row in rows {
            if row.array()?.len() != quantizers {
                return Err(invalid("ragged audio codes"));
            }
            for code in row.array()? {
                data.push(code.usize()?);
            }
        }
        Self::new(rows.len(), quantizers, data)
    }
}

pub struct Qwen3TTSTokenizer {
    weights: Weights,
    config: Value,
    encoder: Transformer,
    decoder: Transformer,
    pub input_sample_rate: u32,
    pub output_sample_rate: u32,
    pub downsample_rate: usize,
    pub upsample_rate: usize,
    pub quantizers: usize,
}
impl Qwen3TTSTokenizer {
    pub fn load(options: &crate::ModelOptions) -> Result<Self> {
        let metal = options.metal()?;
        let cache = checkpoints::Cache::workspace(options.local_files_only)?;
        Self::from_cache(&cache, &options.tokenizer, metal)
    }
    pub(crate) fn from_cache(
        cache: &checkpoints::Cache,
        source: &crate::Source,
        metal: bool,
    ) -> Result<Self> {
        let snapshot = source.resolve(cache, &crate::releases::TOKENIZER)?;
        let directory = snapshot.path();
        let config = crate::json::read(directory.join("config.json"))?;
        Self::from_weights(config, Weights::load(directory, metal)?)
    }
    /// Construct the codec from a verified bundled component.
    pub fn from_weights(config: Value, weights: Weights) -> Result<Self> {
        if config.get("model_type")?.string()? != "qwen3_tts_tokenizer_12hz" {
            return Err(invalid("expected Qwen3-TTS 12 Hz tokenizer checkpoint"));
        }
        let ec = config.get("encoder_config")?;
        let dc = config.get("decoder_config")?;
        if !ec.bool_or("use_causal_conv", true)? || ec.get("pad_mode")?.string()? != "constant" {
            return Err(invalid(
                "unsupported Mimi encoder convolution configuration",
            ));
        }
        let mut encoder = Transformer::qwen(Config::read(ec)?, "encoder.encoder_transformer");
        // Mimi uses create_causal_mask on its default eager/SDPA path;
        // its sliding_window setting is used only by FlashAttention.
        encoder.config.window = None;
        encoder.qk_norm = false;
        encoder.layer_scale = true;
        encoder.gated_mlp = false;
        encoder.layer_norm = true;
        let mut decoder = Transformer::qwen(Config::read(dc)?, "decoder.pre_transformer");
        decoder.qk_norm = false;
        decoder.layer_scale = true;
        let input_sample_rate = u32::try_from(config.get("input_sample_rate")?.usize()?)?;
        let output_sample_rate = u32::try_from(config.get("output_sample_rate")?.usize()?)?;
        let downsample_rate = config.get("encode_downsample_rate")?.usize()?;
        let upsample_rate = config.get("decode_upsample_rate")?.usize()?;
        let quantizers = config.get("encoder_valid_num_quantizers")?.usize()?;
        Ok(Self {
            weights,
            config,
            encoder,
            decoder,
            input_sample_rate,
            output_sample_rate,
            downsample_rate,
            upsample_rate,
            quantizers,
        })
    }
    pub fn encode(&self, audio: &Audio) -> Result<AudioCodes> {
        let audio = audio.resample(self.input_sample_rate)?;
        let ec = self.config.get("encoder_config")?;
        let mut hidden =
            Matrix::new(audio.samples.len(), 1, audio.samples)?.on_device(self.weights.metal);
        let length = hidden.rows;
        hidden = nn::causal_conv(
            &self.weights,
            "encoder.encoder.layers.0.conv",
            &hidden,
            1,
            1,
            1,
        )?;
        let mut layer = 1;
        let ratios = ec.get("upsampling_ratios")?.array()?;
        for ratio in ratios.iter().rev() {
            for residual in 0..ec.size_or("num_residual_layers", 1)? {
                let prefix = format!("encoder.encoder.layers.{layer}");
                let mut branch = hidden.clone();
                nn::activation(&mut branch, "elu")?;
                branch = nn::causal_conv(
                    &self.weights,
                    &format!("{prefix}.block.1.conv"),
                    &branch,
                    1,
                    ec.size_or("dilation_growth_rate", 2)?.pow(residual as u32),
                    1,
                )?;
                nn::activation(&mut branch, "elu")?;
                branch = nn::causal_conv(
                    &self.weights,
                    &format!("{prefix}.block.3.conv"),
                    &branch,
                    1,
                    1,
                    1,
                )?;
                if ec.bool_or("use_conv_shortcut", false)? {
                    hidden = nn::causal_conv(
                        &self.weights,
                        &format!("{prefix}.shortcut.conv"),
                        &hidden,
                        1,
                        1,
                        1,
                    )?;
                }
                hidden.add(&branch)?;
                layer += 1;
            }
            nn::activation(&mut hidden, "elu")?;
            layer += 1;
            hidden = nn::causal_conv(
                &self.weights,
                &format!("encoder.encoder.layers.{layer}.conv"),
                &hidden,
                ratio.usize()?,
                1,
                1,
            )?;
            layer += 1;
        }
        nn::activation(&mut hidden, "elu")?;
        layer += 1;
        hidden = nn::causal_conv(
            &self.weights,
            &format!("encoder.encoder.layers.{layer}.conv"),
            &hidden,
            1,
            1,
            1,
        )?;
        hidden = self.encoder.forward(
            &self.weights,
            &hidden,
            &mut Cache::new(self.encoder.config.layers),
        )?;
        // Mimi's frame-rate reduction has replication padding instead of zeros.
        let w = self.weights.get("encoder.downsample.conv.weight")?;
        let stride = 2;
        let left = w.shape[2] - stride;
        let right = (stride - hidden.rows % stride) % stride;
        let padded = hidden.pad_rows(left, right, false)?;
        hidden = nn::conv(
            &padded,
            w,
            self.weights.optional("encoder.downsample.conv.bias"),
            stride,
            1,
            1,
            0,
            0,
        )?;
        let semantic = ec.size_or("num_semantic_quantizers", 1)?;
        let mut codes = AudioCodes::new(
            hidden.rows,
            self.quantizers,
            vec![0; hidden.rows * self.quantizers],
        )?;
        self.encode_quantizers(
            "encoder.quantizer.semantic_residual_vector_quantizer",
            &hidden,
            0,
            semantic,
            &mut codes,
        )?;
        self.encode_quantizers(
            "encoder.quantizer.acoustic_residual_vector_quantizer",
            &hidden,
            semantic,
            self.quantizers - semantic,
            &mut codes,
        )?;
        let frames = length.div_ceil(self.downsample_rate);
        if codes.frames < frames {
            return Err(invalid("Mimi encoder produced fewer frames than expected"));
        }
        Ok(codes.slice(0, frames))
    }
    pub fn encode_batch(&self, audios: &[Audio]) -> Result<Vec<AudioCodes>> {
        if audios.is_empty() {
            return Err(invalid("empty audio batch"));
        }
        // Match upstream right padding, which can affect the final encoded frame.
        let audios = audios
            .iter()
            .map(|a| a.resample(self.input_sample_rate))
            .collect::<Result<Vec<_>>>()?;
        let max = audios.iter().map(|a| a.samples.len()).max().unwrap();
        audios
            .into_iter()
            .map(|mut a| {
                let length = a.samples.len();
                a.samples.resize(max, 0.);
                let codes = self.encode(&a)?;
                Ok(codes.slice(0, length.div_ceil(self.downsample_rate)))
            })
            .collect()
    }
    fn encode_quantizers(
        &self,
        prefix: &str,
        x: &Matrix,
        start: usize,
        count: usize,
        codes: &mut AudioCodes,
    ) -> Result<()> {
        let mut residual = if self
            .weights
            .optional(&format!("{prefix}.input_proj.weight"))
            .is_some()
        {
            nn::causal_conv(&self.weights, &format!("{prefix}.input_proj"), x, 1, 1, 1)?
        } else {
            x.clone()
        };
        #[cfg(feature = "metal")]
        let device_codes = if self.weights.metal {
            Some(crate::metal::Buffer::allocate(residual.rows * count * 4)?)
        } else {
            None
        };
        for layer in 0..count {
            let table = codebook(
                &self.weights,
                &format!("{prefix}.layers.{layer}.codebook"),
                "embed_sum",
            )?;
            if table.cols != residual.cols {
                return Err(invalid("Mimi codebook dimension mismatch"));
            }
            #[cfg(feature = "metal")]
            if let Some(ids) = &device_codes {
                use crate::metal::{Buffer, Params, run};
                let dots = crate::metal::linear(
                    residual.data.gpu()?,
                    table.data.gpu()?,
                    0,
                    residual.rows,
                    table.rows,
                    table.cols,
                    None,
                )?;
                let norms = Buffer::allocate(table.rows * 4)?;
                let p = Params::ints(&[residual.rows, table.rows, table.cols, count, layer]);
                run(
                    "codebook_norms",
                    &p,
                    &[table.data.gpu()?, &norms],
                    [table.rows, 1, 1],
                    [256, 1, 1],
                )?;
                run(
                    "codebook_pick",
                    &p,
                    &[&dots, &norms, ids],
                    [residual.rows, 1, 1],
                    [256, 1, 1],
                )?;
                let output = Buffer::allocate(residual.data.len() * 4)?;
                run(
                    "codebook_subtract",
                    &p,
                    &[residual.data.gpu()?, table.data.gpu()?, ids, &output],
                    [residual.data.len(), 1, 1],
                    [256, 1, 1],
                )?;
                residual = Matrix::device(residual.rows, residual.cols, output);
                continue;
            }
            let dots = nn::linear_raw(&residual, &table.data, table.rows, None)?;
            let norms: Vec<_> = table
                .data
                .chunks_exact(table.cols)
                .map(|r| r.iter().map(|v| v * v).sum::<f32>())
                .collect();
            for t in 0..residual.rows {
                let id = (0..table.rows)
                    .min_by(|&a, &b| {
                        (norms[a] - 2. * dots.data[t * table.rows + a])
                            .total_cmp(&(norms[b] - 2. * dots.data[t * table.rows + b]))
                    })
                    .unwrap();
                codes.data[t * codes.quantizers + start + layer] = id;
                for c in 0..residual.cols {
                    residual.data[t * residual.cols + c] -= table.data[id * table.cols + c];
                }
            }
        }
        #[cfg(feature = "metal")]
        if let Some(ids) = device_codes {
            let ids = ids.read()?;
            for t in 0..residual.rows {
                for layer in 0..count {
                    codes.data[t * codes.quantizers + start + layer] =
                        ids[t * count + layer].to_bits() as usize;
                }
            }
        }
        Ok(())
    }
    pub fn decode(&self, codes: &AudioCodes) -> Result<Audio> {
        self.decode_from(codes, 0)
    }
    /// Return only the waveform starting at `first`, keeping the same decoder
    /// chunk boundaries and attention context as a full decode.
    pub(crate) fn decode_from(&self, codes: &AudioCodes, first: usize) -> Result<Audio> {
        if codes.quantizers != self.quantizers || first >= codes.frames {
            return Err(invalid(
                "audio decoder requires nonempty codes with the checkpoint's quantizer count",
            ));
        }
        let mut samples = Vec::with_capacity((codes.frames - first) * self.upsample_rate);
        let first_chunk = first / DECODE_CHUNK * DECODE_CHUNK;
        for start in (first_chunk..codes.frames).step_by(DECODE_CHUNK) {
            let end = (start + DECODE_CHUNK).min(codes.frames);
            let left = start.saturating_sub(DECODE_CONTEXT);
            let prefix = first.max(start) - left;
            let skip = prefix.saturating_sub(DECODE_CONTEXT);
            let chunk = self.decode_chunk(&codes.slice(left, end), skip)?;
            samples.extend_from_slice(&chunk[(prefix - skip) * self.upsample_rate..]);
        }
        Audio::new(samples, self.output_sample_rate)
    }
    pub fn decode_batch(&self, codes: &[AudioCodes]) -> Result<Vec<Audio>> {
        codes.iter().map(|c| self.decode(c)).collect()
    }
    /// Decode a serialized code matrix, a dict containing `audio_codes`, or
    /// a list of those dicts, matching the upstream tokenizer input forms.
    pub fn decode_json(&self, value: &Value) -> Result<Vec<Audio>> {
        if let Value::Array(items) = value
            && items
                .first()
                .is_some_and(|item| matches!(item, Value::Object(_)))
        {
            return items
                .iter()
                .map(|item| self.decode(&AudioCodes::from_json(item)?))
                .collect();
        }
        Ok(vec![self.decode(&AudioCodes::from_json(value)?)?])
    }
    /// Start a new independent causal decoder. Only new frames are supplied to each call.
    pub fn stream(&self) -> DecoderStream<'_> {
        DecoderStream {
            codec: self,
            state: DecoderState::new(self.decoder.config.layers, true),
        }
    }
    fn decode_chunk(&self, codes: &AudioCodes, skip: usize) -> Result<Vec<f32>> {
        self.decode_step(
            codes,
            skip,
            &mut DecoderState::new(self.decoder.config.layers, false),
        )
    }
    fn decode_step(
        &self,
        codes: &AudioCodes,
        skip: usize,
        state: &mut DecoderState,
    ) -> Result<Vec<f32>> {
        let dc = self.config.get("decoder_config")?;
        let mut hidden = self.decode_quantizers("decoder.quantizer.rvq_first", codes, 0, 1)?;
        hidden.add(&self.decode_quantizers(
            "decoder.quantizer.rvq_rest",
            codes,
            1,
            codes.quantizers - 1,
        )?)?;
        hidden = state.causal(&self.weights, "decoder.pre_conv.conv", &hidden, 1, 1)?;
        hidden = nn::project(&self.weights, "decoder.pre_transformer.input_proj", &hidden)?;
        hidden = self
            .decoder
            .forward(&self.weights, &hidden, &mut state.cache)?;
        // Attention needs the full window. The causal upsampler only needs
        // the last DECODE_CONTEXT frames before the requested waveform.
        if skip > 0 {
            hidden = hidden.slice_rows(skip, hidden.rows);
        }
        hidden = nn::project(
            &self.weights,
            "decoder.pre_transformer.output_proj",
            &hidden,
        )?;
        for (i, factor) in dc.get("upsampling_ratios")?.array()?.iter().enumerate() {
            let factor = factor.usize()?;
            hidden = state.upsample(
                &self.weights,
                &format!("decoder.upsample.{i}.0.conv"),
                &hidden,
                factor,
                0,
            )?;
            let prefix = format!("decoder.upsample.{i}.1");
            let mut branch = state.causal(
                &self.weights,
                &format!("{prefix}.dwconv.conv"),
                &hidden,
                1,
                hidden.cols,
            )?;
            branch = nn::norm_weight(
                &branch,
                self.weights.get(&format!("{prefix}.norm.weight"))?,
                Some(self.weights.get(&format!("{prefix}.norm.bias"))?),
                1e-6,
                branch.cols,
            )?;
            branch = nn::project(&self.weights, &format!("{prefix}.pwconv1"), &branch)?;
            nn::gelu(&mut branch);
            branch = nn::project(&self.weights, &format!("{prefix}.pwconv2"), &branch)?;
            branch.scale_weight(self.weights.get(&format!("{prefix}.gamma"))?)?;
            hidden.add(&branch)?;
        }
        hidden = state.causal(&self.weights, "decoder.decoder.0.conv", &hidden, 1, 1)?;
        let rates = dc.get("upsample_rates")?.array()?;
        for (i, rate) in rates.iter().enumerate() {
            let rate = rate.usize()?;
            let prefix = format!("decoder.decoder.{}.block", i + 1);
            snake(&self.weights, &format!("{prefix}.0"), &mut hidden)?;
            hidden = state.upsample(
                &self.weights,
                &format!("{prefix}.1.conv"),
                &hidden,
                rate,
                rate,
            )?;
            for (j, dilation) in [1, 3, 9].into_iter().enumerate() {
                let prefix = format!("{prefix}.{}", j + 2);
                let mut branch = hidden.clone();
                snake(&self.weights, &format!("{prefix}.act1"), &mut branch)?;
                branch = state.causal(
                    &self.weights,
                    &format!("{prefix}.conv1.conv"),
                    &branch,
                    dilation,
                    1,
                )?;
                snake(&self.weights, &format!("{prefix}.act2"), &mut branch)?;
                branch = state.causal(
                    &self.weights,
                    &format!("{prefix}.conv2.conv"),
                    &branch,
                    1,
                    1,
                )?;
                hidden.add(&branch)?;
            }
        }
        snake(
            &self.weights,
            &format!("decoder.decoder.{}", rates.len() + 1),
            &mut hidden,
        )?;
        hidden = state.causal(
            &self.weights,
            &format!("decoder.decoder.{}.conv", rates.len() + 2),
            &hidden,
            1,
            1,
        )?;
        if hidden.cols != 1 || hidden.rows != (codes.frames - skip) * self.upsample_rate {
            return Err(invalid("waveform decoder output shape mismatch"));
        }
        if !nn::gpu_activation(&mut hidden, 6) {
            for value in &mut hidden.data {
                *value = value.clamp(-1., 1.);
            }
        }
        Ok(hidden.into_values())
    }
    fn decode_quantizers(
        &self,
        prefix: &str,
        codes: &AudioCodes,
        start: usize,
        count: usize,
    ) -> Result<Matrix> {
        let first = codebook(
            &self.weights,
            &format!("{prefix}.vq.layers.0._codebook"),
            "embedding_sum",
        )?;
        let mut quantized = Matrix::zeros_on(codes.frames, first.cols, self.weights.metal);
        for layer in 0..count {
            let table = if layer == 0 {
                first.clone()
            } else {
                codebook(
                    &self.weights,
                    &format!("{prefix}.vq.layers.{layer}._codebook"),
                    "embedding_sum",
                )?
            };
            let mut values = Matrix::zeros(0, table.cols);
            for frame in 0..codes.frames {
                let id = codes.frame(frame)[start + layer];
                if id >= table.rows {
                    return Err(invalid(format!(
                        "audio code {id} exceeds codebook size {}",
                        table.rows
                    )));
                }
                if !self.weights.metal {
                    values.push(table.row(id))?;
                }
            }
            #[cfg(feature = "metal")]
            if self.weights.metal {
                use crate::metal::{Buffer, Params, run};
                let ids: Vec<u32> = (0..codes.frames)
                    .map(|t| codes.frame(t)[start + layer] as u32)
                    .collect();
                let ids = Buffer::upload(unsafe {
                    std::slice::from_raw_parts(ids.as_ptr().cast(), ids.len() * 4)
                })?;
                let output = Buffer::allocate(codes.frames * table.cols * 4)?;
                run(
                    "codebook_gather",
                    &Params::ints(&[codes.frames, table.cols]),
                    &[table.data.gpu()?, &ids, &output],
                    [codes.frames * table.cols, 1, 1],
                    [256, 1, 1],
                )?;
                values = Matrix::device(codes.frames, table.cols, output);
            }
            let projection = format!("{prefix}.vq.layers.{layer}.project_out");
            if self
                .weights
                .optional(&format!("{projection}.weight"))
                .is_some()
            {
                values = nn::project(&self.weights, &projection, &values)?;
            }
            quantized.add(&values)?;
        }
        nn::causal_conv(
            &self.weights,
            &format!("{prefix}.output_proj"),
            &quantized,
            1,
            1,
            1,
        )
    }
}
pub struct DecoderStream<'a> {
    codec: &'a Qwen3TTSTokenizer,
    state: DecoderState,
}
impl DecoderStream<'_> {
    pub fn decode(&mut self, codes: &AudioCodes) -> Result<Vec<f32>> {
        if codes.frames == 0
            || codes.quantizers != self.codec.quantizers
            || codes.frames.checked_mul(codes.quantizers) != Some(codes.data.len())
        {
            return Err(invalid("invalid streaming audio code shape"));
        }
        self.codec.decode_step(codes, 0, &mut self.state)
    }
}

struct DecoderState {
    cache: Cache,
    history: Option<std::collections::HashMap<String, Matrix>>,
}
impl DecoderState {
    fn new(layers: usize, streaming: bool) -> Self {
        Self {
            cache: Cache::new(layers),
            history: streaming.then(Default::default),
        }
    }

    // Keep just the receptive field. The first call uses the normal zero padding.
    fn prefix(&mut self, key: &str, x: &Matrix, count: usize) -> Result<Option<Matrix>> {
        let Some(history) = &mut self.history else {
            return Ok(None);
        };
        if count == 0 {
            return Ok(None);
        }
        let mut joined = history.remove(key);
        if let Some(prev) = &mut joined {
            prev.append(x)?;
        }
        let input = joined.as_ref().unwrap_or(x);
        history.insert(
            key.to_owned(),
            input.slice_rows(input.rows.saturating_sub(count), input.rows),
        );
        Ok(joined)
    }
    fn causal(
        &mut self,
        w: &Weights,
        key: &str,
        x: &Matrix,
        dilation: usize,
        groups: usize,
    ) -> Result<Matrix> {
        let weight = w.get(&format!("{key}.weight"))?;
        let kernel = weight
            .shape
            .get(2)
            .copied()
            .filter(|k| *k > 0)
            .ok_or_else(|| invalid("invalid decoder kernel"))?;
        let left = (kernel - 1) * dilation;
        let joined = self.prefix(key, x, left)?;
        let input = joined.as_ref().unwrap_or(x);
        nn::conv(
            input,
            weight,
            w.optional(&format!("{key}.bias")),
            1,
            dilation,
            groups,
            left - (input.rows - x.rows),
            0,
        )
    }
    fn upsample(
        &mut self,
        w: &Weights,
        key: &str,
        x: &Matrix,
        stride: usize,
        trim: usize,
    ) -> Result<Matrix> {
        // The overlap of a 2*stride kernel is one previous input row.
        let joined = self.prefix(key, x, trim.div_ceil(stride))?;
        let input = joined.as_ref().unwrap_or(x);
        nn::transposed_conv(
            w,
            key,
            input,
            stride,
            1,
            (input.rows - x.rows) * stride,
            trim,
        )
    }
}

fn codebook(weights: &Weights, prefix: &str, sum_name: &str) -> Result<Matrix> {
    let sum = weights.get(&format!("{prefix}.{sum_name}"))?;
    sum.normalized_rows(
        weights.get(&format!("{prefix}.cluster_usage"))?,
        weights.metal,
    )
}
fn snake(weights: &Weights, prefix: &str, x: &mut Matrix) -> Result<()> {
    #[cfg(feature = "metal")]
    if weights.metal {
        use crate::metal::{Buffer, Data, Params, run};
        let (a, ad) = weights.get(&format!("{prefix}.alpha"))?.gpu()?;
        let (b, bd) = weights.get(&format!("{prefix}.beta"))?.gpu()?;
        let out = Buffer::allocate(x.data.len() * 4)?;
        run(
            "snake_beta",
            &Params::ints(&[x.data.len(), x.cols, ad, bd]),
            &[x.data.gpu()?, a, b, &out],
            [x.data.len(), 1, 1],
            [256, 1, 1],
        )?;
        x.data = Data::device(out);
        return Ok(());
    }
    let alpha = weights.get(&format!("{prefix}.alpha"))?.data();
    let beta = weights.get(&format!("{prefix}.beta"))?.data();
    if alpha.len() != x.cols || beta.len() != x.cols {
        return Err(invalid("SnakeBeta shape mismatch"));
    }
    let alpha: Vec<_> = alpha.iter().map(|v| v.exp()).collect();
    let beta: Vec<_> = beta.iter().map(|v| v.exp() + 1e-9).collect();
    let input: Vec<_> = x
        .data
        .iter()
        .enumerate()
        .map(|(i, v)| v * alpha[i % x.cols])
        .collect();
    let mut sin = vec![0.; input.len()];
    for (input, out) in input
        .chunks(i32::MAX as usize)
        .zip(sin.chunks_mut(i32::MAX as usize))
    {
        let n = input.len() as i32;
        unsafe {
            nn::vvsinf(out.as_mut_ptr(), input.as_ptr(), &n);
        }
    }
    for (i, (v, s)) in x.data.iter_mut().zip(sin).enumerate() {
        *v += s * s / beta[i % x.cols];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires cached Qwen 12 Hz tokenizer and release build"]
    fn cached_attention_matches_full_pass_at_partial_tiles() -> Result<()> {
        let mut tokenizer = Qwen3TTSTokenizer::load(&crate::ModelOptions {
            local_files_only: true,
            ..Default::default()
        })?;
        let decoder = &mut tokenizer.decoder;
        // Both edges of the sliding window cross four-key tile boundaries.
        decoder.config.window = Some(9);
        let cols = decoder.config.hidden;
        let values = (0..37 * cols).map(|i| (i as f32 * 0.1).sin()).collect();
        let input = Matrix::new(37, cols, values)?.on_device(tokenizer.weights.metal);
        let mut cache = Cache::new(decoder.config.layers);
        let full = decoder.forward(&tokenizer.weights, &input, &mut cache)?;
        let mut cache = Cache::new(decoder.config.layers);
        for (start, end) in [(0, 3), (3, 15), (15, 25), (25, 36), (36, 37)] {
            let part = decoder.forward(
                &tokenizer.weights,
                &input.slice_rows(start, end),
                &mut cache,
            )?;
            let expected = &full.data[start * cols..end * cols];
            let max_error = part
                .data
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_error < 1e-4,
                "rows {start}..{end}, max error {max_error}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires cached Qwen 12 Hz tokenizer and release build"]
    fn partial_decode_matches_full_waveform_across_chunk_boundaries() -> Result<()> {
        let tokenizer = Qwen3TTSTokenizer::load(&crate::ModelOptions {
            local_files_only: true,
            ..Default::default()
        })?;
        let frames = DECODE_CHUNK + 40;
        let data = (0..frames * tokenizer.quantizers)
            .map(|i| (i * 37) % 2048)
            .collect();
        let codes = AudioCodes::new(frames, tokenizer.quantizers, data)?;
        let full = tokenizer.decode(&codes)?;
        for first in [12, 120, DECODE_CHUNK - 1, DECODE_CHUNK, frames - 1] {
            let tail = tokenizer.decode_from(&codes, first)?;
            let expected = &full.samples[first * tokenizer.upsample_rate..];
            assert_eq!(tail.samples.len(), expected.len());
            // Smaller matrix multiplications can round differently.
            let max_error = tail
                .samples
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_error < 1e-5, "frame {first}, max error {max_error}");
        }
        assert!(tokenizer.decode_from(&codes, frames).is_err());
        Ok(())
    }

    #[test]
    fn stream_windows_keep_only_recent_context_across_the_reference_boundary() {
        let reference = AudioCodes::new(40, 2, (0..80).collect()).unwrap();
        let reply = AudioCodes::new(80, 2, (80..240).collect()).unwrap();
        for start in [0, 12, 25, 30, 79] {
            let window = reply.decode_window(Some(&reference), start).unwrap();
            assert_eq!(window.frames, DECODE_CONTEXT + reply.frames - start);
            assert_eq!(window.frame(DECODE_CONTEXT), reply.frame(start));
            assert_eq!(
                window.data,
                (2 * (40 + start - DECODE_CONTEXT)..240).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn stream_windows_accept_short_or_missing_reference_audio() {
        let reference = AudioCodes::new(1, 1, vec![1]).unwrap();
        let reply = AudioCodes::new(3, 1, vec![2, 3, 4]).unwrap();
        assert_eq!(reply.decode_window(None, 0).unwrap().data, reply.data);
        assert_eq!(
            reply.decode_window(Some(&reference), 2).unwrap().data,
            [1, 2, 3, 4]
        );
    }
}

#[cfg(all(test, feature = "metal"))]
#[test]
#[ignore = "requires a Metal device and the cached tokenizer"]
fn backend_selection_is_per_tokenizer() -> Result<()> {
    use crate::{Backend, ModelOptions};
    let load = |backend| {
        Qwen3TTSTokenizer::load(&ModelOptions {
            backend,
            local_files_only: true,
            ..Default::default()
        })
    };
    let gpu = load(Backend::Metal)?;
    let cpu = load(Backend::Cpu)?;
    assert!(gpu.weights.metal && !cpu.weights.metal);
    let ids = AudioCodes::new(4, cpu.quantizers, vec![0; 4 * cpu.quantizers])?;
    let expected = cpu.decode(&ids)?;
    let actual = gpu.decode(&ids)?;
    assert_eq!(expected.samples.len(), actual.samples.len());
    let error = actual
        .samples
        .iter()
        .zip(expected.samples)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(error < 1e-3, "max error {error}");
    Ok(())
}

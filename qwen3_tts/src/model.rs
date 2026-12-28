//! Qwen3-TTS talker/code predictor and the three public synthesis modes.
use crate::{
    Audio, AudioCodes, Qwen3TTSTokenizer, Result,
    checkpoint::Weights,
    invalid,
    json::Value,
    nn::{self, Matrix},
    text::Tokenizer,
    transformer::{self, Cache, Config, Rng, Sampling},
};
use std::io::Read;

#[derive(Clone, Debug, Default)]
pub struct GenerationOptions {
    pub max_new_tokens: Option<usize>,
    pub sampling: Option<Sampling>,
    pub subtalker_sampling: Option<Sampling>,
    pub non_streaming_mode: Option<bool>,
    /// Fixed seeds preserve the original per-sequence random draw order.
    pub seed: Option<u64>,
    /// Receive each generated acoustic frame before waveform decoding.
    pub on_frame: Option<fn(usize, &[usize])>,
}
#[derive(Clone, Debug)]
pub struct VoiceClonePromptItem {
    pub ref_code: Option<AudioCodes>,
    pub ref_spk_embedding: Vec<f32>,
    pub x_vector_only_mode: bool,
    pub icl_mode: bool,
    pub ref_text: String,
}
#[derive(Clone, Copy)]
struct PromptRequest<'a> {
    text: &'a str,
    language: &'a str,
    speaker: Option<&'a str>,
    instruction: &'a str,
    prompt: Option<&'a VoiceClonePromptItem>,
    non_streaming: bool,
}
struct Prepared {
    input: Matrix,
    trailing: Matrix,
    pad: Matrix,
}
struct Sequence {
    prepared: Prepared,
    past: Matrix,
    cache: Cache,
    codes: AudioCodes,
    history: Vec<usize>,
    done: bool,
}
pub struct Qwen3TTSModel {
    weights: Weights,
    config: Value,
    tokenizer: Tokenizer,
    pub speech_tokenizer: Qwen3TTSTokenizer,
    talker: transformer::Transformer,
    predictor: transformer::Transformer,
    defaults: Value,
    pub model_type: String,
    pub model_size: String,
}
impl Qwen3TTSModel {
    /// The backend selected for this instance after device discovery.
    pub fn backend(&self) -> crate::Backend {
        if self.weights.metal {
            crate::Backend::Metal
        } else {
            crate::Backend::Cpu
        }
    }
    pub fn load(options: &crate::ModelOptions) -> Result<Self> {
        let metal = options.metal()?;
        let cache = checkpoints::Cache::workspace(options.local_files_only)?;
        let snapshot = options.source.resolve(&cache, options.voice.release())?;
        let directory = snapshot.path();
        let config = crate::json::read(directory.join("config.json"))?;
        if config.get("model_type")?.string()? != "qwen3_tts"
            || config.get("tokenizer_type")?.string()? != "qwen3_tts_tokenizer_12hz"
        {
            return Err(invalid("expected Qwen3-TTS 12 Hz speech checkpoint"));
        }
        let tc = config.get("talker_config")?;
        let talker = transformer::Transformer::qwen(Config::read(tc)?, "talker.model");
        let predictor = transformer::Transformer::qwen(
            Config::read(tc.get("code_predictor_config")?)?,
            "talker.code_predictor.model",
        );
        let model_type = config.get("tts_model_type")?.string()?.to_owned();
        if model_type != options.voice.kind() {
            return Err(invalid(format!(
                "Expected {} checkpoint, got {model_type}",
                options.voice.kind()
            )));
        }
        let model_size = config.get("tts_model_size")?.string()?.to_owned();
        let defaults = if directory.join("generation_config.json").exists() {
            crate::json::read(directory.join("generation_config.json"))?
        } else {
            Value::Object(Default::default())
        };
        Ok(Self {
            weights: Weights::load(directory, metal)?,
            tokenizer: Tokenizer::from_split_files(directory)?,
            speech_tokenizer: Qwen3TTSTokenizer::from_cache(&cache, &options.tokenizer, metal)?,
            config,
            talker,
            predictor,
            defaults,
            model_type,
            model_size,
        })
    }
    /// Text token IDs before speech prompt formatting.
    pub fn text_tokens(&self, text: &str) -> Result<Vec<usize>> {
        self.tokenizer.encode(text)
    }
    pub fn get_supported_languages(&self) -> Result<Vec<String>> {
        let mut values = vec!["auto".into()];
        values.extend(
            self.tc()?
                .get("codec_language_id")?
                .object()?
                .keys()
                .filter(|k| !k.contains("dialect"))
                .cloned(),
        );
        Ok(values)
    }
    pub fn get_supported_speakers(&self) -> Result<Vec<String>> {
        Ok(self
            .tc()?
            .get("spk_id")?
            .object()?
            .keys()
            .cloned()
            .collect())
    }
    fn tc(&self) -> Result<&Value> {
        self.config.get("talker_config")
    }
    fn require_type(&self, expected: &str) -> Result<()> {
        if self.model_type == expected {
            Ok(())
        } else {
            Err(invalid(format!(
                "{} checkpoint cannot perform {expected} synthesis",
                self.model_type
            )))
        }
    }
    pub fn generate_custom_voice(
        &self,
        texts: &[&str],
        languages: &[&str],
        speakers: &[&str],
        instructions: &[&str],
        options: &GenerationOptions,
    ) -> Result<Vec<Audio>> {
        self.require_type("custom_voice")?;
        validate_batch(
            texts.len(),
            &[languages.len(), speakers.len(), instructions.len()],
        )?;
        let mut rng = rng(options.seed)?;
        if texts.len() > 1 && self.can_batch(options)? {
            let requests: Vec<_> = texts
                .iter()
                .enumerate()
                .map(|(i, text)| PromptRequest {
                    text,
                    language: item(languages, i),
                    speaker: Some(*item(speakers, i)),
                    instruction: if self.model_size == "0b6" {
                        ""
                    } else {
                        item(instructions, i)
                    },
                    prompt: None,
                    non_streaming: true,
                })
                .collect();
            return self
                .generate_batch(&requests, options, &mut rng)?
                .iter()
                .map(|c| self.speech_tokenizer.decode(c))
                .collect();
        }
        let mut output = Vec::new();
        for (i, text) in texts.iter().enumerate() {
            let instruction = if self.model_size == "0b6" {
                ""
            } else {
                item(instructions, i)
            };
            let codes = self.generate(
                PromptRequest {
                    text,
                    language: item(languages, i),
                    speaker: Some(item(speakers, i)),
                    instruction,
                    prompt: None,
                    non_streaming: true,
                },
                options,
                &mut rng,
                |_| Ok(()),
            )?;
            output.push(self.speech_tokenizer.decode(&codes)?);
        }
        Ok(output)
    }
    pub fn generate_voice_design(
        &self,
        texts: &[&str],
        languages: &[&str],
        instructions: &[&str],
        options: &GenerationOptions,
    ) -> Result<Vec<Audio>> {
        self.require_type("voice_design")?;
        validate_batch(texts.len(), &[languages.len(), instructions.len()])?;
        let mut rng = rng(options.seed)?;
        if texts.len() > 1 && self.can_batch(options)? {
            let requests: Vec<_> = texts
                .iter()
                .enumerate()
                .map(|(i, text)| PromptRequest {
                    text,
                    language: item(languages, i),
                    speaker: None,
                    instruction: item(instructions, i),
                    prompt: None,
                    non_streaming: true,
                })
                .collect();
            return self
                .generate_batch(&requests, options, &mut rng)?
                .iter()
                .map(|c| self.speech_tokenizer.decode(c))
                .collect();
        }
        let mut output = Vec::new();
        for (i, text) in texts.iter().enumerate() {
            let codes = self.generate(
                PromptRequest {
                    text,
                    language: item(languages, i),
                    speaker: None,
                    instruction: item(instructions, i),
                    prompt: None,
                    non_streaming: true,
                },
                options,
                &mut rng,
                |_| Ok(()),
            )?;
            output.push(self.speech_tokenizer.decode(&codes)?);
        }
        Ok(output)
    }
    pub fn create_voice_clone_prompt(
        &self,
        audios: &[Audio],
        ref_texts: &[&str],
        x_vector_only: &[bool],
    ) -> Result<Vec<VoiceClonePromptItem>> {
        self.require_type("base")?;
        validate_batch(audios.len(), &[ref_texts.len(), x_vector_only.len()])?;
        for i in 0..audios.len() {
            if !*item(x_vector_only, i) && item(ref_texts, i).is_empty() {
                return Err(invalid(
                    "reference transcript is required for ICL voice cloning",
                ));
            }
        }
        let codes = if (0..audios.len()).all(|i| *item(x_vector_only, i)) {
            vec![None; audios.len()]
        } else if audios
            .iter()
            .all(|a| a.sample_rate == audios[0].sample_rate)
        {
            self.speech_tokenizer
                .encode_batch(audios)?
                .into_iter()
                .map(Some)
                .collect()
        } else {
            audios
                .iter()
                .map(|a| self.speech_tokenizer.encode(a).map(Some))
                .collect::<Result<Vec<_>>>()?
        };
        let mut prompts = Vec::new();
        let speaker_config = self
            .config
            .optional("speaker_encoder_config")
            .cloned()
            .unwrap_or_else(|| Value::Object(Default::default()));
        for (i, (audio, code)) in audios.iter().zip(codes).enumerate() {
            let x_vector_only_mode = *item(x_vector_only, i);
            let ref_spk_embedding = crate::speaker::encode(&self.weights, &speaker_config, audio)?;
            if ref_spk_embedding.len() != self.talker.config.hidden {
                return Err(invalid("speaker embedding dimension differs from talker"));
            }
            prompts.push(VoiceClonePromptItem {
                ref_code: if x_vector_only_mode { None } else { code },
                ref_spk_embedding,
                x_vector_only_mode,
                icl_mode: !x_vector_only_mode,
                ref_text: item(ref_texts, i).to_string(),
            });
        }
        Ok(prompts)
    }
    pub fn generate_voice_clone(
        &self,
        texts: &[&str],
        languages: &[&str],
        audios: &[Audio],
        ref_texts: &[&str],
        x_vector_only: &[bool],
        options: &GenerationOptions,
    ) -> Result<Vec<Audio>> {
        let prompts = self.create_voice_clone_prompt(audios, ref_texts, x_vector_only)?;
        self.generate_voice_clone_with_prompt(texts, languages, &prompts, options)
    }
    pub fn generate_voice_clone_with_prompt(
        &self,
        texts: &[&str],
        languages: &[&str],
        prompts: &[VoiceClonePromptItem],
        options: &GenerationOptions,
    ) -> Result<Vec<Audio>> {
        self.require_type("base")?;
        validate_batch(texts.len(), &[languages.len(), prompts.len()])?;
        let mut rng = rng(options.seed)?;
        let batched = if texts.len() > 1 && self.can_batch(options)? {
            let requests: Vec<_> = texts
                .iter()
                .enumerate()
                .map(|(i, text)| PromptRequest {
                    text,
                    language: item(languages, i),
                    speaker: None,
                    instruction: "",
                    prompt: Some(item(prompts, i)),
                    non_streaming: false,
                })
                .collect();
            Some(self.generate_batch(&requests, options, &mut rng)?)
        } else {
            None
        };
        let mut output = Vec::new();
        for (i, text) in texts.iter().enumerate() {
            let prompt = item(prompts, i);
            let codes = if let Some(codes) = &batched {
                codes[i].clone()
            } else {
                self.generate(
                    PromptRequest {
                        text,
                        language: item(languages, i),
                        speaker: None,
                        instruction: "",
                        prompt: Some(prompt),
                        non_streaming: false,
                    },
                    options,
                    &mut rng,
                    |_| Ok(()),
                )?
            };
            let audio = if let Some(reference) = &prompt.ref_code {
                let mut combined = reference.clone();
                combined.append(&codes)?;
                self.speech_tokenizer
                    .decode_from(&combined, reference.frames)?
            } else {
                self.speech_tokenizer.decode(&codes)?
            };
            output.push(audio);
        }
        Ok(output)
    }
    /// Synthesize one utterance, delivering consecutive PCM chunks as soon as
    /// they decode. The talker keeps its attention cache across chunk boundaries.
    pub fn stream_voice_clone_with_prompt(
        &self,
        text: &str,
        language: &str,
        prompt: &VoiceClonePromptItem,
        options: &GenerationOptions,
        mut emit: impl FnMut(Audio) -> Result<()>,
    ) -> Result<()> {
        self.require_type("base")?;
        let request = PromptRequest {
            text,
            language,
            speaker: None,
            instruction: "",
            prompt: Some(prompt),
            non_streaming: false,
        };
        // Start with just under a second of speech at 12.5 frames/s. Increase
        // the chunk size gradually so decoding can stay ahead of playback.
        let mut chunk = 12;
        let mut sent = 0;
        let mut overlap = Vec::new();
        let mut decode = |codes: &AudioCodes, start, more| {
            let window = codes.decode_window(prompt.ref_code.as_ref(), start)?;
            let context = window.frames - (codes.frames - start);
            let mut audio = self.speech_tokenizer.decode_from(&window, context)?;
            let stride = self.speech_tokenizer.upsample_rate;
            // The decoder sees slightly different left context in each window.
            // Blend the first 10 ms of the shared frame to avoid a click.
            let fade = overlap.len().min(audio.sample_rate as usize / 100);
            for (i, old) in overlap.drain(..fade).enumerate() {
                let weight = i as f32 / fade as f32;
                audio.samples[i] = old * (1. - weight) + audio.samples[i] * weight;
            }
            if more {
                overlap = audio.samples.split_off(audio.samples.len() - stride);
            }
            emit(audio)
        };
        let codes = self.generate(request, options, &mut rng(options.seed)?, |codes| {
            if codes.frames - sent > chunk {
                decode(codes, sent, true)?;
                sent += chunk;
                chunk = (chunk * 3 / 2).min(75);
            }
            Ok(())
        })?;
        decode(&codes, sent, false)
    }
    fn text_embedding(&self, ids: &[usize]) -> Result<Matrix> {
        let x = nn::embedding(&self.weights, "talker.model.text_embedding.weight", ids)?;
        let mut x = nn::project(&self.weights, "talker.text_projection.linear_fc1", &x)?;
        nn::activation(&mut x, &self.talker.config.activation)?;
        nn::project(&self.weights, "talker.text_projection.linear_fc2", &x)
    }
    fn codec_embedding(&self, ids: &[usize]) -> Result<Matrix> {
        nn::embedding(&self.weights, "talker.model.codec_embedding.weight", ids)
    }
    fn group_embedding(&self, group: usize, id: usize) -> Result<Matrix> {
        self.group_embeddings(group, &[id])
    }
    fn group_embeddings(&self, group: usize, ids: &[usize]) -> Result<Matrix> {
        if group == 0 {
            self.codec_embedding(ids)
        } else {
            nn::embedding(
                &self.weights,
                &format!(
                    "talker.code_predictor.model.codec_embedding.{}.weight",
                    group - 1
                ),
                ids,
            )
        }
    }
    fn prepare(
        &self,
        request: &PromptRequest<'_>,
        options: &GenerationOptions,
    ) -> Result<Prepared> {
        let PromptRequest {
            text,
            language,
            speaker,
            instruction,
            prompt,
            non_streaming: default_non_streaming,
        } = *request;
        if text.is_empty() {
            return Err(invalid("synthesis text is empty"));
        }
        let ids = self.tokenizer.encode(&format!(
            "<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
        ))?;
        if ids.len() < 9 {
            return Err(invalid("synthesis text has no content tokens"));
        }
        let tc = self.tc()?;
        let width = self.talker.config.hidden;
        let mut input = Matrix::zeros(0, width);
        if !instruction.is_empty() {
            append(
                &mut input,
                &self.text_embedding(
                    &self
                        .tokenizer
                        .encode(&format!("<|im_start|>user\n{instruction}<|im_end|>\n"))?,
                )?,
            )?;
        }
        let speaker_embed = if let Some(prompt) = prompt {
            if prompt.x_vector_only_mode || prompt.icl_mode {
                Some(Matrix::vector(prompt.ref_spk_embedding.clone()).on_device(self.weights.metal))
            } else {
                None
            }
        } else if let Some(speaker) = speaker.filter(|s| !s.is_empty()) {
            Some(
                self.codec_embedding(&[tc
                    .get("spk_id")?
                    .get(&speaker.to_lowercase())?
                    .usize()?])?,
            )
        } else {
            None
        };
        let language = language.to_lowercase();
        let language_map = tc.get("codec_language_id")?;
        let mut language_id = if language == "auto" {
            None
        } else {
            Some(language_map.get(&language)?.usize()?)
        };
        if matches!(language.as_str(), "auto" | "chinese")
            && let Some(speaker) = speaker.filter(|s| !s.is_empty())
            && let Some(Value::String(dialect)) =
                tc.get("spk_is_dialect")?.optional(&speaker.to_lowercase())
        {
            language_id = Some(language_map.get(dialect)?.usize()?);
        }
        let tts_bos = self.text_embedding(&[self.config.get("tts_bos_token_id")?.usize()?])?;
        let tts_eos = self.text_embedding(&[self.config.get("tts_eos_token_id")?.usize()?])?;
        let tts_pad = self.text_embedding(&[self.config.get("tts_pad_token_id")?.usize()?])?;
        let codec_pad = self.codec_embedding(&[tc.get("codec_pad_id")?.usize()?])?;
        let codec_bos = self.codec_embedding(&[tc.get("codec_bos_id")?.usize()?])?;
        let prefix_ids = if let Some(language_id) = language_id {
            vec![
                tc.get("codec_think_id")?.usize()?,
                tc.get("codec_think_bos_id")?.usize()?,
                language_id,
                tc.get("codec_think_eos_id")?.usize()?,
            ]
        } else {
            vec![
                tc.get("codec_nothink_id")?.usize()?,
                tc.get("codec_think_bos_id")?.usize()?,
                tc.get("codec_think_eos_id")?.usize()?,
            ]
        };
        let mut codec_prefix = self.codec_embedding(&prefix_ids)?;
        if let Some(speaker) = speaker_embed {
            append(&mut codec_prefix, &speaker)?;
        }
        append(&mut codec_prefix, &codec_pad)?;
        append(&mut input, &self.text_embedding(&ids[..3])?)?;
        for t in 0..codec_prefix.rows {
            let mut row = codec_prefix.slice_rows(t, t + 1);
            row.add(if t + 1 == codec_prefix.rows {
                &tts_bos
            } else {
                &tts_pad
            })?;
            append(&mut input, &row)?;
        }
        let non_streaming = options.non_streaming_mode.unwrap_or(default_non_streaming);
        let trailing;
        if let Some(prompt) = prompt.filter(|p| p.icl_mode) {
            let ref_code = prompt
                .ref_code
                .as_ref()
                .ok_or_else(|| invalid("ICL prompt lacks reference codes"))?;
            let ref_ids = self.tokenizer.encode(&format!(
                "<|im_start|>assistant\n{}<|im_end|>\n",
                prompt.ref_text
            ))?;
            if ref_ids.len() < 5 {
                return Err(invalid("ICL prompt lacks reference transcript"));
            }
            let mut text_ids = ref_ids[3..ref_ids.len() - 2].to_vec();
            text_ids.extend_from_slice(&ids[3..ids.len() - 5]);
            let mut text = self.text_embedding(&text_ids)?;
            append(&mut text, &tts_eos)?;
            let mut codec = codec_bos.clone();
            if ref_code.quantizers != tc.get("num_code_groups")?.usize()? {
                return Err(invalid("ICL reference quantizer count mismatch"));
            }
            let ids: Vec<_> = (0..ref_code.frames).map(|t| ref_code.frame(t)[0]).collect();
            let mut reference = self.group_embeddings(0, &ids)?;
            for group in 1..ref_code.quantizers {
                let ids: Vec<_> = (0..ref_code.frames)
                    .map(|t| ref_code.frame(t)[group])
                    .collect();
                reference.add(&self.group_embeddings(group, &ids)?)?;
            }
            append(&mut codec, &reference)?;
            if non_streaming {
                text.add(&codec_pad)?;
                codec.add(&tts_pad)?;
                append(&mut input, &text)?;
                append(&mut input, &codec)?;
                trailing = tts_pad.clone();
            } else {
                // Add whole spans at once. Appending one row at a time copies the
                // growing prompt for every frame of the reference recording.
                let shared = text.rows.min(codec.rows);
                let mut aligned = codec.slice_rows(0, shared);
                aligned.add(&text.slice_rows(0, shared))?;
                append(&mut input, &aligned)?;
                if shared < codec.rows {
                    let mut rest = codec.slice_rows(shared, codec.rows);
                    rest.add(&tts_pad)?;
                    append(&mut input, &rest)?;
                }
                trailing = if text.rows > codec.rows {
                    text.slice_rows(codec.rows, text.rows)
                } else {
                    tts_pad.clone()
                };
            }
        } else if non_streaming {
            let mut text = self.text_embedding(&ids[3..ids.len() - 5])?;
            append(&mut text, &tts_eos)?;
            text.add(&codec_pad)?;
            append(&mut input, &text)?;
            let mut row = codec_bos.clone();
            row.add(&tts_pad)?;
            append(&mut input, &row)?;
            trailing = tts_pad.clone();
        } else {
            let mut row = self.text_embedding(&ids[3..4])?;
            row.add(&codec_bos)?;
            append(&mut input, &row)?;
            let mut text = self.text_embedding(&ids[4..ids.len() - 5])?;
            append(&mut text, &tts_eos)?;
            trailing = text;
        }
        Ok(Prepared {
            input,
            trailing,
            pad: tts_pad,
        })
    }
    fn generate(
        &self,
        request: PromptRequest<'_>,
        options: &GenerationOptions,
        rng: &mut Rng,
        mut on_codes: impl FnMut(&AudioCodes) -> Result<()>,
    ) -> Result<AudioCodes> {
        let Prepared {
            input,
            trailing,
            pad: tts_pad,
        } = self.prepare(&request, options)?;
        let tc = self.tc()?;
        let settings = options
            .sampling
            .clone()
            .unwrap_or(self.sampling_defaults(false)?);
        let mut sub_settings = options
            .subtalker_sampling
            .clone()
            .unwrap_or(self.sampling_defaults(true)?);
        sub_settings.repetition_penalty = 1.;
        let max_new_tokens = options
            .max_new_tokens
            .unwrap_or(self.defaults.size_or("max_new_tokens", 2048)?);
        if max_new_tokens < 2 {
            return Err(invalid("max_new_tokens must be at least two"));
        }
        let groups = tc.get("num_code_groups")?.usize()?;
        let eos = tc.get("codec_eos_token_id")?.usize()?;
        let vocab = tc.get("vocab_size")?.usize()?;
        if vocab < 1024 || eos >= vocab {
            return Err(invalid("invalid codec vocabulary"));
        }
        let mut cache = Cache::new(self.talker.config.layers);
        let output = self.talker.forward(&self.weights, &input, &mut cache)?;
        let mut past = output.slice_rows(output.rows - 1, output.rows);
        let mut codes = AudioCodes::new(0, groups, vec![])?;
        let mut history = Vec::new();
        for step in 0..max_new_tokens {
            let logits = nn::project(&self.weights, "talker.codec_head", &past)?;
            let mut logits = logits.data;
            if logits.len() != vocab {
                return Err(invalid("codec head dimension mismatch"));
            }
            for (id, value) in logits.iter_mut().enumerate().skip(vocab - 1024) {
                if id != eos {
                    *value = f32::NEG_INFINITY;
                }
            }
            if step < 2 {
                logits[eos] = f32::NEG_INFINITY;
            }
            let first = transformer::sample(&logits, &settings, &history, rng)?;
            history.push(first);
            // GenerationMixin returns codes from forward calls, so the last
            // sampled token at the max-token boundary has no residual codes.
            if first == eos || step + 1 == max_new_tokens {
                break;
            }
            let frame = self.predict_frame(&past, first, groups, &sub_settings, rng)?;
            let mut next = self.group_embedding(0, first)?;
            for (group, &id) in frame.iter().enumerate().skip(1) {
                next.add(&self.group_embedding(group, id)?)?;
            }
            let text = if step < trailing.rows {
                trailing.slice_rows(step, step + 1)
            } else {
                tts_pad.clone()
            };
            next.add(&text)?;
            past = self.talker.forward(&self.weights, &next, &mut cache)?;
            codes.data.extend_from_slice(&frame);
            codes.frames += 1;
            if let Some(on_frame) = options.on_frame {
                on_frame(codes.frames, &frame);
            }
            on_codes(&codes)?;
        }
        if codes.frames == 0 {
            return Err(invalid("model generated no acoustic frames"));
        }
        Ok(codes)
    }
    fn can_batch(&self, options: &GenerationOptions) -> Result<bool> {
        if options.on_frame.is_some() {
            return Ok(false);
        }
        if options.seed.is_none() {
            return Ok(true);
        }
        let main = options
            .sampling
            .as_ref()
            .map(|s| s.do_sample)
            .unwrap_or(self.sampling_defaults(false)?.do_sample);
        let sub = options
            .subtalker_sampling
            .as_ref()
            .map(|s| s.do_sample)
            .unwrap_or(self.sampling_defaults(true)?.do_sample);
        Ok(!main && !sub)
    }
    fn generate_batch(
        &self,
        requests: &[PromptRequest<'_>],
        options: &GenerationOptions,
        rng: &mut Rng,
    ) -> Result<Vec<AudioCodes>> {
        let tc = self.tc()?;
        let groups = tc.get("num_code_groups")?.usize()?;
        let eos = tc.get("codec_eos_token_id")?.usize()?;
        let vocab = tc.get("vocab_size")?.usize()?;
        let max = options
            .max_new_tokens
            .unwrap_or(self.defaults.size_or("max_new_tokens", 2048)?);
        if max < 2 || vocab < 1024 || eos >= vocab {
            return Err(invalid("invalid generation limit or codec vocabulary"));
        }
        let settings = options
            .sampling
            .clone()
            .unwrap_or(self.sampling_defaults(false)?);
        let mut sub = options
            .subtalker_sampling
            .clone()
            .unwrap_or(self.sampling_defaults(true)?);
        sub.repetition_penalty = 1.;
        let mut sequences = Vec::with_capacity(requests.len());
        for request in requests {
            sequences.push(Sequence {
                prepared: self.prepare(request, options)?,
                past: Matrix::zeros(0, self.talker.config.hidden),
                cache: Cache::new(self.talker.config.layers),
                codes: AudioCodes::new(0, groups, vec![])?,
                history: Vec::new(),
                done: false,
            });
        }
        let inputs: Vec<_> = sequences.iter().map(|s| s.prepared.input.clone()).collect();
        let hidden = self.talker.forward_batch(
            &self.weights,
            &inputs,
            &mut sequences
                .iter_mut()
                .map(|s| &mut s.cache)
                .collect::<Vec<_>>(),
        )?;
        for (s, h) in sequences.iter_mut().zip(hidden) {
            s.past = h.slice_rows(h.rows - 1, h.rows);
        }
        for step in 0..max {
            let active: Vec<_> = sequences
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.done)
                .map(|(i, _)| i)
                .collect();
            if active.is_empty() {
                break;
            }
            let mut past = Matrix::zeros(0, self.talker.config.hidden);
            for &i in &active {
                past.append(&sequences[i].past)?;
            }
            let logits = nn::project(&self.weights, "talker.codec_head", &past)?;
            if logits.cols != vocab {
                return Err(invalid("codec head dimension mismatch"));
            }
            let mut live = Vec::new();
            let mut firsts = Vec::new();
            for (row, &i) in active.iter().enumerate() {
                let mut scores = logits.row(row).to_vec();
                for (id, v) in scores.iter_mut().enumerate().skip(vocab - 1024) {
                    if id != eos {
                        *v = f32::NEG_INFINITY;
                    }
                }
                if step < 2 {
                    scores[eos] = f32::NEG_INFINITY;
                }
                let first = transformer::sample(&scores, &settings, &sequences[i].history, rng)?;
                sequences[i].history.push(first);
                if first == eos || step + 1 == max {
                    sequences[i].done = true;
                } else {
                    live.push(i);
                    firsts.push(first);
                }
            }
            if live.is_empty() {
                continue;
            }
            let past: Vec<_> = live.iter().map(|&i| sequences[i].past.clone()).collect();
            let frames = self.predict_frames_batch(&past, &firsts, groups, &sub, rng)?;
            let mut inputs = Vec::with_capacity(live.len());
            for (&i, frame) in live.iter().zip(&frames) {
                let mut next = self.group_embedding(0, frame[0])?;
                for (group, &id) in frame.iter().enumerate().skip(1) {
                    next.add(&self.group_embedding(group, id)?)?;
                }
                let prepared = &sequences[i].prepared;
                next.add(&if step < prepared.trailing.rows {
                    prepared.trailing.slice_rows(step, step + 1)
                } else {
                    prepared.pad.clone()
                })?;
                inputs.push(next);
                sequences[i].codes.data.extend_from_slice(frame);
                sequences[i].codes.frames += 1;
            }
            let hidden = self.talker.forward_batch(
                &self.weights,
                &inputs,
                &mut sequences
                    .iter_mut()
                    .enumerate()
                    .filter(|(i, _)| live.contains(i))
                    .map(|(_, s)| &mut s.cache)
                    .collect::<Vec<_>>(),
            )?;
            for (&i, h) in live.iter().zip(hidden) {
                sequences[i].past = h;
            }
        }
        sequences
            .into_iter()
            .map(|s| {
                if s.codes.frames == 0 {
                    Err(invalid("model generated no acoustic frames"))
                } else {
                    Ok(s.codes)
                }
            })
            .collect()
    }
    fn predict_frames_batch(
        &self,
        past: &[Matrix],
        firsts: &[usize],
        groups: usize,
        settings: &Sampling,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<usize>>> {
        let count = past.len();
        let project = self
            .weights
            .optional("talker.code_predictor.small_to_mtp_projection.weight")
            .is_some();
        let mut inputs = Vec::with_capacity(count);
        for (past, &first) in past.iter().zip(firsts) {
            let mut input = past.clone();
            input.append(&self.codec_embedding(&[first])?)?;
            if project {
                input = nn::project(
                    &self.weights,
                    "talker.code_predictor.small_to_mtp_projection",
                    &input,
                )?;
            }
            inputs.push(input);
        }
        let mut caches: Vec<_> = (0..count)
            .map(|_| Cache::new(self.predictor.config.layers))
            .collect();
        let mut hidden = self.predictor.forward_batch(
            &self.weights,
            &inputs,
            &mut caches.iter_mut().collect::<Vec<_>>(),
        )?;
        let mut frames: Vec<_> = firsts.iter().map(|&id| vec![id]).collect();
        enum FrameIds {
            Cpu,
            #[cfg(feature = "metal")]
            Metal(crate::metal::Buffer),
        }
        #[cfg(not(feature = "metal"))]
        let device_ids = FrameIds::Cpu;
        #[cfg(feature = "metal")]
        let device_ids = if self.weights.metal {
            let ids = crate::metal::Buffer::allocate(count * groups * 4)?;
            for (i, &id) in firsts.iter().enumerate() {
                let first = crate::metal::Buffer::upload(&(id as u32).to_le_bytes())?;
                crate::metal::copy(&first, &ids.view(i * groups * 4, 4))?;
            }
            FrameIds::Metal(ids)
        } else {
            FrameIds::Cpu
        };
        for group in 1..groups {
            let mut last = Matrix::zeros(0, self.predictor.config.hidden);
            for h in &hidden {
                last.append(&h.slice_rows(h.rows - 1, h.rows))?;
            }
            let logits = nn::project(
                &self.weights,
                &format!("talker.code_predictor.lm_head.{}", group - 1),
                &last,
            )?;
            let mut inputs = Vec::with_capacity(count);
            for (i, frame) in frames.iter_mut().enumerate() {
                let mut input = match &device_ids {
                    #[cfg(feature = "metal")]
                    FrameIds::Metal(ids) => {
                        transformer::sample_device(
                            &logits.slice_rows(i, i + 1),
                            settings,
                            rng,
                            ids,
                            i * groups + group,
                        )?;
                        if group + 1 == groups {
                            continue;
                        }
                        nn::embedding_device(
                            &self.weights,
                            &format!(
                                "talker.code_predictor.model.codec_embedding.{}.weight",
                                group - 1
                            ),
                            ids,
                            i * groups + group,
                        )?
                    }
                    FrameIds::Cpu => {
                        let id = transformer::sample(logits.row(i), settings, &[], rng)?;
                        frame.push(id);
                        if group + 1 == groups {
                            continue;
                        }
                        self.group_embedding(group, id)?
                    }
                };
                if project {
                    input = nn::project(
                        &self.weights,
                        "talker.code_predictor.small_to_mtp_projection",
                        &input,
                    )?;
                }
                inputs.push(input);
            }
            if group + 1 < groups {
                hidden = self.predictor.forward_batch(
                    &self.weights,
                    &inputs,
                    &mut caches.iter_mut().collect::<Vec<_>>(),
                )?;
            }
        }
        #[cfg(feature = "metal")]
        if let FrameIds::Metal(ids) = device_ids {
            let raw = ids.read()?;
            frames = raw
                .chunks_exact(groups)
                .map(|r| r.iter().map(|v| v.to_bits() as usize).collect())
                .collect();
            if frames.iter().flatten().any(|&id| id == u32::MAX as usize) {
                return Err(invalid("nonfinite model logits or all tokens suppressed"));
            }
        }
        Ok(frames)
    }
    fn predict_frame(
        &self,
        past: &Matrix,
        first: usize,
        groups: usize,
        settings: &Sampling,
        rng: &mut Rng,
    ) -> Result<Vec<usize>> {
        #[cfg(feature = "metal")]
        if self.weights.metal {
            return self.predict_frame_device(past, first, groups, settings, rng);
        }
        let mut input = past.clone();
        append(&mut input, &self.codec_embedding(&[first])?)?;
        let project = self
            .weights
            .optional("talker.code_predictor.small_to_mtp_projection.weight")
            .is_some();
        if project {
            input = nn::project(
                &self.weights,
                "talker.code_predictor.small_to_mtp_projection",
                &input,
            )?;
        }
        let mut cache = Cache::new(self.predictor.config.layers);
        let mut hidden = self.predictor.forward(&self.weights, &input, &mut cache)?;
        let mut frame = vec![first];
        for group in 1..groups {
            let logits = nn::project(
                &self.weights,
                &format!("talker.code_predictor.lm_head.{}", group - 1),
                &hidden.slice_rows(hidden.rows - 1, hidden.rows),
            )?;
            let id = transformer::sample(&logits.data, settings, &[], rng)?;
            frame.push(id);
            if group + 1 < groups {
                let mut input = self.group_embedding(group, id)?;
                if project {
                    input = nn::project(
                        &self.weights,
                        "talker.code_predictor.small_to_mtp_projection",
                        &input,
                    )?;
                }
                hidden = self.predictor.forward(&self.weights, &input, &mut cache)?;
            }
        }
        Ok(frame)
    }
    #[cfg(feature = "metal")]
    fn predict_frame_device(
        &self,
        past: &Matrix,
        first: usize,
        groups: usize,
        settings: &Sampling,
        rng: &mut Rng,
    ) -> Result<Vec<usize>> {
        use crate::metal::Buffer;
        let ids = Buffer::allocate(groups * 4)?;
        let first_buffer = Buffer::upload(&(first as u32).to_le_bytes())?;
        crate::metal::copy(&first_buffer, &ids.view(0, 4))?;
        let mut input = past.clone();
        input.append(&self.codec_embedding(&[first])?)?;
        let project = self
            .weights
            .optional("talker.code_predictor.small_to_mtp_projection.weight")
            .is_some();
        if project {
            input = nn::project(
                &self.weights,
                "talker.code_predictor.small_to_mtp_projection",
                &input,
            )?;
        }
        let mut cache = Cache::new(self.predictor.config.layers);
        let mut hidden = self.predictor.forward(&self.weights, &input, &mut cache)?;
        for group in 1..groups {
            let logits = nn::project(
                &self.weights,
                &format!("talker.code_predictor.lm_head.{}", group - 1),
                &hidden.slice_rows(hidden.rows - 1, hidden.rows),
            )?;
            transformer::sample_device(&logits, settings, rng, &ids, group)?;
            if group + 1 < groups {
                let mut input = nn::embedding_device(
                    &self.weights,
                    &format!(
                        "talker.code_predictor.model.codec_embedding.{}.weight",
                        group - 1
                    ),
                    &ids,
                    group,
                )?;
                if project {
                    input = nn::project(
                        &self.weights,
                        "talker.code_predictor.small_to_mtp_projection",
                        &input,
                    )?;
                }
                hidden = self.predictor.forward(&self.weights, &input, &mut cache)?;
            }
        }
        let ids: Vec<_> = ids
            .read()?
            .into_iter()
            .map(|v| v.to_bits() as usize)
            .collect();
        if ids.contains(&(u32::MAX as usize)) {
            return Err(invalid("nonfinite model logits or all tokens suppressed"));
        }
        Ok(ids)
    }
    fn sampling_defaults(&self, sub: bool) -> Result<Sampling> {
        let prefix = if sub { "subtalker_" } else { "" };
        let key = |field: &str| format!("{prefix}{field}");
        Ok(Sampling {
            do_sample: self.defaults.bool_or(
                if sub {
                    "subtalker_dosample"
                } else {
                    "do_sample"
                },
                true,
            )?,
            top_k: self.defaults.size_or(&key("top_k"), 50)?,
            top_p: self.defaults.float_or(&key("top_p"), 1.)? as f32,
            temperature: self.defaults.float_or(&key("temperature"), 0.9)? as f32,
            repetition_penalty: if sub {
                1.
            } else {
                self.defaults.float_or("repetition_penalty", 1.05)? as f32
            },
        })
    }
}
fn item<T>(items: &[T], index: usize) -> &T {
    &items[if items.len() == 1 { 0 } else { index }]
}
fn validate_batch(count: usize, lengths: &[usize]) -> Result<()> {
    if count == 0 || lengths.iter().any(|&n| n != 1 && n != count) {
        Err(invalid(format!(
            "batch size mismatch: {count} texts, other lengths {lengths:?}"
        )))
    } else {
        Ok(())
    }
}
fn append(destination: &mut Matrix, source: &Matrix) -> Result<()> {
    if destination.cols != source.cols {
        return Err(invalid("prompt embedding dimension mismatch"));
    }
    destination.append(source)
}
fn rng(seed: Option<u64>) -> Result<Rng> {
    let seed = if let Some(seed) = seed {
        seed
    } else {
        let mut bytes = [0; 8];
        std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
        u64::from_ne_bytes(bytes)
    };
    Ok(Rng::new(seed))
}

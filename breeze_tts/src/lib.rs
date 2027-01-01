//! Breeze TTS 2 inference, adapted from BreezeBlue's Apache-2.0 implementation.
//! Backbone and depth architecture copyright 2025 Sesame and Hugging Face.
#![forbid(unsafe_code)]
mod dialogue;
mod generate;
pub mod releases;
mod session;
mod text;
mod tokenizer;
pub use dialogue::{Dialogue, DialogueScript, Turn, VoiceFile};
pub use native::{Result, runtime::Backend};
use native::{invalid, json, runtime::ComputeConfig};
pub use qwen3_tts::{Audio, AudioCodes, transformer::Sampling};
use qwen3_tts::{
    Qwen3TTSTokenizer, Weights,
    transformer::{Config, Transformer},
};
pub use session::{DialogueSession, TurnEdit};
use std::path::PathBuf;
pub use tokenizer::Tokenizer;

pub const RATE: u32 = 24000;
pub const MAX_FRAMES: usize = 1500;
pub const MAX_BATCH: usize = 128;
pub type Frame = [usize; 16];

#[derive(Debug, Clone, Default)]
pub struct Options {
    pub model: Option<PathBuf>,
    pub revision: Option<String>,
    pub local_files_only: bool,
    pub backend: Backend,
}
#[derive(Debug, Clone, Default, Copy)]
pub struct FastStages {
    pub text_encoder: bool,
    pub backbone_prefill: bool,
    pub backbone_decode: bool,
    pub depth_decoder: bool,
    pub codec: bool,
}
impl FastStages {
    pub fn chunk_frames(self) -> usize {
        if self.codec { 1 } else { 2 }
    }
    pub fn all(on: bool) -> Self {
        Self {
            text_encoder: on,
            backbone_prefill: on,
            backbone_decode: on,
            depth_decoder: on,
            codec: on,
        }
    }
}
#[derive(Debug, Clone)]
pub struct Generation {
    pub seed: u64,
    pub max_new_tokens: usize,
    /// Scale 0 selects only the negative prompt in the direct library API.
    pub cfg_scale: f32,
    /// Separate reference and instruction weights for three-way guidance.
    pub dual_cfg: Option<(f32, f32)>,
    pub backbone: Sampling,
    pub depth: Sampling,
}
impl Default for Generation {
    fn default() -> Self {
        Self {
            seed: 42,
            max_new_tokens: MAX_FRAMES,
            cfg_scale: 1.,
            dual_cfg: None,
            backbone: Sampling {
                repetition_penalty: 1.1,
                ..Default::default()
            },
            depth: Sampling {
                repetition_penalty: 1.,
                ..Default::default()
            },
        }
    }
}

impl Generation {
    /// Validate text and guidance settings before encoding reference audio.
    pub fn validate_for(
        &self,
        text: &str,
        instruction: &str,
        has_reference: bool,
        contrast: bool,
    ) -> Result<()> {
        let positive = |v: f32| v.is_finite() && v > 0.;
        if text.trim().is_empty() {
            return Err(invalid("expected non-empty text"));
        }
        if !self.cfg_scale.is_finite()
            || self.cfg_scale < 0.
            || !(1..=MAX_FRAMES).contains(&self.max_new_tokens)
        {
            return Err(invalid(
                "expected nonnegative cfg_scale and 1..=1500 new tokens",
            ));
        }
        if contrast && (!has_reference || self.dual_cfg.is_some()) {
            return Err(invalid("contrast needs a voice reference and ordinary CFG"));
        }
        if self.cfg_scale != 1. && instruction.trim().is_empty() && !contrast {
            return Err(invalid(
                "guidance requires an instruction or contrasting performances",
            ));
        }
        if let Some((a, b)) = self.dual_cfg
            && (!a.is_finite()
                || !b.is_finite()
                || !has_reference
                || instruction.trim().is_empty()
                || self.cfg_scale != 1.)
        {
            return Err(invalid(
                "dual guidance requires reference and instruction, finite scales and cfg_scale=1",
            ));
        }
        for s in [&self.backbone, &self.depth] {
            if !positive(s.temperature)
                || !positive(s.repetition_penalty)
                || !positive(s.top_p)
                || s.top_p > 1.
            {
                return Err(invalid("invalid sampling parameters"));
            }
        }
        if self.depth.repetition_penalty != 1. {
            return Err(invalid(
                "repetition penalty applies only to the first codebook",
            ));
        }
        Ok(())
    }

    /// Merge an explicit generated-token penalty with the generation settings.
    /// An enabled penalty is applied once, even when both values agree.
    pub fn with_penalty_processor(mut self, penalty: f32) -> Result<Self> {
        let configured = self.backbone.repetition_penalty;
        if !penalty.is_finite() || penalty <= 0. {
            return Err(invalid("expected a finite positive repetition penalty"));
        }
        if configured != 1. && configured != penalty {
            return Err(invalid("conflicting repetition penalties"));
        }
        self.backbone.repetition_penalty = penalty;
        Ok(self)
    }
}

#[derive(Debug, Clone)]
pub struct Reference {
    pub transcript: String,
    pub codes: AudioCodes,
}

/// Controls for [Breeze::continue_speech]. By default the result contains the
/// entire reference followed by the new speech, decoded together.
#[derive(Debug, Clone, Copy, Default)]
pub struct Continuation {
    /// Remove one 80 ms frame before conditioning and decoding.
    pub drop_last_frame: bool,
    /// Return only the new samples, keeping the reference as decoder context.
    pub omit_reference: bool,
}

impl Continuation {
    fn prepare(self, r: &Request, g: &Generation) -> Result<(Request, AudioCodes)> {
        if !r.additional_references.is_empty() || r.performance.is_some() {
            return Err(invalid(
                "continuation takes exactly one voice reference and no performance",
            ));
        }
        let reference = r
            .reference
            .as_ref()
            .ok_or_else(|| invalid("continuation requires a reference"))?;
        if g.dual_cfg.is_some() {
            return Err(invalid("continuation does not support dual guidance"));
        }
        r.validate(g)?;
        let frames = reference.codes.frames - usize::from(self.drop_last_frame);
        if frames == 0 {
            return Err(invalid(
                "dropping the last frame requires at least two reference frames",
            ));
        }
        let left = reference.transcript.trim();
        let right = r.text.trim();
        // Insert a word boundary for English, without separating Chinese
        // characters or adding a space before sentence punctuation.
        let chinese = |c: char| {
            matches!(
                c,
                '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '、' | '，' | '。' | '！' | '？' | '：' | '；'
            )
        };
        let space = if left.ends_with(chinese)
            || right.starts_with(chinese)
            || right.starts_with([',', '.', '!', '?', ':', ';', '’', '\''])
        {
            ""
        } else {
            " "
        };
        let full = Request {
            text: format!("{left}{space}{right}"),
            speaker: r.speaker.clone(),
            instruction: r.instruction.clone(),
            ..Default::default()
        };
        Ok((full, reference.codes.slice(0, frames)))
    }
}

impl Reference {
    fn validate(&self) -> Result<()> {
        if self.transcript.trim().is_empty()
            || self.codes.quantizers != 16
            || self.codes.frames == 0
            || self.codes.frames >= 2048
            || self.codes.data.len() != self.codes.frames * 16
            || self.codes.data.iter().any(|&c| c >= 2048)
        {
            return Err(invalid(
                "expected reference transcript and valid 16-codebook reference audio",
            ));
        }
        Ok(())
    }
}
/// A demonstration by a separate speaker, optionally contrasted with another take.
#[derive(Debug, Clone)]
pub struct Performance {
    pub positive: Reference,
    pub negative: Option<Reference>,
}

impl Performance {
    pub fn new(positive: Reference) -> Self {
        Self {
            positive,
            negative: None,
        }
    }
    pub fn with_negative(mut self, negative: Reference) -> Self {
        self.negative = Some(negative);
        self
    }
}

#[derive(Debug, Clone)]
pub struct Request {
    pub text: String,
    pub speaker: String,
    pub instruction: String,
    pub reference: Option<Reference>,
    pub additional_references: Vec<Reference>,
    pub performance: Option<Performance>,
}
impl Default for Request {
    fn default() -> Self {
        Self {
            text: String::new(),
            speaker: "S0".into(),
            instruction: String::new(),
            reference: None,
            additional_references: vec![],
            performance: None,
        }
    }
}
impl Request {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Default::default()
        }
    }
    pub fn with_instruction(mut self, instruction: impl Into<String>) -> Self {
        self.instruction = instruction.into();
        self
    }
    /// Append a voice example, preserving the order of calls.
    pub fn with_reference(mut self, reference: Reference) -> Self {
        if self.reference.is_none() {
            self.reference = Some(reference);
        } else {
            self.additional_references.push(reference);
        }
        self
    }
    pub fn with_performance(mut self, performance: Performance) -> Self {
        self.performance = Some(performance);
        self
    }
    pub fn references(&self) -> impl Iterator<Item = &Reference> {
        self.reference.iter().chain(&self.additional_references)
    }
    pub fn validate(&self, settings: &Generation) -> Result<()> {
        if self.reference.is_none() && !self.additional_references.is_empty() {
            return Err(invalid("missing first reference"));
        }
        for r in self.references() {
            r.validate()?;
        }
        let mut contrast = false;
        if let Some(p) = &self.performance {
            if self.reference.is_none()
                || self.speaker.trim().is_empty()
                || settings.dual_cfg.is_some()
            {
                return Err(invalid(
                    "performance needs a labelled target voice reference and ordinary CFG",
                ));
            }
            p.positive.validate()?;
            if let Some(n) = &p.negative {
                n.validate()?;
                contrast = true;
            }
        }
        settings.validate_for(
            &self.text,
            &self.instruction,
            self.reference.is_some(),
            contrast,
        )
    }
    fn segment(&self, text: &str, instruct: bool) -> String {
        segment(
            &self.speaker,
            text,
            if instruct { &self.instruction } else { "" },
        )
    }
}
fn segment(s: &str, text: &str, instruction: &str) -> String {
    let mut prefix = if s.is_empty() || s.starts_with('[') && s.ends_with(']') {
        s.to_owned()
    } else {
        format!("[{s}]")
    };
    if !instruction.trim().is_empty() {
        prefix.push_str(&format!("<ins_bos>{}<ins_eos>", instruction.trim()));
    }
    prefix.push_str(text);
    prefix
}

pub struct Breeze {
    weights: Weights,
    metal: bool,
    tokenizer: Tokenizer,
    codec: Qwen3TTSTokenizer,
    backbone: Transformer,
    depth: Transformer,
}
impl Breeze {
    pub fn load(options: &Options) -> Result<Self> {
        let compute = ComputeConfig {
            backend: options.backend,
            ..Default::default()
        }
        .resolve(cfg!(feature = "metal"))?;
        let metal = compute.metal_enabled();
        let dir = releases::resolve(
            options
                .model
                .as_deref()
                .unwrap_or_else(|| releases::BREEZE.id.as_ref()),
            options.revision.as_deref(),
            options.local_files_only,
        )?;
        let config = json::read(dir.join("config.json"))?;
        let backbone = Transformer::qwen(
            Config::read(config.get("backbone_config")?)?,
            "backbone_model",
        );
        let depth = generate::depth_model()?;
        let mapped = native::checkpoint::Weights::open_files(
            &dir,
            [
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
            ],
        )?;
        let weights = Weights::from_mapped(mapped, metal)?;
        let audio = dir.join("audio_tokenizer");
        let codec = Qwen3TTSTokenizer::from_weights(
            json::read(audio.join("config.json"))?,
            Weights::from_mapped(
                native::checkpoint::Weights::open_files(&audio, ["model.safetensors"])?,
                metal,
            )?,
        )?;
        let tokenizer = Tokenizer::load(&dir.join("tokenizer.json"))?;
        Ok(Self {
            weights,
            metal,
            tokenizer,
            codec,
            backbone,
            depth,
        })
    }
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    pub fn codec(&self) -> &Qwen3TTSTokenizer {
        &self.codec
    }
    pub fn backend(&self) -> Backend {
        if self.metal {
            Backend::Metal
        } else {
            Backend::Cpu
        }
    }
    pub fn reference(&self, audio: &Audio, transcript: &str) -> Result<Reference> {
        if transcript.trim().is_empty()
            || audio.samples.is_empty()
            || audio.sample_rate == 0
            || audio.samples.iter().any(|v| !v.is_finite())
            || audio.samples.len() as f64 / audio.sample_rate as f64 > 163.8
        {
            return Err(invalid("invalid reference audio or transcript"));
        }
        Ok(Reference {
            codes: self.codec.encode(audio)?,
            transcript: transcript.trim().into(),
        })
    }
    /// Emit each complete 80 ms frame before the next backbone step. Returning
    /// an error from the callback cancels generation and drops all request state.
    pub fn stream(
        &self,
        r: &Request,
        g: &Generation,
        mut emit: impl FnMut(&Frame, &[f32]) -> Result<()>,
    ) -> Result<()> {
        self.stream_chunks(r, g, 1, |frames, pcm| emit(&frames[0], pcm))
    }
    /// Decode a fixed number of new frames per chunk. Flush an incomplete
    /// chunk on EOS or at the context limit, including for odd-length speech.
    pub fn stream_chunks(
        &self,
        r: &Request,
        g: &Generation,
        chunk_frames: usize,
        mut emit: impl FnMut(&[Frame], &[f32]) -> Result<()>,
    ) -> Result<()> {
        if !(1..=MAX_FRAMES).contains(&chunk_frames) {
            return Err(invalid("invalid codec chunk length"));
        }
        let mut decoder = self.codec.stream();
        let mut buffer = Vec::with_capacity(chunk_frames);
        let mut flush = |frames: &[Frame]| -> Result<()> {
            let codes = AudioCodes::new(frames.len(), 16, frames.as_flattened().to_vec())?;
            let pcm = decoder.decode(&codes)?;
            emit(frames, &pcm)
        };
        self.generate(std::slice::from_ref(r), g, |_, frame| {
            buffer.push(*frame);
            if buffer.len() == chunk_frames {
                flush(&buffer)?;
                buffer.clear();
            }
            Ok(())
        })?;
        if !buffer.is_empty() {
            flush(&buffer)?;
        }
        Ok(())
    }
    pub fn codes(&self, requests: &[Request], g: &Generation) -> Result<Vec<AudioCodes>> {
        if requests.len() > MAX_BATCH {
            return Err(invalid("batch exceeds 128 texts"));
        }
        let mut out = vec![AudioCodes::new(0, 16, vec![])?; requests.len()];
        self.generate(requests, g, |i, frame| {
            out[i].frames += 1;
            out[i].data.extend_from_slice(frame);
            Ok(())
        })?;
        Ok(out)
    }
    pub fn batch(&self, requests: &[Request], g: &Generation) -> Result<Vec<Audio>> {
        self.codes(requests, g)?
            .iter()
            .map(|c| {
                if c.frames == 0 {
                    Ok(Audio {
                        samples: vec![],
                        sample_rate: RATE,
                    })
                } else {
                    self.codec.decode(c)
                }
            })
            .collect()
    }
    pub fn synthesize(&self, r: &Request, g: &Generation) -> Result<Audio> {
        let mut samples = vec![];
        self.stream(r, g, |_, pcm| {
            samples.extend_from_slice(pcm);
            Ok(())
        })?;
        Audio::new(samples, RATE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn continuation_has_one_transcript_and_keeps_the_reference_reusable() -> Result<()> {
        let g = Generation::default();
        let mut r = Request::new(" along the river. ");
        r.speaker = "S2".into();
        r.reference = Some(Reference {
            transcript: "We walked ".into(),
            codes: AudioCodes::new(2, 16, (0..32).collect())?,
        });
        let mut options = Continuation::default();
        assert!(!options.omit_reference);
        let (full, codes) = options.prepare(&r, &g)?;
        assert_eq!(
            full.segment(&full.text, true),
            "[S2]We walked along the river."
        );
        assert!(full.reference.is_none());
        assert_eq!(codes.frames, 2);
        options.drop_last_frame = true;
        let (_, trimmed) = options.prepare(&r, &g)?;
        assert_eq!(trimmed.frames, 1);
        assert_eq!(trimmed.data, codes.data[..16]);
        options.omit_reference = true;
        let (same, hidden) = options.prepare(&r, &g)?;
        assert_eq!(same.text, full.text);
        assert_eq!(hidden.data, trimmed.data);
        assert_eq!(r.reference.as_ref().unwrap().codes.frames, 2);
        r.text = ", then stopped.".into();
        assert_eq!(options.prepare(&r, &g)?.0.text, "We walked, then stopped.");
        r.reference.as_mut().unwrap().transcript = "我们走到".into();
        r.text = "河边。".into();
        assert_eq!(options.prepare(&r, &g)?.0.text, "我们走到河边。");
        Ok(())
    }

    #[test]
    fn invalid_continuation_inputs() -> Result<()> {
        let mut r = Request::new("world!");
        let mut g = Generation::default();
        let mut options = Continuation::default();
        assert!(options.prepare(&r, &g).is_err());
        r.reference = Some(Reference {
            transcript: "Hello".into(),
            codes: AudioCodes::new(1, 16, vec![0; 16])?,
        });
        options.prepare(&r, &g)?;
        options.drop_last_frame = true;
        assert!(options.prepare(&r, &g).is_err());
        options.drop_last_frame = false;
        r.instruction = "Be gentle.".into();
        g.dual_cfg = Some((1., 2.));
        assert!(options.prepare(&r, &g).is_err());
        Ok(())
    }

    #[test]
    fn speaker_and_instruction_boundaries() {
        let mut r = Request::new("(laugh) Hello.");
        r.instruction = " Be gentle. ".into();
        assert_eq!(
            r.segment(&r.text, true),
            "[S0]<ins_bos>Be gentle.<ins_eos>(laugh) Hello."
        );
        r.speaker = "[S3]".into();
        assert_eq!(r.segment("[笑] 你好。", false), "[S3][笑] 你好。");
        r.speaker.clear();
        assert_eq!(r.segment("Hi", false), "Hi");
    }
    #[test]
    fn invalid_settings_and_reference() {
        let mut r = Request::new("Hello");
        let mut g = Generation {
            cfg_scale: 4.,
            ..Default::default()
        };
        assert!(r.validate(&g).is_err());
        r.instruction = "speak softly".into();
        assert!(r.validate(&g).is_ok());
        g.cfg_scale = 0.;
        assert!(r.validate(&g).is_ok());
        for value in [f32::NAN, -1., f32::INFINITY] {
            g.cfg_scale = value;
            assert!(r.validate(&g).is_err());
        }
        g.cfg_scale = 1.;
        g.dual_cfg = Some((2., 3.));
        assert!(r.validate(&g).is_err());
        r.reference = Some(Reference {
            transcript: "Quiet, please.".into(),
            codes: AudioCodes::new(1, 16, vec![0; 16]).unwrap(),
        });
        assert!(r.validate(&g).is_ok());
        r.reference.as_mut().unwrap().codes.data[3] = 2050;
        assert!(r.validate(&g).is_err());
    }
    #[test]
    fn multiple_examples_and_contrast_validation() -> Result<()> {
        let example = Reference {
            transcript: "Hi".into(),
            codes: AudioCodes::new(1, 16, vec![0; 16])?,
        };
        let mut r = Request::new("Hello.").with_performance(Performance::new(example.clone()));
        let mut g = Generation::default();
        assert!(r.validate(&g).is_err());
        r = r
            .with_reference(example.clone())
            .with_reference(example.clone());
        r.validate(&g)?;
        assert_eq!(r.references().count(), 2);
        assert!(Continuation::default().prepare(&r, &g).is_err());
        g.cfg_scale = 2.;
        assert!(r.validate(&g).is_err());
        r = r.with_performance(Performance::new(example.clone()).with_negative(example));
        r.validate(&g)?;
        g.cfg_scale = 1.;
        g.dual_cfg = Some((2., 1.));
        r.instruction = "Quiet".into();
        assert!(r.validate(&g).is_err());
        g.dual_cfg = None;
        r.additional_references[0].codes.data[2] = 2048;
        assert!(r.validate(&g).is_err());
        Ok(())
    }

    #[test]
    fn explicit_penalty_is_merged_once() {
        let g = Generation::default().with_penalty_processor(1.1).unwrap();
        assert_eq!(g.backbone.repetition_penalty, 1.1);
        assert!(g.with_penalty_processor(1.2).is_err());
        let mut g = Generation::default();
        g.backbone.repetition_penalty = 1.;
        assert_eq!(
            g.with_penalty_processor(1.2)
                .unwrap()
                .backbone
                .repetition_penalty,
            1.2
        );
    }
    #[test]
    fn pinned_codec_matches_qwen() {
        for &(name, sha) in qwen3_tts::releases::TOKENIZER.files {
            assert!(
                releases::BREEZE
                    .files
                    .contains(&(format!("audio_tokenizer/{name}").as_str(), sha))
            );
        }
        assert!(releases::resolve("models/example".as_ref(), Some("main"), true).is_err());
    }
    #[cfg(not(feature = "metal"))]
    #[test]
    fn metal_request_fails_before_checkpoint_access() {
        let err = Breeze::load(&Options {
            backend: Backend::Metal,
            local_files_only: true,
            ..Default::default()
        })
        .err()
        .unwrap();
        assert!(err.to_string().contains("metal"));
    }
}

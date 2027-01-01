//! [ACE Music](https://acemusic.ai) v1 Flash on Apple silicon.
//! Reuse a Model across requests to retain the loaded components.

#[cfg(feature = "metal")]
mod adapter;
#[cfg(feature = "metal")]
mod decoder;
#[cfg(feature = "metal")]
mod dit;
#[cfg(feature = "metal")]
mod encoder;
#[cfg(feature = "metal")]
mod filter;
#[cfg(feature = "metal")]
mod gpu;
#[cfg(feature = "metal")]
mod lm;
#[cfg(feature = "metal")]
mod model;
#[cfg(feature = "metal")]
mod progress;
#[cfg(feature = "metal")]
mod spectral;
#[cfg(feature = "metal")]
mod tokenizer;
#[cfg(feature = "metal")]
mod tower;

mod options;
mod prompts;
pub use prompts::{Example, examples};
mod output;
mod reference;
#[cfg(feature = "covers")]
pub use reference::{LyricLine, lyric_lines};
pub use reference::{ReferenceKind, reference_window};
pub mod releases;
mod score;
#[cfg(feature = "metal")]
mod section;
mod session;
#[cfg(feature = "stems")]
pub mod stems;
pub use session::{Session, line_after_edit, lyrics_around_section};
mod solver;
mod tempo;
pub use score::{ScoreEdit, ScoreFormat, encode_score};
pub use tempo::retime;
#[cfg(test)]
mod tests;

#[cfg(feature = "metal")]
pub use adapter::Adapter;
#[cfg(feature = "metal")]
pub use model::{Composition, Config, Model, Recording, Song};
use native::invalid;
pub use native::{Result, runtime::Backend, tensor::Tensor};
pub use options::{Request, Sampling, Voice};
pub use output::{RATE, save_audio, save_audio_with_gain};
pub use solver::{Render, Sampler};
#[cfg(all(test, feature = "metal"))]
use tests::{fixture, input_fixture};

#[cfg(any(feature = "metal", test))]
struct Random(u64);
#[cfg(any(feature = "metal", test))]
impl Random {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn uniform(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((z ^ (z >> 31)) >> 40) as f32 + 0.5) / 16777216.
    }
    fn normal(&mut self) -> f32 {
        (-2. * self.uniform().ln()).sqrt() * (std::f32::consts::TAU * self.uniform()).cos()
    }
}

impl Request {
    fn chat(&self) -> Result<String> {
        self.stage_chat(false, true)
    }
    fn stage_chat(&self, later: bool, style: bool) -> Result<String> {
        self.chat_with_score(
            later,
            style,
            self.abc || self.score.is_some() || self.voice.is_some(),
        )
    }
    fn chat_with_score(&self, later: bool, style: bool, abc: bool) -> Result<String> {
        let caption = if later && self.plan_caption_prompt {
            self.plan_caption.as_ref().unwrap_or(&self.caption)
        } else {
            &self.caption
        };
        let caption = caption.trim_start_matches('\u{feff}').trim();
        let lyrics = self
            .words()
            .trim_start_matches('\u{feff}')
            .replace("\r\n", "\n")
            .replace('\r', "\n")
            .lines()
            .map(str::trim)
            .collect::<Vec<_>>()
            .join("\n");
        if caption.is_empty() || caption.chars().count() + lyrics.chars().count() > 4096 {
            return Err(invalid(
                "A caption is required and combined text must fit 4096 characters",
            ));
        }
        let lyrics = if instrumental(&lyrics) {
            "[Instrumental]"
        } else {
            &lyrics
        };
        let user = format!("# Caption\n{caption}\n\n# Lyric\n{lyrics}\n");
        if (self.voice.is_some() || later && self.plan_caption_prompt)
            && user.chars().count() > 4096
        {
            return Err(invalid(
                "Reference prompt exceeds 4096 characters with headings",
            ));
        }
        let user: String = user.chars().take(4096).collect();
        let music = if style {
            self.style
                .iter()
                .map(|n| format!("<|{n:05}|>"))
                .collect::<String>()
        } else {
            String::new()
        };
        let reference = if self.style_slot && !music.is_empty() {
            &music
        } else {
            "none"
        };
        let turn = if self.style_turn && !music.is_empty() {
            let duration = (self.style.len() as f64 / 25.).round();
            format!(
                "<|im_start|>user\n# Caption\nA song\n\n# Lyric\n[Instrumental]\n\n\n# Reference\nnone\nuse_abc: false<|im_end|>\n<|im_start|>assistant\n<think>\ncaption: A song\nduration: {duration}\n</think>\n\n{music}<|im_end|>\n"
            )
        } else {
            String::new()
        };
        Ok(format!(
            "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n{turn}<|im_start|>user\n{user}\n\n# Reference\n{reference}\nuse_abc: {abc}<|im_end|>\n<|im_start|>assistant\n"
        ))
    }
}

fn strip_marks(line: &str) -> &str {
    line.trim_matches(|c:char| c.is_whitespace()||matches!(c,
        '\u{feff}'|'\u{200b}'..='\u{200f}'|'\u{061c}'|'\u{202a}'..='\u{202e}'|'\u{2066}'..='\u{2069}'))
}

fn instrumental(text: &str) -> bool {
    text.lines().all(|line| {
        let mut s = strip_marks(line);
        while let Some((tag, rest)) = s.strip_prefix('[').and_then(|v| v.split_once(']')) {
            if tag.is_empty() {
                return false;
            }
            s = rest.trim_start();
        }
        s.is_empty()
    })
}

#[derive(Debug, Clone, Default)]
pub struct Condition {
    pub caption: String,
    pub lyrics: String,
    pub duration: f64,
    pub bpm: Option<f64>,
    pub timesignature: String,
    pub keyscale: String,
    pub language: String,
}
#[cfg(any(feature = "metal", test))]
impl Condition {
    fn text(&self) -> [String; 2] {
        let meta = |s: &str| match s.trim() {
            "" | "-1" | "None" | "none" | "null" => "N/A".to_owned(),
            v => v.into(),
        };
        let language = self.vocal_language();
        [
            format!(
                "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n{}\n\n# Metas\n- bpm: {}\n- timesignature: {}\n- keyscale: {}\n- duration: {} seconds\n<|endoftext|>\n",
                self.caption,
                self.bpm.map_or("N/A".into(), |b| b.to_string()),
                meta(&self.timesignature.replace("time signature", "")),
                meta(&self.keyscale),
                self.duration.ceil()
            ),
            format!(
                "# Languages\n{language}\n\n# Lyric\n{}<|endoftext|>\n",
                self.lyrics
            ),
        ]
    }
    fn vocal_language(&self) -> String {
        let mut words = String::new();
        let mut rest = self.lyrics.as_str();
        while let Some((before, after)) = rest.split_once('[')
            && let Some((_, suffix)) = after.split_once(']')
        {
            words.push_str(before);
            words.push(' ');
            rest = suffix;
        }
        words.push_str(rest);
        if words.trim().is_empty() {
            return "zxx".into();
        }
        match self.language.split(',').next().unwrap().trim() {
            "" | "unknown" | "und" | "zxx" | "none" | "None" | "null" | "N/A" => {}
            code => return code.into(),
        }
        #[cfg(feature = "metal")]
        {
            unsafe extern "C" {
                fn ace_language(utf8: *const u8, size: usize) -> u16;
            }
            // The bridge copies this UTF-8 slice before running the recognizer.
            let code = unsafe { ace_language(words.as_ptr(), words.len()) }.to_be_bytes();
            if code.iter().all(u8::is_ascii_lowercase) {
                return String::from_utf8(code.to_vec()).unwrap();
            }
        }
        "en".into()
    }
}
pub fn validate_latent(x: &[f32]) -> Result<()> {
    if x.is_empty()
        || !x.len().is_multiple_of(128)
        || x.len() > 15000 * 128
        || x.iter().any(|x| !x.is_finite())
    {
        return Err(invalid(
            "Expected 1–15000 finite latent rows of 128 float32 values",
        ));
    }
    Ok(())
}
pub fn validate_tokens(ids: &[usize]) -> Result<()> {
    if ids.is_empty() || ids.len() > 15000 || ids.iter().any(|&i| i >= 32768) {
        return Err(invalid("Expected 1–15000 integer music codes in 0..32768"));
    }
    Ok(())
}
/// Decode up to ten minutes of audio as 48 kHz interleaved stereo for Flash.
/// Use this for file inputs to `Model::encode` and `Model::encode_latent`.
pub fn read_audio(path: impl AsRef<std::path::Path>) -> Result<Tensor> {
    native::audio::read_stereo_polyphase(path.as_ref(), RATE as u32, 600)
}

#[cfg(feature = "covers")]
pub fn transcribe(
    path: impl AsRef<std::path::Path>,
    offline: bool,
) -> Result<sheetsage2::Transcription> {
    let model = sheetsage2::SheetSage2::load(&sheetsage2::ModelOptions {
        local_files_only: offline,
        ..Default::default()
    })?;
    model.transcribe(path, &sheetsage2::Options::default())
}

/// Decode up to ten minutes of vocals and return timed Parakeet words.
#[cfg(feature = "covers")]
pub fn recognize(path: impl AsRef<std::path::Path>, offline: bool) -> Result<parakeet::Transcript> {
    let audio = native::audio::read_mono(path.as_ref(), 16000, Some(600 * 16000 + 1))?;
    if audio.len() > 600 * 16000 {
        return Err(invalid("Recording exceeds 600 seconds"));
    }
    let recognizer = parakeet::Parakeet::from_options(&parakeet::LoadOptions {
        local_files_only: offline,
        ..Default::default()
    })?;
    recognizer.transcribe(&audio)
}

#[cfg(all(test, feature = "metal"))]
#[path = "../bench/end_to_end.rs"]
mod end_to_end;

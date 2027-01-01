// Copyright 2026. Qwen model ports are derived from Apache-2.0 licensed
// implementations by Alibaba Qwen, Hugging Face, and Kyutai.
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(not(target_os = "macos"))]
compile_error!("qwen3_tts requires macOS (Apple Accelerate and CoreFoundation)");

pub mod audio;
mod checkpoint;
pub use checkpoint::Weights;
pub mod codec;
pub mod releases;
pub mod runtime;
pub use native::{Error, Result, invalid, json};
pub use runtime::{Backend, ModelOptions, Source, Voice};
#[cfg(feature = "metal")]
#[path = "apple/mod.rs"]
mod metal;
pub mod model;
pub mod nn;
mod speaker;
pub mod text;
pub mod transformer;

pub use audio::Audio;
pub use codec::{AudioCodes, Qwen3TTSTokenizer};
pub use model::{GenerationOptions, Qwen3TTSModel, VoiceClonePromptItem};

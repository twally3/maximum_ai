//! Checkpoint and device selection are local to each model instance.
use crate::{Result, invalid, releases};
use checkpoints::{Cache, Snapshot, Spec};
pub use native::runtime::Backend;
use native::runtime::ComputeConfig;
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Voice {
    #[default]
    Base,
    CustomVoice,
    VoiceDesign,
}
impl Voice {
    pub fn release(self) -> &'static Spec {
        match self {
            Self::Base => &releases::BASE,
            Self::CustomVoice => &releases::CUSTOM_VOICE,
            Self::VoiceDesign => &releases::VOICE_DESIGN,
        }
    }
    pub(crate) fn kind(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::CustomVoice => "custom_voice",
            Self::VoiceDesign => "voice_design",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Source {
    pub model: Option<PathBuf>,
    pub revision: Option<String>,
}
impl Source {
    pub(crate) fn resolve(&self, cache: &Cache, spec: &Spec) -> Result<Snapshot> {
        let path = self.model.as_deref().unwrap_or_else(|| spec.id.as_ref());
        cache.resolve(spec, path, self.revision.as_deref())
    }
}

#[derive(Clone, Debug, Default)]
pub struct ModelOptions {
    pub voice: Voice,
    pub source: Source,
    pub tokenizer: Source,
    pub backend: Backend,
    pub local_files_only: bool,
}

impl ModelOptions {
    pub(crate) fn metal(&self) -> Result<bool> {
        let compute = ComputeConfig {
            backend: self.backend,
            ..Default::default()
        }
        .resolve(cfg!(feature = "metal"))?;
        if !compute.metal_enabled() {
            return Ok(false);
        }
        #[cfg(feature = "metal")]
        if crate::metal::available()? {
            return Ok(true);
        }
        if self.backend == Backend::Metal {
            return Err(invalid("No compatible Qwen Metal device"));
        }
        Ok(false)
    }
}

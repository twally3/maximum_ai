//! Offline macOS speech recognition with NVIDIA Parakeet TDT 0.6B v3.
pub mod audio;
mod features;
mod gguf;
mod math;
#[cfg(feature = "metal")]
mod metal;
mod model;
mod quant;
pub mod releases;

pub use model::{Parakeet, Timings, Token, Transcript, Word};
use native::invalid;
use native::runtime::ComputeConfig;
pub use native::{Error, Result, runtime::Backend};
use std::path::{Path, PathBuf};

/// Checkpoint and execution policy for one recognizer.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    pub model: PathBuf,
    pub revision: Option<String>,
    pub gguf: Option<String>,
    pub local_files_only: bool,
    pub backend: Backend,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            model: releases::TDT_V3.id.into(),
            revision: None,
            gguf: None,
            local_files_only: false,
            backend: Backend::Auto,
        }
    }
}

impl Parakeet {
    /// Load a Hub ID or a verified local snapshot under models/.
    pub fn load(model: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_backend(model, Backend::Auto)
    }

    pub fn load_with_backend(model: impl AsRef<Path>, backend: Backend) -> Result<Self> {
        Self::from_options(&LoadOptions {
            model: model.as_ref().to_owned(),
            backend,
            ..Default::default()
        })
    }

    pub fn from_options(options: &LoadOptions) -> Result<Self> {
        let compute = ComputeConfig {
            backend: options.backend,
            ..Default::default()
        }
        .resolve(cfg!(feature = "metal"))?;
        let cache = checkpoints::Cache::workspace(options.local_files_only)?;
        let load_cpu = || {
            let path = cache.resolve_gguf(
                &releases::TDT_V3,
                &options.model,
                options.revision.as_deref(),
                options.gguf.as_deref(),
            )?;
            Self::from_verified_file(&path)
        };
        let model = load_cpu()?;
        #[cfg(feature = "metal")]
        if compute.metal_enabled() {
            return match model.into_metal() {
                Err(e) if compute.backend == Backend::Auto => {
                    // A partial upload has already released some CPU layers.
                    eprintln!("[parakeet] Metal unavailable ({e}), reloading on Accelerate CPU");
                    load_cpu()
                }
                result => result,
            };
        }
        #[cfg(not(feature = "metal"))]
        debug_assert_eq!(compute, ComputeConfig::CPU);
        Ok(model)
    }
}

#[cfg(all(test, not(feature = "metal")))]
#[test]
fn metal_requires_this_crates_feature_before_checkpoint_access() {
    let error = Parakeet::from_options(&LoadOptions {
        backend: Backend::Metal,
        local_files_only: true,
        ..Default::default()
    })
    .err()
    .expect("Metal must be rejected");
    assert!(error.to_string().contains("'metal' feature"));
}

#[cfg(test)]
#[path = "../../native/src/test_dir.rs"]
mod test_dir;

//! Nemotron 3.5 streaming and offline speech recognition on macOS.
pub mod audio;
pub mod cli;
mod decoder;
mod math;
#[cfg(feature = "metal")]
pub mod metal;
pub mod microphone;
mod model;
#[cfg(feature = "metal")]
mod objc;
mod quant;
mod recognizer;
pub mod releases;

pub use decoder::{Transcript, Word};
pub use model::Model;
pub use native::{Error, Result, runtime::Backend};
use native::{invalid, runtime::ComputeConfig};
pub use recognizer::Stream;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub model: PathBuf,
    pub revision: Option<String>,
    pub gguf: Option<String>,
    pub local_files_only: bool,
    pub backend: Backend,
    /// An explicit device index requires Metal. Device zero prefers a dedicated GPU.
    pub gpu: Option<usize>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            model: releases::STREAMING_0_6B.id.into(),
            revision: None,
            gguf: None,
            local_files_only: false,
            backend: Backend::Auto,
            gpu: None,
        }
    }
}

impl Model {
    /// Load the CPU recognizer, as in the standalone crate. All paths use the verified cache.
    pub fn load(model: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_gpu(model, -1)
    }

    pub fn load_with_gpu(model: impl AsRef<Path>, gpu: i32) -> Result<Self> {
        if gpu < -1 {
            return Err(invalid("Expected --gpu -1 or a nonnegative index"));
        }
        Self::from_options(&LoadOptions {
            model: model.as_ref().to_owned(),
            backend: if gpu == -1 {
                Backend::Cpu
            } else {
                Backend::Metal
            },
            gpu: usize::try_from(gpu).ok(),
            ..Default::default()
        })
    }

    pub fn from_options(options: &LoadOptions) -> Result<Self> {
        let backend = match (options.backend, options.gpu) {
            (Backend::Cpu, Some(_)) => return Err(invalid("GPU index conflicts with CPU backend")),
            (_, Some(_)) => Backend::Metal,
            (backend, None) => backend,
        };
        let compute = ComputeConfig {
            backend,
            ..Default::default()
        }
        .resolve_features(cfg!(feature = "metal"))?;
        let cache = checkpoints::Cache::workspace(options.local_files_only)?;
        let load_cpu = || {
            let path = cache.resolve_gguf(
                &releases::STREAMING_0_6B,
                &options.model,
                options.revision.as_deref(),
                options.gguf.as_deref(),
            )?;
            Self::from_verified_file(&path)
        };
        #[cfg(feature = "metal")]
        if compute.backend != Backend::Cpu {
            // Nemotron owns its device and queue. The shared Metal runtime
            // probes the system default, which can be a different GPU.
            let attempt = match metal::Metal::new(options.gpu) {
                Ok(metal) => load_cpu()?.into_metal(metal),
                Err(e) => Err(e),
            };
            return match attempt {
                Err(e) if compute.backend == Backend::Auto => {
                    // A failed upload may have consumed part of the encoder.
                    eprintln!("[nemotron] Metal unavailable ({e}), using Accelerate CPU");
                    load_cpu()
                }
                result => result,
            };
        }
        #[cfg(not(feature = "metal"))]
        debug_assert_eq!(compute, ComputeConfig::CPU);
        load_cpu()
    }

    pub fn backend(&self) -> Backend {
        #[cfg(feature = "metal")]
        if self.metal.is_some() {
            return Backend::Metal;
        }
        Backend::Cpu
    }
}

#[cfg(all(test, not(feature = "metal")))]
#[test]
fn explicit_gpu_requires_local_feature_before_checkpoint_access() {
    for (backend, gpu) in [(Backend::Metal, None), (Backend::Auto, Some(0))] {
        let err = Model::from_options(&LoadOptions {
            backend,
            gpu,
            local_files_only: true,
            ..Default::default()
        })
        .err()
        .unwrap();
        assert!(err.to_string().contains("'metal' feature"));
    }
}

#[test]
fn local_loads_cannot_bypass_checkpoint_verification() {
    let err = Model::load("Cargo.toml").err().unwrap();
    assert!(err.to_string().contains("workspace models/"));
    let err = Model::from_options(&LoadOptions {
        revision: Some("0000000000000000000000000000000000000000".into()),
        local_files_only: true,
        backend: Backend::Cpu,
        ..Default::default()
    })
    .err()
    .unwrap();
    assert!(err.to_string().contains("No cached checkpoint"));
}

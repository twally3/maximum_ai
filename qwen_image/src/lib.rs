//! Text-to-image and ordered reference editing with Qwen Image 2.1.
mod options;
pub mod releases;
pub use native::{Result, runtime::Backend};
pub use options::{Attention, LoadOptions, Precision, Request, Reuse, Sdpa};

#[cfg(qwen_metal)]
mod dit;
#[cfg(qwen_metal)]
mod encoder;
#[cfg(qwen_metal)]
mod gpu;
#[cfg(qwen_metal)]
mod image;
#[cfg(qwen_metal)]
pub use image::read_rgba;
#[cfg(qwen_metal)]
mod packed;
#[cfg(qwen_metal)]
mod quant;
#[cfg(qwen_metal)]
mod sampling;
#[cfg(qwen_metal)]
mod session;
#[cfg(qwen_metal)]
mod tokenizer;
#[cfg(qwen_metal)]
mod vae;
#[cfg(qwen_metal)]
mod weights;
#[cfg(qwen_metal)]
pub use session::Session;

impl LoadOptions {
    /// Check build features and backend policy. Session::open also probes the device.
    pub fn check_backend(&self) -> Result<()> {
        use native::runtime::ComputeConfig;
        let config = ComputeConfig {
            backend: self.backend,
            ..Default::default()
        }
        .resolve_features(cfg!(qwen_metal))?;
        if config.backend == Backend::Cpu {
            return Err(native::invalid(
                "Qwen Image requires Apple silicon and the metal feature. CPU inference is unavailable.",
            ));
        }
        Ok(())
    }
    /// Verify the selected pipeline, including every configuration and tokenizer file.
    pub fn resolve(&self) -> Result<checkpoints::Snapshot> {
        use releases::{BASE, TURBO};
        let cache = checkpoints::Cache::workspace(self.local_files_only)?;
        let rev = self.revision.as_deref();
        let model = self.model.as_path();
        if model == std::path::Path::new("base") || model == std::path::Path::new(BASE.id) {
            return cache.resolve(&BASE, BASE.id.as_ref(), rev);
        }
        if model == std::path::Path::new("turbo") || model == std::path::Path::new(TURBO.id) {
            return cache.resolve(&TURBO, TURBO.id.as_ref(), rev);
        }
        // Local exports need no marker. The resolver checks the small model
        // index against the release pin before reading any component weights.
        if rev == Some(BASE.revision) {
            return cache.resolve(&BASE, model, rev);
        }
        if rev.is_some() {
            return cache.resolve(&TURBO, model, rev);
        }
        cache.resolve(&TURBO, model, None).or_else(|turbo| {
            cache.resolve(&BASE, model, None).map_err(|base| {
                native::invalid(format!(
                    "Could not verify Qwen Image checkpoint (Turbo: {turbo}, base: {base})"
                ))
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_cpu_before_loading() {
        let opts = LoadOptions {
            backend: Backend::Cpu,
            ..Default::default()
        };
        assert!(opts.check_backend().is_err());
    }
    #[cfg(not(qwen_metal))]
    #[test]
    fn no_metal_build_rejects_auto_and_metal() {
        for backend in [Backend::Auto, Backend::Metal] {
            assert!(
                LoadOptions {
                    backend,
                    ..Default::default()
                }
                .check_backend()
                .is_err()
            );
        }
    }
}

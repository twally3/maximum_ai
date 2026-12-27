//! YuE2 execution policy, independent of checkpoint and sampling configuration.
use crate::{Result, invalid};
pub use native::runtime::{Attention, Backend, ComputeConfig};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NarMode {
    #[default]
    Auto,
    /// Evaluate acoustic layers individually. Their matrix operations can still use Metal.
    Eager,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuntimeConfig {
    pub compute: ComputeConfig,
    /// Backend for single-token decoding.
    pub ar: Backend,
    pub nar: NarMode,
    /// None selects the automatic budget. Zero disables this weight cache.
    pub cpu_cache_mib: Option<usize>,
    /// Applies to both converted matrices and the single-token weight cache.
    pub gpu_cache_mib: Option<usize>,
}

impl RuntimeConfig {
    /// Validate requested settings before loading any checkpoints.
    pub fn resolve(mut self) -> Result<Self> {
        if self.compute.backend == Backend::Cpu && self.ar == Backend::Metal {
            return Err(invalid("Metal AR decoding conflicts with the CPU backend"));
        }
        for limit in [self.cpu_cache_mib, self.gpu_cache_mib]
            .into_iter()
            .flatten()
        {
            if limit.checked_mul(1 << 20).is_none() {
                return Err(invalid("Cache size in MiB is too large"));
            }
        }
        if self.ar == Backend::Metal {
            self.compute.backend = Backend::Metal;
        }
        if !cfg!(feature = "metal") && self.gpu_cache_mib.is_some() {
            return Err(invalid("The GPU cache requires the 'metal' feature"));
        }
        self.compute = self.compute.resolve(cfg!(feature = "metal"))?;
        Ok(self)
    }

    #[cfg(feature = "metal")]
    pub(crate) fn gpu_cache_bytes(self) -> usize {
        // SIZE_MAX signals automatic sizing and cannot be a whole number of MiB.
        self.gpu_cache_mib.map_or(usize::MAX, |mib| mib << 20)
    }
}

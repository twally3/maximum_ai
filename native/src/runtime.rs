//! Execution settings shared by models. Hardware availability is cached, policy is per model.
use crate::{Error, Result, invalid, tensor};
use std::str::FromStr;

/// Current default device and host memory counters in bytes. A zero
/// recommendation, available count or pressure code means unavailable.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct MetalMemory {
    pub physical: u64,
    pub recommended: u64,
    /// Free plus file-backed memory, counting speculative pages once.
    pub available: u64,
    /// macOS pressure level (1 normal, 2 warning, 4 critical).
    pub pressure: i32,
    pub unified: bool,
}

/// Read current counters on each call. Do not cache transient headroom.
pub fn metal_memory() -> Option<MetalMemory> {
    #[cfg(feature = "metal")]
    {
        unsafe extern "C" {
            fn maximum_metal_memory(out: *mut MetalMemory) -> bool;
        }
        let mut info = MetalMemory::default();
        unsafe { maximum_metal_memory(&mut info) }.then_some(info)
    }
    #[cfg(not(feature = "metal"))]
    None
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Backend {
    /// Use Metal when available and Accelerate otherwise.
    #[default]
    Auto,
    Cpu,
    /// Require a usable Metal device. Individual operations can still use Accelerate.
    Metal,
}

impl FromStr for Backend {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "metal" => Ok(Self::Metal),
            _ => Err(invalid(format!(
                "Expected auto, cpu or metal, got {value:?}"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Attention {
    #[default]
    Auto,
    Cpu,
    /// Use tiled Metal attention instead of a fused implementation when eligible.
    Tiled,
}

impl FromStr for Attention {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "tiled" => Ok(Self::Tiled),
            _ => Err(invalid(format!(
                "Expected auto, cpu or tiled attention, got {value:?}"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputeConfig {
    pub backend: Backend,
    pub attention: Attention,
}

impl ComputeConfig {
    pub const CPU: Self = Self {
        backend: Backend::Cpu,
        attention: Attention::Cpu,
    };

    /// Use the calling project's feature set. Another workspace member can
    /// enable Metal on the shared native crate through Cargo feature unification.
    pub fn resolve(self, metal_compiled: bool) -> Result<Self> {
        let config = self.resolve_features(metal_compiled)?;
        if (config.backend == Backend::Metal || config.attention == Attention::Tiled)
            && !tensor::metal_available()
        {
            return Err(invalid("No compatible Metal device available"));
        }
        Ok(config)
    }

    /// Apply backend and feature policy without probing the system default GPU.
    /// Callers that select their own device must check it before using Metal.
    pub fn resolve_features(self, metal_compiled: bool) -> Result<Self> {
        if self.backend == Backend::Cpu && self.attention == Attention::Tiled {
            return Err(invalid(
                "Tiled Metal attention conflicts with the CPU backend",
            ));
        }
        if metal_compiled && cfg!(feature = "metal") {
            return Ok(self);
        }
        if self.backend == Backend::Metal || self.attention == Attention::Tiled {
            return Err(invalid("This setting requires the 'metal' feature"));
        }
        Ok(Self::CPU)
    }

    pub fn metal_enabled(self) -> bool {
        self.backend != Backend::Cpu && tensor::metal_available()
    }

    pub fn metal_attention(self) -> bool {
        self.attention != Attention::Cpu && self.metal_enabled()
    }

    pub fn backend_name(self) -> String {
        if self.backend == Backend::Cpu {
            "Accelerate CPU".into()
        } else {
            tensor::backend_name()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_selection_is_local_to_the_caller() -> Result<()> {
        let automatic = ComputeConfig::default();
        let cpu = automatic.resolve(false)?;
        assert!(!cpu.metal_enabled());
        assert!(!cpu.metal_attention());
        assert_eq!(cpu.backend_name(), "Accelerate CPU");
        assert_eq!(automatic.backend, Backend::Auto);
        assert_eq!(automatic.attention, Attention::Auto);
        for compute in [
            ComputeConfig {
                backend: Backend::Metal,
                ..automatic
            },
            ComputeConfig {
                attention: Attention::Tiled,
                ..automatic
            },
        ] {
            assert!(compute.resolve(false).is_err());
        }
        Ok(())
    }

    #[test]
    fn custom_device_policy_checks_features_without_default_gpu() {
        let required = ComputeConfig {
            backend: Backend::Metal,
            ..Default::default()
        };
        assert!(required.resolve_features(false).is_err());
        assert_eq!(
            required.resolve_features(true).is_ok(),
            cfg!(feature = "metal")
        );
        assert_eq!(
            ComputeConfig::default().resolve_features(false).unwrap(),
            ComputeConfig::CPU
        );
    }

    #[test]
    fn rejects_invalid_and_conflicting_settings() {
        assert!("gpu".parse::<Backend>().is_err());
        assert!("flash".parse::<Attention>().is_err());
        assert!(
            ComputeConfig {
                backend: Backend::Cpu,
                attention: Attention::Tiled
            }
            .resolve(true)
            .is_err()
        );
    }
}

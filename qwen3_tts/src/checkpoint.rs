//! Per-model caches for Qwen projections, transposed convolutions and codebooks.
use crate::{Result, invalid};
use native::checkpoint as shared;
#[cfg(feature = "metal")]
use shared::DType;
use std::{collections::BTreeMap, path::Path, sync::OnceLock};
pub struct Weight {
    raw: shared::Weight,
    converted: OnceLock<Vec<f32>>,
    #[cfg(feature = "metal")]
    gpu: OnceLock<crate::metal::Buffer>,
    #[cfg(feature = "metal")]
    packed_gpu: std::sync::Mutex<BTreeMap<usize, crate::metal::Buffer>>,
    normalized: OnceLock<crate::nn::Matrix>,
}
impl std::ops::Deref for Weight {
    type Target = shared::Weight;
    fn deref(&self) -> &Self::Target {
        &self.raw
    }
}
impl Weight {
    pub(crate) fn normalized_rows(&self, usage: &Weight, metal: bool) -> Result<crate::nn::Matrix> {
        if self.normalized.get().is_none() {
            if self.shape.len() != 2 || usage.len() != self.shape[0] {
                return Err(invalid("codebook shape mismatch"));
            }
            let mut table =
                crate::nn::Matrix::new(self.shape[0], self.shape[1], self.data().to_vec())?
                    .on_device(metal);
            for (row, &denominator) in table.data.chunks_mut(table.cols).zip(usage.data()) {
                for v in row {
                    *v /= denominator.max(1e-5);
                }
            }
            #[cfg(feature = "metal")]
            if metal {
                let _ = table.data.gpu()?;
            }
            let _ = self.normalized.set(table);
        }
        Ok(self.normalized.get().unwrap().clone())
    }
    #[cfg(feature = "metal")]
    pub(crate) fn transpose_kernel(&self, groups: usize) -> Result<crate::metal::Buffer> {
        let mut packed = self.packed_gpu.lock().unwrap();
        if let Some(buffer) = packed.get(&groups) {
            return Ok(buffer.clone());
        }
        let (w, d) = self.gpu()?;
        let input = self.shape[0] / groups;
        let out = self.shape[1];
        let kernel = self.shape[2];
        let buffer = crate::metal::Buffer::allocate(self.len() * 4)?;
        crate::metal::run(
            "pack_transpose",
            &crate::metal::Params::ints(&[self.len(), input, out, kernel, d]),
            &[w, &buffer],
            [self.len(), 1, 1],
            [256, 1, 1],
        )?;
        packed.insert(groups, buffer.clone());
        Ok(buffer)
    }

    #[cfg(feature = "metal")]
    pub(crate) fn gpu(&self) -> Result<(&crate::metal::Buffer, usize)> {
        let dtype = match self.dtype {
            DType::F32 => 0,
            DType::BF16 => 1,
            DType::F16 => 2,
        };
        if self.gpu.get().is_none() {
            let _ = self
                .gpu
                .set(crate::metal::Buffer::upload(self.raw_bytes())?);
        }
        Ok((self.gpu.get().unwrap(), dtype))
    }
    pub fn data(&self) -> &[f32] {
        if let Some(values) = self.raw.as_f32_slice() {
            return values;
        }
        self.converted.get_or_init(|| self.raw.values())
    }
    pub fn row(&self, index: usize) -> Result<Vec<f32>> {
        if self.shape.len() != 2 || index >= self.shape[0] {
            return Err(invalid("Embedding index outside vocabulary"));
        }
        let width = self.shape[1];
        let mut result = vec![0.; width];
        self.copy_range(index * width, (index + 1) * width, &mut result);
        Ok(result)
    }
}
pub struct Weights {
    tensors: BTreeMap<String, Weight>,
    pub(crate) metal: bool,
}
impl Weights {
    pub(crate) fn load(directory: &Path, metal: bool) -> Result<Self> {
        Self::from_mapped(shared::Weights::open(directory)?, metal)
    }
    /// Attach the projection caches to an already verified set of tensors.
    pub fn from_mapped(mapped: shared::Weights, metal: bool) -> Result<Self> {
        let mut tensors = BTreeMap::new();
        for name in mapped.names() {
            let raw = mapped.tensor(name)?;
            tensors.insert(
                name.into(),
                Weight {
                    raw,
                    converted: OnceLock::new(),
                    normalized: OnceLock::new(),
                    #[cfg(feature = "metal")]
                    gpu: OnceLock::new(),
                    #[cfg(feature = "metal")]
                    packed_gpu: Default::default(),
                },
            );
        }
        Ok(Self { tensors, metal })
    }
    pub fn get(&self, name: &str) -> Result<&Weight> {
        self.tensors
            .get(name)
            .ok_or_else(|| invalid(format!("checkpoint lacks tensor {name}")))
    }
    pub fn optional(&self, name: &str) -> Option<&Weight> {
        self.tensors.get(name)
    }
}

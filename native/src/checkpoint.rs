//! Memory-mapped safetensors; no model code is executed when loading a checkpoint.
use crate::{Result, invalid, json};
use std::{
    collections::BTreeMap,
    ffi::c_void,
    fs::File,
    os::{fd::AsRawFd, unix::fs::FileExt},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
}
pub fn resource_id() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}
struct Mapping {
    file: File,
    ptr: *mut c_void,
    len: usize,
    id: usize,
}
// Mappings are immutable and remain alive until every tensor view has dropped.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}
impl Mapping {
    fn open(path: &Path) -> Result<Self> {
        let f = File::open(path)?;
        let len = usize::try_from(f.metadata()?.len())?;
        if len < 8 {
            return Err(invalid("Short safetensors file"));
        }
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, f.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(Self {
            file: f,
            ptr,
            len,
            id: resource_id(),
        })
    }
    fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.cast(), self.len) }
    }
}
impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe {
            munmap(self.ptr, self.len);
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DType {
    F32,
    BF16,
    F16,
}
impl DType {
    fn width(self) -> usize {
        if self == Self::F32 { 4 } else { 2 }
    }
}
#[derive(Clone)]
pub struct Weight {
    map: Arc<Mapping>,
    offset: usize,
    pub shape: Vec<usize>,
    pub dtype: DType,
}
impl Weight {
    pub fn cache_identity(&self) -> (usize, usize, usize) {
        (self.map.id, self.offset, self.len())
    }
    pub fn raw_bytes(&self) -> &[u8] {
        &self.map.bytes()[self.offset..self.offset + self.len() * self.dtype.width()]
    }
    /// Stream bytes from the mapped file directly into a caller-owned buffer.
    /// Large Metal uploads avoid faulting a second copy through the mapping.
    pub fn read_bytes_at(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        let bytes = self.len() * self.dtype.width();
        if offset > bytes || dst.len() > bytes - offset {
            return Err(invalid("Read outside checkpoint tensor"));
        }
        self.map
            .file
            .read_exact_at(dst, (self.offset + offset) as u64)?;
        Ok(())
    }
    /// Borrow aligned FP32 weights without copying the mapped tensor.
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        if self.dtype != DType::F32 || !cfg!(target_endian = "little") {
            return None;
        }
        // The map is immutable and owned by this weight. Every bit pattern is a
        // valid f32. Reject unaligned data instead of dropping partial values.
        let (prefix, values, suffix) = unsafe { self.raw_bytes().align_to::<f32>() };
        (prefix.is_empty() && suffix.is_empty()).then_some(values)
    }
    pub fn copy_range(&self, start: usize, end: usize, out: &mut [f32]) {
        assert!(start <= end && end <= self.len() && out.len() == end - start);
        let bytes = &self.map.bytes()
            [self.offset + start * self.dtype.width()..self.offset + end * self.dtype.width()];
        match self.dtype {
            DType::BF16 => {
                for (v, b) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                    *v = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
                }
            }
            DType::F32 => {
                for (v, b) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                    *v = f32::from_le_bytes(b.try_into().unwrap());
                }
            }
            DType::F16 => {
                for (v, b) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                    *v = half_to_float(u16::from_le_bytes([b[0], b[1]]));
                }
            }
        }
    }
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn get(&self, index: usize) -> f32 {
        assert!(index < self.len());
        let start = self.offset + index * self.dtype.width();
        let b = &self.map.bytes()[start..];
        match self.dtype {
            DType::F32 => f32::from_le_bytes(b[..4].try_into().unwrap()),
            DType::BF16 => f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16),
            DType::F16 => half_to_float(u16::from_le_bytes([b[0], b[1]])),
        }
    }
    pub fn values(&self) -> Vec<f32> {
        let mut values = vec![0.; self.len()];
        self.copy_range(0, self.len(), &mut values);
        values
    }
    pub fn expect(&self, shape: &[usize], name: &str) -> Result<()> {
        if self.shape != shape {
            return Err(invalid(format!(
                "Tensor {name}: expected {shape:?}, found {:?}",
                self.shape
            )));
        }
        Ok(())
    }
}
/// Decode an IEEE 754 binary16 value from checkpoint bits.
pub fn half_to_float(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as u32;
    let bits = if e == 0 {
        if m == 0 {
            sign
        } else {
            let shift = m.leading_zeros() - 21;
            sign | ((127 - 14 - shift) << 23) | ((m << shift & 1023) << 13)
        }
    } else if e == 31 {
        sign | 0x7f800000 | (m << 13)
    } else {
        sign | (((e + 112) as u32) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}
/// Packed integer words for model-specific kernels. Never interpreted as floats.
pub struct PackedU32 {
    map: Arc<Mapping>,
    range: std::ops::Range<usize>,
    pub shape: Vec<usize>,
}
impl PackedU32 {
    pub fn raw_bytes(&self) -> &[u8] {
        &self.map.bytes()[self.range.clone()]
    }
}

pub struct Weights {
    tensors: BTreeMap<String, Weight>,
    pub directory: PathBuf,
}
fn shard_filename(file: &str) -> bool {
    file.ends_with(".safetensors") && Path::new(file).file_name() == Some(file.as_ref())
}

/// The exact files the loader maps, shared with checkpoint verification.
pub fn weight_files(path: &Path) -> Result<Vec<String>> {
    let index = path.join("model.safetensors.index.json");
    let files: Vec<String> = if index.exists() {
        let v = json::read(index)?;
        v.get("weight_map")?
            .object()?
            .values()
            .map(|v| v.string().map(str::to_owned))
            .collect::<Result<std::collections::BTreeSet<_>>>()?
            .into_iter()
            .collect()
    } else {
        vec!["model.safetensors".into()]
    };
    if files.is_empty() || files.iter().any(|file| !shard_filename(file)) {
        return Err(invalid("Invalid or empty safetensors shard list"));
    }
    Ok(files)
}

impl Weights {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let files = weight_files(path)?;
        Self::open_files(path, files.iter().map(String::as_str))
    }

    /// Map an explicit verified shard list without consulting a directory index.
    pub fn open_files<'a>(path: &Path, files: impl IntoIterator<Item = &'a str>) -> Result<Self> {
        Self::map_files(path, files, false).map(|(weights, _)| weights)
    }

    /// Opt in to packed U32 tensors for a verified mixed floating/quantized shard.
    pub fn open_packed(path: &Path, file: &str) -> Result<(Self, BTreeMap<String, PackedU32>)> {
        Self::map_files(path, [file], true)
    }

    fn map_files<'a>(
        path: &Path,
        files: impl IntoIterator<Item = &'a str>,
        allow_packed: bool,
    ) -> Result<(Self, BTreeMap<String, PackedU32>)> {
        let mut packed = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut files = files.into_iter().peekable();
        if files.peek().is_none() {
            return Err(invalid("Empty safetensors shard list"));
        }
        for file in files {
            if !shard_filename(file) {
                return Err(invalid("Invalid safetensors shard filename"));
            }
            let map = Arc::new(Mapping::open(&path.join(file))?);
            let bytes = map.bytes();
            let header = usize::try_from(u64::from_le_bytes(bytes[..8].try_into()?))?;
            if header > 100_000_000 || header > bytes.len() - 8 {
                return Err(invalid("Invalid safetensors header size"));
            }
            let data = header + 8;
            let root = json::parse(std::str::from_utf8(&bytes[8..data])?)?;
            let mut ranges = Vec::new();
            for (name, v) in root.object()? {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = match v.get("dtype")?.string()? {
                    "F32" => Some(DType::F32),
                    "U32" if allow_packed => None,
                    "BF16" => Some(DType::BF16),
                    "F16" => Some(DType::F16),
                    d => return Err(invalid(format!("Unsupported dtype {d} for {name}"))),
                };
                let shape = v
                    .get("shape")?
                    .array()?
                    .iter()
                    .map(json::Value::usize)
                    .collect::<Result<Vec<_>>>()?;
                let offsets = v.get("data_offsets")?.array()?;
                if offsets.len() != 2 {
                    return Err(invalid("Invalid tensor offsets"));
                }
                let a = offsets[0].usize()?;
                let b = offsets[1].usize()?;
                let count = shape
                    .iter()
                    .try_fold(1usize, |a, &b| a.checked_mul(b))
                    .ok_or_else(|| invalid("Tensor size overflow"))?;
                let size = count
                    .checked_mul(dtype.map_or(4, DType::width))
                    .ok_or_else(|| invalid("Tensor bytes overflow"))?;
                if b < a || b > bytes.len() - data || b - a != size {
                    return Err(invalid(format!("Invalid tensor extent {name}")));
                }
                ranges.push((a, b));
                let Some(dtype) = dtype else {
                    packed.insert(
                        name.clone(),
                        PackedU32 {
                            map: map.clone(),
                            range: data + a..data + b,
                            shape,
                        },
                    );
                    continue;
                };
                let w = Weight {
                    map: map.clone(),
                    offset: data + a,
                    shape,
                    dtype,
                };
                if tensors.insert(name.clone(), w).is_some() {
                    return Err(invalid(format!("Duplicate tensor {name}")));
                }
            }
            ranges.sort_unstable();
            if ranges.windows(2).any(|r| r[0].1 > r[1].0) {
                return Err(invalid("Overlapping safetensors tensors"));
            }
        }
        Ok((
            Self {
                tensors,
                directory: path.to_owned(),
            },
            packed,
        ))
    }
    /// Share immutable mappings under a prefix, with that prefix stripped.
    pub fn submodule(&self, prefix: &str) -> Self {
        Self {
            directory: self.directory.clone(),
            tensors: self
                .tensors
                .iter()
                .filter_map(|(name, w)| Some((name.strip_prefix(prefix)?.to_owned(), w.clone())))
                .collect(),
        }
    }
    pub fn tensor(&self, name: &str) -> Result<Weight> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| invalid(format!("Missing checkpoint tensor {name}")))
    }
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }
    pub fn checked(&self, name: &str, shape: &[usize]) -> Result<Weight> {
        let w = self.tensor(name)?;
        w.expect(shape, name)?;
        Ok(w)
    }
}
#[cfg(test)]
mod tests;

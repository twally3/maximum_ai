use crate::checkpoint::half_to_float;
use crate::{Result, invalid};
use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};

#[derive(Debug)]
pub enum Value {
    Integer(i64),
    Float(f64),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
    /// Packed U8 metadata larger than the one-million element array limit.
    Bytes(Vec<u8>),
}
impl Value {
    pub fn integer(&self) -> Result<usize> {
        match self {
            Self::Integer(x) if *x >= 0 => Ok(*x as usize),
            _ => Err(invalid("expected nonnegative integer metadata")),
        }
    }
    pub fn float(&self) -> Result<f32> {
        match self {
            Self::Float(x) => Ok(*x as f32),
            _ => Err(invalid("expected floating point metadata")),
        }
    }
    pub fn string(&self) -> Result<&str> {
        match self {
            Self::String(x) => Ok(x),
            _ => Err(invalid("expected string metadata")),
        }
    }
    pub fn boolean(&self) -> Result<bool> {
        match self {
            Self::Bool(x) => Ok(*x),
            _ => Err(invalid("expected boolean metadata")),
        }
    }
}
pub struct Tensor {
    pub dims: Vec<usize>,
    pub kind: u32,
    pub q8: Option<Vec<u8>>,
    pub data: Vec<f32>,
}
struct TensorInfo {
    name: String,
    dims: Vec<usize>,
    kind: u32,
    offset: u64,
}
pub struct Gguf {
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, Tensor>,
}
fn bytes<const N: usize>(r: &mut impl Read) -> Result<[u8; N]> {
    let mut b = [0; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn u32le(r: &mut impl Read) -> Result<u32> {
    Ok(u32::from_le_bytes(bytes(r)?))
}
fn u64le(r: &mut impl Read) -> Result<u64> {
    Ok(u64::from_le_bytes(bytes(r)?))
}
fn string(r: &mut impl Read) -> Result<String> {
    let len = u64le(r)?;
    if len > 16 * 1024 * 1024 {
        return Err(invalid("GGUF string exceeds size limit"));
    }
    let mut b = vec![0; len as usize];
    r.read_exact(&mut b)?;
    String::from_utf8(b).map_err(|e| invalid(e.to_string()))
}
fn value(r: &mut impl Read, t: u32, depth: usize) -> Result<Value> {
    if depth > 4 {
        return Err(invalid("GGUF metadata nesting exceeds limit"));
    }
    Ok(match t {
        0 => Value::Integer(bytes::<1>(r)?[0] as i64),
        1 => Value::Integer(bytes::<1>(r)?[0] as i8 as i64),
        2 => Value::Integer(u16::from_le_bytes(bytes(r)?) as i64),
        3 => Value::Integer(i16::from_le_bytes(bytes(r)?) as i64),
        4 => Value::Integer(u32le(r)? as i64),
        5 => Value::Integer(i32::from_le_bytes(bytes(r)?) as i64),
        6 => Value::Float(f32::from_le_bytes(bytes(r)?) as f64),
        7 => Value::Bool(bytes::<1>(r)?[0] != 0),
        8 => Value::String(string(r)?),
        9 => {
            let kind = u32le(r)?;
            let n = u64le(r)?;
            if kind == 0 && n > 1_000_000 && n <= 64 * 1024 * 1024 {
                let mut raw = vec![0; n as usize];
                r.read_exact(&mut raw)?;
                return Ok(Value::Bytes(raw));
            }
            if n > 1_000_000 {
                return Err(invalid("GGUF metadata array exceeds limit"));
            }
            Value::Array(
                (0..n)
                    .map(|_| value(r, kind, depth + 1))
                    .collect::<Result<_>>()?,
            )
        }
        10 => {
            Value::Integer(i64::try_from(u64le(r)?).map_err(|_| invalid("GGUF integer overflow"))?)
        }
        11 => Value::Integer(i64::from_le_bytes(bytes(r)?)),
        12 => Value::Float(f64::from_le_bytes(bytes(r)?)),
        _ => return Err(invalid(format!("unsupported GGUF metadata type {t}"))),
    })
}
impl Gguf {
    /// Read one verified GGUF. Check model metadata before allocating weights.
    /// The caller selects tensors that need their packed Q8 blocks alongside FP32.
    pub fn load(
        path: &Path,
        check: impl FnOnce(&Self) -> Result<()>,
        keep_q8: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        let mut tensors = HashMap::new();
        let mut result = Self::visit(path, check, |name, dims, kind, raw| {
            let data = decode(kind, &raw)?;
            if data.iter().any(|v| !v.is_finite()) {
                return Err(invalid(format!("non-finite weights in {name}")));
            }
            let q8 = (kind == 8 && keep_q8(&name)).then_some(raw);
            tensors.insert(
                name,
                Tensor {
                    dims,
                    kind,
                    q8,
                    data,
                },
            );
            Ok(())
        })?;
        result.tensors = tensors;
        Ok(result)
    }

    /// Visit validated tensor extents without first expanding the whole file to FP32.
    /// The returned directory contains metadata only.
    pub fn visit(
        path: &Path,
        check: impl FnOnce(&Self) -> Result<()>,
        mut consume: impl FnMut(String, Vec<usize>, u32, Vec<u8>) -> Result<()>,
    ) -> Result<Self> {
        let mut names = std::collections::HashSet::new();
        let mut r = BufReader::new(File::open(path)?);
        if bytes::<4>(&mut r)? != *b"GGUF" {
            return Err(invalid("model is not a GGUF file"));
        }
        let version = u32le(&mut r)?;
        if !(2..=3).contains(&version) {
            return Err(invalid(format!("unsupported GGUF version {version}")));
        }
        let nt = u64le(&mut r)?;
        let nk = u64le(&mut r)?;
        if nt > 100_000 || nk > 100_000 {
            return Err(invalid("GGUF directory exceeds limit"));
        }
        let mut meta = HashMap::new();
        for _ in 0..nk {
            let k = string(&mut r)?;
            let ty = u32le(&mut r)?;
            if meta.insert(k, value(&mut r, ty, 0)?).is_some() {
                return Err(invalid("duplicate GGUF metadata key"));
            }
        }
        let model = Self {
            meta,
            tensors: HashMap::new(),
        };
        check(&model)?;
        let mut infos = Vec::new();
        for _ in 0..nt {
            let name = string(&mut r)?;
            let nd = u32le(&mut r)?;
            if nd == 0 || nd > 4 {
                return Err(invalid("invalid GGUF tensor rank"));
            }
            let dims = (0..nd)
                .map(|_| {
                    let x = u64le(&mut r)?;
                    if x == 0 || x > i32::MAX as u64 {
                        return Err(invalid("invalid GGUF tensor dimension"));
                    }
                    Ok(x as usize)
                })
                .collect::<Result<Vec<_>>>()?;
            infos.push(TensorInfo {
                name,
                dims,
                kind: u32le(&mut r)?,
                offset: u64le(&mut r)?,
            });
        }
        let alignment = model
            .meta
            .get("general.alignment")
            .map(Value::integer)
            .transpose()?
            .unwrap_or(32);
        if !alignment.is_power_of_two() || alignment > 4096 {
            return Err(invalid("invalid GGUF alignment"));
        }
        let pos = r.stream_position()?;
        let base = pos.div_ceil(alignment as u64) * alignment as u64;
        let file_size = r.get_ref().metadata()?.len();

        for info in infos {
            let n = info
                .dims
                .iter()
                .try_fold(1usize, |n, d| n.checked_mul(*d))
                .ok_or_else(|| invalid("tensor size overflow"))?;
            let len = match info.kind {
                0 => n.checked_mul(4),
                1 | 30 => n.checked_mul(2),
                8 if info.dims[0] % 32 == 0 => (n / 32).checked_mul(34),
                _ => {
                    return Err(invalid(format!(
                        "{}: unsupported GGUF tensor type {} (supported: F32, F16, BF16, Q8_0)",
                        info.name, info.kind
                    )));
                }
            }
            .ok_or_else(|| invalid("tensor byte size overflow"))?;
            let start = base
                .checked_add(info.offset)
                .ok_or_else(|| invalid("tensor offset overflow"))?;
            if start
                .checked_add(len as u64)
                .is_none_or(|end| end > file_size)
            {
                return Err(invalid(format!(
                    "{}: tensor extends beyond file",
                    info.name
                )));
            }
            r.seek(SeekFrom::Start(start))?;
            let mut raw = vec![0; len];
            r.read_exact(&mut raw)?;
            if !names.insert(info.name.clone()) {
                return Err(invalid("duplicate GGUF tensor name"));
            }
            consume(info.name, info.dims, info.kind, raw)?;
        }
        Ok(model)
    }
    pub fn get(&self, k: &str) -> Result<&Value> {
        self.meta
            .get(k)
            .ok_or_else(|| invalid(format!("missing model metadata {k}")))
    }
    pub fn tensor(&self, k: &str) -> Result<&Tensor> {
        self.tensors
            .get(k)
            .ok_or_else(|| invalid(format!("missing model tensor {k}")))
    }
    pub fn int(&self, k: &str) -> Result<usize> {
        self.get(k)?.integer()
    }
    pub fn strings(&self, k: &str) -> Result<Vec<String>> {
        match self.get(k)? {
            Value::Array(items) => items.iter().map(|v| Ok(v.string()?.to_owned())).collect(),
            _ => Err(invalid(format!("expected string array {k}"))),
        }
    }
    pub fn take(&mut self, k: &str) -> Result<Tensor> {
        self.tensors
            .remove(k)
            .ok_or_else(|| invalid(format!("missing model tensor {k}")))
    }
}

/// Expand the floating point formats and Q8_0 blocks accepted by the reader.
pub fn decode(kind: u32, raw: &[u8]) -> Result<Vec<f32>> {
    let (bytes, items) = match kind {
        0 => (4, 1),
        1 | 30 => (2, 1),
        8 => (34, 32),
        _ => return Err(invalid("unsupported GGUF type")),
    };
    if !raw.len().is_multiple_of(bytes) {
        return Err(invalid("truncated GGUF data"));
    }
    let mut data = Vec::with_capacity(raw.len() / bytes * items);
    match kind {
        0 => data.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b)),
        ),
        1 => data.extend(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|&b| half_to_float(u16::from_le_bytes(b))),
        ),
        30 => data.extend(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f32::from_bits((u16::from_le_bytes(b) as u32) << 16)),
        ),
        8 => {
            for b in raw.as_chunks::<34>().0 {
                let scale = half_to_float(u16::from_le_bytes([b[0], b[1]]));
                data.extend(b[2..].iter().map(|x| (*x as i8 as f32) * scale));
            }
        }
        _ => unreachable!(),
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_dir::TestDir;
    use std::fs;

    fn string_field(bytes: &mut Vec<u8>, text: &str) {
        bytes.extend((text.len() as u64).to_le_bytes());
        bytes.extend(text.as_bytes());
    }

    #[test]
    fn packed_metadata_is_bounded_and_requires_complete_data() -> Result<()> {
        let mut raw = 0u32.to_le_bytes().to_vec();
        raw.extend(1_000_001u64.to_le_bytes());
        raw.resize(12 + 1_000_001, 37);
        assert!(matches!(value(&mut &raw[..],9,0)?,Value::Bytes(data) if data==raw[12..]));
        raw.pop();
        assert!(value(&mut &raw[..], 9, 0).is_err());
        raw[4..12].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(value(&mut &raw[..], 9, 0).is_err());
        assert!(decode(8, &[0; 33]).is_err());
        assert_eq!(decode(30, &[0x80, 0x3f])?, [1.0]);
        Ok(())
    }

    #[test]
    fn block_weights_round_trip_and_truncation_fails() -> Result<()> {
        let dir = TestDir::new();
        let path = dir.0.join("tiny.gguf");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        string_field(&mut bytes, "asr.head_type");
        bytes.extend(8u32.to_le_bytes());
        string_field(&mut bytes, "tdt");
        string_field(&mut bytes, "joint.pred.weight");
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(32u64.to_le_bytes());
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend(0x3800u16.to_le_bytes());
        bytes.extend([254u8; 32]);
        fs::write(&path, &bytes)?;
        let weight = Gguf::load(&path, |_| Ok(()), |_| true)?.take("joint.pred.weight")?;
        assert_eq!(weight.data, [-1.; 32]);
        assert_eq!(weight.q8.unwrap(), bytes[bytes.len() - 34..]);
        let dense = Gguf::load(
            &path,
            |g| {
                assert_eq!(g.get("asr.head_type")?.string()?, "tdt");
                Ok(())
            },
            |_| false,
        )?;
        assert!(dense.tensor("joint.pred.weight")?.q8.is_none());
        assert_eq!(dense.tensor("joint.pred.weight")?.data, weight.data);
        let scale = bytes.len() - 34;
        bytes[scale..scale + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
        fs::write(&path, &bytes)?;
        assert!(Gguf::load(&path, |_| Ok(()), |_| true).is_err());
        bytes[scale..scale + 2].copy_from_slice(&0x3800u16.to_le_bytes());
        bytes.pop();
        fs::write(&path, &bytes)?;
        assert!(Gguf::load(&path, |_| Ok(()), |_| true).is_err());
        Ok(())
    }
}

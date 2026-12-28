use crate::{Result, invalid};
use std::{
    ffi::{CStr, CString, c_char, c_void},
    ops::{Deref, DerefMut},
    sync::{Arc, Mutex, OnceLock},
};

unsafe extern "C" {
    fn qt_metal_create(source: *const c_char, error: *mut c_char, size: usize) -> *mut c_void;
    fn qt_metal_name(ctx: *mut c_void) -> *const c_char;
    fn qt_metal_error(ctx: *mut c_void) -> *const c_char;
    fn qt_metal_width(ctx: *mut c_void, name: *const c_char) -> u32;
    fn qt_metal_buffer(ctx: *mut c_void, bytes: *const c_void, length: usize) -> *mut c_void;
    fn qt_metal_release(buffer: *mut c_void);
    fn qt_metal_read(
        ctx: *mut c_void,
        buffer: *mut c_void,
        offset: usize,
        out: *mut c_void,
        length: usize,
    ) -> i32;
    fn qt_metal_run(
        ctx: *mut c_void,
        name: *const c_char,
        param: *const c_void,
        size: usize,
        buffers: *const *mut c_void,
        offsets: *const usize,
        count: usize,
        gx: usize,
        gy: usize,
        gz: usize,
        tx: usize,
        ty: usize,
        tz: usize,
    ) -> i32;
    fn qt_metal_gemm(
        ctx: *mut c_void,
        input: *mut c_void,
        input_offset: usize,
        weight: *mut c_void,
        weight_offset: usize,
        output: *mut c_void,
        output_offset: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> i32;
}
struct Context(*mut c_void);
unsafe impl Send for Context {}
static CONTEXT: OnceLock<std::result::Result<Option<Mutex<Context>>, String>> = OnceLock::new();
fn context() -> Result<Option<&'static Mutex<Context>>> {
    match CONTEXT.get_or_init(|| {
        let source = CString::new(format!(
            "{}\n{}\n{}",
            include_str!(concat!(env!("OUT_DIR"), "/math.metal")),
            include_str!("kernels.metal"),
            include_str!("sampling.metal")
        ))
        .unwrap();
        let mut error = vec![0i8; 8192];
        let ptr = unsafe { qt_metal_create(source.as_ptr(), error.as_mut_ptr(), error.len()) };
        if ptr.is_null() {
            let error = unsafe { CStr::from_ptr(error.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            // An unavailable device is normal in restricted execution environments.
            // A shader compilation error must never silently disable acceleration.
            if !error.contains("No Metal compute device") {
                return Err(error);
            }
            Ok(None)
        } else {
            eprintln!(
                "Qwen Metal: {} (float32 compute, original checkpoint precision)",
                unsafe { CStr::from_ptr(qt_metal_name(ptr)) }.to_string_lossy()
            );
            Ok(Some(Mutex::new(Context(ptr))))
        }
    }) {
        Ok(v) => Ok(v.as_ref()),
        Err(e) => Err(invalid(e.clone())),
    }
}
pub(crate) fn available() -> Result<bool> {
    Ok(context()?.is_some())
}
fn with_context<T>(f: impl FnOnce(*mut c_void) -> Result<T>) -> Result<T> {
    let c = context()?
        .ok_or_else(|| invalid("Metal device unavailable"))?
        .lock()
        .unwrap();
    f(c.0)
}
fn check(ctx: *mut c_void, ok: i32) -> Result<()> {
    if ok == 0 {
        Err(invalid(
            unsafe { CStr::from_ptr(qt_metal_error(ctx)) }
                .to_string_lossy()
                .into_owned(),
        ))
    } else {
        Ok(())
    }
}
struct Allocation {
    ptr: *mut c_void,
    bytes: usize,
    pooled: bool,
}
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}
static POOL: Mutex<Vec<Allocation>> = Mutex::new(Vec::new());
impl Drop for Allocation {
    fn drop(&mut self) {
        if self.pooled && self.bytes <= 64 * 1024 * 1024 {
            let mut pool = POOL.lock().unwrap();
            if pool.iter().map(|a| a.bytes).sum::<usize>() + self.bytes <= 256 * 1024 * 1024 {
                pool.push(Allocation {
                    ptr: self.ptr,
                    bytes: self.bytes,
                    pooled: false,
                });
                return;
            }
        }
        unsafe { qt_metal_release(self.ptr) };
    }
}
#[derive(Clone)]
pub(crate) struct Buffer {
    allocation: Arc<Allocation>,
    pub offset: usize,
    pub bytes: usize,
}
impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalBuffer")
            .field("bytes", &self.bytes)
            .finish()
    }
}
impl Buffer {
    pub fn allocate(bytes: usize) -> Result<Self> {
        let size = bytes.max(4).next_multiple_of(256);
        let mut pool = POOL.lock().unwrap();
        if let Some(index) = pool
            .iter()
            .enumerate()
            .filter(|(_, a)| a.bytes >= size && a.bytes <= size * 2)
            .min_by_key(|(_, a)| a.bytes)
            .map(|(i, _)| i)
        {
            let mut a = pool.swap_remove(index);
            a.pooled = true;
            drop(pool);
            return Ok(Self {
                allocation: Arc::new(a),
                offset: 0,
                bytes,
            });
        }
        drop(pool);
        let ptr = with_context(|c| {
            let p = unsafe { qt_metal_buffer(c, std::ptr::null(), size) };
            if p.is_null() {
                Err(invalid("Metal buffer allocation failed"))
            } else {
                Ok(p)
            }
        })?;
        Ok(Self {
            allocation: Arc::new(Allocation {
                ptr,
                bytes: size,
                pooled: true,
            }),
            offset: 0,
            bytes,
        })
    }
    pub fn upload(bytes: &[u8]) -> Result<Self> {
        if bytes.is_empty() {
            return Self::allocate(0);
        }
        let padded;
        let raw = if !bytes.len().is_multiple_of(4) {
            padded = [bytes, &vec![0; 4 - bytes.len() % 4]].concat();
            &padded[..]
        } else {
            bytes
        };
        let ptr = with_context(|c| {
            let p = unsafe { qt_metal_buffer(c, raw.as_ptr().cast(), raw.len().max(4)) };
            if p.is_null() {
                Err(invalid("Metal upload failed"))
            } else {
                Ok(p)
            }
        })?;
        Ok(Self {
            allocation: Arc::new(Allocation {
                ptr,
                bytes: raw.len().max(4),
                pooled: false,
            }),
            offset: 0,
            bytes: bytes.len(),
        })
    }
    pub fn floats(values: &[f32]) -> Result<Self> {
        Self::upload(unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast(), values.len() * 4)
        })
    }
    pub fn view(&self, offset: usize, bytes: usize) -> Self {
        assert!(offset + bytes <= self.bytes);
        Self {
            allocation: self.allocation.clone(),
            offset: self.offset + offset,
            bytes,
        }
    }
    pub fn read(&self) -> Result<Vec<f32>> {
        assert!(self.bytes.is_multiple_of(4));
        let mut result = vec![0.; self.bytes / 4];
        if self.bytes != 0 {
            with_context(|c| {
                check(c, unsafe {
                    qt_metal_read(
                        c,
                        self.allocation.ptr,
                        self.offset,
                        result.as_mut_ptr().cast(),
                        self.bytes,
                    )
                })
            })?;
        }
        Ok(result)
    }
}
#[repr(C)]
pub(crate) struct Params {
    pub u: [u32; 32],
    pub f: [f32; 16],
}
impl Default for Params {
    fn default() -> Self {
        Self {
            u: [0; 32],
            f: [0.; 16],
        }
    }
}
impl Params {
    pub fn ints(values: &[usize]) -> Self {
        let mut p = Self::default();
        for (i, &v) in values.iter().enumerate() {
            p.u[i] = u32::try_from(v).expect("Metal dimension exceeds uint32");
        }
        p
    }
}
pub(crate) fn run(
    name: &str,
    p: &Params,
    buffers: &[&Buffer],
    grid: [usize; 3],
    group: [usize; 3],
) -> Result<()> {
    if grid.contains(&0) {
        return Ok(());
    }
    let name = CString::new(name).unwrap();
    let ptrs: Vec<_> = buffers.iter().map(|b| b.allocation.ptr).collect();
    let offsets: Vec<_> = buffers.iter().map(|b| b.offset).collect();
    with_context(|c| {
        check(c, unsafe {
            qt_metal_run(
                c,
                name.as_ptr(),
                (p as *const Params).cast(),
                std::mem::size_of::<Params>(),
                ptrs.as_ptr(),
                offsets.as_ptr(),
                buffers.len(),
                grid[0],
                grid[1],
                grid[2],
                group[0],
                group[1],
                group[2],
            )
        })
    })
}
pub(crate) fn width(name: &str) -> Result<usize> {
    let name = CString::new(name).unwrap();
    with_context(|c| Ok(unsafe { qt_metal_width(c, name.as_ptr()) } as usize))
}
pub(crate) fn unary(input: &Buffer, op: usize) -> Result<Buffer> {
    let out = Buffer::allocate(input.bytes)?;
    let count = input.bytes / 4;
    run(
        "unary",
        &Params::ints(&[count, op]),
        &[input, &out],
        [count, 1, 1],
        [256, 1, 1],
    )?;
    Ok(out)
}
pub(crate) fn norm(
    input: &Buffer,
    weight: &Buffer,
    dtype: usize,
    bias: Option<(&Buffer, usize)>,
    cols: usize,
    eps: f32,
) -> Result<Buffer> {
    let rows = input.bytes / 4 / cols;
    let out = Buffer::allocate(input.bytes)?;
    let mut p = Params::ints(&[
        rows,
        cols,
        dtype,
        bias.map_or(0, |(_, d)| d),
        usize::from(bias.is_some()),
    ]);
    p.f[0] = eps;
    let width = with_context(|c| Ok(unsafe { qt_metal_width(c, c"normalize".as_ptr()) } as usize))?;
    run(
        "normalize",
        &p,
        &[input, weight, bias.map_or(weight, |(b, _)| b), &out],
        [width, rows, 1],
        [width, 1, 1],
    )?;
    Ok(out)
}
pub(crate) fn binary(a: &Buffer, b: &Buffer, op: usize) -> Result<Buffer> {
    let out = Buffer::allocate(a.bytes)?;
    let count = a.bytes / 4;
    run(
        "binary",
        &Params::ints(&[count, b.bytes / 4, op]),
        &[a, b, &out],
        [count, 1, 1],
        [256, 1, 1],
    )?;
    Ok(out)
}
pub(crate) fn copy(src: &Buffer, dst: &Buffer) -> Result<()> {
    assert!(src.bytes <= dst.bytes);
    let count = src.bytes / 4;
    run(
        "copy_values",
        &Params::ints(&[count, 0, 0]),
        &[src, dst],
        [count, 1, 1],
        [256, 1, 1],
    )
}
pub(crate) fn linear(
    input: &Buffer,
    weight: &Buffer,
    dtype: usize,
    m: usize,
    n: usize,
    k: usize,
    bias: Option<(&Buffer, usize)>,
) -> Result<Buffer> {
    let out = Buffer::allocate(m * n * 4)?;
    // Small batches reuse a weight row in cache; BF16 also avoids materializing
    // a float32 copy for MPS. Radeon measurements favor MPS above 16 rows.
    if m <= 16 {
        // gemv_bf16 consumes four float4 vectors per lane per iteration.
        let bf16_width = (m == 1 && dtype == 1)
            .then(|| width("gemv_bf16"))
            .transpose()?;
        let (kernel, lanes) = match bf16_width {
            Some(lanes) if k.is_multiple_of(16 * lanes) => ("gemv_bf16", lanes),
            _ => ("gemv", width("gemv")?),
        };
        run(
            kernel,
            &Params::ints(&[m, n, k, dtype]),
            &[input, weight, &out],
            [lanes, m * n, 1],
            [lanes, 1, 1],
        )?;
    } else {
        let converted;
        let w = if dtype == 0 {
            weight
        } else {
            converted = Buffer::allocate(n * k * 4)?;
            run(
                "cast_weight",
                &Params::ints(&[n * k, dtype]),
                &[weight, &converted],
                [n * k, 1, 1],
                [256, 1, 1],
            )?;
            &converted
        };
        with_context(|c| {
            check(c, unsafe {
                qt_metal_gemm(
                    c,
                    input.allocation.ptr,
                    input.offset,
                    w.allocation.ptr,
                    w.offset,
                    out.allocation.ptr,
                    out.offset,
                    m,
                    n,
                    k,
                )
            })
        })?;
    }
    if let Some((b, dtype)) = bias {
        run(
            "bias_add",
            &Params::ints(&[m * n, n, dtype]),
            &[&out, b],
            [m * n, 1, 1],
            [256, 1, 1],
        )?;
    }
    Ok(out)
}

/// A tensor only downloads when a caller requests host data. Mutation invalidates
/// its uploaded representation; GPU operations instead create immutable outputs.
pub(crate) struct Data {
    cpu: OnceLock<Vec<f32>>,
    gpu: OnceLock<Buffer>,
    len: usize,
}
impl Data {
    pub fn device(buffer: Buffer) -> Self {
        let len = buffer.bytes / 4;
        Self {
            cpu: OnceLock::new(),
            gpu: OnceLock::from(buffer),
            len,
        }
    }
    pub fn gpu(&self) -> Result<&Buffer> {
        if self.gpu.get().is_none() {
            let b = Buffer::floats(self.cpu.get().unwrap())?;
            let _ = self.gpu.set(b);
        }
        Ok(self.gpu.get().unwrap())
    }
    pub fn len(&self) -> usize {
        self.cpu.get().map_or(self.len, Vec::len)
    }
    pub fn into_vec(self) -> Vec<f32> {
        if let Some(v) = self.cpu.into_inner() {
            v
        } else {
            self.gpu
                .into_inner()
                .unwrap()
                .read()
                .expect("Metal read failed")
        }
    }
}
impl From<Vec<f32>> for Data {
    fn from(v: Vec<f32>) -> Self {
        Self {
            len: v.len(),
            cpu: OnceLock::from(v),
            gpu: OnceLock::new(),
        }
    }
}
impl Clone for Data {
    fn clone(&self) -> Self {
        if let Some(b) = self.gpu.get() {
            Self::device(b.clone())
        } else {
            Self::from(self.cpu.get().unwrap().clone())
        }
    }
}
impl std::fmt::Debug for Data {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TensorData")
            .field("len", &self.len())
            .field("gpu", &self.gpu.get().is_some())
            .finish()
    }
}
impl Deref for Data {
    type Target = Vec<f32>;
    fn deref(&self) -> &Vec<f32> {
        self.cpu
            .get_or_init(|| self.gpu.get().unwrap().read().expect("Metal read failed"))
    }
}
impl DerefMut for Data {
    fn deref_mut(&mut self) -> &mut Vec<f32> {
        let _ = <Self as Deref>::deref(self);
        self.gpu.take();
        self.cpu.get_mut().unwrap()
    }
}
impl<'a> IntoIterator for &'a mut Data {
    type Item = &'a mut f32;
    type IntoIter = std::slice::IterMut<'a, f32>;
    fn into_iter(self) -> Self::IntoIter {
        self.deref_mut().iter_mut()
    }
}
impl IntoIterator for Data {
    type Item = f32;
    type IntoIter = std::vec::IntoIter<f32>;
    fn into_iter(self) -> Self::IntoIter {
        self.into_vec().into_iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Metal device"]
    fn bf16_single_token_matches_batched_projection() -> Result<()> {
        assert!(available()?);
        // Cover both whole unrolled blocks and the generic fallback.
        let block = 16 * width("gemv_bf16")?;
        for k in [block * 2, block + 4] {
            let x: Vec<_> = (0..k).map(|i| (i as f32 * 0.13).sin()).collect();
            let weights: Vec<_> = (0..3 * k)
                .flat_map(|i| (((i as f32 * 0.19).cos().to_bits() >> 16) as u16).to_le_bytes())
                .collect();
            let w = Buffer::upload(&weights)?;
            let single = linear(&Buffer::floats(&x)?, &w, 1, 1, 3, k, None)?.read()?;
            let batch = linear(&Buffer::floats(&x.repeat(2))?, &w, 1, 2, 3, k, None)?.read()?;
            assert_eq!(single, &batch[..3]);
        }
        Ok(())
    }
}

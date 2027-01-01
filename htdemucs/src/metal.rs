use super::*;
use crate::ops::Buf;
use std::{
    cell::RefCell,
    ffi::{CStr, c_char, c_void},
    rc::Rc,
};
type Ptr = *mut c_void;
unsafe extern "C" {
    fn ht_create() -> Ptr;
    fn ht_alloc(bytes: usize, data: *const f32) -> Ptr;
    fn ht_free(ptr: Ptr);
    fn ht_copy(ptr: Ptr, out: *mut f32, bytes: usize);
    fn ht_begin(c: Ptr);
    fn ht_finish(c: Ptr, commit: bool) -> bool;
    fn ht_kernel(
        c: Ptr,
        name: *const c_char,
        count: usize,
        p: *const u32,
        np: usize,
        inputs: *const Ptr,
        n: usize,
    ) -> bool;
    fn ht_linear(c: Ptr, x: Ptr, w: Ptr, y: Ptr, m: usize, k: usize, n: usize);
    fn ht_attention(c: Ptr, q: Ptr, k: Ptr, v: Ptr, y: Ptr, m: u32, n: u32, d: u32) -> bool;
}
struct Handle(Ptr);
impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { ht_free(self.0) }
    }
}
type Pool = Rc<RefCell<Vec<(usize, Handle)>>>;
pub struct Storage {
    handle: Option<Handle>,
    size: usize,
    pool: Option<Pool>,
}
impl Drop for Storage {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            pool.borrow_mut()
                .push((self.size, self.handle.take().unwrap()));
        }
    }
}
impl Storage {
    fn ptr(&self) -> Ptr {
        self.handle.as_ref().unwrap().0
    }
    pub fn read(&self, len: usize) -> Vec<f32> {
        assert!(len <= self.size);
        let mut v = vec![0.; len];
        unsafe { ht_copy(self.ptr(), v.as_mut_ptr(), len * 4) };
        v
    }
}
pub struct Metal {
    ctx: Handle,
    pool: Pool,
}
pub struct Pass<'a>(&'a Metal, bool);
impl Drop for Pass<'_> {
    fn drop(&mut self) {
        if !self.1 {
            unsafe {
                ht_finish(self.0.ctx.0, false);
            }
        }
    }
}
impl Pass<'_> {
    pub fn finish(mut self) -> Result<()> {
        self.1 = true;
        if !unsafe { ht_finish(self.0.ctx.0, true) } {
            return Err(invalid("Metal execution failed"));
        }
        Ok(())
    }
}
impl Metal {
    pub fn new() -> Result<Self> {
        let c = unsafe { ht_create() };
        if c.is_null() {
            return Err(invalid("Cannot initialize HTDemucs Metal kernels"));
        }
        Ok(Self {
            ctx: Handle(c),
            pool: Default::default(),
        })
    }
    pub fn begin(&self) -> Pass<'_> {
        unsafe { ht_begin(self.ctx.0) };
        Pass(self, false)
    }
    pub fn alloc(&self, size: usize, data: Option<&[f32]>) -> Result<Storage> {
        if let Some(v) = data {
            assert_eq!(size, v.len())
        }
        let pool = data.is_none().then(|| self.pool.clone());
        // Only intermediate tensors are recycled. Metal orders writes to a reused buffer on this queue.
        if let Some(p) = &pool {
            let mut p = p.borrow_mut();
            if let Some((i, _)) = p
                .iter()
                .enumerate()
                .filter(|(_, b)| b.0 >= size)
                .min_by_key(|(_, b)| b.0)
            {
                let (size, h) = p.swap_remove(i);
                return Ok(Storage {
                    handle: Some(h),
                    size,
                    pool: Some(self.pool.clone()),
                });
            }
        }
        let b = unsafe { ht_alloc(size * 4, data.map_or(std::ptr::null(), |v| v.as_ptr())) };
        if b.is_null() {
            return Err(invalid("Metal buffer allocation failed"));
        }
        Ok(Storage {
            handle: Some(Handle(b)),
            size,
            pool,
        })
    }
    pub fn kernel(
        &self,
        name: &CStr,
        count: usize,
        args: &[usize],
        inputs: &[&Buf],
        out: &Buf,
    ) -> Result<()> {
        let ids: Vec<_> = inputs.iter().copied().chain([out]).map(ptr).collect();
        let args: Vec<_> = args.iter().map(|&x| x as u32).collect();
        if !unsafe {
            ht_kernel(
                self.ctx.0,
                name.as_ptr(),
                count,
                args.as_ptr(),
                args.len(),
                ids.as_ptr(),
                ids.len(),
            )
        } {
            return Err(invalid(format!("Metal kernel {name:?} failed")));
        }
        Ok(())
    }
    pub fn linear(&self, x: &Buf, w: &Buf, y: &Buf, [m, k, n]: [usize; 3]) {
        unsafe { ht_linear(self.ctx.0, ptr(x), ptr(w), ptr(y), m, k, n) }
    }
    pub fn attention(
        &self,
        q: &Buf,
        k: &Buf,
        v: &Buf,
        y: &Buf,
        [m, n, d]: [usize; 3],
    ) -> Result<()> {
        if !unsafe {
            ht_attention(
                self.ctx.0,
                ptr(q),
                ptr(k),
                ptr(v),
                ptr(y),
                m as u32,
                n as u32,
                d as u32,
            )
        } {
            return Err(invalid("Metal attention failed"));
        }
        Ok(())
    }
}
fn ptr(b: &Buf) -> Ptr {
    b.gpu.as_ref().unwrap().ptr()
}

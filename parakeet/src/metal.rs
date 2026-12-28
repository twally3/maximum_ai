// Direct Objective-C runtime bindings to the macOS Metal and MPS frameworks.
use crate::{Result, invalid};
use std::{
    collections::HashMap,
    ffi::{CStr, CString, c_char, c_void},
    ptr,
};
type Id = *mut c_void;
#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Id;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> Id;
    fn objc_autoreleasePoolPop(pool: Id);
}
#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}
#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}
#[link(name = "MetalPerformanceShaders", kind = "framework")]
unsafe extern "C" {
    fn MPSSupportsMTLDevice(device: Id) -> bool;
}

macro_rules! msg {
    ($obj:expr, $sel:literal, $ret:ty $(, $ty:ty => $arg:expr)* $(,)?) => {{
        // Every selector below is bound with its exact SDK method signature.
        unsafe {
            let call: unsafe extern "C" fn(Id, Id $(, $ty)*) -> $ret = std::mem::transmute(objc_msgSend as *const ());
            call($obj, sel_registerName(concat!($sel, "\0").as_ptr().cast()) $(, $arg)*)
        }
    }};
}
fn class(name: &str) -> Id {
    let name = CString::new(name).unwrap();
    unsafe { objc_getClass(name.as_ptr()) }
}
pub(crate) struct Pool(Id);
impl Pool {
    pub fn new() -> Self {
        Self(unsafe { objc_autoreleasePoolPush() })
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        unsafe { objc_autoreleasePoolPop(self.0) }
    }
}
struct Object(Id);
impl Object {
    fn owned(x: Id, message: &str) -> Result<Self> {
        if x.is_null() {
            Err(invalid(message))
        } else {
            Ok(Self(x))
        }
    }
    fn retained(x: Id, message: &str) -> Result<Self> {
        let obj = Self::owned(x, message)?;
        msg!(x, "retain", Id);
        Ok(obj)
    }
}
impl Drop for Object {
    fn drop(&mut self) {
        msg!(self.0, "release", ());
    }
}
fn nsstring(s: &str) -> Result<Object> {
    let x = msg!(class("NSString"), "alloc", Id);
    Object::owned(
        msg!(x, "initWithBytes:length:encoding:", Id, *const u8 => s.as_ptr(), usize => s.len(), usize => 4),
        "NSString allocation failed",
    )
}
fn error_string(error: Id) -> String {
    if error.is_null() {
        return "no error detail".into();
    }
    let description = msg!(error, "localizedDescription", Id);
    let utf8 = msg!(description, "UTF8String", *const c_char);
    if utf8.is_null() {
        "no error detail".into()
    } else {
        unsafe { CStr::from_ptr(utf8) }
            .to_string_lossy()
            .into_owned()
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Size {
    width: usize,
    height: usize,
    depth: usize,
}
pub(crate) struct Buffer {
    object: Object,
    pub len: usize,
    shared: bool,
}
pub(crate) struct Matrix<'a> {
    pub buffer: &'a Buffer,
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,
    pub offset: usize,
}
impl Buffer {
    pub fn matrix(&self, rows: usize, cols: usize) -> Matrix<'_> {
        assert!(rows * cols <= self.len);
        Matrix {
            buffer: self,
            rows,
            cols,
            stride: cols,
            offset: 0,
        }
    }
}
pub(crate) struct Command(Object);
pub(crate) struct Metal {
    device: Object,
    queue: Object,
    unified: bool,
    pipelines: HashMap<&'static str, Object>,
}
impl Metal {
    pub fn new() -> Result<Self> {
        let _pool = Pool::new();
        let device = Object::owned(
            unsafe { MTLCreateSystemDefaultDevice() },
            "no Metal device is available",
        )?;
        if !unsafe { MPSSupportsMTLDevice(device.0) } {
            return Err(invalid("device does not support Metal Performance Shaders"));
        }
        let queue = Object::owned(
            msg!(device.0, "newCommandQueue", Id),
            "Metal command queue allocation failed",
        )?;
        let source = nsstring(include_str!("kernels.metal"))?;
        let options_alloc = msg!(class("MTLCompileOptions"), "alloc", Id);
        let options = Object::owned(
            msg!(options_alloc, "init", Id),
            "Metal compile options allocation failed",
        )?;
        msg!(options.0, "setFastMathEnabled:", (), bool => false);
        let mut error: Id = ptr::null_mut();
        let lib_id = msg!(device.0, "newLibraryWithSource:options:error:", Id, Id => source.0, Id => options.0, *mut Id => &mut error);
        let library = Object::owned(
            lib_id,
            &format!("Metal shader compilation failed: {}", error_string(error)),
        )?;
        let mut pipelines = HashMap::new();
        for name in [
            "norm",
            "activation",
            "residual",
            "glu",
            "depthwise",
            "queries",
            "relative_softmax",
            "conv2d",
            "flatten",
        ] {
            let s = nsstring(name)?;
            let function = Object::owned(
                msg!(library.0, "newFunctionWithName:", Id, Id => s.0),
                "missing Metal function",
            )?;
            error = ptr::null_mut();
            let pipeline_id = msg!(device.0, "newComputePipelineStateWithFunction:error:", Id, Id => function.0, *mut Id => &mut error);
            let pipeline = Object::owned(
                pipeline_id,
                &format!("Metal pipeline creation failed: {}", error_string(error)),
            )?;
            pipelines.insert(name, pipeline);
        }
        let unified = msg!(device.0, "hasUnifiedMemory", bool);
        Ok(Self {
            device,
            queue,
            unified,
            pipelines,
        })
    }
    pub fn name(&self) -> String {
        let name = msg!(self.device.0, "name", Id);
        let text = msg!(name, "UTF8String", *const c_char);
        if text.is_null() {
            "Metal".into()
        } else {
            unsafe { CStr::from_ptr(text) }
                .to_string_lossy()
                .into_owned()
        }
    }
    pub fn buffer(&self, len: usize) -> Result<Buffer> {
        self.allocate(len, self.unified)
    }
    fn allocate(&self, len: usize, shared: bool) -> Result<Buffer> {
        let bytes = len
            .checked_mul(4)
            .ok_or_else(|| invalid("Metal buffer size overflow"))?;
        let max = msg!(self.device.0, "maxBufferLength", usize);
        if bytes > max {
            return Err(invalid(format!(
                "Metal buffer requires {bytes} bytes, device limit is {max}"
            )));
        }
        // Apple Silicon shares physical memory. Discrete AMD GPUs keep
        // weights and intermediates in VRAM, with staging only at the edges.
        let options = if shared { 0 } else { 2 << 4 };
        let object = Object::owned(
            msg!(self.device.0, "newBufferWithLength:options:", Id, usize => bytes.max(4), usize => options),
            "Metal buffer allocation failed",
        )?;
        Ok(Buffer {
            object,
            len,
            shared,
        })
    }
    fn copy(&self, cb: &Command, source: &Buffer, target: &Buffer, len: usize) -> Result<()> {
        assert!(len <= source.len && len <= target.len);
        let encoder = Object::retained(
            msg!(cb.0.0, "blitCommandEncoder", Id),
            "Metal blit encoder allocation failed",
        )?;
        msg!(encoder.0, "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:", (),
            Id => source.object.0, usize => 0, Id => target.object.0, usize => 0, usize => len * 4);
        msg!(encoder.0, "endEncoding", ());
        Ok(())
    }
    pub fn upload(&self, x: &[f32]) -> Result<Buffer> {
        let staging = self.allocate(x.len(), true)?;
        let address = msg!(staging.object.0, "contents", *mut f32);
        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr(), address, x.len());
        }
        if self.unified {
            return Ok(staging);
        }
        let buffer = self.buffer(x.len())?;
        let cb = self.command()?;
        self.copy(&cb, &staging, &buffer, x.len())?;
        self.finish(cb)?;
        Ok(buffer)
    }
    pub fn download(&self, buffer: &Buffer, len: usize) -> Result<Vec<f32>> {
        assert!(len <= buffer.len);
        let staging;
        let buffer = if buffer.shared {
            buffer
        } else {
            staging = self.allocate(len, true)?;
            let cb = self.command()?;
            self.copy(&cb, buffer, &staging, len)?;
            self.finish(cb)?;
            &staging
        };
        let address = msg!(buffer.object.0, "contents", *const f32);
        Ok(unsafe { std::slice::from_raw_parts(address, len) }.to_vec())
    }
    pub fn command(&self) -> Result<Command> {
        Ok(Command(Object::retained(
            msg!(self.queue.0, "commandBuffer", Id),
            "Metal command buffer allocation failed",
        )?))
    }
    pub fn finish(&self, cb: Command) -> Result<()> {
        msg!(cb.0.0, "commit", ());
        msg!(cb.0.0, "waitUntilCompleted", ());
        if msg!(cb.0.0, "status", usize) != 4 {
            let error = msg!(cb.0.0, "error", Id);
            return Err(invalid(format!(
                "Metal execution failed: {}",
                error_string(error)
            )));
        }
        Ok(())
    }
    pub fn kernel(
        &self,
        cb: &Command,
        name: &str,
        buffers: &[&Buffer],
        parameters: &[u32],
        groups: usize,
        threads: usize,
    ) -> Result<()> {
        let pipeline = &self.pipelines[name];
        let encoder = Object::retained(
            msg!(cb.0.0, "computeCommandEncoder", Id),
            "Metal compute encoder allocation failed",
        )?;
        msg!(encoder.0, "setComputePipelineState:", (), Id => pipeline.0);
        for (i, buffer) in buffers.iter().enumerate() {
            msg!(encoder.0, "setBuffer:offset:atIndex:", (), Id => buffer.object.0, usize => 0, usize => i);
        }
        msg!(encoder.0, "setBytes:length:atIndex:", (), *const u32 => parameters.as_ptr(), usize => std::mem::size_of_val(parameters), usize => buffers.len());
        msg!(encoder.0, "dispatchThreadgroups:threadsPerThreadgroup:", (), Size => Size { width: groups, height: 1, depth: 1 }, Size => Size { width: threads, height: 1, depth: 1 });
        msg!(encoder.0, "endEncoding", ());
        Ok(())
    }
    pub fn elementwise(
        &self,
        cb: &Command,
        name: &str,
        buffers: &[&Buffer],
        parameters: &[u32],
        count: usize,
    ) -> Result<()> {
        self.kernel(cb, name, buffers, parameters, count.div_ceil(256), 256)
    }
    fn matrix(&self, view: &Matrix<'_>) -> Result<Object> {
        assert!(view.rows > 0 && view.cols > 0 && view.cols <= view.stride);
        assert!(view.offset + (view.rows - 1) * view.stride + view.cols <= view.buffer.len);
        let descriptor = msg!(class("MPSMatrixDescriptor"), "matrixDescriptorWithRows:columns:rowBytes:dataType:", Id,
            usize => view.rows, usize => view.cols, usize => view.stride * 4, u32 => 0x10000020);
        let alloc = msg!(class("MPSMatrix"), "alloc", Id);
        Object::owned(
            msg!(alloc, "initWithBuffer:offset:descriptor:", Id, Id => view.buffer.object.0, usize => view.offset * 4, Id => descriptor),
            "MPS matrix allocation failed",
        )
    }
    pub fn matmul(
        &self,
        cb: &Command,
        a: Matrix<'_>,
        b: Matrix<'_>,
        out: Matrix<'_>,
        transpose_right: bool,
    ) -> Result<()> {
        assert_eq!(a.rows, out.rows);
        assert_eq!(a.cols, if transpose_right { b.cols } else { b.rows });
        assert_eq!(out.cols, if transpose_right { b.rows } else { b.cols });
        let alloc = msg!(class("MPSMatrixMultiplication"), "alloc", Id);
        let kernel = Object::owned(
            msg!(alloc, "initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:", Id,
            Id => self.device.0, bool => false, bool => transpose_right, usize => out.rows, usize => out.cols, usize => a.cols, f64 => 1.0, f64 => 0.0),
            "MPS multiplication allocation failed",
        )?;
        let am = self.matrix(&a)?;
        let bm = self.matrix(&b)?;
        let om = self.matrix(&out)?;
        msg!(kernel.0, "encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:", (), Id => cb.0.0, Id => am.0, Id => bm.0, Id => om.0);
        Ok(())
    }
}

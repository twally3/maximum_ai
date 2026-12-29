use std::ffi::{CStr, CString, c_void};
pub(crate) type Id = *mut c_void;
#[link(name = "objc")]
unsafe extern "C" {
    pub fn objc_msgSend();
    fn objc_getClass(name: *const i8) -> Id;
    fn sel_registerName(name: *const i8) -> Id;
}
#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}
pub fn class(name: &str) -> Id {
    unsafe { objc_getClass(CString::new(name).unwrap().as_ptr()) }
}
pub fn sel(name: &str) -> Id {
    unsafe { sel_registerName(CString::new(name).unwrap().as_ptr()) }
}
macro_rules! msg {
    ($o:expr,$s:expr => $ret:ty $(,$arg:expr => $ty:ty)*) => {{
        let receiver=$o;
        let f:unsafe extern "C" fn($crate::objc::Id,$crate::objc::Id $(,$ty)*)->$ret=unsafe{std::mem::transmute($crate::objc::objc_msgSend as *const ())};
        unsafe{f(receiver,$crate::objc::sel($s) $(,$arg)*)}
    }};
}
pub(crate) use msg;
pub struct Object(pub Id);
// Retained system objects used here support access from different host threads.
unsafe impl Send for Object {}
unsafe impl Sync for Object {}
impl Object {
    pub fn owned(id: Id) -> Self {
        assert!(!id.is_null(), "macOS returned a nil object");
        Self(id)
    }
    pub fn retained(id: Id) -> Self {
        Self::owned(msg!(id,"retain"=>Id))
    }
}
impl Drop for Object {
    fn drop(&mut self) {
        msg!(self.0,"release"=>());
    }
}
pub struct Pool(Object);
impl Pool {
    pub fn new() -> Self {
        Self(Object::owned(
            msg!(msg!(class("NSAutoreleasePool"),"alloc"=>Id),"init"=>Id),
        ))
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        let _ = &self.0;
    }
}
pub fn string(s: &str) -> Object {
    let raw = CString::new(s).unwrap();
    Object::owned(
        msg!(msg!(class("NSString"),"alloc"=>Id),"initWithUTF8String:"=>Id,raw.as_ptr()=>*const i8),
    )
}
pub fn description(id: Id) -> String {
    if id.is_null() {
        return "Unknown macOS error".into();
    }
    let d = msg!(id,"description"=>Id);
    let p = msg!(d,"UTF8String"=>*const i8);
    if p.is_null() {
        "Unknown macOS error".into()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

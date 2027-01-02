use super::{DIM, Layer, Tensor, WIDTH};
use std::{ffi::c_void, ptr::NonNull};

unsafe extern "C" {
    fn diar_create(p: *const [*const f32; 13], count: usize) -> *mut c_void;
    fn diar_destroy(handle: *mut c_void);
    fn diar_encode(handle: *mut c_void, data: *mut f32, n: u32, angles: *const f32) -> i32;
}

pub(super) struct Encoder(NonNull<c_void>);

impl Encoder {
    pub fn new(layers: &[Layer]) -> Option<Self> {
        let pointers: Vec<_> = layers
            .iter()
            .map(|l| {
                [
                    l.norm1.scale.as_ptr(),
                    l.norm1.bias.as_ptr(),
                    l.q.as_f32_slice().unwrap().as_ptr(),
                    l.k.as_f32_slice().unwrap().as_ptr(),
                    l.v.as_f32_slice().unwrap().as_ptr(),
                    l.out.matrix.as_f32_slice().unwrap().as_ptr(),
                    l.out.bias.as_ptr(),
                    l.norm2.scale.as_ptr(),
                    l.norm2.bias.as_ptr(),
                    l.up.matrix.as_f32_slice().unwrap().as_ptr(),
                    l.up.bias.as_ptr(),
                    l.down.matrix.as_f32_slice().unwrap().as_ptr(),
                    l.down.bias.as_ptr(),
                ]
            })
            .collect();
        // Layer::load checked all 13 shapes. The bridge copies all weights synchronously.
        NonNull::new(unsafe { diar_create(pointers.as_ptr(), pointers.len()) }).map(Self)
    }

    pub fn encode(&self, x: &mut Tensor, angles: &[[[f32; 2]; DIM / 2]]) -> bool {
        assert_eq!(x.data.len(), x.rows * WIDTH);
        assert_eq!(angles.len(), x.rows);
        assert!((1..=1024).contains(&x.rows));
        // The command completes before returning. On failure x remains intact.
        unsafe {
            diar_encode(
                self.0.as_ptr(),
                x.data.as_mut_ptr(),
                x.rows as u32,
                angles.as_ptr().cast(),
            ) != 0
        }
    }
}
impl Drop for Encoder {
    fn drop(&mut self) {
        unsafe { diar_destroy(self.0.as_ptr()) }
    }
}

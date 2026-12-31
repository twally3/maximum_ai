#[cfg(h3_metal)]
use std::{
    ffi::{CString, c_char},
    path::Path,
};
#[cfg(h3_metal)]
unsafe extern "C" {
    fn h3_image_load(
        file: *const c_char,
        w: *mut u32,
        h: *mut u32,
        rgba: *mut u8,
        crop: u32,
    ) -> bool;
}
pub struct Image {
    pub w: usize,
    pub h: usize,
    pub pixels: Vec<u8>,
}
impl Image {
    pub fn grid(&self) -> (usize, usize) {
        (self.w / 16, self.h / 16)
    }
    #[cfg(h3_metal)]
    pub fn load(
        path: &Path,
        grid: [usize; 2],
        kind: crate::dit::Kind,
        ref_edge: usize,
    ) -> Result<Self, String> {
        let file = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        let (mut w, mut h) = (0, 0);
        if !unsafe { h3_image_load(file.as_ptr(), &mut w, &mut h, std::ptr::null_mut(), 0) } {
            return Err(format!("Cannot decode {}", path.display()));
        }
        let [rows, cols] = if kind == crate::dit::Kind::Image {
            if w > 4 * h || h > 4 * w {
                return Err("Reference aspect ratio must be between 1:4 and 4:1".into());
            }
            [h, w].map(|v| {
                (v as f64 / w.min(h) as f64 * ref_edge as f64 / 32.).round_ties_even() as usize
            })
        } else {
            grid
        };
        let crop = (kind == crate::dit::Kind::Last) as u32;
        (h, w) = ((rows * 32) as u32, (cols * 32) as u32);
        let mut pixels = vec![0; w as usize * h as usize * 4];
        if !unsafe { h3_image_load(file.as_ptr(), &mut w, &mut h, pixels.as_mut_ptr(), crop) } {
            return Err(format!("Cannot resize {}", path.display()));
        }
        Ok(Self {
            w: w as usize,
            h: h as usize,
            pixels,
        })
    }
}
pub fn fit(grid: [usize; 2], w: u32, h: u32) -> [usize; 2] {
    let ratio = (w as f64 / h as f64).clamp(0.25, 4.).sqrt();
    let side = ((grid[0] * grid[1]) as f64).sqrt();
    [side / ratio, side * ratio].map(|v| v.round().max(1.) as usize)
}

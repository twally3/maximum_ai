use crate::gpu::{Tensor, bf, fp};
use native::{Result, invalid};
use std::{
    ffi::{CString, c_char},
    path::Path,
};
unsafe extern "C" {
    fn image_load(file: *const c_char, w: *mut u32, h: *mut u32, rgba: *mut u8) -> bool;
    fn image_save(file: *const c_char, w: u32, h: u32, rgba: *const u8) -> bool;
}
pub struct Image {
    pub w: usize,
    pub h: usize,
    pub pixels: Vec<u8>,
}
/// Read premultiplied sRGB pixels at native resolution for output comparisons.
pub fn read_rgba(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    let image = Image::read(path, None)?;
    Ok((image.w as u32, image.h as u32, image.pixels))
}
impl Image {
    pub fn load(path: &Path, res: usize) -> Result<Self> {
        Self::read(path, Some(res))
    }
    fn read(path: &Path, res: Option<usize>) -> Result<Self> {
        let file = CString::new(path.as_os_str().as_encoded_bytes())?;
        let (mut w, mut h) = (0, 0);
        let failure = || invalid(format!("Cannot read {}", path.display()));
        if !unsafe { image_load(file.as_ptr(), &mut w, &mut h, std::ptr::null_mut()) } {
            return Err(failure());
        }
        if let Some(res) = res {
            let ratio = (w as f64 / h as f64).sqrt();
            let scale = |r: f64| (res as f64 * r / 32.).round_ties_even() as u32 * 32;
            (w, h) = (scale(ratio), scale(1. / ratio));
        }
        if w == 0 || h == 0 || w > 16384 || h > 16384 {
            return Err("Unsupported image dimensions".into());
        }
        let mut pixels = vec![0; w as usize * h as usize * 4];
        if !unsafe { image_load(file.as_ptr(), &mut w, &mut h, pixels.as_mut_ptr()) } {
            return Err(failure());
        }
        Ok(Self {
            w: w as usize,
            h: h as usize,
            pixels,
        })
    }
    pub fn grid(&self) -> (usize, usize) {
        (self.w / 16, self.h / 16)
    }
    pub fn rgba(&self) -> Tensor {
        Tensor::upload(self.w * self.h, 4, |s| {
            for (out, p) in s
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(self.pixels.as_chunks::<4>().0.iter())
            {
                let alpha = p[3] as f32;
                for c in 0..3 {
                    out[c] = bf(2. * p[c] as f32 / alpha.max(1.) - 1.)
                }
                out[3] = bf(alpha / 127.5 - 1.);
            }
        })
    }
    pub fn save(path: &Path, rgba: &Tensor, w: usize, h: usize) -> Result<()> {
        assert_eq!((rgba.n, rgba.d), (w * h, 4));
        let pixels: Vec<_> = rgba
            .read()
            .into_iter()
            .map(|x| {
                let x = fp(x);
                assert!(x.is_finite(), "Nonfinite VAE output");
                ((x + 1.) * 127.5).round_ties_even() as u8
            })
            .collect();
        let file = CString::new(path.as_os_str().as_encoded_bytes())?;
        if !unsafe { image_save(file.as_ptr(), w as u32, h as u32, pixels.as_ptr()) } {
            return Err(invalid(format!("Cannot write {}", path.display())));
        }
        Ok(())
    }
}

#[test]
fn png_round_trip() {
    let dir = std::env::temp_dir();
    let path = dir.join(format!("qwen21-{}-rgba.png", std::process::id()));
    let name = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
    let mut rgba = vec![0u8; 512 * 128 * 4];
    for row in rgba.as_chunks_mut::<2048>().0.iter_mut().take(64) {
        for px in row.as_chunks_mut::<4>().0 {
            *px = [255, 0, 0, 128];
        }
    }
    assert!(unsafe { image_save(name.as_ptr(), 512, 128, rgba.as_ptr()) });
    let loaded = Image::load(&path, 256).unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!((loaded.w, loaded.h), (512, 128));
    // The bridge loads premultiplied sRGB. The VAE path removes premultiplication.
    assert_eq!(loaded.pixels[..4], [128, 0, 0, 128]);
    assert_eq!(loaded.pixels[512 * 127 * 4..512 * 127 * 4 + 4], [0; 4]);
}

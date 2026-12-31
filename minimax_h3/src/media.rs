use crate::{
    dit::{Kind, Target},
    image::{Image, fit},
};
#[cfg(h3_cuda)]
#[path = "cuda/media.rs"]
mod linux;
#[cfg(h3_cuda)]
pub use linux::{load, save};
#[cfg(h3_metal)]
use std::{
    ffi::{CString, c_char},
    path::Path,
};
#[cfg(h3_metal)]
unsafe extern "C" {
    fn h3_read_sound(path: *const c_char, data: *mut f32, capacity: i32) -> i32;
    fn h3_read_frames(
        path: *const c_char,
        w: *mut u32,
        h: *mut u32,
        data: *mut u8,
        limit: i32,
    ) -> i32;
    fn h3_write_mp4(
        path: *const c_char,
        w: i32,
        h: i32,
        video: *const u8,
        n: i32,
        audio: *const f32,
        m: i32,
    ) -> bool;
}
pub struct Reference {
    pub kind: Kind,
    pub frames: Vec<Image>,
    pub audio: Vec<f32>,
}
impl Reference {
    pub fn packed_tokens(&self) -> usize {
        let visual = self.frames.first().map_or(0, |img| {
            let n = if self.frames.len() == 1 {
                1
            } else {
                (self.frames.len() - 5) / 17 * 5 + 2
            };
            n * (img.w / 32) * (img.h / 32)
        });
        visual + self.audio.len().div_ceil(1600) * 2
    }
}

#[cfg(h3_metal)]
fn name(path: &Path) -> CString {
    CString::new(path.as_os_str().as_encoded_bytes()).unwrap()
}
#[cfg(h3_metal)]
pub fn load(
    path: &Path,
    kind: Kind,
    target: &Target,
    ref_edge: usize,
) -> Result<Reference, String> {
    let file = name(path);
    let mut audio = vec![];
    if matches!(kind, Kind::Audio | Kind::Video) {
        audio.resize(target.frames * 32000 / 24 * 2, 0.);
        let n = unsafe { h3_read_sound(file.as_ptr(), audio.as_mut_ptr(), audio.len() as i32) };
        if n < 0 || n % 2 != 0 || (n == 0 && kind == Kind::Audio) {
            return Err(format!("Cannot decode audio from {}", path.display()));
        }
        audio.truncate(n as usize);
    }
    let frames = match kind {
        Kind::Audio => vec![],
        Kind::Video => {
            let (mut w, mut h) = (0, 0);
            let n = unsafe {
                h3_read_frames(
                    file.as_ptr(),
                    &mut w,
                    &mut h,
                    std::ptr::null_mut(),
                    target.frames as i32,
                )
            };
            if n < 22 {
                return Err(format!(
                    "Need at least 22 decodable frames in {}",
                    path.display()
                ));
            }
            let [rows, cols] = fit(target.grid, w, h);
            (w, h) = ((cols * 32) as u32, (rows * 32) as u32);
            let size = w as usize * h as usize * 4;
            let mut data = vec![0; size * n as usize];
            if unsafe { h3_read_frames(file.as_ptr(), &mut w, &mut h, data.as_mut_ptr(), n) } != n {
                return Err("Video frame extraction failed".into());
            }
            data.chunks_exact(size)
                .map(|p| Image {
                    w: w as usize,
                    h: h as usize,
                    pixels: p.to_vec(),
                })
                .collect()
        }
        _ => vec![Image::load(path, target.grid, kind, ref_edge)?],
    };
    Ok(Reference {
        kind,
        frames,
        audio,
    })
}
#[cfg(h3_metal)]
pub fn save(path: &Path, target: &Target, video: &[u8], audio: &[f32]) -> Result<(), String> {
    let [h, w] = target.grid.map(|x| x * 32);
    assert_eq!(video.len(), target.frames * h * w * 4);
    let file = name(path);
    if path.exists() {
        return Err(format!("Output already exists: {}", path.display()));
    }
    if !unsafe {
        h3_write_mp4(
            file.as_ptr(),
            w as i32,
            h as i32,
            video.as_ptr(),
            target.frames as i32,
            audio.as_ptr(),
            (audio.len() / 2) as i32,
        )
    } {
        return Err("AVFoundation MP4 encoding failed".into());
    }
    Ok(())
}
#[cfg(h3_metal)]
#[test]
#[ignore = "uses AVFoundation codecs"]
fn media_round_trip() {
    let _pool = crate::Pool::new();
    let path = std::env::temp_dir().join(format!("h3-test-{}.mp4", std::process::id()));
    let t = Target {
        grid: [4, 6],
        frames: 22,
        steps: 2,
        max_tokens: Target::MAX_TOKENS,
    };
    let sound: Vec<_> = (0..t.samples() * 800)
        .flat_map(|i| [(i as f32 * 0.1).sin() * 0.2, 0.])
        .collect();
    save(
        &path,
        &t,
        &[20, 60, 200, 255].repeat(192 * 128 * 22),
        &sound,
    )
    .unwrap();
    let r = load(&path, Kind::Video, &t, 0).unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!(r.frames.len(), 22);
    assert!(r.frames[12].pixels[0] > 180);
    assert!(r.audio.len() > 57000);
    assert!(
        r.audio
            .as_chunks::<2>()
            .0
            .iter()
            .any(|p| p[0] > 0.15 && p[1].abs() < 0.01)
    );
}

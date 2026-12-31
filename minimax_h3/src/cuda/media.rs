//! Linux media interchange without a codec runtime. AVI stores top-down
//! BGRA frames and interleaved 32 kHz PCM16. Offsets are relative to movi.
use super::{Image, Kind, Reference, Target, fit};
use std::{
    fs::File,
    io::{self, BufWriter, Write},
    path::Path,
};

fn words(out: &mut Vec<u8>, v: &[u32]) {
    for x in v {
        out.extend(x.to_le_bytes());
    }
}
fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend(tag);
    words(out, &[data.len() as u32]);
    out.extend(data);
    if !data.len().is_multiple_of(2) {
        out.push(0);
    }
}
fn stream(header: &mut Vec<u8>, kind: &[u8; 8], fields: &[u32], format: &[u32]) {
    let mut list = b"strl".to_vec();
    let mut info = kind.to_vec();
    words(&mut info, fields);
    chunk(&mut list, b"strh", &info);
    let mut fmt = Vec::new();
    words(&mut fmt, format);
    chunk(&mut list, b"strf", &fmt);
    chunk(header, b"LIST", &list);
}
pub fn save(path: &Path, target: &Target, video: &[u8], audio: &[f32]) -> io::Result<()> {
    let [h, w] = target.grid.map(|x| (x * 32) as u32);
    let frames = target.frames as u32;
    let size = w * h * 4;
    let samples = frames * 32000 / 24;
    assert_eq!(video.len(), size as usize * target.frames);
    let mut header = b"hdrl".to_vec();
    let mut main = Vec::new();
    words(
        &mut main,
        &[
            1_000_000 / 24,
            size * 24 + 128000,
            0,
            0x110,
            frames,
            0,
            2,
            size,
            w,
            h,
            0,
            0,
            0,
            0,
        ],
    );
    chunk(&mut header, b"avih", &main);
    stream(
        &mut header,
        b"vidsDIB ",
        &[
            0,
            0,
            0,
            1,
            24,
            0,
            frames,
            size,
            u32::MAX,
            0,
            0,
            w | (h << 16),
        ],
        &[40, w, h.wrapping_neg(), 1 | (32 << 16), 0, size, 0, 0, 0, 0],
    );
    stream(
        &mut header,
        b"auds\0\0\0\0",
        &[0, 0, 0, 1, 32000, 0, samples, 5336, u32::MAX, 4, 0, 0],
        &[1 | (2 << 16), 32000, 128000, 4 | (16 << 16)],
    );
    let mut prefix = b"RIFF\0\0\0\0AVI ".to_vec();
    chunk(&mut prefix, b"LIST", &header);
    let movi = 4 + frames * (size + 16) + samples * 4;
    let total = prefix.len() as u32 + 8 + movi + 32 * frames;
    prefix[4..8].copy_from_slice(&total.to_le_bytes());
    prefix.extend(b"LIST");
    words(&mut prefix, &[movi]);
    prefix.extend(b"movi");
    let mut out = BufWriter::new(File::create_new(path)?);
    out.write_all(&prefix)?;
    let mut index = Vec::new();
    let mut offset = 4;
    let mut write = |id: &[u8; 4], data: &[u8]| -> io::Result<()> {
        let n = data.len() as u32;
        index.extend(id);
        words(&mut index, &[16, offset, n]);
        offset += 8 + n;
        out.write_all(id)?;
        out.write_all(&n.to_le_bytes())?;
        out.write_all(data)
    };
    let mut pcm = Vec::new();
    for (i, frame) in video.chunks_exact(size as usize).enumerate() {
        write(b"00db", frame)?;
        pcm.clear();
        for j in i * 32000 / 24 * 2..(i + 1) * 32000 / 24 * 2 {
            let v = audio.get(j).copied().unwrap_or(0.);
            pcm.extend(((v * 32768.).round() as i16).to_le_bytes());
        }
        write(b"01wb", &pcm)?;
    }
    out.write_all(b"idx1")?;
    out.write_all(&(index.len() as u32).to_le_bytes())?;
    out.write_all(&index)?;
    out.flush()
}

fn word(data: &[u8], pos: usize) -> Option<u32> {
    Some(u32::from_le_bytes(data.get(pos..pos + 4)?.try_into().ok()?))
}
fn chunks(mut bytes: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    std::iter::from_fn(move || {
        let n = word(bytes, 4)? as usize;
        let item = (&bytes[..4], bytes.get(8..8 + n)?);
        bytes = bytes.get(8 + n + n % 2..).unwrap_or_default();
        Some(item)
    })
}
fn find<'a>(data: &'a [u8], id: &[u8]) -> Option<&'a [u8]> {
    chunks(data).find_map(|(tag, b)| {
        if tag == id {
            Some(b)
        } else if tag == b"LIST" && b.starts_with(id) {
            b.get(4..)
        } else {
            None
        }
    })
}

fn decode_jpeg(data: &[u8]) -> Option<(Bitmap, Vec<u8>)> {
    unsafe extern "C" {
        fn h3_jpeg(
            src: *const u8,
            len: usize,
            w: *mut i32,
            h: *mut i32,
            dest: *mut u8,
            capacity: usize,
        ) -> bool;
    }
    let (mut width, mut height) = (0, 0);
    if !unsafe {
        h3_jpeg(
            data.as_ptr(),
            data.len(),
            &mut width,
            &mut height,
            std::ptr::null_mut(),
            0,
        )
    } {
        return None;
    }
    let bmp = Bitmap {
        width: width as usize,
        height: height as usize,
        bottom_up: false,
        bytes: 3,
    };
    let mut pixels = vec![0; (bmp.width * 3).next_multiple_of(4) * bmp.height];
    if !unsafe {
        h3_jpeg(
            data.as_ptr(),
            data.len(),
            &mut width,
            &mut height,
            pixels.as_mut_ptr(),
            pixels.len(),
        )
    } {
        return None;
    }
    Some((bmp, pixels))
}

struct Bitmap {
    width: usize,
    height: usize,
    bottom_up: bool,
    bytes: usize,
}
impl Bitmap {
    fn dib(header: &[u8]) -> Option<Self> {
        let width = word(header, 4)? as usize;
        let h = word(header, 8)? as i32;
        let height = h.unsigned_abs() as usize;
        let bits = word(header, 12)? >> 16;
        if word(header, 0)? < 40
            || word(header, 16)? != 0
            || !matches!(bits, 24 | 32)
            || !(1..=32768).contains(&width)
            || !(1..=32768).contains(&height)
        {
            return None;
        }
        Some(Self {
            width,
            height,
            bottom_up: h > 0,
            bytes: (bits / 8) as usize,
        })
    }
    fn resize(&self, src: &[u8], [rows, cols]: [usize; 2], crop: bool) -> Option<Image> {
        let stride = (self.bytes * self.width).next_multiple_of(4);
        if src.len() < stride * self.height {
            return None;
        }
        let (w, h) = (cols * 32, rows * 32);
        let (mut sx, mut sy) = (self.width as f32 / w as f32, self.height as f32 / h as f32);
        if crop {
            sx = sx.min(sy);
            sy = sx;
        }
        let axis = |i: usize, len: usize, orig: usize, scale: f32| {
            let p = ((i as f32 + 0.5 - len as f32 * 0.5) * scale + orig as f32 * 0.5 - 0.5)
                .clamp(0., (orig - 1) as f32);
            (p as usize, (p as usize + 1).min(orig - 1), p.fract())
        };
        let mut pixels = vec![255; w * h * 4];
        for y in 0..h {
            let (y0, y1, dy) = axis(y, h, self.height, sy);
            for x in 0..w {
                let (x0, x1, dx) = axis(x, w, self.width, sx);
                for c in 0..3 {
                    let row = |r: usize| {
                        let base = if self.bottom_up {
                            self.height - 1 - r
                        } else {
                            r
                        } * stride
                            + 2
                            - c;
                        (1. - dx) * src[base + x0 * self.bytes] as f32
                            + dx * src[base + x1 * self.bytes] as f32
                    };
                    pixels[(y * w + x) * 4 + c] =
                        ((1. - dy) * row(y0) + dy * row(y1)).round() as u8;
                }
            }
        }
        Some(Image { w, h, pixels })
    }
}
fn sound(format: &[u8], data: &[u8], limit: usize) -> Option<Vec<f32>> {
    let tag = word(format, 0)?;
    let channels = (tag >> 16) as usize;
    let rate = word(format, 4)? as usize;
    let bits = word(format, 12)? >> 16;
    let bytes = match (tag & 65535, bits) {
        (1, 16) => 2,
        (3, 32) => 4,
        _ => return None,
    };
    if !(1..=2).contains(&channels) || !(8000..=384000).contains(&rate) {
        return None;
    }
    let n = data.len() / bytes / channels;
    let mut out = Vec::new();
    for j in 0..limit.min(n * 32000 / rate) {
        let t = j * rate / 32000;
        let f = (j * rate % 32000) as f32 / 32000.;
        for c in 0..2 {
            let at = |i: usize| {
                let pos = (i * channels + c % channels) * bytes;
                if bytes == 2 {
                    i16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as f32 / 32768.
                } else {
                    f32::from_bits(word(data, pos).unwrap())
                }
            };
            let v = at(t) * (1. - f) + at((t + 1).min(n - 1)) * f;
            if !v.is_finite() {
                return None;
            }
            out.push(v);
        }
    }
    Some(out)
}

fn decode(data: &[u8], kind: Kind, t: &Target, edge: usize) -> Option<Reference> {
    let mut frames = Vec::new();
    let mut audio = Vec::new();
    let limit = t.frames * 32000 / 24;
    match kind {
        Kind::Audio => {
            if data.get(8..12)? != b"WAVE" {
                return None;
            }
            let riff = &data[12..];
            audio = sound(find(riff, b"fmt ")?, find(riff, b"data")?, limit)?;
            if audio.is_empty() {
                return None;
            }
        }
        Kind::Video => {
            if data.get(8..12)? != b"AVI " {
                return None;
            }
            let hdr = find(&data[12..], b"hdrl")?;
            let mut streams = chunks(hdr).filter_map(|(tag, list)| {
                (tag == b"LIST")
                    .then(|| list.strip_prefix(b"strl"))
                    .flatten()
            });
            let video = streams.next()?;
            let info = find(video, b"strh")?;
            if !info.starts_with(b"vids")
                || word(info, 20)? == 0
                || word(info, 20)?.checked_mul(24)? != word(info, 24)?
            {
                return None;
            }
            let bmp = Bitmap::dib(find(video, b"strf")?)?;
            let grid = fit(t.grid, bmp.width as u32, bmp.height as u32);
            let mut pcm = Vec::new();
            for (tag, body) in chunks(find(&data[12..], b"movi")?) {
                if (tag == b"00db" || tag == b"00dc") && frames.len() < t.frames {
                    frames.push(bmp.resize(body, grid, false)?);
                } else if tag == b"01wb" {
                    pcm.extend_from_slice(body);
                }
            }
            if frames.len() < 22 {
                return None;
            }
            if !pcm.is_empty() {
                audio = sound(find(streams.next()?, b"strf")?, &pcm, limit)?;
            }
        }
        _ => {
            let jpeg;
            let (bmp, pixels) = if data.starts_with(b"BM") {
                (
                    Bitmap::dib(data.get(14..)?)?,
                    data.get(word(data, 10)? as usize..)?,
                )
            } else if data.starts_with(&[0xff, 0xd8]) {
                let (bmp, bytes) = decode_jpeg(data)?;
                jpeg = bytes;
                (bmp, jpeg.as_slice())
            } else {
                return None;
            };
            let grid = if kind == Kind::Image {
                let (w, h) = (bmp.width, bmp.height);
                if w > 4 * h || h > 4 * w {
                    return None;
                }
                [h, w].map(|v| {
                    (v as f64 / w.min(h) as f64 * edge as f64 / 32.).round_ties_even() as usize
                })
            } else {
                t.grid
            };
            frames.push(bmp.resize(pixels, grid, kind == Kind::Last)?);
        }
    }
    Some(Reference {
        kind,
        frames,
        audio,
    })
}
pub fn load(path: &Path, kind: Kind, target: &Target, edge: usize) -> Result<Reference, String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    decode(&data,kind,target,edge).ok_or_else(|| {
        format!("Cannot decode {}. Use JPEG, uncompressed BMP, 24 fps DIB AVI (22+ frames), or PCM16/float32 WAV.",path.display())
    })
}

#[test]
fn round_trip() -> io::Result<()> {
    let dir = crate::test_dir::TestDir::new();
    let path = dir.0.join("test.avi");
    let t = Target {
        grid: [2, 3],
        frames: 22,
        steps: 2,
        max_tokens: 65536,
    };
    let video = [20, 60, 200, 255].repeat(96 * 64 * 22);
    let audio = [0.25, -0.5].repeat(32000);
    save(&path, &t, &video, &audio)?;
    assert!(save(&path, &t, &video, &audio).is_err());
    let file = std::fs::read(path)?;
    assert_eq!(word(&file, 4).unwrap() as usize + 8, file.len());
    let r = decode(&file, Kind::Video, &t, 0).unwrap();
    assert_eq!(r.frames.len(), 22);
    assert_eq!(&r.frames[12].pixels[..4], &[200, 60, 20, 255]);
    assert_eq!(r.audio, audio[..22 * 32000 / 24 * 2]);
    Ok(())
}

#[test]
fn bottom_up_bmp_and_mono_wav() {
    let target = Target {
        grid: [1, 1],
        frames: 22,
        steps: 2,
        max_tokens: 1024,
    };
    let mut bmp = b"BM".to_vec();
    words(
        &mut bmp,
        &[62, 0, 54, 40, 1, 2, 1 | (24 << 16), 0, 8, 0, 0, 0, 0],
    );
    bmp.extend([0, 0, 255, 0, 255, 0, 0, 0]);
    let img = decode(&bmp, Kind::First, &target, 32)
        .unwrap()
        .frames
        .remove(0);
    assert_eq!(&img.pixels[..4], &[0, 0, 255, 255]);
    assert_eq!(&img.pixels[31 * 32 * 4..][..4], &[255, 0, 0, 255]);
    bmp.pop();
    assert!(decode(&bmp, Kind::First, &target, 32).is_none());
    let mut wav = b"RIFF".to_vec();
    words(&mut wav, &[40]);
    wav.extend(b"WAVE");
    let mut fmt = Vec::new();
    words(&mut fmt, &[1 | (1 << 16), 16000, 32000, 2 | (16 << 16)]);
    chunk(&mut wav, b"fmt ", &fmt);
    chunk(&mut wav, b"data", &[0, 0, 0, 64]);
    let audio = decode(&wav, Kind::Audio, &target, 0).unwrap().audio;
    assert_eq!(audio, [0., 0., 0.25, 0.25, 0.5, 0.5, 0.5, 0.5]);
}

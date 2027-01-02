//! Linux media interchange without a codec runtime. AVI stores top-down
//! BGRA frames and interleaved 32 kHz PCM16. Offsets are relative to movi.
use super::{Image, Kind, Reference, Target, fit};
use native::{
    Result, invalid, polyphase,
    riff::Chunks,
    wav::{self, Pcm},
};
use std::{
    fs::{self, File},
    io::{self, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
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
    publish(path, |out| write_avi(out, target, video, audio))
}

struct PartialFile(PathBuf);
impl Drop for PartialFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn publish(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let (temporary, file) = loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let sibling = path.with_file_name(format!(".h3-{}-{id}.part", std::process::id()));
        match File::create_new(&sibling) {
            Ok(file) => break (PartialFile(sibling), file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let mut out = BufWriter::new(file);
    write(&mut out)?;
    out.flush()?;
    drop(out);
    // Atomically publish the complete file only if no other writer won the race.
    fs::hard_link(&temporary.0, path)
}

fn write_avi(out: &mut impl Write, target: &Target, video: &[u8], audio: &[f32]) -> io::Result<()> {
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
    out.write_all(&index)
}

fn word(data: &[u8], pos: usize) -> Option<u32> {
    Some(u32::from_le_bytes(data.get(pos..pos + 4)?.try_into().ok()?))
}
// Bound both compressed inputs and the decoded staging buffer for a single image.
const MAX_IMAGE_BYTES: usize = 256 << 20;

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
    let mut pixels = vec![0; bmp.size()?];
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
            || word(header, 12)? & 65535 != 1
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
    fn size(&self) -> Option<usize> {
        let bytes = (self.width * self.bytes)
            .next_multiple_of(4)
            .checked_mul(self.height)?;
        (bytes <= MAX_IMAGE_BYTES).then_some(bytes)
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
fn source_limit(fmt: Pcm, frames: usize) -> Result<usize> {
    if !(8000..=384000).contains(&fmt.rate) {
        return Err(invalid("Unsupported reference sample rate"));
    }
    polyphase::source_frames(frames, fmt.rate, 32000)
}

fn stereo(fmt: Pcm, pcm: Vec<f32>, limit: usize) -> Result<Vec<f32>> {
    let samples = if fmt.channels == 1 {
        pcm.into_iter().flat_map(|v| [v, v]).collect()
    } else {
        pcm
    };
    let mut out = polyphase::resample(samples, fmt.rate, 32000)?;
    out.truncate(2 * limit);
    if out.iter().any(|v| !v.is_finite()) {
        return Err(invalid("Non-finite resampled audio"));
    }
    Ok(out)
}

fn streams(input: &mut (impl Read + Seek), mut header: Chunks) -> Result<(Bitmap, Option<Pcm>)> {
    let mut video = None;
    let mut audio = None;
    while let Some(chunk) = header.next(input)? {
        if &chunk.id != b"LIST" {
            continue;
        }
        let (id, mut stream) = chunk.list(input)?;
        if &id != b"strl" {
            continue;
        }
        let mut info = [0; 28];
        let mut have_header = false;
        let mut have_format = false;
        while let Some(field) = stream.next(input)? {
            match &field.id {
                b"strh" => {
                    if have_header || field.len < 56 {
                        return Err(invalid("Invalid AVI stream header"));
                    }
                    input.read_exact(&mut info)?;
                    have_header = true;
                }
                b"strf" => {
                    if !have_header || have_format {
                        return Err(invalid("Invalid AVI stream format"));
                    }
                    if video.is_none() {
                        let scale = word(&info, 20).unwrap();
                        if !info.starts_with(b"vids")
                            || scale == 0
                            || scale.checked_mul(24) != word(&info, 24)
                            || field.len < 40
                        {
                            return Err(invalid("Expected 24 fps AVI video first"));
                        }
                        let mut dib = [0; 40];
                        input.read_exact(&mut dib)?;
                        if word(&dib, 0).unwrap() as usize > field.len {
                            return Err(invalid("Truncated AVI bitmap header"));
                        }
                        video =
                            Some(Bitmap::dib(&dib).ok_or_else(|| invalid("Invalid AVI bitmap"))?);
                    } else if audio.is_none() && info.starts_with(b"auds") {
                        audio = Some(Pcm::read(input, field.len)?);
                    } else {
                        return Err(invalid("Expected one video and optional PCM audio stream"));
                    }
                    have_format = true;
                }
                _ => {}
            }
        }
        if !have_format {
            return Err(invalid("Missing AVI stream format"));
        }
    }
    Ok((video.ok_or_else(|| invalid("Missing AVI video"))?, audio))
}

fn avi(input: &mut (impl Read + Seek), t: &Target, limit: usize) -> Result<Reference> {
    let mut riff = Chunks::open(input, b"AVI ")?;
    let mut header = None;
    let mut movie = None;
    while let Some(chunk) = riff.next(input)? {
        if &chunk.id == b"LIST" {
            let (id, list) = chunk.list(input)?;
            match &id {
                b"hdrl" => header = Some(list),
                b"movi" => movie = Some(list),
                _ => {}
            }
        }
    }
    let (bmp, fmt) = streams(input, header.ok_or_else(|| invalid("Missing AVI header"))?)?;
    let mut movie = movie.ok_or_else(|| invalid("Missing AVI movie"))?;
    let source_frames = fmt
        .map(|f| source_limit(f, limit))
        .transpose()?
        .unwrap_or(0);
    let size = bmp.size().ok_or_else(|| invalid("AVI frame too large"))?;
    let grid = fit(t.grid, bmp.width as u32, bmp.height as u32);
    let mut pixels = Vec::new();
    let mut frames = Vec::new();
    let mut pcm = Vec::new();
    while frames.len() < t.frames || fmt.is_some_and(|f| pcm.len() / f.channels < source_frames) {
        let Some(chunk) = movie.next(input)? else {
            break;
        };
        match &chunk.id {
            b"00db" | b"00dc" if frames.len() < t.frames => {
                if chunk.len < size {
                    return Err(invalid("Truncated AVI frame"));
                }
                pixels.resize(size, 0);
                input.read_exact(&mut pixels)?;
                frames.push(
                    bmp.resize(&pixels, grid, false)
                        .ok_or_else(|| invalid("Invalid AVI frame"))?,
                );
            }
            b"01wb" => {
                let fmt = fmt.ok_or_else(|| invalid("Missing AVI audio format"))?;
                fmt.append(input, chunk.len, source_frames, &mut pcm)?;
            }
            _ => {}
        }
    }
    if frames.len() < 22 {
        return Err(invalid("Need at least 22 AVI frames"));
    }
    let audio = match fmt {
        Some(fmt) => stereo(fmt, pcm, limit)?,
        None => Vec::new(),
    };
    Ok(Reference {
        kind: Kind::Video,
        frames,
        audio,
    })
}

fn still(data: &[u8], kind: Kind, t: &Target, edge: usize) -> Option<Image> {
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
        [h, w].map(|v| (v as f64 / w.min(h) as f64 * edge as f64 / 32.).round_ties_even() as usize)
    } else {
        t.grid
    };
    bmp.size()?;
    bmp.resize(pixels, grid, kind == Kind::Last)
}

fn read_reference(
    input: &mut (impl Read + Seek),
    kind: Kind,
    t: &Target,
    edge: usize,
) -> Result<Reference> {
    let limit = t.frames * 32000 / 24;
    match kind {
        Kind::Audio => {
            let (fmt, samples) = wav::read_pcm(input, |fmt| source_limit(fmt, limit))?;
            if samples.is_empty() {
                return Err(invalid("Empty WAV"));
            }
            Ok(Reference {
                kind,
                frames: Vec::new(),
                audio: stereo(fmt, samples, limit)?,
            })
        }
        Kind::Video => avi(input, t, limit),
        _ => {
            let size = input.seek(SeekFrom::End(0))?;
            if size > MAX_IMAGE_BYTES as u64 {
                return Err(invalid("Image too large"));
            }
            input.rewind()?;
            let mut data = vec![0; size as usize];
            input.read_exact(&mut data)?;
            let frame =
                still(&data, kind, t, edge).ok_or_else(|| invalid("Invalid JPEG or BMP"))?;
            Ok(Reference {
                kind,
                frames: vec![frame],
                audio: Vec::new(),
            })
        }
    }
}

pub fn load(
    path: &Path,
    kind: Kind,
    target: &Target,
    edge: usize,
) -> std::result::Result<Reference, String> {
    let mut input = File::open(path).map_err(|e| e.to_string())?;
    read_reference(&mut input, kind, target, edge)
        .map_err(|e| format!("Cannot decode {}: {e}. Use JPEG, uncompressed BMP, 24 fps DIB AVI (22+ frames), or PCM16/float32 WAV.",path.display()))
}

#[cfg(test)]
#[path = "media_tests.rs"]
mod tests;

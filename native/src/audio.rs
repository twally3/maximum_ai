use crate::{Result, invalid, tensor::Tensor};
use std::{ffi::c_void, os::unix::ffi::OsStrExt, path::Path};

use crate::polyphase;

#[repr(C)]
#[derive(Default)]
struct StreamDescription {
    rate: f64,
    format: u32,
    flags: u32,
    bytes_per_packet: u32,
    frames_per_packet: u32,
    bytes_per_frame: u32,
    channels: u32,
    bits: u32,
    reserved: u32,
}
#[repr(C)]
struct AudioBuffer {
    channels: u32,
    bytes: u32,
    data: *mut c_void,
}
#[repr(C)]
struct AudioBufferList {
    count: u32,
    buffer: AudioBuffer,
}
#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFURLCreateFromFileSystemRepresentation(
        allocator: *const c_void,
        bytes: *const u8,
        len: isize,
        is_directory: u8,
    ) -> *const c_void;
    fn CFRelease(value: *const c_void);
}
#[link(name = "AudioToolbox", kind = "framework")]
unsafe extern "C" {
    fn AudioFormatGetProperty(
        property: u32,
        specifier_size: u32,
        specifier: *const c_void,
        data_size: *mut u32,
        data: *mut c_void,
    ) -> i32;
    fn ExtAudioFileCreateWithURL(
        url: *const c_void,
        file_type: u32,
        format: *const StreamDescription,
        layout: *const c_void,
        flags: u32,
        file: *mut *mut c_void,
    ) -> i32;
    fn ExtAudioFileGetProperty(
        file: *mut c_void,
        property: u32,
        size: *mut u32,
        data: *mut c_void,
    ) -> i32;
    fn ExtAudioFileSetProperty(
        file: *mut c_void,
        property: u32,
        size: u32,
        data: *const c_void,
    ) -> i32;
    fn ExtAudioFileOpenURL(url: *const c_void, file: *mut *mut c_void) -> i32;
    fn ExtAudioFileRead(file: *mut c_void, frames: *mut u32, buffers: *mut AudioBufferList) -> i32;
    fn ExtAudioFileWrite(file: *mut c_void, frames: u32, buffers: *const AudioBufferList) -> i32;
    fn ExtAudioFileDispose(file: *mut c_void) -> i32;
}
fn fourcc(v: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*v)
}
fn audio_status(status: i32, operation: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "CoreAudio {operation} failed ({status}); the macOS audio codec service must be available"
        )))
    }
}
pub fn save_flac(path: impl AsRef<Path>, audio: &Tensor, sample_rate: usize) -> Result<()> {
    encode_file(path.as_ref(), audio, sample_rate, false)
}

/// Encode an AAC stream in an MPEG-4 audio container with Core Audio.
pub fn save_m4a(path: impl AsRef<Path>, audio: &Tensor, sample_rate: usize) -> Result<()> {
    encode_file(path.as_ref(), audio, sample_rate, true)
}

fn encode_file(path: &Path, audio: &Tensor, sample_rate: usize, aac: bool) -> Result<()> {
    if audio.rows == 0
        || audio.cols == 0
        || audio.cols > 8
        || sample_rate == 0
        || sample_rate > 0xfffff
        || !audio.finite()
        || audio.rows.checked_mul(audio.cols) != Some(audio.data.len())
    {
        return Err(invalid("Invalid audio shape"));
    }
    let path = std::path::absolute(path)?;
    let name = path.as_os_str().as_bytes();
    let url = unsafe {
        CFURLCreateFromFileSystemRepresentation(
            std::ptr::null(),
            name.as_ptr(),
            name.len() as isize,
            0,
        )
    };
    if url.is_null() {
        return Err(invalid("Unable to create CoreAudio file URL"));
    }
    let mut output = StreamDescription {
        rate: sample_rate as f64,
        format: fourcc(if aac { b"aac " } else { b"flac" }),
        flags: if aac { 0 } else { 3 },
        bytes_per_packet: 0,
        frames_per_packet: 0,
        bytes_per_frame: 0,
        channels: audio.cols as u32,
        bits: if aac { 0 } else { 24 },
        reserved: 0,
    };
    let mut size = std::mem::size_of::<StreamDescription>() as u32;
    let status = unsafe {
        AudioFormatGetProperty(
            fourcc(b"fmti"),
            0,
            std::ptr::null(),
            &mut size,
            (&mut output as *mut StreamDescription).cast(),
        )
    };
    if status != 0 {
        unsafe {
            CFRelease(url);
        }
        return audio_status(status, "output format");
    }
    let mut file = std::ptr::null_mut();
    let status = unsafe {
        ExtAudioFileCreateWithURL(
            url,
            fourcc(if aac { b"m4af" } else { b"flac" }),
            &output,
            std::ptr::null(),
            1,
            &mut file,
        )
    };
    unsafe {
        CFRelease(url);
    }
    audio_status(status, "file creation")?;
    let client = StreamDescription {
        rate: sample_rate as f64,
        format: fourcc(b"lpcm"),
        flags: 9,
        bytes_per_packet: audio.cols as u32 * 4,
        frames_per_packet: 1,
        bytes_per_frame: audio.cols as u32 * 4,
        channels: audio.cols as u32,
        bits: 32,
        reserved: 0,
    };
    let result = (|| -> Result<()> {
        audio_status(
            unsafe {
                ExtAudioFileSetProperty(
                    file,
                    fourcc(b"cfmt"),
                    std::mem::size_of::<StreamDescription>() as u32,
                    (&client as *const StreamDescription).cast(),
                )
            },
            "client format",
        )?;
        for start in (0..audio.rows).step_by(65536) {
            let count = (audio.rows - start).min(65536);
            let buffers = AudioBufferList {
                count: 1,
                buffer: AudioBuffer {
                    channels: audio.cols as u32,
                    bytes: (count * audio.cols * 4) as u32,
                    data: audio.data[start * audio.cols..].as_ptr() as *mut c_void,
                },
            };
            audio_status(
                unsafe { ExtAudioFileWrite(file, count as u32, &buffers) },
                "audio encode",
            )?;
        }
        Ok(())
    })();
    let closed = unsafe { ExtAudioFileDispose(file) };
    result?;
    audio_status(closed, "file close")
}

/// Core Audio decodes and converts to interleaved mono floating point PCM.
pub fn read_mono(path: &Path, rate: u32, limit: Option<usize>) -> Result<Vec<f32>> {
    Ok(decode_pcm(path, Decode::Convert(rate, 1, limit))?.0)
}

/// Decode at the original rate and average channels before model-specific resampling.
pub fn read_mono_at_source_rate(path: &Path) -> Result<(Vec<f32>, u32)> {
    decode_pcm(path, Decode::SourceMono)
}

/// Interleaved floating-point stereo. The optional limit counts sample frames.
pub fn read_stereo(path: &Path, rate: u32, limit: Option<usize>) -> Result<Tensor> {
    let samples = decode_pcm(path, Decode::Convert(rate, 2, limit))?.0;
    Tensor::from_vec(samples.len() / 2, 2, samples)
}

/// Store unnormalized floating point samples. No per-stem gain changes.
pub fn write_float_wav(path: impl AsRef<Path>, audio: &Tensor, rate: u32) -> Result<()> {
    if audio.cols != 2 || audio.rows.checked_mul(2) != Some(audio.data.len()) || !audio.finite() {
        return Err(invalid("Expected finite stereo samples"));
    }
    write_f32(path, &audio.data, rate, 2)
}

/// Write mono PCM without clipping or changing its gain.
pub fn write_mono_float_wav(path: impl AsRef<Path>, samples: &[f32], rate: u32) -> Result<()> {
    if samples.is_empty() || !samples.iter().all(|v| v.is_finite()) {
        return Err(invalid("Expected finite mono samples"));
    }
    write_f32(path, samples, rate, 1)
}

fn write_f32(path: impl AsRef<Path>, samples: &[f32], rate: u32, channels: u16) -> Result<()> {
    use std::io::{BufWriter, Write};
    let align = channels * 4;
    let byte_rate = rate
        .checked_mul(u32::from(align))
        .filter(|&r| r > 0)
        .ok_or_else(|| invalid("Invalid WAV sample rate"))?;
    let bytes = u32::try_from(std::mem::size_of_val(samples))?;
    let size = bytes
        .checked_add(36)
        .ok_or_else(|| invalid("WAV too large"))?;
    use std::{
        fs,
        os::unix::fs::OpenOptionsExt,
        sync::atomic::{AtomicU64, Ordering},
    };
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = path.as_ref();
    let tmp = path.with_file_name(format!(
        ".wav-{}-{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)?;
    let result = (|| -> Result<()> {
        let mut f = BufWriter::new(file);
        f.write_all(b"RIFF")?;
        f.write_all(&size.to_le_bytes())?;
        f.write_all(b"WAVEfmt \x10\0\0\0\x03\0")?;
        f.write_all(&channels.to_le_bytes())?;
        f.write_all(&rate.to_le_bytes())?;
        f.write_all(&byte_rate.to_le_bytes())?;
        f.write_all(&align.to_le_bytes())?;
        f.write_all(b"\x20\0data")?;
        f.write_all(&bytes.to_le_bytes())?;
        for &v in samples {
            f.write_all(&v.to_le_bytes())?;
        }
        f.flush()?;
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Apply the same polyphase filter as read_stereo_polyphase to interleaved stereo.
pub fn resample_stereo_polyphase(audio: Tensor, source: u32, target: u32) -> Result<Tensor> {
    if audio.cols != 2 || audio.rows.checked_mul(2) != Some(audio.data.len()) || !audio.finite() {
        return Err(invalid("Expected finite stereo samples"));
    }
    let samples = polyphase::resample(audio.data, source, target)?;
    Tensor::from_vec(samples.len() / 2, 2, samples)
}

/// Decode at the file's rate, then apply SciPy-compatible polyphase resampling.
/// Duplicate mono or take the first two channels. Reject recordings over the limit.
pub fn read_stereo_polyphase(path: &Path, rate: u32, max_seconds: usize) -> Result<Tensor> {
    let (samples, source) = decode_pcm(path, Decode::SourceStereo { max_seconds })?;
    let samples = polyphase::resample(samples, source, rate)?;
    Tensor::from_vec(samples.len() / 2, 2, samples)
}

#[derive(Clone, Copy)]
enum Decode {
    Convert(u32, u32, Option<usize>),
    SourceMono,
    SourceStereo { max_seconds: usize },
}

fn decode_pcm(path: &Path, mode: Decode) -> Result<(Vec<f32>, u32)> {
    let path = path.canonicalize()?;
    let name = path.as_os_str().as_bytes();
    let url = unsafe {
        CFURLCreateFromFileSystemRepresentation(
            std::ptr::null(),
            name.as_ptr(),
            name.len() as isize,
            0,
        )
    };
    if url.is_null() {
        return Err(invalid("Invalid audio URL"));
    }
    let mut file = std::ptr::null_mut();
    let status = unsafe { ExtAudioFileOpenURL(url, &mut file) };
    unsafe { CFRelease(url) };
    audio_status(status, "open input")?;
    let result = (|| {
        let (rate, channels) = if let Decode::Convert(rate, channels, _) = mode {
            (rate as f64, channels)
        } else {
            let mut source = StreamDescription::default();
            let mut size = size_of::<StreamDescription>() as u32;
            audio_status(
                unsafe {
                    ExtAudioFileGetProperty(
                        file,
                        fourcc(b"ffmt"),
                        &mut size,
                        (&mut source as *mut StreamDescription).cast(),
                    )
                },
                "read source format",
            )?;
            (source.rate, source.channels)
        };
        if rate as u32 == 0 || channels == 0 || channels > 65536 {
            return Err(invalid("Invalid audio stream format"));
        }
        let client = StreamDescription {
            rate,
            format: fourcc(b"lpcm"),
            flags: 9,
            bytes_per_packet: 4 * channels,
            frames_per_packet: 1,
            bytes_per_frame: 4 * channels,
            channels,
            bits: 32,
            reserved: 0,
        };
        audio_status(
            unsafe {
                ExtAudioFileSetProperty(
                    file,
                    fourcc(b"cfmt"),
                    size_of::<StreamDescription>() as u32,
                    (&client as *const StreamDescription).cast(),
                )
            },
            "PCM conversion",
        )?;
        let mut samples = Vec::new();
        let mut block = vec![0f32; 65536];
        let (stride, limit) = match mode {
            Decode::Convert(_, channels, limit) => (channels as usize, limit.unwrap_or(usize::MAX)),
            Decode::SourceMono => (1, usize::MAX),
            Decode::SourceStereo { max_seconds } => {
                if rate != rate as u32 as f64 {
                    return Err(invalid("Expected an integer audio sample rate"));
                }
                let frames = max_seconds.saturating_mul(rate as usize);
                (2, frames.saturating_add(1))
            }
        };
        while samples.len() / stride < limit {
            let mut count =
                (limit - samples.len() / stride).min(block.len() / channels as usize) as u32;
            let mut list = AudioBufferList {
                count: 1,
                buffer: AudioBuffer {
                    channels,
                    bytes: count * 4 * channels,
                    data: block.as_mut_ptr().cast(),
                },
            };
            audio_status(
                unsafe { ExtAudioFileRead(file, &mut count, &mut list) },
                "decode",
            )?;
            if count == 0 {
                break;
            }
            if channels as usize == stride {
                samples.extend_from_slice(&block[..count as usize * stride]);
            } else if stride == 2 {
                for frame in
                    block[..count as usize * channels as usize].chunks_exact(channels as usize)
                {
                    samples
                        .extend_from_slice(&[frame[0], frame.get(1).copied().unwrap_or(frame[0])]);
                }
            } else {
                samples.extend(
                    block[..count as usize * channels as usize]
                        .chunks_exact(channels as usize)
                        .map(|frame| frame.iter().sum::<f32>() / channels as f32),
                );
            }
        }
        if let Decode::SourceStereo { max_seconds } = mode
            && samples.len() / stride == limit
        {
            return Err(invalid(format!("Recording exceeds {max_seconds} seconds")));
        }
        Ok((samples, rate as u32))
    })();
    unsafe { ExtAudioFileDispose(file) };
    result
}

#[cfg(test)]
mod tests;

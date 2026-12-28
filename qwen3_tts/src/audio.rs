//! Audio I/O and resampling using macOS AudioToolbox.
mod playback;
pub use playback::Playback;

use crate::{Result, invalid};
use std::{ffi::c_void, path::Path};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Format {
    sample_rate: f64,
    format_id: u32,
    flags: u32,
    bytes_per_packet: u32,
    frames_per_packet: u32,
    bytes_per_frame: u32,
    channels: u32,
    bits_per_channel: u32,
    reserved: u32,
}
impl Format {
    fn pcm(sample_rate: f64, channels: u32) -> Self {
        Self {
            sample_rate,
            format_id: fourcc(b"lpcm"),
            flags: 1 | 8,
            bytes_per_packet: 4 * channels,
            frames_per_packet: 1,
            bytes_per_frame: 4 * channels,
            channels,
            bits_per_channel: 32,
            reserved: 0,
        }
    }
}
fn fourcc(s: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*s)
}
fn status(code: i32, operation: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(invalid(format!("AudioToolbox {operation} failed ({code})")))
    }
}
#[derive(Clone, Debug)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}
impl Audio {
    pub fn new(samples: Vec<f32>, sample_rate: u32) -> Result<Self> {
        if sample_rate == 0 || samples.is_empty() || samples.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "audio requires finite samples and a positive sample rate",
            ));
        }
        Ok(Self {
            samples,
            sample_rate,
        })
    }
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        read_file(path.as_ref())
    }
    pub fn load(source: &str) -> Result<Self> {
        if source.starts_with("https://") || source.starts_with("http://") {
            let output = std::process::Command::new("/usr/bin/curl")
                .args([
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--max-time",
                    "120",
                    source,
                ])
                .output()?;
            if !output.status.success() {
                return Err(invalid(format!(
                    "audio download failed: {}",
                    String::from_utf8_lossy(&output.stderr)
                )));
            }
            return Self::from_bytes(&output.stdout);
        }
        if Path::new(source).is_file() {
            return read_file(Path::new(source));
        }
        let encoded = source
            .strip_prefix("data:audio/")
            .and_then(|s| s.split_once(";base64,").map(|(_, data)| data))
            .unwrap_or(source);
        Self::from_bytes(&base64(encoded)?)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let path = std::env::temp_dir().join(format!("qwen-{}-{unique}.audio", std::process::id()));
        use std::io::Write;
        let mut file = std::fs::File::create_new(&path)?;
        let result = file
            .write_all(bytes)
            .map_err(crate::Error::from)
            .and_then(|_| read_file(&path));
        let _ = std::fs::remove_file(path);
        result
    }
    pub fn resample(&self, target: u32) -> Result<Self> {
        if target == self.sample_rate {
            return Ok(self.clone());
        }
        if target == 0 {
            return Err(invalid("zero sample rate"));
        }
        // Linear-phase Kaiser-windowed sinc matching the upstream HQ
        // passband and stopband. Precompute each rational-rate phase.
        let ratio = target as f64 / self.sample_rate as f64;
        let length = (self.samples.len() as f64 * ratio).ceil() as usize;
        let bandwidth = ratio.min(1.);
        let cutoff = bandwidth * 0.9568718266366533;
        let support = 96.83333333333333 / bandwidth;
        let radius = support.ceil() as isize;
        let beta = 13.04009634668088;
        let window_norm = bessel_i0(beta);
        let mut a = target;
        let mut b = self.sample_rate;
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let phases = (target / a) as usize;
        let coefficients = |fraction: f64| {
            (-radius..=radius)
                .map(|offset| {
                    let d = fraction - offset as f64;
                    if d.abs() > support {
                        return 0.;
                    }
                    let z = std::f64::consts::PI * d * cutoff;
                    let sinc = if z.abs() < 1e-12 { 1. } else { z.sin() / z };
                    let window =
                        bessel_i0(beta * (1. - (d / support).powi(2)).sqrt()) / window_norm;
                    cutoff * sinc * window
                })
                .collect::<Vec<_>>()
        };
        let filters = if phases <= 1024 {
            (0..phases)
                .map(|p| {
                    coefficients(
                        (p as u64 * self.sample_rate as u64 % target as u64) as f64 / target as f64,
                    )
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let mut samples = Vec::with_capacity(length);
        for t in 0..length {
            let numerator = t as u128 * self.sample_rate as u128;
            let center = (numerator / target as u128) as isize;
            let filter;
            let weights = if filters.is_empty() {
                filter = coefficients((numerator % target as u128) as f64 / target as f64);
                &filter
            } else {
                &filters[t % phases]
            };
            let mut sum = 0.;
            for (offset, &weight) in (-radius..=radius).zip(weights) {
                let i = center + offset;
                if i >= 0 && (i as usize) < self.samples.len() {
                    sum += self.samples[i as usize] as f64 * weight;
                }
            }
            samples.push(sum as f32);
        }
        Self::new(samples, target)
    }
    /// Write the same PCM16 WAV format used by soundfile's default WAV writer.
    pub fn write_wav(&self, path: impl AsRef<Path>) -> Result<()> {
        use std::io::Write;
        let byte_len = u32::try_from(
            self.samples
                .len()
                .checked_mul(2)
                .ok_or_else(|| invalid("WAV length overflow"))?,
        )?;
        let riff_len = byte_len
            .checked_add(36)
            .ok_or_else(|| invalid("WAV exceeds RIFF limit"))?;
        let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
        file.write_all(b"RIFF")?;
        file.write_all(&riff_len.to_le_bytes())?;
        file.write_all(b"WAVEfmt ")?;
        file.write_all(&16u32.to_le_bytes())?;
        file.write_all(&1u16.to_le_bytes())?;
        file.write_all(&1u16.to_le_bytes())?;
        file.write_all(&self.sample_rate.to_le_bytes())?;
        file.write_all(&(self.sample_rate * 2).to_le_bytes())?;
        file.write_all(&2u16.to_le_bytes())?;
        file.write_all(&16u16.to_le_bytes())?;
        file.write_all(b"data")?;
        file.write_all(&byte_len.to_le_bytes())?;
        for &sample in &self.samples {
            let value = (sample * 32768.).floor().clamp(-32768., 32767.) as i16;
            file.write_all(&value.to_le_bytes())?;
        }
        file.flush()?;
        Ok(())
    }
}
fn bessel_i0(x: f64) -> f64 {
    let y = x * x * 0.25;
    let mut sum = 1.;
    let mut term = 1.;
    for k in 1..100 {
        term *= y / (k * k) as f64;
        sum += term;
        if term < sum * 1e-16 {
            break;
        }
    }
    sum
}
fn read_file(path: &Path) -> Result<Audio> {
    let (samples, rate) = native::audio::read_mono_at_source_rate(path)?;
    Audio::new(samples, rate)
}
fn base64(input: &str) -> Result<Vec<u8>> {
    let mut output = Vec::new();
    let mut accumulator = 0u32;
    let mut bits = 0;
    let mut padded = false;
    for b in input.bytes().filter(|v| !v.is_ascii_whitespace()) {
        if b == b'=' {
            padded = true;
            continue;
        }
        if padded {
            return Err(invalid("invalid base64 padding"));
        }
        let value = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(invalid("audio path not found or invalid base64 audio")),
        };
        accumulator = (accumulator << 6) | value as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            output.push((accumulator >> bits) as u8);
        }
    }
    if bits == 6 || output.is_empty() {
        return Err(invalid("invalid base64 length"));
    }
    Ok(output)
}

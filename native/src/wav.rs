use crate::{Result, invalid, riff::Chunks};
use std::{
    fs::File,
    io::{Read, Seek},
    path::Path,
};

/// Read 16 kHz mono PCM16 or float32 RIFF WAV without conversion.
pub fn read_wav(path: impl AsRef<Path>) -> Result<Vec<f32>> {
    mono(&mut File::open(path)?)
}

fn mono(input: &mut (impl Read + Seek)) -> Result<Vec<f32>> {
    let (_, samples) = read_pcm(input, |fmt| {
        if fmt.channels != 1 || fmt.rate != 16000 {
            return Err(invalid("audio must be 16 kHz mono WAV, PCM16 or float32"));
        }
        Ok(usize::MAX)
    })?;
    Ok(samples)
}

/// Interleaved PCM16 or IEEE float32 in a WAVE fmt or AVI audio strf chunk.
#[derive(Clone, Copy)]
pub struct Pcm {
    pub channels: usize,
    pub rate: u32,
    bytes: usize,
}

impl Pcm {
    pub fn read(input: &mut impl Read, len: usize) -> Result<Self> {
        if len < 16 {
            return Err(invalid("Truncated WAV format"));
        }
        let mut header = [0; 40];
        input.read_exact(&mut header[..16])?;
        let mut tag = u16::from_le_bytes(header[..2].try_into().unwrap());
        let channels = u16::from_le_bytes(header[2..4].try_into().unwrap()) as usize;
        let rate = u32::from_le_bytes(header[4..8].try_into().unwrap());
        let byte_rate = u32::from_le_bytes(header[8..12].try_into().unwrap());
        let align = u16::from_le_bytes(header[12..14].try_into().unwrap()) as usize;
        let bits = u16::from_le_bytes(header[14..16].try_into().unwrap());
        if tag == 0xfffe {
            if len < 40 {
                return Err(invalid("Truncated extensible WAV format"));
            }
            input.read_exact(&mut header[16..])?;
            let extra = u16::from_le_bytes(header[16..18].try_into().unwrap()) as usize;
            let valid = u16::from_le_bytes(header[18..20].try_into().unwrap());
            if !(22..=len - 18).contains(&extra)
                || valid > bits
                || header[26..40] != [0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]
            {
                return Err(invalid("Invalid extensible WAV format"));
            }
            tag = u16::from_le_bytes(header[24..26].try_into().unwrap());
        }
        let bytes = match (tag, bits) {
            (1, 16) => 2,
            (3, 32) => 4,
            _ => return Err(invalid("Expected PCM16 or float32")),
        };
        if !(1..=2).contains(&channels)
            || rate == 0
            || align != channels * bytes
            || rate.checked_mul(align as u32) != Some(byte_rate)
        {
            return Err(invalid("Invalid PCM channel count, rate or alignment"));
        }
        Ok(Self {
            channels,
            rate,
            bytes,
        })
    }

    /// Append at most the remaining frames in the caller's total input budget.
    pub fn append(
        self,
        input: &mut impl Read,
        len: usize,
        limit: usize,
        samples: &mut Vec<f32>,
    ) -> Result<()> {
        let stride = self.channels * self.bytes;
        if !len.is_multiple_of(stride) {
            return Err(invalid("Incomplete PCM frame"));
        }
        let remaining = limit.saturating_sub(samples.len() / self.channels);
        let mut left = (len / stride).min(remaining) * stride;
        let mut buf = [0; 8192];
        while left > 0 {
            let n = left.min(buf.len());
            input.read_exact(&mut buf[..n])?;
            if self.bytes == 2 {
                samples.extend(
                    buf[..n]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&v| i16::from_le_bytes(v) as f32 / 32768.),
                );
            } else {
                for &v in buf[..n].as_chunks::<4>().0 {
                    let sample = f32::from_le_bytes(v);
                    if !sample.is_finite() {
                        return Err(invalid("Non-finite PCM sample"));
                    }
                    samples.push(sample);
                }
            }
            left -= n;
        }
        Ok(())
    }
}

/// Validate the format before reading samples. The callback sets a source-frame limit.
pub fn read_pcm(
    input: &mut (impl Read + Seek),
    limit: impl Fn(Pcm) -> Result<usize>,
) -> Result<(Pcm, Vec<f32>)> {
    let mut chunks = Chunks::open(input, b"WAVE")?;
    let mut format = None;
    let mut samples = Vec::new();
    let mut data_format = None;
    while let Some(chunk) = chunks.next(input)? {
        match &chunk.id {
            b"fmt " => {
                if format.is_some() {
                    return Err(invalid("Duplicate WAV format"));
                }
                let fmt = Pcm::read(input, chunk.len)?;
                format = Some((fmt, limit(fmt)?));
            }
            b"data" => {
                let (fmt, max) = format.ok_or_else(|| invalid("WAV data before format"))?;
                fmt.append(input, chunk.len, max, &mut samples)?;
                data_format = Some(fmt);
                if samples.len() / fmt.channels >= max {
                    break;
                }
            }
            _ => {}
        }
    }
    Ok((
        data_format.ok_or_else(|| invalid("WAV has no data chunk"))?,
        samples,
    ))
}

#[cfg(test)]
fn decode(b: &[u8]) -> Result<Vec<f32>> {
    mono(&mut std::io::Cursor::new(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(tag: u16, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut bytes = b"RIFF".to_vec();
        bytes.extend((36 + data.len() as u32).to_le_bytes());
        bytes.extend(b"WAVEfmt \x10\0\0\0");
        bytes.extend(tag.to_le_bytes());
        bytes.extend(1u16.to_le_bytes());
        bytes.extend(16000u32.to_le_bytes());
        bytes.extend((16000 * u32::from(bits / 8)).to_le_bytes());
        bytes.extend((bits / 8).to_le_bytes());
        bytes.extend(bits.to_le_bytes());
        bytes.extend(b"data");
        bytes.extend((data.len() as u32).to_le_bytes());
        bytes.extend(data);
        bytes
    }

    #[test]
    fn mono_wav_preserves_pcm_and_float_samples() -> Result<()> {
        assert_eq!(decode(&wav(1, 16, &[0, 128, 0, 0, 0, 64]))?, [-1., 0., 0.5]);
        assert_eq!(decode(&wav(3, 32, &0.125f32.to_le_bytes()))?, [0.125]);
        Ok(())
    }

    #[test]
    fn respects_padding_and_rejects_incomplete_chunks() -> Result<()> {
        let mut bytes = wav(1, 16, &[0, 64]);
        bytes.extend(b"JUNK\x01\0\0\0!\0data\x02\0\0\0\0\x80");
        let size = bytes.len() as u32 - 8;
        bytes[4..8].copy_from_slice(&size.to_le_bytes());
        assert_eq!(decode(&bytes)?, [0.5, -1.]);
        for end in [47u32, 55, 65] {
            bytes[4..8].copy_from_slice(&(end - 8).to_le_bytes());
            assert!(decode(&bytes).is_err());
        }
        Ok(())
    }

    #[test]
    fn rejects_bad_wav_without_resampling_or_downmixing() {
        let mut bytes = wav(1, 16, &[0, 0]);
        assert!(decode(&bytes[..45]).is_err());
        bytes[22] = 2;
        assert!(decode(&bytes).is_err());
        bytes[22] = 1;
        bytes[24..28].copy_from_slice(&24000u32.to_le_bytes());
        assert!(decode(&bytes).is_err());
        assert!(decode(&wav(3, 32, &f32::NAN.to_le_bytes())).is_err());
    }
}

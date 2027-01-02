use crate::{Result, invalid, riff::Chunks};
use std::{
    fs::File,
    io::{self, Read, Seek},
    path::Path,
};

const PCM_BUFFER_BYTES: usize = 64 * 1024;

/// Read 16 kHz mono PCM16 or float32 RIFF WAV without conversion.
pub fn read_wav(path: impl AsRef<Path>) -> Result<Vec<f32>> {
    mono(&mut File::open(path)?)
}

fn mono(input: &mut impl Read) -> Result<Vec<f32>> {
    let chunks = Chunks::read_header(input, b"WAVE")?;
    let (_, samples) = read_chunks(input, chunks, speech_limit, skip_exact)?;
    Ok(samples)
}

fn speech_limit(fmt: Pcm) -> Result<usize> {
    if fmt.channels != 1 || fmt.rate != 16000 {
        return Err(invalid("audio must be 16 kHz mono WAV, PCM16 or float32"));
    }
    Ok(usize::MAX)
}

// Pipes have no length to check up front. Even skipped metadata must exist.
fn skip_exact(input: &mut impl Read, bytes: u64) -> io::Result<()> {
    if io::copy(&mut input.take(bytes), &mut io::sink())? != bytes {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(())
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
        let mut buf = [0; PCM_BUFFER_BYTES];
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
                let values = buf[..n]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes);
                // A full reduction lets the compiler vectorize the finite check.
                if !values.clone().fold(true, |ok, v| ok & v.is_finite()) {
                    return Err(invalid("Non-finite PCM sample"));
                }
                samples.extend(values);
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
    let chunks = Chunks::open(input, b"WAVE")?;
    read_chunks(input, chunks, limit, |r, n| r.seek_relative(n as i64))
}

fn read_chunks<R: Read>(
    input: &mut R,
    mut chunks: Chunks,
    limit: impl Fn(Pcm) -> Result<usize>,
    skip: impl Fn(&mut R, u64) -> io::Result<()>,
) -> Result<(Pcm, Vec<f32>)> {
    let mut format = None;
    let mut samples = Vec::new();
    let mut data_format = None;
    while let Some(chunk) = chunks.read_next(input)? {
        let mut payload = input.take(chunk.len as u64);
        match &chunk.id {
            b"fmt " => {
                if format.is_some() {
                    return Err(invalid("Duplicate WAV format"));
                }
                let fmt = Pcm::read(&mut payload, chunk.len)?;
                format = Some((fmt, limit(fmt)?));
            }
            b"data" => {
                let (fmt, max) = format.ok_or_else(|| invalid("WAV data before format"))?;
                fmt.append(&mut payload, chunk.len, max, &mut samples)?;
                data_format = Some(fmt);
                if samples.len() / fmt.channels >= max {
                    break;
                }
            }
            _ => {}
        }
        let remaining = payload.limit() + (chunk.len & 1) as u64;
        if remaining != 0 {
            skip(input, remaining)?;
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
    use std::{io::Write, os::fd::AsRawFd};

    fn wav(tag: u16, bits: u16, data: &[u8]) -> Vec<u8> {
        wave_format(tag, bits, 1, 16000, data)
    }

    fn wave_format(tag: u16, bits: u16, channels: u16, rate: u32, data: &[u8]) -> Vec<u8> {
        let align = channels * (bits / 8);
        let mut bytes = b"RIFF".to_vec();
        bytes.extend((36 + data.len() as u32).to_le_bytes());
        bytes.extend(b"WAVEfmt \x10\0\0\0");
        bytes.extend(tag.to_le_bytes());
        bytes.extend(channels.to_le_bytes());
        bytes.extend(rate.to_le_bytes());
        bytes.extend((rate * u32::from(align)).to_le_bytes());
        bytes.extend(align.to_le_bytes());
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
    fn float_samples_are_checked_across_read_boundaries() -> Result<()> {
        let boundary = PCM_BUFFER_BYTES / size_of::<f32>();
        let mut samples = vec![0.25f32; boundary + 1];
        samples[boundary - 1] = -0.125;
        samples[boundary] = 0.75;
        let mut pcm: Vec<_> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(decode(&wav(3, 32, &pcm))?, samples);
        for offset in [PCM_BUFFER_BYTES - 4, PCM_BUFFER_BYTES] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                pcm[offset..offset + 4].copy_from_slice(&bad.to_le_bytes());
                assert!(decode(&wav(3, 32, &pcm)).is_err());
            }
            pcm[offset..offset + 4].copy_from_slice(&samples[offset / 4].to_le_bytes());
        }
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
    fn speech_rejects_valid_stereo_and_other_sample_rates() -> Result<()> {
        for (channels, rate) in [(2, 16000), (1, 24000)] {
            let bytes = wave_format(1, 16, channels, rate, &[0, 64, 0, 128]);
            let (fmt, samples) = read_pcm(&mut io::Cursor::new(&bytes), |_| Ok(2))?;
            assert_eq!((fmt.channels, fmt.rate), (channels as usize, rate));
            assert_eq!(samples, [0.5, -1.]);
            assert!(decode(&bytes).is_err());
        }
        Ok(())
    }

    fn piped(bytes: &[u8]) -> Result<Vec<f32>> {
        let (reader, mut writer) = io::pipe()?;
        writer.write_all(bytes)?;
        drop(writer);
        read_wav(format!("/dev/fd/{}", reader.as_raw_fd()))
    }

    #[test]
    fn pipe_matches_regular_file_and_checks_truncation() -> Result<()> {
        let dir = crate::test_dir::TestDir::new();
        let path = dir.0.join("speech.wav");
        let mut bytes = wav(1, 16, &[0, 64, 0, 128]);
        bytes.extend(b"JUNK\x01\0\0\0!\0");
        let size = bytes.len() as u32 - 8;
        bytes[4..8].copy_from_slice(&size.to_le_bytes());
        std::fs::write(&path, &bytes)?;
        let regular = read_wav(&path)?;
        assert_eq!(regular, [0.5, -1.]);
        assert_eq!(piped(&bytes)?, regular);

        let mut partial_frame = wav(1, 16, &[0, 64, 0, 128]);
        // Three payload bytes and a padding byte fit the extent but split a sample.
        partial_frame[40..44].copy_from_slice(&3u32.to_le_bytes());
        for bad in [&bytes[..47], &bytes[..bytes.len() - 1], &partial_frame[..]] {
            assert!(piped(bad).is_err());
            assert!(read_pcm(&mut io::Cursor::new(bad), |_| Ok(10)).is_err());
        }
        Ok(())
    }

    #[test]
    fn rejects_malformed_headers_and_non_finite_samples() {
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

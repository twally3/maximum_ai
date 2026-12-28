use crate::{Result, invalid};
use std::path::Path;

/// Read the same 16 kHz mono PCM16 / float32 RIFF WAV formats as transcribe_file.cpp.
pub fn read_wav(path: impl AsRef<Path>) -> Result<Vec<f32>> {
    decode(&std::fs::read(path)?)
}

fn decode(b: &[u8]) -> Result<Vec<f32>> {
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err(invalid("expected a RIFF WAV file"));
    }
    let riff_end = (u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize)
        .checked_add(8)
        .ok_or_else(|| invalid("WAV size overflow"))?;
    if riff_end > b.len() {
        return Err(invalid("truncated RIFF WAV"));
    }
    let mut p = 12;
    let mut format = None;
    let mut chunks = Vec::new();
    while p + 8 <= riff_end {
        let n = u32::from_le_bytes(b[p + 4..p + 8].try_into().unwrap()) as usize;
        let end = (p + 8)
            .checked_add(n)
            .filter(|e| *e <= riff_end)
            .ok_or_else(|| invalid("truncated WAV chunk"))?;
        let x = &b[p + 8..end];
        if &b[p..p + 4] == b"fmt " {
            if n < 16 {
                return Err(invalid("invalid WAV fmt chunk"));
            }
            let mut tag = u16::from_le_bytes(x[0..2].try_into().unwrap());
            let channels = u16::from_le_bytes(x[2..4].try_into().unwrap());
            let sr = u32::from_le_bytes(x[4..8].try_into().unwrap());
            let align = u16::from_le_bytes(x[12..14].try_into().unwrap());
            let bits = u16::from_le_bytes(x[14..16].try_into().unwrap());
            if tag == 0xfffe {
                if n < 40 || u16::from_le_bytes(x[16..18].try_into().unwrap()) < 22 {
                    return Err(invalid("invalid extensible WAV fmt chunk"));
                }
                let guid_tail = [0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71];
                if x[28..40] != guid_tail || x[26..28] != [0, 0] {
                    return Err(invalid("unsupported extensible WAV subtype"));
                }
                tag = u16::from_le_bytes(x[24..26].try_into().unwrap());
            }
            if channels != 1
                || sr != 16000
                || !((tag == 1 && bits == 16) || (tag == 3 && bits == 32))
                || align != bits / 8
            {
                return Err(invalid("audio must be 16 kHz mono WAV, PCM16 or float32"));
            }
            format = Some((tag, bits));
        } else if &b[p..p + 4] == b"data" {
            chunks.push(x);
        }
        p = end + (n & 1);
    }
    let (tag, bits) = format.ok_or_else(|| invalid("WAV has no fmt chunk"))?;
    if chunks.is_empty() {
        return Err(invalid("WAV has no data chunk"));
    }
    let mut audio = Vec::new();
    for x in chunks {
        if x.len() % (bits as usize / 8) != 0 {
            return Err(invalid("incomplete WAV sample"));
        }
        if tag == 1 {
            audio.extend(
                x.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| i16::from_le_bytes(*b) as f32 / 32768.0),
            );
        } else {
            audio.extend(x.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes));
        }
    }
    if audio.iter().any(|x| !x.is_finite()) {
        return Err(invalid("audio contains non-finite samples"));
    }
    Ok(audio)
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

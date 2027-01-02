//! Read RIFF headers without allocating from untrusted chunk lengths.
use crate::{Result, invalid};
use std::io::{Read, Seek, SeekFrom};

pub struct Chunks {
    next: u64,
    end: u64,
}

pub struct Chunk {
    pub id: [u8; 4],
    pub len: usize,
    start: u64,
}

impl Chunks {
    pub fn open(input: &mut (impl Read + Seek), form: &[u8; 4]) -> Result<Self> {
        let size = input.seek(SeekFrom::End(0))?;
        input.rewind()?;
        let chunks = Self::read_header(input, form)?;
        if chunks.end > size {
            return Err(invalid("Truncated RIFF container"));
        }
        Ok(chunks)
    }

    /// Sequential readers must consume each payload and its padding in full.
    pub(crate) fn read_header(input: &mut impl Read, form: &[u8; 4]) -> Result<Self> {
        let mut header = [0; 12];
        input.read_exact(&mut header)?;
        let end = 8 + u32::from_le_bytes(header[4..8].try_into().unwrap()) as u64;
        if &header[..4] != b"RIFF" || &header[8..] != form || end < 12 {
            return Err(invalid("Invalid RIFF container"));
        }
        Ok(Self { next: 12, end })
    }

    /// Position the reader at the payload. Unconsumed bytes are skipped on the next call.
    pub fn next(&mut self, input: &mut (impl Read + Seek)) -> Result<Option<Chunk>> {
        input.seek(SeekFrom::Start(self.next))?;
        self.read_next(input)
    }

    pub(crate) fn read_next(&mut self, input: &mut impl Read) -> Result<Option<Chunk>> {
        if self.next == self.end {
            return Ok(None);
        }
        if self.end - self.next < 8 {
            return Err(invalid("Truncated RIFF chunk header"));
        }
        let mut header = [0; 8];
        input.read_exact(&mut header)?;
        let id = header[..4].try_into().unwrap();
        let len = u32::from_le_bytes(header[4..].try_into().unwrap()) as usize;
        let start = self.next + 8;
        let next = start + len as u64 + (len & 1) as u64;
        if next > self.end {
            return Err(invalid("RIFF chunk exceeds container"));
        }
        self.next = next;
        Ok(Some(Chunk { id, len, start }))
    }
}

impl Chunk {
    pub fn list(&self, input: &mut (impl Read + Seek)) -> Result<([u8; 4], Chunks)> {
        if &self.id != b"LIST" || self.len < 4 {
            return Err(invalid("Invalid RIFF list"));
        }
        input.seek(SeekFrom::Start(self.start))?;
        let mut kind = [0; 4];
        input.read_exact(&mut kind)?;
        Ok((
            kind,
            Chunks {
                next: self.start + 4,
                end: self.start + self.len as u64,
            },
        ))
    }
}

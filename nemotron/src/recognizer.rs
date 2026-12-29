use crate::{Model, Result, Transcript, decoder::Decoder, model::EncoderCache};

pub(crate) const CONTEXTS: [usize; 5] = [0, 1, 3, 6, 13];

// Return None when the full input, including the flush, needs streaming.
fn offline_mel_padding(hops: usize, sub: usize, right: usize) -> Option<usize> {
    // The frontend includes frame zero. Each causal stride-2 convolution
    // maps n + 1 frames to ceil(n / 2) + 1.
    let frames = hops.div_ceil(sub) + 1;
    // A final subword can be delayed until the next attention chunk.
    // Open that chunk with one encoder frame only at an exact boundary.
    // Extending a partial chunk would change its existing right context.
    let flush = frames.is_multiple_of(right + 1);
    (frames + usize::from(flush) <= 5000).then_some(if flush { sub } else { 0 })
}

impl Model {
    pub fn transcribe(&self, audio: &[f32], language: &str) -> Result<Transcript> {
        self.transcribe_with_context(audio, language, None)
    }

    /// Use the requested right context if the file exceeds the offline frame
    /// budget. Short files still use the checkpoint's offline context.
    pub fn transcribe_with_context(
        &self,
        audio: &[f32],
        language: &str,
        right_context: Option<usize>,
    ) -> Result<Transcript> {
        if audio.is_empty() {
            return Ok(Transcript::default());
        }
        if audio.iter().any(|s| !s.is_finite()) {
            return Err("Non-finite audio samples".into());
        }
        // The reference recognizer uses the cache-aware runner for Nemotron
        // files beyond the positional table's offline budget.
        let hops = audio.len() / self.fe.hop;
        let Some(padding) = offline_mel_padding(hops, self.cfg.sub, self.cfg.right) else {
            let mut stream = self.stream(language, right_context)?;
            stream.push(audio)?;
            return stream.finish();
        };
        let mut decoder = Decoder::new(self);
        let mut mel = self.fe.compute(audio);
        mel.resize(mel.len() + padding * self.fe.mels, 0.);
        let enc = self.encode(&mel, self.prompt(language), self.cfg.right, None)?;
        decoder.step(self, &enc, 0);
        Ok(decoder.finish(audio.len()).clone())
    }
    pub fn stream(&self, language: &str, right_context: Option<usize>) -> Result<Stream<'_>> {
        let right = right_context.unwrap_or(1);
        if !CONTEXTS.contains(&right) {
            return Err(
                "Right context must be 0, 1, 3, 6 or 13 (80, 160, 320, 560, 1120 ms)".into(),
            );
        }
        Ok(Stream {
            model: self,
            prompt: self.prompt(language),
            right,
            audio: Vec::new(),
            audio_base: 0,
            mel: Vec::new(),
            mel_frames: 0,
            mel_offset: 0,
            initial_padding: false,
            cache: EncoderCache::new(&self.cfg),
            decoder: Decoder::new(self),
            emitted: 0,
            finished: false,
        })
    }
}
pub struct Stream<'a> {
    model: &'a Model,
    prompt: usize,
    right: usize,
    audio: Vec<f32>,
    audio_base: usize,
    mel: Vec<f32>,
    mel_frames: usize,
    mel_offset: usize,
    initial_padding: bool,
    cache: EncoderCache,
    decoder: Decoder,
    emitted: usize,
    finished: bool,
}
impl Stream<'_> {
    /// Process audio and copy the full transcript so far, including any open word.
    /// Use [`Self::feed_text`] for incremental text without a snapshot.
    pub fn feed(&mut self, samples: &[f32]) -> Result<Transcript> {
        self.feed_text(samples)?;
        Ok(self.decoder.partial())
    }

    /// Borrow only the text appended by this call, possibly empty or part of a word.
    /// Concatenate these slices and [`Self::finish_text`] without extra separators.
    pub fn feed_text(&mut self, samples: &[f32]) -> Result<&str> {
        if self.finished {
            return Err("Cannot feed a finished stream".into());
        }
        if samples.iter().any(|s| !s.is_finite()) {
            return Err("Non-finite audio samples".into());
        }
        let start = self.decoder.text().len();
        self.push(samples)?;
        Ok(&self.decoder.text()[start..])
    }

    // A long file or one large feed should not keep a second recording and
    // all its mel frames in the stream, or clone a transcript for each block.
    fn push(&mut self, samples: &[f32]) -> Result<()> {
        for block in samples.chunks(16000) {
            self.push_block(block)?;
        }
        Ok(())
    }

    fn push_block(&mut self, samples: &[f32]) -> Result<()> {
        self.audio.extend_from_slice(samples);
        let fe = &self.model.fe;
        let end = self.audio_base + self.audio.len();
        let ready = if end >= fe.fft / 2 {
            (end - fe.fft / 2) / fe.hop + 1
        } else {
            0
        };
        if ready > self.mel_frames {
            // Keep a hop-aligned audio origin and one extra sample for pre-emphasis.
            let first = self.mel_frames - self.audio_base / fe.hop;
            self.mel
                .extend(fe.frames(&self.audio, first, ready - self.mel_frames, false));
            self.mel_frames = ready;
        }
        self.drain(false)?;
        // Retain enough audio for the next frame's window and pre-emphasis.
        let keep = self
            .mel_frames
            .saturating_mul(fe.hop)
            .saturating_sub(fe.fft + fe.hop);
        let trim = (keep.saturating_sub(self.audio_base) / fe.hop) * fe.hop;
        if trim > 0 {
            self.audio.drain(..trim);
            self.audio_base += trim;
        }
        Ok(())
    }
    fn drain(&mut self, finalizing: bool) -> Result<()> {
        let n = self.model.fe.mels;
        let chunk = 9 + self.model.cfg.sub * (1 + self.right);
        let shift = self.model.cfg.sub * (1 + self.right);
        if !self.initial_padding && (finalizing || self.mel.len() / n >= chunk) {
            let mut pad = vec![0.; 9 * n];
            pad.append(&mut self.mel);
            self.mel = pad;
            self.initial_padding = true;
        }
        while self.mel.len() - self.mel_offset >= chunk * n {
            let enc = self.model.encode(
                &self.mel[self.mel_offset..self.mel_offset + chunk * n],
                self.prompt,
                self.right,
                Some(&mut self.cache),
            )?;
            self.decoder.step(self.model, &enc, self.emitted);
            self.emitted += enc.len() / self.model.cfg.joint;
            self.mel_offset += shift * n;
        }
        if self.mel_offset > 0 {
            self.mel.drain(..self.mel_offset);
            self.mel_offset = 0;
        }
        Ok(())
    }
    /// Return the complete transcript, even after [`Self::finish_text`].
    pub fn finish(&mut self) -> Result<Transcript> {
        self.finish_text()?;
        Ok(self.decoder.partial())
    }

    /// Flush pending audio and borrow just the newly appended text.
    /// Returns an empty slice if the stream has already been finished.
    pub fn finish_text(&mut self) -> Result<&str> {
        if self.finished {
            return Ok("");
        }
        let start = self.decoder.text().len();
        let n = self.model.fe.mels;
        let chunk = 9 + self.model.cfg.sub * (1 + self.right);
        let shift = self.model.cfg.sub * (1 + self.right);
        let samples = self.audio_base + self.audio.len();
        // Match the streaming model's flush: use complete STFT windows,
        // then pad in mel space. An extra partial window can suppress the
        // final punctuation and language tag on chunk-aligned recordings.
        if !self.mel.is_empty() {
            self.drain(true)?;
            self.mel.resize(self.mel.len() + (chunk + shift) * n, 0.);
            self.drain(true)?;
        }
        self.finished = true;
        Ok(&self.decoder.finish(samples).text[start..])
    }
}

#[test]
fn offline_flush_only_extends_complete_chunks() {
    // 19, 20 and 21 encoder frames with four frames per chunk.
    assert_eq!(offline_mel_padding(144, 8, 3), Some(0));
    assert_eq!(offline_mel_padding(145, 8, 3), Some(8));
    assert_eq!(offline_mel_padding(152, 8, 3), Some(8));
    assert_eq!(offline_mel_padding(153, 8, 3), Some(0));
    assert_eq!(offline_mel_padding(152, 8, 6), Some(0));
}

#[test]
fn offline_budget_includes_flush_frame() {
    assert_eq!(offline_mel_padding(39_984, 8, 3), Some(0));
    // Exactly 5,000 frames leave no room to open a new chunk.
    assert_eq!(offline_mel_padding(39_985, 8, 3), None);
    // A seven-frame chunk needs no flush at 5,000 frames.
    assert_eq!(offline_mel_padding(39_992, 8, 6), Some(0));
    assert_eq!(offline_mel_padding(39_993, 8, 6), None);
    assert_eq!(offline_mel_padding(usize::MAX / 160, 8, 3), None);
}

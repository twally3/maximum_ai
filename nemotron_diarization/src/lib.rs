//! Nemotron 3 Diarization. Input is mono 16 kHz PCM, output is one
//! independent logit per speaker every 10 ms, in order of first arrival.
//! The optional `parakeet` (default) and `nemotron` features enable the
//! corresponding variants of `Recognizer` for speaker-attributed transcription.
#[cfg(any(feature = "parakeet", feature = "nemotron"))]
mod asr;
#[cfg(any(feature = "parakeet", feature = "nemotron"))]
pub use asr::Recognizer;
mod cache;
mod network;
pub mod releases;

pub use native::{Error, Result, runtime::Backend, wav::read_wav};
use native::{checkpoint::Weights, invalid, log_mel::LogMel, runtime::ComputeConfig};
use std::path::PathBuf;

pub const SAMPLE_RATE: usize = 16000;
const HOP: usize = 160;
const MELS: usize = 128;
const STACK: usize = 8;
pub type Frame = [f32; 8];

#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub model: PathBuf,
    pub revision: Option<String>,
    pub local_files_only: bool,
    pub backend: Backend,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            model: releases::DIARIZATION.id.into(),
            revision: None,
            local_files_only: false,
            backend: Backend::Auto,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Offline,
    LowLatency,
    VeryLowLatency,
    UltraLowLatency,
}
impl std::str::FromStr for Mode {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "offline" => Ok(Self::Offline),
            "low_latency" => Ok(Self::LowLatency),
            "very_low_latency" => Ok(Self::VeryLowLatency),
            "ultra_low_latency" => Ok(Self::UltraLowLatency),
            _ => Err(invalid("invalid --mode")),
        }
    }
}

impl Mode {
    /// Chunk and right context measured in 80 ms encoder steps.
    fn sizes(self) -> (usize, usize) {
        match self {
            Self::Offline => (340, 40),
            Self::LowLatency => (9, 4),
            Self::VeryLowLatency => (6, 2),
            Self::UltraLowLatency => (3, 1),
        }
    }
    pub fn first_chunk_samples(self) -> usize {
        let (step, ahead) = self.sizes();
        ((step + ahead) * STACK - 1) * HOP + 200
    }
}

pub struct Model {
    network: network::Network,
    frontend: LogMel,
    compute: ComputeConfig,
}

impl Model {
    pub fn from_options(options: &LoadOptions) -> Result<Self> {
        let compute = ComputeConfig {
            backend: options.backend,
            ..Default::default()
        }
        .resolve(cfg!(feature = "metal"))?;
        let dir = releases::resolve(
            &options.model,
            options.revision.as_deref(),
            options.local_files_only,
        )?;
        let weights = Weights::open_files(&dir, ["model.safetensors"])?;
        Ok(Self {
            network: network::Network::load(&weights, compute)?,
            frontend: frontend()?,
            compute,
        })
    }
    pub fn backend_name(&self) -> String {
        self.compute.backend_name()
    }

    pub fn logits(&self, audio: &[f32], mode: Mode) -> Result<Vec<Frame>> {
        let mut stream = self.stream(mode);
        let mut out = stream.feed(audio)?;
        out.extend(stream.finish()?);
        Ok(out)
    }

    pub fn diarize(&self, audio: &[f32]) -> Result<Vec<Segment>> {
        segments(&self.logits(audio, Mode::Offline)?, 0.5)
    }

    pub fn stream(&self, mode: Mode) -> Stream<'_> {
        Stream {
            model: self,
            mode,
            cache: cache::Cache::new(mode == Mode::Offline),
            buffer: vec![],
            prefix: 0,
        }
    }
}

/// One recording. Independent streams can borrow the same model.
pub struct Stream<'a> {
    model: &'a Model,
    mode: Mode,
    cache: cache::Cache,
    buffer: Vec<f32>,
    prefix: usize,
}

impl Stream<'_> {
    /// Feed any number of samples. Only complete steps are returned.
    pub fn feed(&mut self, mut audio: &[f32]) -> Result<Vec<Frame>> {
        if !audio.iter().all(|s| s.is_finite()) {
            return Err(invalid("non-finite audio samples"));
        }
        let mut out = vec![];
        let (step, ahead) = self.mode.sizes();
        while !audio.is_empty() {
            let capacity = self.mode.first_chunk_samples() + self.prefix;
            let take = (capacity - self.buffer.len()).min(audio.len());
            self.buffer.extend_from_slice(&audio[..take]);
            audio = &audio[take..];
            if self.buffer.len() == capacity {
                out.extend(self.run((step + ahead) * STACK, step)?);
                // Keep two hops for the centered Hann window and pre-emphasis.
                self.buffer
                    .drain(..self.prefix + step * STACK * HOP - 2 * HOP);
                self.prefix = 2 * HOP;
            }
        }
        Ok(out)
    }

    fn run(&mut self, frames: usize, score: usize) -> Result<Vec<Frame>> {
        let mel = extract(&self.model.frontend, &self.buffer);
        let start = self.prefix / HOP * MELS;
        let chunk = self
            .model
            .network
            .embed(mel[start..start + frames * MELS].to_vec());
        self.cache.step(&self.model.network, &chunk, score)
    }

    /// Flush the unscored look-ahead and final partial stack exactly once.
    pub fn finish(mut self) -> Result<Vec<Frame>> {
        let frames = (self.buffer.len() - self.prefix) / HOP;
        if frames == 0 {
            return Ok(Vec::new());
        }
        let (step, _) = self.mode.sizes();
        let mut out = if self.mode == Mode::Offline && frames > step * STACK {
            let mut out = self.run(frames, step)?;
            self.buffer
                .drain(..self.prefix + step * STACK * HOP - 2 * HOP);
            self.prefix = 2 * HOP;
            let tail = frames - step * STACK;
            out.extend(self.run(tail, tail.div_ceil(STACK))?);
            out
        } else {
            self.run(frames, frames.div_ceil(STACK))?
        };
        out.truncate(frames);
        Ok(out)
    }
}

// Split long offline windows at hop boundaries. Two hops on either side
// cover the 400-sample window plus the previous sample for pre-emphasis.
fn extract(frontend: &LogMel, audio: &[f32]) -> Vec<f32> {
    let frames = audio.len() / HOP + 1;
    if frames < 512 {
        return frontend.compute(audio);
    }
    let mut mel = vec![0.; frames * MELS];
    let block = frames.div_ceil(6);
    std::thread::scope(|scope| {
        for (index, output) in mel.chunks_mut(block * MELS).enumerate() {
            scope.spawn(move || {
                let start = index * block;
                let left = start.saturating_sub(2);
                let right = (start + output.len() / MELS + 2) * HOP;
                let part = frontend.compute(&audio[left * HOP..right.min(audio.len())]);
                let offset = (start - left) * MELS;
                output.copy_from_slice(&part[offset..offset + output.len()]);
            });
        }
    });
    mel
}

fn frontend() -> Result<LogMel> {
    // Slaney's linear scale below 1 kHz and logarithmic scale above.
    let log_step = 6.4f64.ln() / 27.;
    let max_mel = 15. + 8f64.ln() / log_step;
    let edges: [f64; MELS + 2] = std::array::from_fn(|i| {
        let m = i as f64 * max_mel / (MELS + 1) as f64;
        if m < 15. {
            m * 1000. / 15.
        } else {
            1000. * ((m - 15.) * log_step).exp()
        }
    });
    let mut filters = Vec::with_capacity(MELS * 257);
    for row in edges.windows(3) {
        let (a, b, c) = (row[0], row[1], row[2]);
        for i in 0..257 {
            let f = i as f64 * 16000. / 512.;
            let slope = ((f - a) / (b - a)).min((c - f) / (c - b)).max(0.);
            filters.push((slope * 2. / (c - a)) as f32);
        }
    }
    LogMel::new(512, HOP, 400, false, true, 0.97, &filters)
}

pub fn probabilities(logits: Frame) -> Frame {
    logits.map(|x| 1. / (1. + (-x).exp()))
}

/// A recognized word with start and end times in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    /// None when no speaker passes the threshold during the word.
    pub speaker: Option<usize>,
}

/// Half-open intervals in seconds, sorted by start time then speaker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    pub speaker: usize,
    pub start: f64,
    pub end: f64,
}

/// Tracks open intervals across blocks, emitting them in order of completion.
pub struct Segmenter {
    starts: [Option<usize>; 8],
    index: usize,
    threshold: f32,
}
impl Segmenter {
    pub fn new(threshold: f32) -> Result<Self> {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(invalid("threshold must be between 0 and 1"));
        }
        Ok(Self {
            starts: [None; 8],
            index: 0,
            threshold,
        })
    }

    pub fn feed(&mut self, logits: &[Frame]) -> Vec<Segment> {
        let mut out = vec![];
        for frame in logits {
            self.update(probabilities(*frame), &mut out);
            self.index += 1;
        }
        out
    }

    /// Close speakers still active at the end of the recording.
    pub fn finish(mut self) -> Vec<Segment> {
        let mut out = vec![];
        self.update([0.; 8], &mut out);
        out
    }

    fn update(&mut self, frame: Frame, out: &mut Vec<Segment>) {
        for (speaker, value) in frame.into_iter().enumerate() {
            if value > self.threshold {
                self.starts[speaker].get_or_insert(self.index);
            } else if let Some(start) = self.starts[speaker].take() {
                out.push(Segment {
                    speaker,
                    start: start as f64 / 100.,
                    end: self.index as f64 / 100.,
                });
            }
        }
    }
}

/// Extract all intervals in order of start time, retaining overlapping speech.
pub fn segments(logits: &[Frame], threshold: f32) -> Result<Vec<Segment>> {
    let mut segmenter = Segmenter::new(threshold)?;
    let mut out = segmenter.feed(logits);
    out.extend(segmenter.finish());
    out.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.speaker.cmp(&b.speaker)));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overlap_strict_threshold_and_final_frame() -> Result<()> {
        let mut frames = [[0.; 8]; 4];
        frames[0][2] = 2.;
        frames[1][2] = 1.;
        frames[1][0] = 2.;
        frames[3][1] = 3.;
        assert_eq!(
            segments(&frames, 0.5)?,
            [
                Segment {
                    speaker: 2,
                    start: 0.,
                    end: 0.02
                },
                Segment {
                    speaker: 0,
                    start: 0.01,
                    end: 0.02
                },
                Segment {
                    speaker: 1,
                    start: 0.03,
                    end: 0.04
                }
            ]
        );
        assert!(segments(&frames, f32::NAN).is_err());
        Ok(())
    }

    #[test]
    fn segment_can_cross_blocks_and_outlast_another_speaker() -> Result<()> {
        let mut tracker = Segmenter::new(0.5)?;
        let mut frame = [-1.; 8];
        frame[1] = 1.;
        assert!(tracker.feed(&[frame]).is_empty());
        frame[0] = 1.;
        assert!(tracker.feed(&[frame]).is_empty());
        frame[0] = -1.;
        assert_eq!(
            tracker.feed(&[frame]),
            [Segment {
                speaker: 0,
                start: 0.01,
                end: 0.02
            }]
        );
        assert_eq!(
            tracker.finish(),
            [Segment {
                speaker: 1,
                start: 0.,
                end: 0.03
            }]
        );
        Ok(())
    }

    #[test]
    fn parallel_extraction_includes_the_partial_final_hop() -> Result<()> {
        let f = frontend()?;
        let audio: Vec<_> = (0..86037).map(|i| (i as f32 * 0.2).sin()).collect();
        assert_eq!(extract(&f, &audio), f.compute(&audio));
        Ok(())
    }

    #[cfg(not(feature = "metal"))]
    #[test]
    fn explicit_metal_requires_local_feature_before_resolution() {
        let result = Model::from_options(&LoadOptions {
            backend: Backend::Metal,
            local_files_only: true,
            ..Default::default()
        });
        assert!(
            result
                .err()
                .unwrap()
                .to_string()
                .contains("'metal' feature")
        );
    }

    #[test]
    fn checkpoint_pin_cannot_be_overridden() {
        assert!(releases::resolve(releases::DIARIZATION.id.as_ref(), Some("main"), true).is_err());
        assert!(releases::resolve("Cargo.toml".as_ref(), None, true).is_err());
    }

    #[test]
    fn centered_frames_match_after_discarding_history() -> Result<()> {
        let f = frontend()?;
        let audio: Vec<_> = (0..24000).map(|i| (i as f32 * 0.09).sin()).collect();
        let all = f.compute(&audio);
        let next = f.compute(&audio[70 * HOP..]);
        assert_eq!(next[2 * MELS..], all[72 * MELS..]);
        Ok(())
    }
}

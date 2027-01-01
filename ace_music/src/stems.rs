//! Separate a 48 kHz Flash mix without applying listening gain to the tracks.
use crate::{RATE, Result, Tensor, invalid};
pub use htdemucs::{Config, Stem, Variant};
use native::audio::resample_stereo_polyphase as resample;
use std::path::PathBuf;

const MODEL_RATE: u32 = htdemucs::RATE as u32;

fn restore(track: Tensor, frames: usize) -> Result<Tensor> {
    let mut audio = resample(track, MODEL_RATE, RATE as u32)?;
    // Both resampling passes round up to a whole frame.
    audio.data.truncate(frames * 2);
    Tensor::from_vec(frames, 2, audio.data)
}

/// Separate an interleaved stereo mix at the Flash rate. With a name, only
/// reconstruct that track. Progress counts completed windows and total windows.
pub fn separate(
    mix: Tensor,
    config: Config,
    name: Option<&str>,
    progress: impl FnMut(usize, usize),
) -> Result<Vec<Stem>> {
    if mix.rows == 0 || mix.rows > 600 * RATE {
        return Err(invalid("Expected up to 600 seconds of stereo audio"));
    }
    if name.is_some_and(|s| !config.variant.names().contains(&s)) {
        return Err(invalid("Unknown stem for this model"));
    }
    let frames = mix.rows;
    let tracks = {
        let audio = resample(mix, RATE as u32, MODEL_RATE)?;
        let model = htdemucs::Model::load(config)?;
        match name {
            Some(s) => vec![model.stem(&audio, s, progress)?],
            None => model.separate_with_progress(&audio, progress)?,
        }
    };
    tracks
        .into_iter()
        .map(|s| {
            Ok(Stem {
                name: s.name,
                audio: restore(s.audio, frames)?,
            })
        })
        .collect()
}

/// Vocal extraction settings. The cache contains only float WAVs and digests.
#[derive(Debug, Clone)]
pub struct VoiceOptions {
    pub variant: Variant,
    pub cache: PathBuf,
}
impl Default for VoiceOptions {
    fn default() -> Self {
        Self {
            variant: Variant::Four,
            cache: "outputs/ace_music/vocals".into(),
        }
    }
}

#[cfg(feature = "metal")]
pub(crate) mod cache {
    use super::*;
    use checkpoints::sha256_file;
    use std::{
        fs,
        os::unix::fs::DirBuilderExt,
        path::Path,
        sync::atomic::{AtomicU64, Ordering},
    };
    static NEXT: AtomicU64 = AtomicU64::new(0);

    // Increment when separation or sample-rate processing changes.
    fn key(source: &str, config: Config) -> String {
        format!(
            "v1-{}-{}-{:?}-{source}",
            htdemucs::releases::RELEASE.revision,
            config.variant.id(),
            config.backend
        )
    }

    pub fn vocals(
        path: &Path,
        dir: &Path,
        config: Config,
        progress: &crate::progress::Progress,
    ) -> Result<PathBuf> {
        let source = sha256_file(path)?;
        let entry = dir.join(key(&source, config));
        let wav = entry.with_extension("wav");
        let digest = entry.with_extension("sha256");
        if wav.is_file()
            && let Ok(expected) = fs::read_to_string(&digest)
            && expected == sha256_file(&wav)?
        {
            progress.log(format_args!("Using cached vocals"));
            return Ok(wav);
        }
        let mix = crate::read_audio(path)?;
        if mix.rows < 3 * RATE {
            return Err(invalid("Voice input must be 3–600 seconds"));
        }
        if sha256_file(path)? != source {
            return Err(invalid("Voice input changed during decoding"));
        }
        progress.log(format_args!("Separating vocals with HTDemucs"));
        let vocal = separate(mix, config, Some("vocals"), |i, n| {
            progress.log(format_args!("Separated window {i}/{n}"))
        })?
        .remove(0);
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)?;
        // Commit the digest only after publishing a complete WAV. A missing
        // or mismatched checksum causes re-extraction on the next request.
        native::audio::write_float_wav(&wav, &vocal.audio, RATE as u32)?;
        let tmp = dir.join(format!(
            ".digest-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let sum = sha256_file(&wav)?;
        use std::io::Write;
        let mut file = fs::File::create_new(&tmp)?;
        if let Err(err) = file
            .write_all(sum.as_bytes())
            .and_then(|_| fs::rename(&tmp, &digest))
        {
            let _ = fs::remove_file(&tmp);
            return Err(err.into());
        }
        Ok(wav)
    }
    #[test]
    fn checksum_and_cache_reuse() -> Result<()> {
        // A very short source forces a cache miss to fail before loading weights.
        let dir = std::env::temp_dir().join(format!("ace-voice-cache-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let source = dir.join("source.wav");
        let pcm = Tensor::zeros(100, 2);
        native::audio::write_float_wav(&source, &pcm, RATE as u32)?;
        let config = Config {
            local_files_only: true,
            ..Default::default()
        };
        let entry = dir.join(key(&sha256_file(&source)?, config));
        let wav = entry.with_extension("wav");
        let digest = entry.with_extension("sha256");
        native::audio::write_float_wav(&wav, &pcm, RATE as u32)?;
        fs::write(&digest, sha256_file(&wav)?)?;
        let get = || vocals(&source, &dir, config, &crate::progress::Progress::default());
        assert_eq!(get()?, wav);
        fs::write(&wav, b"truncated")?;
        assert!(get().is_err());
        for file in [source, wav, digest] {
            fs::remove_file(file)?;
        }
        fs::remove_dir(dir)?;
        Ok(())
    }

    #[test]
    fn cache_identity() {
        let c = Config::default();
        let a = key("a", c);
        assert_eq!(
            a,
            key(
                "a",
                Config {
                    local_files_only: true,
                    ..c
                }
            )
        );
        assert_ne!(a, key("b", c));
        assert_ne!(
            a,
            key(
                "a",
                Config {
                    variant: Variant::Six,
                    ..c
                }
            )
        );
        assert_ne!(
            a,
            key(
                "a",
                Config {
                    backend: crate::Backend::Metal,
                    ..c
                }
            )
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_length_and_alignment() -> Result<()> {
        for n in [4800, 4801, 4811] {
            let mut audio = Tensor::zeros(n, 2);
            audio.data[2400 * 2] = 1.;
            let track = restore(resample(audio, RATE as u32, MODEL_RATE)?, n)?;
            assert_eq!(track.rows, n);
            assert_eq!(track.data.len(), 2 * n);
            assert!(track.data[4800] > 0.8);
            assert!(track.data.as_chunks::<2>().0.iter().all(|p| p[1] == 0.));
        }
        Ok(())
    }
}

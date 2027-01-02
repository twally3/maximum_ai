use native::checkpoint::Weights;
use nemotron_diarization::*;
use std::{path::Path, time::Instant};

#[test]
#[ignore = "requires cached checkpoint and Transformers audio and probability fixtures"]
fn reference_cpu() -> Result<()> {
    reference(Backend::Cpu)
}
#[test]
#[cfg(feature = "metal")]
#[ignore = "requires Metal and Transformers fixtures"]
fn reference_metal() -> Result<()> {
    reference(Backend::Metal)
}
fn reference(backend: Backend) -> Result<()> {
    let dir = Path::new("../outputs");
    let audio = read_wav(dir.join("reference.wav"))?;
    assert_eq!(audio.len(), 9760 * 160);
    let expected = Weights::open_files(dir, ["expected_probabilities.safetensors"])?;
    let model = Model::from_options(&LoadOptions {
        backend,
        local_files_only: true,
        ..Default::default()
    })?;
    eprintln!("{}", model.backend_name());
    for (key, mode, len) in [
        ("offline_short", Mode::Offline, 3000),
        ("offline_long", Mode::Offline, 9760),
        ("low_latency_long", Mode::LowLatency, 9760),
    ] {
        let target = expected.checked(key, &[len, 8])?.values();
        let t = Instant::now();
        let logits = model.logits(&audio[..len * 160], mode)?;
        assert_eq!(logits.len(), len);
        let elapsed = t.elapsed();
        let probs = logits
            .into_iter()
            .flat_map(probabilities)
            .collect::<Vec<_>>();
        // Transformers omits one stack from the probability comparison
        // because NeMo and Transformers pad the last convolution differently.
        let checked = (len - 8) * 8;
        let max_error = probs[..checked]
            .iter()
            .zip(&target)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let decisions = probs
            .iter()
            .zip(&target)
            .filter(|(p, t)| (**p > 0.5) != (**t > 0.5))
            .count();
        eprintln!("{key} {elapsed:?} max error {max_error}, changed decisions {decisions}");
        assert!(max_error <= 0.001);
        assert_eq!(decisions, 0);
    }
    Ok(())
}

#[test]
#[ignore = "requires cached diarization checkpoint"]
fn stream_boundaries() -> Result<()> {
    let model = Model::from_options(&LoadOptions {
        backend: Backend::Cpu,
        local_files_only: true,
        ..Default::default()
    })?;
    let clip = read_wav("../parakeet/tests/fixtures/welcome.wav")?;
    assert_eq!(
        model.diarize(&clip)?,
        [Segment {
            speaker: 0,
            start: 0.,
            end: 1.36
        }]
    );
    assert!(model.diarize(&[0.; 16000])?.is_empty());
    assert!(model.logits(&[0.; 159], Mode::Offline)?.is_empty());
    assert_eq!(model.logits(&[0.; 160], Mode::Offline)?.len(), 1);
    for (mode, step) in [
        (Mode::LowLatency, 72),
        (Mode::VeryLowLatency, 48),
        (Mode::UltraLowLatency, 24),
    ] {
        let mut stream = model.stream(mode);
        let n = mode.first_chunk_samples();
        assert!(stream.feed(&clip[..n - 1])?.is_empty());
        assert!(stream.feed(&[f32::NAN]).is_err());
        let mut out = stream.feed(&clip[n - 1..n])?;
        assert_eq!(out.len(), step);
        for block in clip[n..clip.len() - 1].chunks(293) {
            out.extend(stream.feed(block)?);
        }
        out.extend(stream.finish()?);
        assert_eq!(out.len(), 135);
        assert_eq!(out, model.logits(&clip[..clip.len() - 1], mode)?);
    }
    Ok(())
}

#[cfg(any(feature = "parakeet", feature = "nemotron"))]
#[test]
#[ignore = "requires cached diarization and enabled ASR checkpoints"]
fn word_attribution() -> Result<()> {
    let model = Model::from_options(&LoadOptions {
        backend: Backend::Cpu,
        local_files_only: true,
        ..Default::default()
    })?;
    let clip = read_wav("../parakeet/tests/fixtures/welcome.wav")?;
    let logits = model.logits(&clip, Mode::Offline)?;
    let check = |asr: Recognizer<'_>| -> Result<()> {
        let words = asr.transcribe(&clip, &logits, 0.5)?;
        assert_eq!(
            words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(),
            ["Welcome", "to", "the", "library."]
        );
        assert!(words.iter().all(|w| w.speaker == Some(0)));
        Ok(())
    };
    #[cfg(feature = "parakeet")]
    check(Recognizer::Parakeet(&parakeet::Parakeet::from_options(
        &parakeet::LoadOptions {
            backend: Backend::Cpu,
            local_files_only: true,
            ..Default::default()
        },
    )?))?;
    #[cfg(feature = "nemotron")]
    check(Recognizer::Nemotron {
        model: &nemotron::Model::from_options(&nemotron::LoadOptions {
            backend: Backend::Cpu,
            local_files_only: true,
            ..Default::default()
        })?,
        language: "auto",
    })?;
    Ok(())
}

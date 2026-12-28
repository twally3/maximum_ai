use parakeet::{Backend, LoadOptions, Parakeet, Result, audio};

const WELCOME: &str = "Welcome to the library.";
const IDS: [usize; 10] = [499, 292, 7880, 1901, 366, 506, 503, 2146, 4323, 7883];

fn recognizer(backend: Backend) -> Result<Parakeet> {
    let model = Parakeet::from_options(&LoadOptions {
        backend,
        local_files_only: true,
        ..Default::default()
    })?;
    assert_eq!(model.sample_rate(), 16000);
    assert_eq!(
        model.backend_name().starts_with("Metal"),
        backend == Backend::Metal
    );
    Ok(model)
}

fn check(backend: Backend) -> Result<()> {
    let model = recognizer(backend)?;
    assert!(model.transcribe(&[f32::NAN]).is_err());
    let audio = audio::read_wav("tests/fixtures/welcome.wav")?;
    let result = model.transcribe(&audio)?;
    assert_eq!(result.text, WELCOME);
    assert!(result.tokens.iter().map(|t| t.id).eq(IDS));
    assert_eq!(
        result
            .words
            .iter()
            .map(|w| (w.text.as_str(), w.start_ms, w.end_ms))
            .collect::<Vec<_>>(),
        [
            ("Welcome", 0, 480),
            ("to", 480, 640),
            ("the", 640, 720),
            ("library.", 720, 1360),
        ]
    );
    for n in [16000, 64, 0, 16000] {
        let result = model.transcribe(&vec![0.; n])?;
        assert!(result.text.is_empty() && result.tokens.is_empty() && result.words.is_empty());
    }
    Ok(())
}

fn check_long_recording(backend: Backend) -> Result<()> {
    let model = recognizer(backend)?;
    let clip = audio::read_wav("tests/fixtures/welcome.wav")?;
    // Two windows exercise predictor reset. Three also expose cumulative
    // timestamp drift from rounding each window up to whole encoder frames.
    for (copies, last_ms) in [(300, 407_945), (610, 829_551)] {
        let audio = clip.repeat(copies);
        let result = model.transcribe(&audio)?;
        assert_eq!(result.words.len(), 4 * copies);
        assert!(result.tokens.iter().map(|t| t.id).eq(IDS.repeat(copies)));
        assert_eq!(result.text, vec![WELCOME; copies].join(" "));
        assert!(
            result
                .words
                .windows(2)
                .all(|w| w[0].start_ms <= w[1].start_ms)
        );
        assert_eq!(result.words.last().unwrap().end_ms, last_ms);
        assert!(last_ms as usize <= audio.len() * 1000 / model.sample_rate());

        if copies == 610 {
            // The third window begins at the second quiet cut in this fixture.
            // Compare every word, so clipping just the final timestamp cannot pass.
            const THIRD_START: usize = 11_663_858;
            let tail = model.transcribe(&audio[THIRD_START..])?;
            assert_eq!(tail.words.len(), 296);
            let offset_ms =
                ((THIRD_START * 1000 + model.sample_rate() / 2) / model.sample_rate()) as u32;
            let actual = &result.words[result.words.len() - tail.words.len()..];
            for (word, local) in actual.iter().zip(&tail.words) {
                assert_eq!(word.text, local.text);
                assert_eq!(word.start_ms, offset_ms + local.start_ms);
                assert_eq!(word.end_ms, offset_ms + local.end_ms);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the cached Parakeet TDT v3 GGUF"]
fn cpu_transcription() -> Result<()> {
    check(Backend::Cpu)
}

#[test]
#[ignore = "requires the cached Parakeet TDT v3 GGUF and a release build"]
fn cpu_long_recording() -> Result<()> {
    check_long_recording(Backend::Cpu)
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires the cached Parakeet TDT v3 GGUF and Metal"]
fn metal_transcription() -> Result<()> {
    check(Backend::Metal)
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires the cached Parakeet TDT v3 GGUF and Metal"]
fn metal_long_recording() -> Result<()> {
    check_long_recording(Backend::Metal)
}

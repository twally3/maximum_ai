//! Run with --release -- --ignored --test-threads=1 after caching the pinned GGUF.
use nemotron::{Backend, LoadOptions, Model, Result, Transcript, audio};

const CLIP: &str = "../parakeet/tests/fixtures/welcome.wav";
const IDS: [usize; 15] = [
    537, 436, 1284, 271, 12945, 46, 150, 2, 262, 140, 288, 1752, 4, 2, 2947,
];

fn recognizer(backend: Backend) -> Result<Model> {
    let model = Model::from_options(&LoadOptions {
        backend,
        local_files_only: true,
        ..Default::default()
    })?;
    assert_eq!(model.backend(), backend);
    assert!(model.languages().contains(&"en-US"));
    Ok(model)
}

fn check_words(result: &Transcript, copies: usize) {
    // Check the spoken content independently of sentence boundaries.
    let words = result
        .words
        .iter()
        .map(|w| w.text.trim_end_matches(['.', ',']).to_lowercase())
        .collect::<Vec<_>>();
    assert_eq!(words, ["welcome", "to", "the", "library"].repeat(copies));
    assert_eq!(
        result.text,
        result
            .words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    );
    assert!(result.words.windows(2).all(|w| w[0].start <= w[1].start));
    for (i, word) in result.words.iter().enumerate() {
        let start = (i / 4) as f64 * 1.36;
        assert!((start..=start + 1.6).contains(&word.start), "{i}: {word:?}");
        assert!(word.start < word.end && word.end <= 1.36 * copies as f64);
    }
}

fn check(backend: Backend) -> Result<()> {
    let model = recognizer(backend)?;
    let clip = audio::read_wav(CLIP)?;
    assert_eq!(clip.len(), 21760);
    let result = model.transcribe(&clip, "auto")?;
    assert_eq!(
        model.transcribe_with_context(&clip, "auto", Some(13))?,
        result
    );
    check_words(&result, 1);
    assert_eq!(result.text, "Welcome to the library.");
    assert_eq!(result.tokens, IDS);
    assert_eq!(result.languages, ["en-US"]);
    let times = |r: &Transcript| {
        r.words
            .iter()
            .map(|w| {
                (
                    (w.start * 1000.).round() as usize,
                    (w.end * 1000.).round() as usize,
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        times(&result),
        [(640, 800), (880, 960), (1040, 1120), (1280, 1360)]
    );

    // At 160 ms of leading silence the last chunk is full and "ry" needs
    // another encoder frame. At 80 ms the partial chunk already has it.
    for delay_ms in [80, 160] {
        let mut delayed = vec![0.; delay_ms * 16];
        delayed.extend_from_slice(&clip);
        let shifted = model.transcribe(&delayed, "auto")?;
        assert_eq!(shifted.text, result.text);
        assert_eq!(shifted.languages, result.languages);
        assert_eq!(times(&shifted).last().unwrap().1, 1360 + delay_ms);
    }

    assert!(model.stream("auto", Some(2)).is_err());
    assert!(model.transcribe(&[f32::NAN], "auto").is_err());
    for right in [0, 1, 3, 6, 13] {
        let mut s = model.stream("auto", Some(right))?;
        assert!(s.feed(&[f32::INFINITY]).is_err());
        let mut partial = Transcript::default();
        for block in clip.chunks(257) {
            let next = s.feed(block)?;
            assert!(next.tokens.starts_with(&partial.tokens));
            partial = next;
        }
        assert!(!partial.text.is_empty());
        let final_result = s.finish()?;
        check_words(&final_result, 1);
        assert!(final_result.tokens.starts_with(&partial.tokens));
        assert_eq!(final_result, s.finish()?);
        assert!(s.feed(&[]).is_err());
        assert_eq!(s.finish_text()?, "");

        // Simulate microphone-sized feeds. Empty updates and the final flush
        // must concatenate to exactly the same text as the snapshot API.
        let mut live = model.stream("auto", Some(right))?;
        assert!(live.feed_text(&[f32::NAN]).is_err());
        let mut text = String::new();
        for block in clip.chunks(256) {
            text.push_str(live.feed_text(block)?);
        }
        assert_eq!(text, partial.text);
        assert_eq!(live.feed_text(&[])?, "");
        text.push_str(live.finish_text()?);
        assert_eq!(text, final_result.text);
        assert_eq!(live.finish_text()?, "");
        assert!(live.feed_text(&[]).is_err());
        assert_eq!(live.finish()?, final_result);
        if right == 1 {
            assert_eq!(final_result.tokens, IDS[..12]);
            assert_eq!(
                times(&final_result),
                [(480, 720), (800, 880), (960, 1040), (1120, 1360)]
            );
            let mut whole = model.stream("auto", None)?;
            whole.feed(&clip)?;
            assert_eq!(whole.finish()?, final_result);
        }
    }
    // Exercise cache rollover and a non-hop-aligned tail with interleaved streams.
    let mut samples = clip.repeat(6);
    samples.extend([0.; 79]);
    let mut a = model.stream("en-US", None)?;
    let mut b = model.stream("en-US", Some(1))?;
    let mut text = String::new();
    for (i, block) in samples.chunks(1600).enumerate() {
        text.push_str(a.feed_text(block)?);
        if i == 1 {
            b.feed(&samples)?;
        }
    }
    text.push_str(a.finish_text()?);
    let result = a.finish()?;
    assert_eq!(text, result.text);
    assert_eq!(result, b.finish()?);
    check_words(&result, 6);
    for n in [0, 64, 160, 3840, 16000] {
        let silence = vec![0.; n];
        assert_eq!(model.transcribe(&silence, "auto")?, Transcript::default());
        let mut stream = model.stream("auto", None)?;
        stream.feed(&silence)?;
        assert_eq!(stream.finish()?, Transcript::default());
    }
    Ok(())
}

fn long_file(backend: Backend) -> Result<()> {
    let model = recognizer(backend)?;
    let audio = audio::read_wav(CLIP)?.repeat(300);
    let result = model.transcribe(&audio, "auto")?;
    check_words(&result, 300);
    assert_eq!(result.words[0].start, 0.48);
    assert!(result.tokens.ends_with(&IDS));
    assert!(result.text.ends_with("Welcome to the library."));
    assert!(result.words.last().unwrap().end > 407.5);
    // The longest context changes the first word and many later intervals.
    // Match an explicit context-13 stream before it reaches the next chunk.
    let mut explicit = model.stream("auto", Some(13))?;
    let prefix = explicit.feed(&audio[..16000 * 3])?;
    let automatic = model.transcribe_with_context(&audio, "auto", Some(13))?;
    check_words(&automatic, 300);
    assert_eq!(automatic.words[0].start, 0.16);
    assert_eq!(automatic.words[..4], prefix.words[..4]);
    Ok(())
}

#[test]
#[ignore = "requires cached Nemotron weights"]
fn cpu_transcription() -> Result<()> {
    check(Backend::Cpu)
}

#[test]
#[ignore = "requires cached Nemotron weights"]
fn streaming_cli_emits_one_preview_including_the_final_flush() -> Result<()> {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_nemotron"))
        .args([CLIP, "--stream", "--backend", "cpu", "--local-files-only"])
        .output()?;
    let stderr = String::from_utf8(output.stderr)?;
    assert!(output.status.success(), "{stderr}");
    let text = String::from_utf8(output.stdout)?;
    assert_eq!(text, "Welcome to the library\n");
    assert!(!stderr.contains('\r'));
    assert_eq!(stderr.matches("Welcome").count(), 1);
    assert!(
        stderr.lines().any(|line| line == text.trim_end()),
        "{stderr}"
    );
    Ok(())
}

#[test]
#[ignore = "requires cached Nemotron weights"]
fn cpu_long_file() -> Result<()> {
    long_file(Backend::Cpu)
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires cached Nemotron weights and Metal"]
fn metal_transcription() -> Result<()> {
    check(Backend::Metal)
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires cached Nemotron weights and Metal"]
fn metal_long_file() -> Result<()> {
    long_file(Backend::Metal)
}

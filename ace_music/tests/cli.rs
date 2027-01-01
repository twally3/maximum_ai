use std::process::Command;

#[test]
fn help_is_available_without_checkpoints() {
    let out = Command::new(env!("CARGO_BIN_EXE_ace_music"))
        .arg("--help")
        .output()
        .unwrap();
    assert!(out.status.success());
    let help = String::from_utf8(out.stdout).unwrap();
    assert!(help.contains("ACE Music") && help.contains("https://acemusic.ai"));
    for flag in ["--no-abc", "--windowed", "--fixed-window", "--whole-song"] {
        assert!(help.contains(flag));
    }
}

#[cfg(feature = "metal")]
#[test]
fn invalid_requests_fail_before_inference() {
    for (flag, value, error) in [
        ("--duration", "NaN", "Duration"),
        ("--output", "song.mp3", ".wav"),
        ("--revision", "main", "pinned"),
        ("--loop-depth", "0", "loop depth"),
        ("--steps", "0", "steps"),
        ("--music-top-k", "0", "sampling"),
        ("--voice", "", "No such file"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_ace_music"))
            .args(["generate", "Clouds", "--local-files-only", flag, value])
            .output()
            .unwrap();
        assert!(!out.status.success());
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(err.contains(error), "{flag} returned {err}");
    }
}

#[cfg(feature = "metal")]
#[test]
fn validate_import_and_drafting_before_model_access() {
    for (args, expected) in [
        (&["encode", "--audio", "file.wav"][..], "--save"),
        (
            &["filter", "--audio", "file.wav", "--hissyfilter", "1.1"],
            "strength",
        ),
        (&["tokenize"], "--latent"),
        (
            &["plan", "Clouds", "--voice-lyrics", "words.txt"],
            "--voice-mix",
        ),
        (
            &[
                "plan",
                "Clouds",
                "--voice-mix",
                "mix.wav",
                "--voice-auto",
                "solo.wav",
            ],
            "one voice",
        ),
        (
            &[
                "plan",
                "Clouds",
                "--voice-mix",
                "mix.wav",
                "--stem-model",
                "invalid",
            ],
            if cfg!(feature = "stems") {
                "htdemucs"
            } else {
                "stems feature"
            },
        ),
        (&["plan", "Clouds", "--draft-text", "9"], "Draft lengths"),
        (
            &["generate", "Clouds", "--style-start", "0"],
            "Reference start",
        ),
        (
            &["generate", "Clouds", "--out", "run", "--save", "run"],
            "--out sets",
        ),
        (
            &[
                "plan",
                "Clouds",
                "--voice-auto",
                "a.wav",
                "--voice-auto",
                "b.wav",
            ],
            "one voice",
        ),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_ace_music"))
            .args(args)
            .arg("--local-files-only")
            .output()
            .unwrap();
        assert!(!out.status.success());
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(err.contains(expected), "{args:?}: {err}");
    }
}

#[test]
fn inspect_session_and_export_scores_offline() -> native::Result<()> {
    use std::fs;
    let root = std::env::temp_dir().join(format!(
        "ace-local-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    fs::create_dir(&root)?;
    let dir = root.join("first");
    fs::create_dir(&dir)?;
    fs::write(dir.join("tokens.json"), "[1,2,3,4]")?;
    fs::write(dir.join("caption.txt"), "Quiet flute")?;
    fs::write(dir.join("score.abc"), "X:1\nM:4/4\nL:1/4\nK:C\nC2z2|")?;
    for (cmd, path) in [("list", &root), ("show", &dir)] {
        let out = Command::new(env!("CARGO_BIN_EXE_ace_music"))
            .arg(cmd)
            .arg(path)
            .output()?;
        assert!(out.status.success());
        assert!(String::from_utf8(out.stdout)?.contains("Quiet flute"));
    }
    let midi = Command::new(env!("CARGO_BIN_EXE_ace_music"))
        .arg("export-score")
        .arg(&dir)
        .args(["--format", "midi", "-o", "-"])
        .output()?;
    assert!(midi.status.success() && midi.stdout.starts_with(b"MThd"));
    let dest = root.join("out.musicxml");
    let xml = Command::new(env!("CARGO_BIN_EXE_ace_music"))
        .arg("export-score")
        .arg(&dir)
        .arg("-o")
        .arg(&dest)
        .output()?;
    assert!(xml.status.success() && fs::read_to_string(dest)?.contains("<duration>960</duration>"));
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn lists_flash_prompts_without_loading_models() {
    let out = Command::new(env!("CARGO_BIN_EXE_ace_music"))
        .arg("examples")
        .output()
        .unwrap();
    assert!(out.status.success());
    let lines = String::from_utf8(out.stdout).unwrap();
    assert_eq!(lines.lines().count(), 200);
    assert!(lines.starts_with("001\t"));
}

#[cfg(feature = "metal")]
#[test]
fn rejects_invalid_queue_controls() {
    for args in [["--count", "0"], ["--concurrency", "5"]] {
        let out = Command::new(env!("CARGO_BIN_EXE_ace_music"))
            .args(["generate", "Piano", "--local-files-only", "--count", "2"])
            .args(args)
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("concurrency"));
    }
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires cached ACE models and Metal"]
fn generation_defaults_and_overrides() {
    // 11 seconds crosses the first adaptive window at 10.24 seconds.
    let generate = |flags: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_ace_music"))
            .args([
                "generate",
                "Soft piano",
                "--local-files-only",
                "--duration",
                "11",
                "--no-end",
                "--seed",
                "42",
                "-o",
                "-",
            ])
            .args(flags)
            .output()
            .unwrap();
        let log = String::from_utf8(out.stderr).unwrap();
        assert!(
            out.status.success() && out.stdout.starts_with(b"RIFF"),
            "{log}"
        );
        log
    };
    let default = generate(&[]);
    for line in [
        "Loading BF16",
        "Loading DSpark",
        "ABC score",
        "Diffusion step 32/32",
    ] {
        assert!(default.contains(line), "{default}");
    }
    assert_eq!(default.matches("Rendering window").count(), 1);
    let previous = generate(&[
        "--bits",
        "4",
        "--no-abc",
        "--draft-text",
        "0",
        "--draft-music",
        "0",
        "--steps",
        "16",
        "--sampler",
        "midpoint",
        "--windowed",
    ]);
    assert!(previous.contains("Loading Q4") && previous.contains("Diffusion step 16/16"));
    assert!(!previous.contains("DSpark") && !previous.contains("ABC score"));
    assert_eq!(previous.matches("Rendering window").count(), 2);
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires cached ACE models and Metal"]
fn progress_keeps_audio_stdout_clean() {
    let generate = |extra: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_ace_music"))
            .args([
                "generate",
                "Soft piano",
                "--local-files-only",
                "--duration",
                "1",
                "--no-end",
                "--seed",
                "42",
                "--steps",
                "2",
                "--staged",
                "-o",
                "-",
            ])
            .args(extra)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        output
    };
    let normal = generate(&[]);
    assert!(normal.stdout.starts_with(b"RIFF"));
    let log = String::from_utf8(normal.stderr).unwrap();
    assert!(log.contains("Music complete • 25/25 tokens"));
    assert!(log.contains("Diffusion step 2/2"));
    assert!(log.contains("Decoding audio chunk 1/1"));
    let quiet = generate(&["--quiet"]);
    assert!(quiet.stderr.is_empty());
    assert_eq!(normal.stdout, quiet.stdout);
}

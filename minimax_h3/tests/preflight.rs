//! Run the CLI in an isolated workspace so even a regression cannot start inference.
#![cfg(any(h3_metal, h3_cuda))]

#[path = "../../native/src/test_dir.rs"]
mod test_dir;
use minimax_h3::releases::H3;
use std::{fs, path::Path, process::Command};

#[test]
#[ignore = "requires a GPU and the cached H3 tokenizer"]
fn invalid_inputs_fail_before_resolving_shards() -> native::Result<()> {
    let tmp = test_dir::TestDir::new();
    fs::create_dir(tmp.0.join("checkpoints"))?;
    fs::write(tmp.0.join("Cargo.toml"), "")?;
    fs::write(tmp.0.join("checkpoints/Cargo.toml"), "")?;
    let check = |args: &[&str], expected: &str| -> native::Result<()> {
        let output = Command::new(env!("CARGO_BIN_EXE_minimax_h3"))
            .current_dir(&tmp.0)
            .args(args)
            .args(["--local-files-only", "--model", "models/test"])
            .output()?;
        let error = String::from_utf8(output.stderr)?;
        assert!(
            !output.status.success() && error.contains(expected),
            "{error}"
        );
        Ok(())
    };
    #[cfg(h3_cuda)]
    {
        let existing = tmp.0.join("clip-seed-7.avi");
        fs::write(&existing, "existing output")?;
        check(
            &[
                "t2va",
                "--prompt",
                "pan",
                "--also-seed",
                "7",
                "--output",
                "clip.avi",
            ],
            "Output already exists: clip-seed-7.avi",
        )?;
        assert_eq!(fs::read(existing)?, b"existing output");
        assert!(!tmp.0.join("clip.avi").exists());
    }
    fs::write(tmp.0.join("bad.png"), "invalid image")?;
    check(
        &["fl2va", "--first", "bad.png", "--prompt", "pan"],
        "Cannot decode",
    )?;

    let cache = checkpoints::Cache::workspace(true)?;
    let files = cache.pinned_files(&H3, Path::new(H3.id))?;
    fs::create_dir_all(tmp.0.join("models/test/processor"))?;
    let preview = |limit: &str, success: bool| -> native::Result<String> {
        let output = Command::new(env!("CARGO_BIN_EXE_minimax_h3"))
            .current_dir(&tmp.0)
            .args([
                "t2va",
                "--dry-run",
                "--model",
                "models/test",
                "--prompt",
                "pan",
                "--width",
                "1344",
                "--height",
                "768",
                "--frames",
                "344",
                "--max-tokens",
                limit,
                "--output",
                "preview/test.mp4",
            ])
            .output()?;
        assert_eq!(
            output.status.success(),
            success,
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!tmp.0.join("preview").exists());
        Ok(String::from_utf8(output.stdout)?)
    };
    assert!(preview("131072", true)?.contains("tokenizer not cached"));
    fs::copy(
        files.file("processor/tokenizer.json")?,
        tmp.0.join("models/test/processor/tokenizer.json"),
    )?;
    let report = preview("131072", true)?;
    assert!(report.contains("345 frames") && report.contains("102816 video + 1150 audio"));
    assert!(report.contains("Within token budget") && report.contains("manual"));
    assert!(preview("65536", false)?.contains("Over budget by"));
    assert!(!tmp.0.join("models/test/transformer").exists());
    check(
        &["t2va", "--prompt", &" pan".repeat(17000)],
        "16384 conditioning tokens",
    )?;
    check(
        &[
            "t2va",
            "--width",
            "1344",
            "--height",
            "768",
            "--frames",
            "209",
            "--max-tokens",
            "65536",
            "--prompt",
            &" pan".repeat(2400),
        ],
        "65536-token memory budget",
    )?;
    check(
        &[
            "t2va",
            "--width",
            "1344",
            "--height",
            "768",
            "--frames",
            "345",
            "--prompt",
            "pan",
            "--max-tokens",
            "131072",
        ],
        "Missing local checkpoint file",
    )?;
    check(
        &[
            "t2va",
            "--prompt",
            &" pan".repeat(100),
            "--max-tokens",
            "5800",
        ],
        "5800-token memory budget",
    )?;
    // A valid prompt should reach checkpoint resolution.
    check(
        &["t2va", "--prompt", "pan"],
        "Missing local checkpoint file",
    )
}

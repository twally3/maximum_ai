//! Run the CLI in an isolated workspace so even a regression cannot start inference.
#![cfg(h3_metal)]

#[path = "../../native/src/test_dir.rs"]
mod test_dir;
use minimax_h3::releases::H3;
use std::{fs, path::Path, process::Command};

#[test]
#[ignore = "requires Metal and the cached H3 tokenizer"]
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
    fs::write(tmp.0.join("bad.png"), "invalid image")?;
    check(
        &["fl2va", "--first", "bad.png", "--prompt", "pan"],
        "Cannot decode",
    )?;

    let cache = checkpoints::Cache::workspace(true)?;
    let files = cache.pinned_files(&H3, Path::new(H3.id))?;
    fs::create_dir_all(tmp.0.join("models/test/processor"))?;
    fs::copy(
        files.file("processor/tokenizer.json")?,
        tmp.0.join("models/test/processor/tokenizer.json"),
    )?;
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

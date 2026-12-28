use std::process::Command;

fn fails(args: &[&str], expected: &str) {
    let out = Command::new(env!("CARGO_BIN_EXE_qwen3_tts"))
        .args(args)
        .arg("--local-files-only")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let message = String::from_utf8_lossy(&out.stderr);
    assert!(message.contains(expected), "{message}");
}

#[test]
fn invalid_requests_fail_before_loading_weights() {
    fails(
        &["clone", "--play", "--text", "Hi", "--reference", "unused"],
        "--reference-text",
    );
    fails(&["clone", "--play", "--output", "unused"], "--play");
    fails(
        &["custom-voice", "--text", "Hi", "--output", "unused"],
        "--speaker",
    );
    fails(
        &["voice-design", "--text", "Hi", "--output", "unused"],
        "--instruction",
    );
    fails(&["decode", "--speaker", "Bob"], "Unexpected option");
    fails(
        &["encode", "--input", "unused", "--output", "."],
        "fresh output",
    );
    fails(
        &["encode", "--input", "unused", "--input", "unused"],
        "Duplicate",
    );
    fails(
        &[
            "encode",
            "--input",
            "unused",
            "--backend",
            "other",
            "--output",
            "unused",
        ],
        "auto, cpu or metal",
    );
}

#[cfg(not(feature = "metal"))]
#[test]
fn cpu_only_model_rejects_metal_even_when_shared_crate_enables_it() {
    fails(
        &[
            "custom-voice",
            "--text",
            "Hello",
            "--speaker",
            "Ryan",
            "--backend",
            "metal",
            "--output",
            "unused",
        ],
        "'metal' feature",
    );
}

#[test]
fn offline_load_does_not_fetch_an_uncached_revision() {
    fails(
        &[
            "custom-voice",
            "--text",
            "Hello",
            "--speaker",
            "Ryan",
            "--revision",
            "no-such-release-test",
            "--output",
            "unused",
        ],
        "No cached checkpoint",
    );
}

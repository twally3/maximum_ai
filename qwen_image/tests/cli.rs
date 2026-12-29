//! Preflight failures must not resolve a checkpoint or start generation.
use std::process::Command;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_qwen_image"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn help_and_invalid_requests_do_not_need_a_device_or_checkpoint() {
    let usage = run(&["--help"]);
    assert!(usage.status.success());
    assert!(String::from_utf8_lossy(&usage.stdout).contains("--local-files-only"));
    assert!(String::from_utf8_lossy(&usage.stdout).contains("--sdpa"));
    assert!(String::from_utf8_lossy(&usage.stdout).contains("--variations"));
    assert!(String::from_utf8_lossy(&usage.stdout).contains("--batch-size"));
    for (args, expected) in [
        (
            &["--prompt", "test", "--backend", "cpu"][..],
            "CPU inference is unavailable",
        ),
        (
            &["--session", "--prompt", "test"],
            "Pass job options in JSON",
        ),
        (&["--prompt", "test", "--size", "32x33"], "multiples of 32"),
        (
            &["--prompt", "test", "--variations", "0"],
            "positive variation",
        ),
        (&["--prompt", "test", "--batch-size", "0"], "positive batch"),
        (
            &["--variations", "--local-files-only"],
            "Missing value for --variations",
        ),
        (
            &["--image", "--batch-size", "2"],
            "Missing value for --image",
        ),
        (
            &["--prompt", "test", "--variations", "6", "--batch-size", "6"],
            "exceeds the maximum",
        ),
        (
            &["--prompt", "test", "--resolution", "255"],
            "reference resolution",
        ),
        (&["--session", "--weights", "bad"], "Expected bf16"),
        (
            &["--session", "--sdpa", "bad"],
            "Expected mpsgraph or metal",
        ),
        (
            &["--sdpa", "--local-files-only"],
            "Missing value for --sdpa",
        ),
        (
            &["--prompt", "--sdpa", "metal"],
            "Missing value for --prompt",
        ),
        (
            &["--prompt", "test", "--image", "--local-files-only"],
            "Missing value for --image",
        ),
        (&["--model", "--session"], "Missing value for --model"),
        (
            &["--prompt", "--size", "256x256"],
            "Missing value for --prompt",
        ),
        (&["--output", "-h"], "Missing value for --output"),
    ] {
        let output = run(args);
        assert_eq!(output.status.code(), Some(2));
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(err.contains(expected), "{err}");
        assert!(!err.contains("Resolving and verifying"));
    }
}

#[cfg(not(qwen_metal))]
#[test]
fn feature_disabled_inference_stops_before_cache_resolution() {
    for backend in ["auto", "metal"] {
        let output = run(&["--session", "--backend", backend, "--local-files-only"]);
        assert_eq!(output.status.code(), Some(2));
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(err.contains("feature"), "{err}");
        assert!(!err.contains("Resolving and verifying"));
    }
}

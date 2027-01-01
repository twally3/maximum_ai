use std::process::{Command, Output};

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_moss_sfx"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn offline_help_lists_generation_controls() {
    let output = cli(&["--help"]);
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    for option in [
        "generate",
        "download",
        "--bits",
        "--negative-prompt",
        "--duration",
        "--sigma-shift",
        "--seed",
        "--window",
        "--also",
        "--steps",
        "--guidance",
        "--no-duration-suffix",
        "--backend",
        "--local-files-only",
        "--quiet",
        "--output",
    ] {
        assert!(text.contains(option), "{option}");
    }
}

#[test]
fn invalid_requests_fail_before_model_lookup() {
    for (option, value, message) in [
        ("--bits", "4", "8 or 16"),
        ("--duration", "nan", "Duration"),
        ("--duration", "30.2", "Duration"),
        ("--window", "5", "Duration"),
        ("--steps", "0", "positive steps"),
        ("--sigma-shift", "0", "sigma shift"),
        ("--guidance", "inf", "guidance"),
        ("--also", " ", "description"),
        ("--output", "x.mp3", ".wav"),
        ("--unknown", "1", "Unknown option"),
    ] {
        let output = cli(&[
            "generate",
            "Thunder",
            "--local-files-only",
            "--quiet",
            option,
            value,
        ]);
        let err = String::from_utf8(output.stderr).unwrap();
        assert!(
            !output.status.success() && err.contains(message),
            "{option} {value} returned {err}"
        );
    }
}

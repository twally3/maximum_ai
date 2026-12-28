use std::process::Command;

#[test]
fn help_and_invalid_flags_do_not_need_a_checkpoint() {
    let cli = || Command::new(env!("CARGO_BIN_EXE_parakeet"));
    let help = cli().arg("--help").output().unwrap();
    assert!(help.status.success());
    let text = String::from_utf8(help.stdout).unwrap();
    for flag in [
        "--local-files-only",
        "--backend",
        "--revision",
        "--model",
        "--word-times",
    ] {
        assert!(text.contains(flag));
    }
    for (flag, value, message) in [
        ("--gpu", "1", "must be -1"),
        ("--backend", "cuda", "auto, cpu or metal"),
        ("--runs", "0", "must be positive"),
        ("--revision", "--local-files-only", "needs a value"),
    ] {
        let result = cli().args(["missing.wav", flag, value]).output().unwrap();
        assert_eq!(result.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&result.stderr).contains(message));
    }
}

#[test]
fn gguf_suffix_on_hub_id_reaches_the_offline_resolver() {
    let result = Command::new(env!("CARGO_BIN_EXE_parakeet"))
        .args([
            "tests/fixtures/welcome.wav",
            "--model",
            "acme/my-model.gguf",
            "--local-files-only",
            "--gguf",
            "alternate.gguf",
        ])
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(2));
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(
        error.contains("No cached checkpoint for acme/my-model.gguf"),
        "{error}"
    );
}

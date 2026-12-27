use std::process::Command;

const COVER_FLAGS: [&str; 4] = [
    "--cover-audio",
    "--sheetsage-model",
    "--sheetsage-revision",
    "--mert-model",
];

#[test]
fn help_matches_compiled_features() {
    let output = Command::new(env!("CARGO_BIN_EXE_yue2"))
        .arg("--help")
        .output()
        .unwrap();
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).unwrap();
    assert!(help.contains("--abc-file"));
    for flag in COVER_FLAGS {
        assert_eq!(help.contains(flag), cfg!(feature = "covers"), "{flag}");
    }
}

#[cfg(not(feature = "covers"))]
#[test]
fn disabled_cover_options_report_the_required_feature() {
    for flag in COVER_FLAGS {
        let output = Command::new(env!("CARGO_BIN_EXE_yue2"))
            .args([flag, "unused"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        let error = String::from_utf8(output.stderr).unwrap();
        assert!(
            error.contains(flag) && error.contains("'covers'"),
            "{error}"
        );
    }
}

#[test]
fn rejects_invalid_runtime_options_before_loading_weights() {
    for (args, expected) in [
        (&["--backend", "gpu"][..], "auto, cpu or metal"),
        (&["--ar", "other"], "auto, cpu or metal"),
        (&["--nar", "other"], "auto or eager"),
        (&["--backend", "cpu", "--ar", "metal"], "conflicts"),
        (&["--attention", "tiled", "--backend", "cpu"], "conflicts"),
        (&["--cpu-cache-mib", "-1"], "--cpu-cache-mib"),
        (&["--gpu-cache-mib", "18446744073709551615"], "too large"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_yue2"))
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(error.contains(expected), "{error}");
    }
}

#[cfg(not(feature = "metal"))]
#[test]
fn cpu_build_rejects_metal_requests() {
    for args in [
        ["--backend", "metal"],
        ["--ar", "metal"],
        ["--attention", "tiled"],
        ["--gpu-cache-mib", "1"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_yue2"))
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains("'metal' feature"));
    }
}

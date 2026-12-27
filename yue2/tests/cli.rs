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

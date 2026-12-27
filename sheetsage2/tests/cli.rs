use std::process::Command;

#[test]
fn validates_compute_settings_before_loading_audio() {
    for (backend, attention, expected) in [
        ("cpu", "auto", "Missing audio file"),
        ("cpu", "tiled", "conflicts"),
        ("auto", "invalid", "attention"),
        ("invalid", "cpu", "auto, cpu or metal"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_sheetsage2"))
            .args([
                "missing.wav",
                "--backend",
                backend,
                "--attention",
                attention,
            ])
            .output()
            .unwrap();
        assert!(!output.status.success());
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(error.contains(expected), "{error}");
    }
}

#[cfg(not(feature = "metal"))]
#[test]
fn cpu_build_rejects_metal_even_when_native_has_metal() {
    let output = Command::new(env!("CARGO_BIN_EXE_sheetsage2"))
        .args(["--backend", "metal"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("'metal' feature"));
}

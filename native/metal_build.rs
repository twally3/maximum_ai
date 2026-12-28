//! Shared by the macOS build scripts. Each crate owns its archive and shader library.
use std::{env, fs, path::Path, process::Command};

#[allow(dead_code)]
pub fn compile(name: &str, shader: &str, sources: &[&str]) {
    let out = env::var_os("OUT_DIR").unwrap();
    let out = Path::new(&out);
    println!("cargo:rerun-if-changed={shader}");
    let source = fs::read_to_string(shader).unwrap();
    fs::write(
        out.join("shader.inc"),
        format!("static const char *shader_source = {source:?};\n"),
    )
    .unwrap();

    compile_archive(name, sources, "11.0");
}

pub fn compile_archive(name: &str, sources: &[&str], minimum: &str) {
    let arch = match env::var("CARGO_CFG_TARGET_ARCH").unwrap().as_str() {
        "aarch64" => "arm64",
        "x86_64" => "x86_64",
        other => panic!("Unsupported Metal target architecture {other}"),
    };
    let out = env::var_os("OUT_DIR").unwrap();
    let out = Path::new(&out);
    let include = Path::new(env!("CARGO_MANIFEST_DIR")).join("../native/src");
    println!(
        "cargo:rerun-if-changed={}",
        include.join("metal.h").display()
    );
    let deployment = format!("-mmacosx-version-min={minimum}");
    // Create a fresh archive so removed sources cannot survive incremental builds.
    let mut archive = Command::new("/usr/bin/libtool");
    archive
        .args(["-static", "-o"])
        .arg(out.join(format!("lib{name}.a")));
    for path in sources {
        println!("cargo:rerun-if-changed={path}");
        let object = out
            .join(Path::new(path).file_name().unwrap())
            .with_extension("o");
        assert!(
            Command::new("/usr/bin/clang")
                .args(["-arch", arch, &deployment, "-O3", "-fobjc-arc", "-I"])
                .arg(&include)
                .arg("-I")
                .arg(out)
                .arg("-c")
                .arg(path)
                .arg("-o")
                .arg(&object)
                .status()
                .unwrap()
                .success(),
            "Failed to compile {path}"
        );
        archive.arg(object);
    }
    assert!(
        archive.status().unwrap().success(),
        "Failed to archive {name}"
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static={name}");
    println!("cargo:rustc-link-arg={deployment}");
}

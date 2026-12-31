#[path = "../native/metal_build.rs"]
mod metal_build;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(h3_metal)");
    println!("cargo:rustc-check-cfg=cfg(h3_cuda)");
    if cfg!(feature = "cuda") && std::env::var("CARGO_CFG_TARGET_OS").unwrap() == "linux" {
        cuda();
        return;
    }
    if !cfg!(feature = "metal") || std::env::var("TARGET").unwrap() != "aarch64-apple-darwin" {
        return;
    }
    println!("cargo:rustc-cfg=h3_metal");
    metal_build::compile_archive("minimax_h3", &["src/apple.m", "src/dit/memory.m"], "15.0");
    for framework in [
        "Foundation",
        "Metal",
        "MetalPerformanceShaders",
        "MetalPerformanceShadersGraph",
        "AVFoundation",
        "CoreVideo",
        "CoreMedia",
        "AudioToolbox",
        "ImageIO",
        "CoreGraphics",
        "CoreFoundation",
    ] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
    println!("cargo:rustc-link-lib=objc");
}

fn cuda() {
    use std::{env, path::PathBuf, process::Command};
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=H3_CUDA_ARCH");
    for source in ["backend.cu", "attention.cuh", "kernels.cuh"] {
        println!("cargo:rerun-if-changed=src/cuda/{source}");
    }
    let home = env::var_os("CUDA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            env::split_paths(&env::var_os("PATH").unwrap_or_default())
                .map(|dir| dir.join("nvcc"))
                .find(|p| p.is_file())
                .and_then(|p| p.canonicalize().ok())
                .and_then(|p| p.parent()?.parent().map(PathBuf::from))
                .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"))
        });
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    // sm_80 includes forward-compatible PTX. Allow tuning without probing a GPU at build time.
    let arch = env::var("H3_CUDA_ARCH").unwrap_or_else(|_| "sm_80".into());
    let status = Command::new(home.join("bin/nvcc"))
        .args(["-lib", "-O3", "-std=c++17", "-Xcompiler=-fPIC"])
        .arg(format!("-arch={arch}"))
        .args(["src/cuda/backend.cu", "-o"])
        .arg(out.join("libh3_cuda.a"))
        .status()
        .expect("CUDA needs nvcc in PATH or $CUDA_HOME/bin");
    assert!(status.success(), "failed to compile H3 CUDA kernels");
    println!("cargo:rustc-cfg=h3_cuda");
    println!("cargo:rustc-link-search=native={}", out.display());
    let lib = home.join("lib64");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    for lib in ["static=h3_cuda", "cublas", "nvjpeg", "cudart", "stdc++"] {
        println!("cargo:rustc-link-lib={lib}");
    }
}

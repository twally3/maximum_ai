#[path = "../native/metal_build.rs"]
mod metal_build;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(h3_metal)");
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

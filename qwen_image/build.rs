#[path = "../native/metal_build.rs"]
mod metal_build;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(qwen_metal)");
    if !cfg!(feature = "metal") || std::env::var("TARGET").unwrap() != "aarch64-apple-darwin" {
        return;
    }
    println!("cargo:rustc-cfg=qwen_metal");
    metal_build::compile_archive("qwen_image", &["src/apple.m"], "15.0");
    for framework in [
        "Foundation",
        "Metal",
        "MetalPerformanceShaders",
        "MetalPerformanceShadersGraph",
        "ImageIO",
        "CoreGraphics",
        "CoreFoundation",
    ] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
    println!("cargo:rustc-link-lib=objc");
}

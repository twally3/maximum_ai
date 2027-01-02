mod metal_build;

fn main() {
    // Linux consumers can use the portable checkpoint and data readers.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        return;
    }
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        panic!("The native crate currently supports macOS and Linux");
    }
    if cfg!(feature = "metal") {
        metal_build::compile("maximum_metal", "src/attention.metal", &["src/metal.m"]);
        for framework in ["Foundation", "Metal", "MetalPerformanceShaders"] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
        println!("cargo:rustc-link-lib=objc");
    }
}

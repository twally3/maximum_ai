#[path = "../native/metal_build.rs"]
mod metal_build;
fn main() {
    if std::env::var_os("CARGO_FEATURE_METAL").is_some() {
        metal_build::compile("ace_metal", "src/ace.metal", &["src/bridge.m"]);
        for framework in ["Foundation", "Metal", "NaturalLanguage"] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
    }
}

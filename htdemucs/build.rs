#[path = "../native/metal_build.rs"]
mod metal_build;
fn main() {
    if cfg!(feature = "metal") {
        metal_build::compile("htdemucs", "src/ops.metal", &["src/metal.m"]);
    }
}

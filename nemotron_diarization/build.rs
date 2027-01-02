#[cfg(feature = "metal")]
#[path = "../native/metal_build.rs"]
mod metal_build;

fn main() {
    #[cfg(feature = "metal")]
    metal_build::compile("diarization", "src/encoder.metal", &["src/encoder.m"]);
}

#[path = "../native/metal_build.rs"]
mod metal_build;

fn main() {
    if cfg!(feature = "metal") {
        metal_build::compile(
            "yue2_metal",
            "src/apple/transformer.metal",
            &["src/apple/metal.m", "src/apple/vae_graph.m"],
        );
        println!("cargo:rustc-link-lib=framework=MetalPerformanceShadersGraph");
    }
}

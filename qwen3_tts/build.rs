use std::{env, path::PathBuf};
unsafe extern "C" {
    fn erf(x: f64) -> f64;
}

#[path = "../native/metal_build.rs"]
mod metal_build;
fn main() {
    if !cfg!(feature = "metal") {
        return;
    }
    println!("cargo:rerun-if-changed=src/apple/bridge.m");
    println!("cargo:rerun-if-changed=src/apple/kernels.metal");
    println!("cargo:rerun-if-changed=src/apple/sampling.metal");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    // Metal has no erf builtin. Generate local Taylor polynomials for the
    // Gaussian integral, with half-unit intervals and float32 coefficients.
    // Base values come from macOS libm; no external numerical library is used.
    let mut table = String::from("constant float erf_coefficients[5][17] = {\n");
    for center in 0..5 {
        let center = center as f64;
        let mut derivative = [0f64; 16];
        derivative[0] = 2. / std::f64::consts::PI.sqrt() * (-center * center).exp();
        for n in 0..15 {
            derivative[n + 1] = (-2. * center * derivative[n]
                - if n > 0 { 2. * derivative[n - 1] } else { 0. })
                / (n + 1) as f64;
        }
        table.push_str(&format!("{{ {:.10e}f", unsafe { erf(center) } as f32));
        for (n, c) in derivative.iter().enumerate() {
            table.push_str(&format!(", {:.10e}f", (*c / (n + 1) as f64) as f32));
        }
        table.push_str(" },\n");
    }
    table.push_str("};\n");
    std::fs::write(out.join("math.metal"), table).unwrap();
    metal_build::compile_archive("qwen_metal", &["src/apple/bridge.m"], "12.0");
}

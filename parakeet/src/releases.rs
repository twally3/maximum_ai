use checkpoints::Spec;

pub const WEIGHTS: &str = "parakeet-tdt-0.6b-v3.q8_0.gguf";
pub const TDT_V3: Spec = Spec {
    id: "nvidia/parakeet-tdt-0.6b-v3",
    revision: "541d1f99c6b0c3cd0b11a95167540bb8edefd82b",
    files: &[(
        WEIGHTS,
        "e3880d0aaaaf2c308ea2c35016b2b895c423eb3fda924c1b463d1c19b7f4d32e",
    )],
    optional: &[],
};

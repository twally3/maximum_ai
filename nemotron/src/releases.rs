use checkpoints::Spec;

pub const WEIGHTS: &str = "nemotron-3.5-asr-streaming-0.6b.q8_0.gguf";
pub const STREAMING_0_6B: Spec = Spec {
    id: "nvidia/nemotron-3.5-asr-streaming-0.6b",
    revision: "ea30d66debe3740a08b573244286791d423d6b3e",
    files: &[(
        WEIGHTS,
        "3fc991d3badad7277c11030a7519832cddaf2057aafed6d4b25147e953a070b1",
    )],
    optional: &[],
};

//! Release files for the transformer and stereo decoder.
use checkpoints::Spec;

const LICENSES: &[&str] = &[
    "licenses/SnakeBeta-NVIDIA-MIT.txt",
    "licenses/stable-audio-tools-MIT.txt",
];

pub const TRANSFORMER: Spec = Spec {
    id: "m-a-p/YuE2-3B",
    revision: "8f24312f187763b9854adeec87e437e2b03bbff1",
    files: &[
        (
            "config.json",
            "ad3477bbef890bf98ae196c1e4b44779494a6231c4ab66f32708eabadf265329",
        ),
        (
            "model.safetensors",
            "1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9",
        ),
        (
            "qwen.tiktoken",
            "b2b1b8dfb5cc5f024bafc373121c6aba3f66f9a5a0269e243470a1de16a33186",
        ),
        (
            "yue2_generation_config.json",
            "203830cebde6e3644eb291925362990d198e66c3b6006cd11f1aaa21904bcc61",
        ),
    ],
    optional: &[
        "yue2_generation_config.json",
        "licenses/SnakeBeta-NVIDIA-MIT.txt",
        "licenses/stable-audio-tools-MIT.txt",
    ],
};

pub const VAE: Spec = Spec {
    id: "m-a-p/YuE2-Vae",
    revision: "152733a19ad43aa67e367f9b5503ef8075bb5126",
    files: &[
        (
            "config.json",
            "f0191bb9694009956de44e0c361a6f1334760be4c8f848e599bde242a54a0970",
        ),
        (
            "model.safetensors",
            "807ce9d5149fa27c5ad3e6582058469852e908f6c5acc8c8aa338e7ab7751346",
        ),
    ],
    optional: LICENSES,
};

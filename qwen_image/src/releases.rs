//! Official Diffusers snapshots from qwen_image_2_1_rs at 3e2b36a.
use checkpoints::Spec;
pub const TURBO: Spec = Spec {
    id: "Qwen/Qwen-Image-2.1-Turbo",
    revision: "fc13ba1986fcb905854dc8de2f52eee395f49b5b",
    files: &[
        (
            "model_index.json",
            "97e2febeb19d93cb41fa44807cde8bd42757950b5dffeacdb0331fb2d390cf20",
        ),
        (
            "processor/tokenizer.json",
            "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
        ),
        (
            "scheduler/scheduler_config.json",
            "16c948c71f9152a34cce6e3a2f309e97ad2dca32beecbe5e2fd3a7925b7eb4bb",
        ),
        (
            "text_encoder/config.json",
            "89050cba6b66c4f68f52305b54fc37efe28d95232246b94aa8dc0cfa36f3b734",
        ),
        (
            "text_encoder/model.safetensors",
            "a1eee8233f3063466dd3b06e857b0a2cf13a77c543908374771d51a546beb2e0",
        ),
        (
            "transformer/config.json",
            "2c567038ca190824728844b8d06d94ae02360e668707afd9734e789a7eb58ce3",
        ),
        (
            "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
            "6cccd922767f01694461bdcf1f34ea7b771f3442e4d5e338ea9aa55277431cc0",
        ),
        (
            "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
            "69f53ebb063d2f606bdaff7e22e0e2144f28d978d73dc75e6e4293fc5982eab5",
        ),
        (
            "vae/config.json",
            "42bfdec412459bbb7bc38a0617ab70edcfc873f84ec47e0c7d01c53ba09885a5",
        ),
        (
            "vae/diffusion_pytorch_model.safetensors",
            "71879ffd5321e6d10c3c87513e2b474b1252efa7f3dec2969214a9bf06a6dd5c",
        ),
    ],
    optional: &[],
};
pub const BASE: Spec = Spec {
    id: "Qwen/Qwen-Image-2.1",
    revision: "d26bb61231c349cf6b7896fa83353113880e1ba3",
    files: &[
        (
            "model_index.json",
            "cf1ecd104ea090855d60d8cec0895c1e9d6ee41b2f87e231b678beecd1cf7809",
        ),
        (
            "processor/tokenizer.json",
            "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
        ),
        (
            "scheduler/scheduler_config.json",
            "5895f3a167c14a967fe9ac70c64924ae5acc79799e0679fd12907e594a713cd1",
        ),
        (
            "text_encoder/config.json",
            "6001331949f7f86ab6d791a80b12246d4f8da5159fa08c3e62368a39f36d63a9",
        ),
        (
            "text_encoder/model-00001-of-00004.safetensors",
            "dde00291b5f7fb92013895310a3da0ddba78674df9f10d505d375243dc01fc6f",
        ),
        (
            "text_encoder/model-00002-of-00004.safetensors",
            "9047faccc0a6d98496a52d55f27be1c94a9c259d1e283fbea0128d054a948d42",
        ),
        (
            "text_encoder/model-00003-of-00004.safetensors",
            "8c54187654c0176b73ae73785bf791dc9a14c9df7fb4310083a09d42048cb57e",
        ),
        (
            "text_encoder/model-00004-of-00004.safetensors",
            "5311532aaaeae3259eb6a7b2c600636be1159adf7ded35f53579f7d0e7d43cdd",
        ),
        (
            "transformer/config.json",
            "56ae3281c4e6c2d1aa3658252d187488071815fd79bef15808bb0205fc1a2241",
        ),
        (
            "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
            "9e6bc2d641e67bf277895ea8777141044a38f3edb7101bc469b2961dd7c36b4b",
        ),
        (
            "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
            "3aaf234dcbe128530479735854a346b5e3e66283b7c11db56f836bbd1c13ebaa",
        ),
        (
            "vae/config.json",
            "9785d527b278cb8b210e9f48a8028d92a4190968ce7e24c8fc85d9d1b82f6ba2",
        ),
        (
            "vae/diffusion_pytorch_model.safetensors",
            "a07a1b7c4ee2966a1b3bdc37de9b4f983d56937e46619f709a80b6e490675417",
        ),
    ],
    optional: &[],
};

#[cfg(all(test, qwen_metal))]
pub(crate) fn cached(variant: &str) -> &'static checkpoints::Snapshot {
    // The read-only metadata tests can share a verified 30 GiB fixture.
    use std::sync::OnceLock;
    static TURBO_FIXTURE: OnceLock<checkpoints::Snapshot> = OnceLock::new();
    static BASE_FIXTURE: OnceLock<checkpoints::Snapshot> = OnceLock::new();
    let fixture = match variant {
        "turbo" => &TURBO_FIXTURE,
        "base" => &BASE_FIXTURE,
        _ => panic!("Unknown test fixture {variant}"),
    };
    fixture.get_or_init(|| {
        crate::LoadOptions {
            model: variant.into(),
            local_files_only: true,
            ..Default::default()
        }
        .resolve()
        .unwrap()
    })
}

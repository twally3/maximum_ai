pub const ID: &str = "ACE-Music/ACE-Music-V1-Flash";
pub const REVISION: &str = "24af681c6be59f85cca8213a898de2e0b854ea04";
pub const RELEASE: checkpoints::Spec = checkpoints::Spec {
    id: ID,
    revision: REVISION,
    optional: &[],
    files: &[
        (
            "drafter/config.json",
            "d25d45ce88c30fc28690bdfafaafb12278a6db889ecb7d73529e4dc24892fa29",
        ),
        (
            "drafter/model.safetensors",
            "7e7eb20cabb49896bba6128b68b96dc05a51d9af68e14969dcb048421e135ed9",
        ),
        (
            "LICENSE",
            "a1a67b8bb86ac2b13a203a5029acf119c79b72f6e7c8715d848d5fe1316a4f16",
        ),
        (
            "LICENSE-APACHE-2.0.txt",
            "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
        ),
        (
            "config.json",
            "5b421ab6ad6abcdfa6ca82b9025d7fb8e2492f9b3cc0650544e4cea8ea639c6c",
        ),
        (
            "decoder/config.json",
            "f1a440488800691f618fa7a8141dab9802a286f539e0a1ab6be0c885f36fd080",
        ),
        (
            "decoder/weights.safetensors",
            "e36eb8810b8eb80ab82de01996c911a3633eeb4b7ddb0c54c7ca469219790d77",
        ),
        (
            "dit/config.json",
            "4a99c114858753c95bc1a11f5a5abcb3b5d3373dd9adbc8c4575ba08682979b4",
        ),
        (
            "dit/tokenizer/tokenizer.json",
            "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
        ),
        (
            "dit/weights.safetensors",
            "338b34787ac0dd4b35310de62f6025bd0a1fd4a33e89daf0aa602cc2f1252db9",
        ),
        (
            "lm-mlx-4bit/config.json",
            "9c1a64c681da9d30bf6cc21f8daf7b43a6fd9144ef5e211a74db1d8d4b5acd91",
        ),
        (
            "lm-mlx-4bit/loop/config.json",
            "f29204824559f53becbb0ac54f29e12ffcc2ea61339c6b63314dbffe9e66a4cf",
        ),
        (
            "lm-mlx-4bit/loop/weights.safetensors",
            "c89242cc2f040dc5c845f7c200cc2eb699a5158362968727b1d09ee0beb42c75",
        ),
        (
            "lm-mlx-4bit/model.safetensors",
            "c5386ed0a8bc4a2d5dc6861d1d1088c7c350e69e58c2ae2fc2b191955b683208",
        ),
        (
            "lm-mlx-4bit/tokenizer.json",
            "180dc437638af067d84fa6fc44cc14a0073785b6451684dd2a0c25115b4814e9",
        ),
        (
            "lm-mlx-8bit/config.json",
            "5bcf8c01afbfff710fd0f48df3fe0f14c8211e8ce98e00f0c121874cc8dcc394",
        ),
        (
            "lm-mlx-8bit/model.safetensors",
            "e51284d92d3003272c0e95139ed108e60852ab465df94ccf96734225ef5fc3f3",
        ),
        (
            "lm/config.json",
            "fc4de93e15cbfeda620e3bc1d9d149005fab6d785988f68235aa57f03a7c9a45",
        ),
        (
            "lm/model.safetensors",
            "f0349b60748138c2fb4cfade8c14ef9bfb6cb42336664b50470fef64fd213f88",
        ),
    ],
};
pub const MS2: checkpoints::Spec = checkpoints::Spec {
    id: "mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder",
    revision: "5e03a95288047135273a99d13d5a33166d8d32f8",
    optional: &[],
    files: &[
        (
            "ms2_latent_encoder.safetensors",
            "24715a118e6179ac0cab85a953ea93108e142b6154a09f37158f3c6d0505a200",
        ),
        (
            "LICENSE",
            "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        ),
        (
            "LICENSE-ACE-Music-v1-Flash",
            "a1a67b8bb86ac2b13a203a5029acf119c79b72f6e7c8715d848d5fe1316a4f16",
        ),
        (
            "NOTICE",
            "5a3168bd6b1ed1c87aba00582de8de44fecbbd36c5964f89534686b575c50809",
        ),
    ],
};
pub const TOKENIZER: checkpoints::Spec = checkpoints::Spec {
    id: "HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer",
    revision: "4bf3f89aedf20ee4bda487e56814e7dfa730dc02",
    optional: &[],
    files: &[
        (
            "flash-audiotok-lm-lora.safetensors",
            "4dc1372c4352ad15174dbeadad81cbe17c78c8b3d23b54ebaf5e9804c52866b6",
        ),
        (
            "flash-audiotok-lm-projector.safetensors",
            "a30c1d60cf03e14ce31f7b91a13f54b682819615515dfeda6ebcc9b5a7f99696",
        ),
        (
            "LICENSE",
            "a1a67b8bb86ac2b13a203a5029acf119c79b72f6e7c8715d848d5fe1316a4f16",
        ),
        (
            "NOTICE",
            "43b2dc029986b9c4477814d73540993c126291ca9d177d27092225dbe76c4002",
        ),
    ],
};
pub const HISSYFILTER: checkpoints::Spec = checkpoints::Spec {
    id: "mcnameface/ACE-Music-v1-Flash-hissyfilter",
    revision: "514702c059ac71b1518a768dda3e0cf0bf7fe771",
    optional: &[],
    files: &[
        (
            "hissyfilter.safetensors",
            "74f58da31229bf72b22a19006f5ce66076ae7c3e74aabccc6726f52b1a1ec1ee",
        ),
        (
            "LICENSE",
            "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        ),
        (
            "LICENSE-ACE-Music-v1-Flash",
            "a1a67b8bb86ac2b13a203a5029acf119c79b72f6e7c8715d848d5fe1316a4f16",
        ),
        (
            "NOTICE",
            "5a3168bd6b1ed1c87aba00582de8de44fecbbd36c5964f89534686b575c50809",
        ),
    ],
};

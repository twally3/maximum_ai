use checkpoints::Spec;
pub const Q8: &str = "MOSS-SoundEffect-v2-GGUF/moss-soundeffect-v2-q8_0.gguf";
pub const BF16: &str = "MOSS-SoundEffect-v2-GGUF/moss-soundeffect-v2-bf16.gguf";
pub const RELEASE: Spec = Spec {
    id: "audio-cpp/audio.cpp-gguf",
    revision: "6cfb9fb92f11caa4c99665eff95f9ed44daad818",
    files: &[
        (
            Q8,
            "99feab80176e5fdd178aa005fa5e4079f8f6a8c45e576b8c4b48f26981ce63a1",
        ),
        (
            BF16,
            "28804478da9867f70ba85385580e597d2279ee4550aff0624d0032dd28dfa706",
        ),
    ],
    optional: &[],
};
pub const Q8_PARTS: (u64, [&str; 16]) = (
    4001175520,
    [
        "0f4bc4f3ea4f247375d9f80ee30508db50c24f7348783bdf19d913c35b04e523",
        "7d807d2fe6a2b29b1625e6f3f55965b18fc0f73779d4c0ed38926af7c27560e2",
        "16979ff7533e8b9b9e48df532bdf3757d5ec08dde06b3380c9ff5c074a420337",
        "aace3d793b9b0f74a1e6624e92be891610729f81ad75ba5667ca29c209eaef7e",
        "a985efd7c6843e3b08f6bd175027bda923a744be5484966c7929c3de54506d7e",
        "235767976750ea23c89c1bb2aa874e65ffa5fe472de8993604b46a43b3d671e3",
        "63f359be85ec81a0694ce7d31456d552d39f3ac55340414a8fdd4f34d32aade6",
        "99a9f4282ddb6d97ef37eba1bb5f1db2ed4409435c95ba1f1da5dc0e92a6931b",
        "ce2961c868d4d76602efd0cdd7cdacf4df038b2302c3b0f0c7a51a3705299407",
        "8ed137d4e03efd10239b168a33dd5f8d047e2e5fd7be5d02a2cd679e3a293cd4",
        "118944faec57d286826962317d7fc6a6ccc3eeaa7b0a84c0163dfb79c80847ff",
        "a45ce4ef38a4b5063360f11955e0fce012fd52380540b08a64b98265ce9f9428",
        "e021405307c01e91c8aba6dafc88c63106550c1ac78f5f1a7c89e2f55926020d",
        "d2c1cadbc65538705b3377cc8837a68bfd59493aa5daba01e02f27e0f45ff2ad",
        "fffd4c9a1b32dcede4a774f84cea53a432d5fe93a688b3a802297a394cf467e3",
        "2b26b1ed064ba16b5702f511e425a6f4af5fb5eda3db6efca87b6fa1da4a6c82",
    ],
);
pub const BF16_PARTS: (u64, [&str; 16]) = (
    6627551200,
    [
        "803d45f91f3e184df982d6ead6e3f14b28b0b3c6b4be4db2887a36ba2a3eaee5",
        "f3706568d3fd1ddc4628d291da5a527c299492e3eb409cdddec57091f9538b49",
        "8180d5d7addfa2fb7a81d1cccfb9c2c38acdac6258747d1d6eafa0227934f1a9",
        "1d6f427d1d564d9ba9f00248e61d2228390c9ba2ff1b04f11bba5ed48316ed61",
        "5d48f6adbb2f61c0764f8da2c37136c604494e89e426b3ab12f7af7f5e710b2b",
        "3d6af5ace838faa06dcf21b1941d6a921385b26a25f45e9724a4dfd942429943",
        "c94ac090a2424d7d7dd69c8329970df1d65fba234f8da66c0cfe1a5390931930",
        "9473bb21200f63b8a5f0d8a0cf6740a6e55c9cfd14a8813628561d9091422a0d",
        "d839ab9ed4508401e7dbf630d116594f391619e4e80f77bafb85dfa67e95f20c",
        "ab27dcb56ecbc239fb8999d7c985678f37484c42b7199c07db480768c5f04a1f",
        "61a2f6673c9ec67122b476873e9d5a26bb81fe489d26e200de6a6fa719a53be1",
        "5468251d2d5a7879308bed6d491a00c46fd225fdf8101c877eca5afcd0c05f58",
        "319af2db4bccd4e3ca5cd725a040d56091c81fc064a45ec63f66a9559b144d43",
        "18a05ba3691949b71b9b60fc51f94985c410bbf4199022f2d40db000cb22b4b9",
        "e4f5500caf6d7a2ccc530a5fed9e0b4a31a5f2d353e4d1b8998820f4a0451993",
        "77d4455ddebc4b5f733b44a401244be1c28f560a2e2aa2e7a1ed02b8e31c4e74",
    ],
);

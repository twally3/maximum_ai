use checkpoints::Spec;

pub const ADAPTER: Spec = Spec {
    id: "m-a-p/SheetSage2",
    revision: "fc5537d158e6045d5f45b3410c831fce638ca4c1",
    files: &[
        (
            "config.json",
            "86795d76ba754efe1bd05b1aacceb9370b9b9d4234e312bb863ca1f14908e685",
        ),
        (
            "model.safetensors",
            "b235f68091a5f5b644000f2b5acb57d1e70432aca2b34ab1b9cf27236e1f4274",
        ),
    ],
    optional: &[],
};

pub const MERT: Spec = Spec {
    id: "m-a-p/MERT-v2-FullSong",
    revision: "ef3b0e441d17b9f6ecd3b031d8d6d2d8f25fc683",
    files: &[
        (
            "config.json",
            "f2e194895f58be3ddba327255db129ff0e3bee550cc0ecf08e4d22d79ce3bca3",
        ),
        (
            "model.safetensors",
            "e6dd2ab187d6dd62b6521cd7d8f932e237acf0c5757745a7232082e28391350d",
        ),
    ],
    optional: &[],
};

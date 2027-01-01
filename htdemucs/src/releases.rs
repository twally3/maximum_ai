use checkpoints::Spec;
pub const FOUR: &str = "HTDemucs-GGUF/htdemucs-q8_0.gguf";
pub const SIX: &str = "HTDemucs-6stems-GGUF/htdemucs-6stems-q8_0.gguf";
pub const RELEASE: Spec = Spec {
    id: "audio-cpp/audio.cpp-gguf",
    revision: "6cfb9fb92f11caa4c99665eff95f9ed44daad818",
    files: &[
        (
            FOUR,
            "b0f532ac6e5f373aeb11fa0df73253251e133832d9c8b9942dc58f50bc5b4388",
        ),
        (
            SIX,
            "71f3d65681a25c28fbf6278fee579f810312eae47d3b26eb04bcd77c77934c0d",
        ),
    ],
    optional: &[],
};

use checkpoints::{Cache, Spec};
use native::{Result, invalid};
use std::path::{Path, PathBuf};

pub const DIARIZATION: Spec = Spec {
    id: "nvidia/Nemotron-3-Diarization",
    revision: "52a432672732425e4c19765b9fec9b5810e6f4ba",
    files: &[
        (
            "config.json",
            "dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873",
        ),
        (
            "processor_config.json",
            "91726746788a024a2f0f2f699a6c3667f0d74e6a0e9288fc44fe3018e23af68e",
        ),
        (
            "model.safetensors",
            "c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6",
        ),
    ],
    optional: &[],
};

pub fn resolve(model: &Path, revision: Option<&str>, offline: bool) -> Result<PathBuf> {
    if revision.is_some_and(|r| r != DIARIZATION.revision) {
        return Err(invalid("expected pinned Nemotron 3 Diarization revision"));
    }
    let files = Cache::workspace(offline)?.pinned_files(&DIARIZATION, model)?;
    files.file("config.json")?;
    files.file("processor_config.json")?;
    let weights = files.file("model.safetensors")?;
    Ok(weights.parent().unwrap().to_owned())
}

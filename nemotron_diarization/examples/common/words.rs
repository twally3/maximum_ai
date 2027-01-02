//! Run the preferred compiled ASR model with the same backend and download policy.
use nemotron_diarization::{Result, Word};

#[cfg(any(feature = "parakeet", feature = "nemotron"))]
pub fn recognize(name: &str, fixture: &str) -> Result<Vec<Word>> {
    use nemotron_diarization::{Mode, Model, Recognizer};
    let input = super::input(name, fixture)?;
    let model = Model::from_options(&input.options)?;
    let logits = model.logits(&input.audio, Mode::Offline)?;
    let backend = input.options.backend;
    let local_files_only = input.options.local_files_only;
    #[cfg(feature = "parakeet")]
    let asr = Recognizer::Parakeet(&parakeet::Parakeet::from_options(&parakeet::LoadOptions {
        backend,
        local_files_only,
        ..Default::default()
    })?);
    #[cfg(not(feature = "parakeet"))]
    let asr = Recognizer::Nemotron {
        model: &nemotron::Model::from_options(&nemotron::LoadOptions {
            backend,
            local_files_only,
            ..Default::default()
        })?,
        language: "auto",
    };
    asr.transcribe(&input.audio, &logits, 0.5)
}

#[cfg(not(any(feature = "parakeet", feature = "nemotron")))]
pub fn recognize(name: &str, _: &str) -> Result<Vec<Word>> {
    Err(format!("{name} requires the 'parakeet' or 'nemotron' Cargo feature").into())
}

pub fn label(speaker: Option<usize>) -> String {
    speaker
        .map(|id| format!("speaker_{id}"))
        .unwrap_or_else(|| "unknown".into())
}

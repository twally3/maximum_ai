//! Continue a recording from a word boundary and optionally return only new speech.
mod common;
use breeze_tts::{Continuation, Generation, Request, Result};

fn main() -> Result<()> {
    let (model, dir) = common::setup("continuation")?;
    let spoken = "When the sun came up,";
    let opening = common::design(&model, spoken, common::DEEP)?;
    opening.write_wav(dir.join("opening.wav"))?;

    // Only the new words belong in the request.
    let request = Request::new("we could finally see the mountains.")
        .with_reference(model.reference(&opening, spoken)?);
    let settings = Generation::default();
    model
        .continue_speech(&request, &settings, Continuation::default())?
        .write_wav(dir.join("full.wav"))?;

    // Drop the last 80 ms of the opening before conditioning this second take.
    let options = Continuation {
        drop_last_frame: true,
        omit_reference: true,
    };
    model
        .continue_speech(&request, &settings, options)?
        .write_wav(dir.join("trimmed-ending.wav"))
}

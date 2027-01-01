//! Change delivery while keeping the speaker, sentence and seed fixed.
mod common;
use breeze_tts::{Generation, Request, Result};

fn main() -> Result<()> {
    let (model, dir) = common::setup("voice_direction")?;
    let voice = common::narrator(&model, &dir)?;
    let line = Request::new("I think somebody is standing behind that door.").with_reference(voice);
    let settings = Generation {
        cfg_scale: 4.,
        ..Default::default()
    };
    for (file, direction) in [
        (
            "whisper.wav",
            "Whisper very softly, as if telling a secret.",
        ),
        (
            "urgent.wav",
            "Call out an urgent warning, quickly and loudly.",
        ),
    ] {
        let request = line.clone().with_instruction(direction);
        model
            .synthesize(&request, &settings)?
            .write_wav(dir.join(file))?;
    }
    Ok(())
}

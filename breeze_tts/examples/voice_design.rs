//! Design two speakers from text alone, holding the words and sampling seed fixed.
mod common;
use breeze_tts::{Generation, Request, Result};

fn main() -> Result<()> {
    let (model, dir) = common::setup("voice_design")?;
    let settings = Generation {
        cfg_scale: 4.,
        ..Default::default()
    };
    for (file, description) in [("deep.wav", common::DEEP), ("high.wav", common::HIGH)] {
        let request = Request::new("Welcome to the museum of very unusual inventions.")
            .with_instruction(description);
        model
            .synthesize(&request, &settings)?
            .write_wav(dir.join(file))?;
    }
    Ok(())
}

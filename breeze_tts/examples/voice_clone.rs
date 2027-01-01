//! Compare the same line with one and two examples of the target speaker.
mod common;
use breeze_tts::{Audio, Generation, Request, Result};

fn main() -> Result<()> {
    let (model, dir) = common::setup("voice_clone")?;
    let settings = Generation::default();

    // Substitute your own recording and its complete transcript here.
    let recording = dir.join("first.wav");
    common::design(&model, common::NARRATION, common::DEEP)?.write_wav(&recording)?;
    let first = model.reference(&Audio::read(&recording)?, common::NARRATION)?;

    // Generate a second example in the same voice, with different words.
    let second_line =
        Request::new("The castle has been empty for years.").with_reference(first.clone());
    let audio = model.synthesize(&second_line, &settings)?;
    audio.write_wav(dir.join("second.wav"))?;
    let second = model.reference(&audio, &second_line.text)?;

    let request = Request::new("At midnight, a light appeared in the tower.").with_reference(first);
    model
        .synthesize(&request, &settings)?
        .write_wav(dir.join("single.wav"))?;
    model
        .synthesize(&request.with_reference(second), &settings)?
        .write_wav(dir.join("multiple.wav"))
}

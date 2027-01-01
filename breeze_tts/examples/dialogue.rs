//! Render the bundled JSON script as a continuous multi-speaker conversation.
mod common;
use breeze_tts::{DialogueScript, Generation, Result};

fn main() -> Result<()> {
    let (model, dir) = common::setup("dialogue")?;
    let settings = Generation::default();
    let mut script = DialogueScript::read("breeze_tts/examples/dialogue.json")?;
    script.validate(&settings)?;
    common::make_voices(&model, &dir, &mut script)?;
    let dialogue = script.prepare(&model)?;
    let (audio, ends) = model.synthesize_dialogue(&dialogue, &settings)?;
    for (turn, end) in dialogue.turns.iter().zip(ends) {
        println!(
            "{} ends at {:.2} s    {}",
            turn.speaker,
            end as f64 * 0.08,
            turn.text
        );
    }
    audio.write_wav(dir.join("conversation.wav"))
}

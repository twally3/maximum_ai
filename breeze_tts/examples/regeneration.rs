//! Save and reopen a session, then replace one turn without changing the rest.
mod common;
use breeze_tts::{DialogueScript, DialogueSession, Generation, Result, TurnEdit};

fn main() -> Result<()> {
    let (model, dir) = common::setup("regeneration")?;
    let mut script = DialogueScript::read("breeze_tts/examples/dialogue.json")?;
    common::make_voices(&model, &dir, &mut script)?;
    let dialogue = script.prepare(&model)?;
    let original = model.generate_dialogue_session(&dialogue, &Generation::default())?;
    let path = dir.join("original.session.json");
    original.save_with_wav(&path, dir.join("original.wav"))?;

    // A later process needs only the JSON and its full WAV to resume editing.
    let saved = DialogueSession::load(path)?;
    let edit = TurnEdit::new(2)
        .with_text("It's coming from the kitchen. I can hear it scratching!")
        .with_instruction("Whisper nervously.")
        .with_cfg_scale(3.)
        .with_seed(91);
    let revised = model.regenerate_turn(&saved, &edit)?;
    revised.save_with_wav(dir.join("revised.session.json"), dir.join("revised.wav"))?;
    revised
        .turn_audio(2)?
        .write_wav(dir.join("replacement.wav"))?;

    // Turn numbers start at one. Later turns can move when the line changes length.
    for turn in [1, 3, 4] {
        assert_eq!(
            saved.turn_audio(turn)?.samples,
            revised.turn_audio(turn)?.samples
        );
    }
    println!(
        "Turn ends in frames: {:?} -> {:?}",
        saved.turn_ends(),
        revised.turn_ends()
    );
    Ok(())
}

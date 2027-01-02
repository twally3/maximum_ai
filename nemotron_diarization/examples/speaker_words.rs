//! Label each recognized word from the two-speaker dialogue.
mod common;
use nemotron_diarization::Result;

fn main() -> Result<()> {
    for word in common::words::recognize("speaker_words", "dialogue")? {
        println!(
            "{:.2} {} {}",
            word.start,
            common::words::label(word.speaker),
            word.text
        );
    }
    Ok(())
}

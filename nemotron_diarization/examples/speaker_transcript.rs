//! Group consecutive recognized words into readable speaker turns.
mod common;
use nemotron_diarization::Result;

fn main() -> Result<()> {
    let words = common::words::recognize("speaker_transcript", "group")?;
    for turn in words.chunk_by(|a, b| a.speaker == b.speaker) {
        let text = turn
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        println!(
            "{:5.2}  {}  {text}",
            turn[0].start,
            common::words::label(turn[0].speaker)
        );
    }
    Ok(())
}

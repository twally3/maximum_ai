//! Print a timeline in the terminal, including any simultaneous speakers.
mod common;
use nemotron_diarization::{Mode, Model, Result};

fn main() -> Result<()> {
    let input = common::input("speaker_activity", "group")?;
    let model = Model::from_options(&input.options)?;
    let masks: Vec<_> = model
        .logits(&input.audio, Mode::Offline)?
        .into_iter()
        .map(common::activity)
        .collect();
    println!("Each column spans 100 ms. # marks speech and + marks simultaneous speech.");
    for (i, block) in masks.chunks(600).enumerate() {
        println!(
            "\n{:5.2}–{:.2} s",
            i as f64 * 6.,
            (i * 600 + block.len()) as f64 / 100.
        );
        for id in 0..8 {
            let active = |m: &u8| m & (1 << id) != 0;
            if block.iter().any(active) {
                let row: String = block
                    .chunks(10)
                    .map(|col| {
                        if col.iter().any(|m| active(m) && m.count_ones() > 1) {
                            '+'
                        } else if col.iter().any(active) {
                            '#'
                        } else {
                            '·'
                        }
                    })
                    .collect();
                println!("speaker_{id}  {row}");
            }
        }
    }
    Ok(())
}

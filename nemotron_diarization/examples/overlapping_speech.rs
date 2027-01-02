//! Find simultaneous speech without an ASR model or reference transcript.
mod common;
use nemotron_diarization::{Mode, Model, Result};

fn main() -> Result<()> {
    let input = common::input("overlapping_speech", "overlap")?;
    let model = Model::from_options(&input.options)?;
    let masks: Vec<_> = model
        .logits(&input.audio, Mode::Offline)?
        .into_iter()
        .map(common::activity)
        .collect();

    // Split whenever the set of speakers changes. Count a three-way overlap only once.
    let mut start = 0;
    let mut overlap = 0;
    for run in masks.chunk_by(|a, b| a == b) {
        let end = start + run.len();
        if run[0].count_ones() >= 2 {
            let names = (0..8)
                .filter(|i| run[0] & (1 << i) != 0)
                .map(|i| format!("speaker_{i}"))
                .collect::<Vec<_>>();
            println!(
                "{:.2}–{:.2} s  {}",
                start as f64 / 100.,
                end as f64 / 100.,
                names.join(" + ")
            );
            overlap += run.len();
        }
        start = end;
    }
    println!(
        "Overlap: {:.2} s ({:.1}% of scored audio)",
        overlap as f64 / 100.,
        100. * overlap as f64 / masks.len() as f64
    );
    Ok(())
}

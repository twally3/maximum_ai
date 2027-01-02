//! Compare speaker decisions on the same recording. Offline is a baseline, not ground truth.
mod common;
use nemotron_diarization::{Model, Result};

fn main() -> Result<()> {
    let input = common::input("compare_modes", "overlap")?;
    let model = Model::from_options(&input.options)?;
    let mut offline = None;
    println!("Mode                Speakers   Overlap   Same active IDs as offline");
    for mode in common::MODES {
        let masks: Vec<_> = model
            .logits(&input.audio, mode)?
            .into_iter()
            .map(common::activity)
            .collect();
        let speakers = masks
            .iter()
            .fold(0u8, |all, &active| all | active)
            .count_ones();
        let overlap = masks.iter().filter(|m| m.count_ones() >= 2).count();
        let reference = offline.get_or_insert_with(|| masks.clone());
        let same = masks
            .iter()
            .zip(reference.iter())
            .filter(|(a, b)| a == b)
            .count();
        println!(
            "{:<20} {speakers:>7} {:>7.2} s {:>9.1}%",
            format!("{mode:?}"),
            overlap as f64 / 100.,
            100. * same as f64 / masks.len() as f64
        );
    }
    Ok(())
}

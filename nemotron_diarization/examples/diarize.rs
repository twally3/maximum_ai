//! Identify the two voices in the station dialogue, or supply your own recording.
mod common;
use nemotron_diarization::{Model, Result};

fn main() -> Result<()> {
    let input = common::input("diarize", "dialogue")?;
    let model = Model::from_options(&input.options)?;
    common::print_segments(model.diarize(&input.audio)?);
    Ok(())
}

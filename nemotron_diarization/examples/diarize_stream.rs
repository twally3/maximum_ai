//! Replay the museum conversation in the same 20 ms blocks a live source could supply.
mod common;
use nemotron_diarization::{Model, Result, Segmenter};

fn main() -> Result<()> {
    let input = common::input("diarize_stream", "group")?;
    let model = Model::from_options(&input.options)?;
    let mut stream = model.stream(input.mode);
    let mut tracker = Segmenter::new(0.5)?;
    for block in input.audio.chunks(320) {
        common::print_segments(tracker.feed(&stream.feed(block)?));
    }
    common::print_segments(tracker.feed(&stream.finish()?));
    common::print_segments(tracker.finish());
    Ok(())
}

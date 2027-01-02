//! Measure three warm passes separately from setup and warmup.
mod common;
use nemotron_diarization::{Model, Result, SAMPLE_RATE};
use std::time::Instant;

fn main() -> Result<()> {
    let input = common::input("diarization_bench", "group")?;
    let audio = input.audio;
    let duration = audio.len() as f64 / SAMPLE_RATE as f64;
    let t = Instant::now();
    let model = Model::from_options(&input.options)?;
    println!(
        "{} load {:?}, {duration:.3}s audio",
        model.backend_name(),
        t.elapsed()
    );
    for mode in common::MODES {
        let run = || -> Result<f64> {
            let t = Instant::now();
            let frames = model.logits(&audio, mode)?;
            assert_eq!(frames.len(), audio.len() / 160);
            Ok(t.elapsed().as_secs_f64())
        };
        let warmup = run()?;
        let mut times = [run()?, run()?, run()?];
        times.sort_by(f64::total_cmp);
        println!(
            "{mode:?} warmup {warmup:.3}s, runs {times:.3?} s, median {:.1}× real time",
            duration / times[1]
        );
    }
    Ok(())
}

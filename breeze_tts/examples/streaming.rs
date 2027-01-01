//! Consume decoded PCM as each 80 ms frame arrives.
mod common;
use breeze_tts::{Audio, Generation, RATE, Request, Result};
use std::time::Instant;

fn main() -> Result<()> {
    let (model, dir) = common::setup("streaming")?;
    let request = Request::new("Good morning. Welcome to the show.");
    let start = Instant::now();
    let mut samples = Vec::new();
    let mut frames = 0;
    model.stream(&request, &Generation::default(), |codes, pcm| {
        if frames == 0 {
            println!(
                "First audio after {:?}, {} codec IDs, {} samples",
                start.elapsed(),
                codes.len(),
                pcm.len()
            );
        }
        // A player could enqueue this slice immediately. Collect it for a WAV here.
        samples.extend_from_slice(pcm);
        frames += 1;
        Ok(())
    })?;
    println!(
        "{frames} frames, {:.2} s of audio",
        samples.len() as f64 / RATE as f64
    );
    Audio::new(samples, RATE)?.write_wav(dir.join("stream.wav"))
}

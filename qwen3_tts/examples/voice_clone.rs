use qwen3_tts::{Audio, Qwen3TTSModel, Result, audio::Playback};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "Usage: cargo run --release -p qwen3_tts --example voice_clone -- <reference-audio> <reference-transcript> <new-text> <output.wav|--play> [language]\nUse --play to stream directly to the audio device. Language defaults to Auto. Quote each transcript and text argument.";
    if args.len() == 1 && matches!(args[0].as_str(), "--help" | "-h") {
        println!("{usage}");
        return Ok(());
    }
    if !(4..=5).contains(&args.len()) {
        return Err(usage.into());
    }
    if args[1].trim().is_empty() || args[2].trim().is_empty() {
        return Err("The reference transcript and new text must both be nonempty.".into());
    }

    let reference = Audio::load(&args[0])?;
    let output = &args[3];
    if output != "--play" && std::path::Path::new(output).exists() {
        return Err("Choose a fresh output file".into());
    }
    let language = args.get(4).map(String::as_str).unwrap_or("Auto");
    let tts = Qwen3TTSModel::load(&qwen3_tts::ModelOptions {
        voice: qwen3_tts::Voice::Base,
        ..Default::default()
    })?;
    let start = std::time::Instant::now();
    let prompts = tts.create_voice_clone_prompt(
        &[reference],
        &[args[1].as_str()],
        &[false], // Use both the reference recording and its transcript.
    )?;
    let options = Default::default();
    if output == "--play" {
        let prompt = prompts
            .first()
            .ok_or("The model returned no voice prompt.")?;
        let mut playback = Playback::new(tts.speech_tokenizer.output_sample_rate)?;
        tts.stream_voice_clone_with_prompt(&args[2], language, prompt, &options, |chunk| {
            playback.enqueue(&chunk)
        })?;
        return playback.finish();
    }
    let waves =
        tts.generate_voice_clone_with_prompt(&[&args[2]], &[language], &prompts, &options)?;
    let wave = waves.first().ok_or("The model returned no audio.")?;
    wave.write_wav(output)?;
    let absolute_output = std::env::current_dir()?.join(output);
    println!(
        "Wrote {} ({:.2}s audio, generated in {:.2}s)",
        absolute_output.display(),
        wave.samples.len() as f64 / wave.sample_rate as f64,
        start.elapsed().as_secs_f64(),
    );
    Ok(())
}

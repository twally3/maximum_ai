#![allow(dead_code)]
use qwen3_tts::{Audio, Result};
use std::path::PathBuf;

pub fn output(name: &str) -> Result<PathBuf> {
    let directory = PathBuf::from("outputs/qwen3_tts").join(name);
    std::fs::create_dir_all(directory.parent().unwrap())?;
    std::fs::create_dir(&directory)
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", directory.display())))?;
    Ok(directory)
}

pub fn audio(name: &str) -> Result<Audio> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("Pass the directory containing the example recordings")?;
    Audio::read(PathBuf::from(path).join(name))
}

pub fn write(label: &str, waves: &[Audio], start: std::time::Instant, prefix: &str) -> Result<()> {
    println!(
        "[{label}] {:.3}s, {} recordings",
        start.elapsed().as_secs_f64(),
        waves.len()
    );
    for (i, audio) in waves.iter().enumerate() {
        audio.write_wav(format!("{prefix}_{i}.wav"))?;
    }
    Ok(())
}

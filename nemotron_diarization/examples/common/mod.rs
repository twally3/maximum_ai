//! Each example uses a subset of the shared audio and display helpers.
#![allow(dead_code)]
pub mod words;

use nemotron_diarization::{Frame, LoadOptions, Mode, Result, SAMPLE_RATE, Segment, probabilities};
use std::path::{Path, PathBuf};

pub const MODES: [Mode; 4] = [
    Mode::Offline,
    Mode::LowLatency,
    Mode::VeryLowLatency,
    Mode::UltraLowLatency,
];

pub struct Input {
    pub audio: Vec<f32>,
    pub options: LoadOptions,
    pub mode: Mode,
}

pub fn input(name: &str, fixture: &str) -> Result<Input> {
    let streaming = name == "diarize_stream";
    let bench = name == "diarization_bench";
    let mut options = LoadOptions {
        local_files_only: bench,
        ..Default::default()
    };
    let mut mode = Mode::LowLatency;
    let mut path = None;
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--local-files-only") => options.local_files_only = true,
            Some("--backend") => {
                options.backend = args
                    .next()
                    .ok_or("missing backend")?
                    .to_string_lossy()
                    .parse()?;
            }
            Some("--mode") if streaming => {
                mode = args
                    .next()
                    .ok_or("missing mode")?
                    .to_string_lossy()
                    .parse()?;
            }
            Some("-h" | "--help") => {
                println!(
                    "cargo run --release -p nemotron_diarization --example {name} -- [AUDIO] [--local-files-only] [--backend auto|cpu|metal]"
                );
                if streaming {
                    println!("  --mode offline|low_latency|very_low_latency|ultra_low_latency");
                }
                if bench {
                    println!("Requires a cached diarization checkpoint.");
                }
                println!(
                    "Default input: {fixture}.wav (synthetic Breeze TTS 2 speech for research and non-commercial use only)"
                );
                std::process::exit(0);
            }
            // Preserve the benchmark's original AUDIO BACKEND invocation.
            Some(backend @ ("cpu" | "metal" | "auto")) if bench && path.is_some() => {
                options.backend = backend.parse()?;
            }
            Some(s) if s.starts_with('-') => return Err(format!("unknown option {s}").into()),
            _ if path.is_none() => path = Some(PathBuf::from(arg)),
            _ => return Err("expected at most one input file".into()),
        }
    }
    let path = path.unwrap_or_else(|| {
        eprintln!("Using {fixture}.wav · synthetic Breeze TTS 2 speech for research and non-commercial use only");
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/fixtures").join(format!("{fixture}.wav"))
    });
    let audio = native::audio::read_mono(&path, SAMPLE_RATE as u32, None)?;
    if audio.len() < SAMPLE_RATE / 100 {
        return Err("expected at least 10 ms of audio".into());
    }
    Ok(Input {
        audio,
        options,
        mode,
    })
}

pub fn print_segments(turns: Vec<Segment>) {
    for s in turns {
        println!("speaker_{} {:.2}–{:.2} s", s.speaker, s.start, s.end);
    }
}

/// One bit per active speaker in each 10 ms frame. A mask can have several bits set.
pub fn activity(frame: Frame) -> u8 {
    let mut mask = 0;
    for (id, p) in probabilities(frame).into_iter().enumerate() {
        if p > 0.5 {
            mask |= 1 << id;
        }
    }
    mask
}

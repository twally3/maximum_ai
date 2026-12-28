use parakeet::{Backend, LoadOptions, Parakeet, Result, audio};
use std::{path::PathBuf, time::Instant};

const HELP: &str = "Usage: parakeet [MODEL.gguf] AUDIO.wav [OPTIONS]

Transcribe 16 kHz mono PCM16 or float32 WAV. Print text to stdout.

  --model ID|DIR           Hub ID or snapshot directory under models/
                           (default nvidia/parakeet-tdt-0.6b-v3)
  --gguf FILE              Select a GGUF filename in an alternate release
  --revision REV           Checkpoint revision (default pinned release)
  --local-files-only       Use verified local files only
  --backend auto|cpu|metal Select encoder backend (default auto)
  --gpu -1|0               Alias for cpu or metal
  --word-times             Print word timestamps to stderr
  --runs N                 Transcribe N times with the same model
  --language CODE          Accepted for compatibility, language is automatic
  -h, --help               Show this help";

struct Args {
    load: LoadOptions,
    wav: PathBuf,
    words: bool,
    runs: usize,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Args> {
    let mut load = LoadOptions::default();
    let mut model = None;
    let mut paths = Vec::new();
    let mut words = false;
    let mut runs = 1;
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| native::invalid(format!("{flag} needs a value")))
        };
        match flag.as_str() {
            "--word-times" => words = true,
            "--model" => model = Some(value()?),
            "--gguf" => load.gguf = Some(value()?),
            "--revision" => load.revision = Some(value()?),
            "--local-files-only" => load.local_files_only = true,
            "--backend" => load.backend = value()?.parse()?,
            "--gpu" => {
                load.backend = match value()?.as_str() {
                    "-1" => Backend::Cpu,
                    "0" => Backend::Metal,
                    _ => return Err("--gpu must be -1 (CPU) or 0 (Metal)".into()),
                }
            }
            "--language" => {
                value()?;
            }
            "--runs" => {
                runs = value()?.parse()?;
                if runs == 0 {
                    return Err("--runs must be positive".into());
                }
            }
            "--diar" => {
                return Err("speaker diarization requires a separate Sortformer model".into());
            }
            flag if flag.starts_with('-') => return Err(format!("unknown option {flag}").into()),
            _ => paths.push(flag),
        }
    }
    let wav = paths.pop().ok_or("WAV path required (see --help)")?.into();
    if !paths.is_empty() {
        if paths.len() != 1 || model.is_some() || !paths[0].ends_with(".gguf") {
            return Err("expected a single WAV path, optionally preceded by a GGUF file".into());
        }
        model = paths.pop();
    }
    if let Some(model) = model {
        load.model = model.into();
    }
    Ok(Args {
        load,
        wav,
        words,
        runs,
    })
}

pub fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.iter().any(|x| x == "--help" || x == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let args = parse(args.into_iter())?;
    let audio = audio::read_wav(args.wav)?;
    if audio.is_empty() {
        return Err("WAV contains no samples".into());
    }
    let start = Instant::now();
    let model = Parakeet::from_options(&args.load)?;
    eprintln!(
        "Model verified and loaded in {:.3}s; {}",
        start.elapsed().as_secs_f64(),
        model.backend_name()
    );
    for run in 0..args.runs {
        let start = Instant::now();
        let result = model.transcribe(&audio)?;
        let seconds = start.elapsed().as_secs_f64();
        println!("{}", result.text);
        if args.words {
            for w in &result.words {
                eprintln!("  [{:5}–{:5} ms] {}", w.start_ms, w.end_ms, w.text);
            }
        }
        eprintln!(
            "Run {}: {:.2}ms (features {:.2}, encoder {:.2}, decoder {:.2}); RTF {:.4}",
            run + 1,
            seconds * 1000.0,
            result.timings.features.as_secs_f64() * 1000.0,
            result.timings.encoder.as_secs_f64() * 1000.0,
            result.timings.decoder.as_secs_f64() * 1000.0,
            seconds / (audio.len() as f64 / model.sample_rate() as f64)
        );
    }
    Ok(())
}

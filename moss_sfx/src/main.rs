use moss_sfx::*;
use native::invalid;
use std::{path::PathBuf, time::Instant};
const HELP: &str = r#"moss_sfx generate "A wooden door closing" [options] -o effect.wav
moss_sfx download [--bits 8|16]

  --also TEXT                Add a prompt to the batch (repeatable)
  --negative-prompt TEXT     Sounds to exclude
  --duration SECONDS         0.1 to 30 seconds (default 10)
  --steps N                  Euler steps (default 100)
  --guidance SCALE           CFG scale (default 4, 1 skips negative pass)
  --sigma-shift N            Schedule shift (default 5)
  --seed N                   Initial noise seed (default 0)
  --no-duration-suffix       Omit the duration instruction
  --window N                 Latent window in seconds (default 30)
  --bits 8|16                Q8_0 (default) or BF16
  --backend auto|cpu|metal   Default auto
  --local-files-only         Use verified cached files only
  --model ID_OR_PATH         Pinned model ID or local snapshot directory
  -q, --quiet                Suppress progress
  -o, --output FILE          48 kHz mono WAV (default outputs/moss_sfx/effect.wav)"#;
fn main() {
    if let Err(e) = run() {
        eprintln!("moss_sfx: {e}");
        std::process::exit(1)
    }
}
fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|s| matches!(s.as_str(), "-h" | "--help")) {
        println!("{HELP}");
        return Ok(());
    }
    let mut args = args.into_iter();
    let cmd = args.next().unwrap();
    let mut conf = Config::default();
    let mut r = Request::default();
    let mut out = PathBuf::from("outputs/moss_sfx/effect.wav");
    let mut quiet = false;
    let mut additional = Vec::new();
    match cmd.as_str() {
        "generate" => {
            r.prompt = args
                .next()
                .filter(|p| !p.starts_with("--"))
                .ok_or_else(|| invalid(HELP))?
        }
        "download" => (),
        _ => return Err(invalid(HELP)),
    }
    while let Some(a) = args.next() {
        let mut next = || {
            args.next()
                .ok_or_else(|| invalid(format!("Missing value after {a}")))
        };
        match a.as_str() {
            "--local-files-only" => conf.local_files_only = true,
            "--model" => conf.model = next()?.into(),
            "--bits" => conf.bits = next()?.parse()?,
            "--backend" => conf.backend = next()?.parse()?,
            "-q" | "--quiet" => quiet = true,
            _ if cmd == "download" => return Err(invalid(HELP)),
            "--also" => additional.push(next()?),
            "--duration" => r.duration = next()?.parse()?,
            "--steps" => r.steps = next()?.parse()?,
            "--negative-prompt" => r.negative_prompt = next()?,
            "--guidance" | "--cfg-scale" => r.guidance = next()?.parse()?,
            "--sigma-shift" => r.sigma_shift = next()?.parse()?,
            "--seed" => r.seed = next()?.parse()?,
            "--no-duration-suffix" => r.append_duration_suffix = false,
            "--window" => r.window = next()?.parse()?,
            "-o" | "--output" => out = next()?.into(),
            _ => return Err(invalid(format!("Unknown option {a}"))),
        }
    }
    if cmd == "download" {
        println!("{}", conf.download()?.display());
        return Ok(());
    }
    r.validate()?;
    if additional.iter().any(|p| p.trim().is_empty()) {
        return Err(invalid("Provide a sound description"));
    }
    if !out
        .extension()
        .is_some_and(|x| x.eq_ignore_ascii_case("wav"))
    {
        return Err(invalid("Expected .wav output"));
    }
    let start = Instant::now();
    if !quiet {
        eprintln!("Loading MOSS-SoundEffect v2 ({} bits)", conf.bits);
    }
    let m = Model::load(conf)?;
    let t = Instant::now();
    if !quiet {
        eprintln!("Loaded in {:.3}s", start.elapsed().as_secs_f64());
    }
    let clips = m.generate_batch_with_progress(&r, &additional, |i, msg| {
        if !quiet {
            if !additional.is_empty() {
                eprint!("[{}/{}] ", i + 1, additional.len() + 1);
            }
            eprintln!("{msg} • {:.3}s", t.elapsed().as_secs_f64())
        }
    })?;
    if !quiet {
        eprintln!("session.wall_ms={:.3}", t.elapsed().as_secs_f64() * 1000.);
    }
    for (i, pcm) in clips.iter().enumerate() {
        let file = if i == 0 {
            out.clone()
        } else {
            out.with_file_name(format!(
                "{}-{}.wav",
                out.file_stem().unwrap().to_string_lossy(),
                i + 1
            ))
        };
        write_wav(&file, pcm)?;
        println!("{}", file.display());
    }
    Ok(())
}

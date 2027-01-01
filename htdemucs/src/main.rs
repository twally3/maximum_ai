use htdemucs::*;
use native::invalid;
use std::{path::PathBuf, time::Instant};
const HELP: &str = "htdemucs separate FILE [--out DIR | --stem NAME -o FILE.wav]
htdemucs download [--model htdemucs|htdemucs-6s]
  --model htdemucs|htdemucs-6s    Four or six stems
  --backend auto|cpu|metal         Default auto
  --local-files-only              Require a verified cached model
  --out DIR                       Write float WAV files to DIR
  --stem NAME                     Save one stem (e.g. vocals)";
fn main() {
    if let Err(err) = run() {
        eprintln!("htdemucs: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args
        .iter()
        .any(|arg| matches!(arg.as_str(), "-h" | "--help"))
    {
        println!("{HELP}");
        return Ok(());
    }
    let mut args = args.into_iter();
    let cmd = args.next().unwrap_or_default();
    let source = match cmd.as_str() {
        "separate" => Some(args.next().ok_or_else(|| invalid(HELP))?),
        "download" => None,
        "" => {
            println!("{HELP}");
            return Ok(());
        }
        _ => return Err(invalid(HELP)),
    };
    let mut config = Config::default();
    let (mut out, mut file, mut stem) = (None, None, None);
    while let Some(key) = args.next() {
        let mut next = || {
            args.next()
                .ok_or_else(|| invalid(format!("Missing argument for {key}")))
        };
        match key.as_str() {
            "--model" => config.variant = next()?.parse()?,
            "--backend" => config.backend = next()?.parse()?,
            "--local-files-only" => config.local_files_only = true,
            "--out" => out = Some(PathBuf::from(next()?)),
            "--stem" => stem = Some(next()?),
            "-o" | "--output" => file = Some(PathBuf::from(next()?)),
            _ => return Err(invalid(HELP)),
        }
    }
    if source.is_none() && (out.is_some() || stem.is_some() || file.is_some())
        || file.is_some() && (out.is_some() || stem.is_none())
    {
        return Err(invalid(HELP));
    }
    if let Some(name) = stem.as_deref()
        && !config.variant.names().contains(&name)
    {
        return Err(invalid(format!(
            "Unknown stem {name}. Choose from {}",
            config.variant.names().join(", ")
        )));
    }
    let input = source.as_ref().map(read).transpose()?;
    let t = Instant::now();
    let m = Model::load(config)?;
    eprintln!("Loaded HTDemucs in {:.3}s", t.elapsed().as_secs_f64());
    let (Some(path), Some(audio)) = (source, input) else {
        return Ok(());
    };
    let t = Instant::now();
    let progress = |i, n| eprintln!("Separated window {i}/{n}");
    let stems = if let Some(name) = stem {
        vec![m.stem(&audio, &name, progress)?]
    } else {
        m.separate_with_progress(&audio, progress)?
    };
    eprintln!(
        "Separated {:.3}s in {:.3}s",
        audio.rows as f64 / RATE as f64,
        t.elapsed().as_secs_f64()
    );
    let dir = out.unwrap_or_else(|| "outputs/htdemucs".into());
    let source = std::fs::canonicalize(&path)?;
    let mut files = Vec::new();
    for s in &stems {
        let target = file
            .clone()
            .unwrap_or_else(|| dir.join(format!("{}.wav", s.name)));
        if target.exists() && target.canonicalize()? == source {
            return Err(invalid("Choose a different output path"));
        }
        files.push(target);
    }
    for (s, target) in stems.into_iter().zip(files) {
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        write_wav(&target, &s.audio)?;
        println!("{}", target.display());
    }
    Ok(())
}

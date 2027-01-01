use super::*;
use ace_music::{RATE, stems};
use native::audio::write_float_wav;

pub fn run(args: &[String]) -> Result<()> {
    let mut args = args.iter();
    let mut path = PathBuf::from(
        args.next()
            .ok_or_else(|| invalid("Use separate FILE --out DIR"))?,
    );
    let mut config = stems::Config::default();
    let mut out = PathBuf::from("outputs/ace_music/stems");
    let mut stem = None;
    let mut quiet = false;
    let mut summary = false;
    while let Some(arg) = args.next() {
        let mut next = || {
            args.next()
                .ok_or_else(|| invalid(format!("Missing value after {arg}")))
        };
        match arg.as_str() {
            "--model" => config.variant = next()?.parse()?,
            "--backend" => config.backend = next()?.parse()?,
            "--out" | "-o" => out = next()?.into(),
            "--json" => summary = true,
            "--stem" => stem = Some(next()?.as_str()),
            "-q" | "--quiet" => quiet = true,
            "--local-files-only" => config.local_files_only = true,
            _ => return Err(invalid(format!("Unknown separation option {arg}"))),
        }
    }
    if path.is_dir() {
        path = recording(&path)?;
    }
    let source = path.canonicalize()?;
    for &name in config.variant.names() {
        let target = out.join(format!("{name}.wav"));
        if stem.is_none_or(|s| s == name) && target.exists() && target.canonicalize()? == source {
            return Err(invalid("Choose a different output directory"));
        }
    }
    let mix = read_audio(path)?;
    let seconds = mix.rows as f64 / RATE as f64;
    if !quiet {
        eprintln!("Separating with HTDemucs");
    }
    let tracks = stems::separate(mix, config, stem, |i, n| {
        if !quiet {
            eprintln!("Separated window {i}/{n}")
        }
    })?;
    fs::create_dir_all(&out)?;
    let mut files = Vec::new();
    for track in tracks {
        let target = out.join(format!("{}.wav", track.name));
        write_float_wav(&target, &track.audio, RATE as u32)?;
        if summary {
            let samples = &track.audio.data;
            let peak = samples.iter().map(|x| x.abs()).fold(0f32, f32::max);
            let rms = (samples.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>()
                / samples.len() as f64)
                .sqrt();
            files.push(json::object([
                ("name", track.name.into()),
                ("file", target.to_string_lossy().into_owned().into()),
                ("peak", f64::from(peak).into()),
                ("rms", rms.into()),
            ]));
        } else {
            println!("{}", target.display());
        }
    }
    if summary {
        println!(
            "{}",
            json::stringify(&json::object([
                ("model", config.variant.id().into()),
                ("seconds", seconds.into()),
                ("sample_rate", RATE.into()),
                ("scale", 1.0.into()),
                ("stems", Value::Array(files))
            ]))
        );
    }
    Ok(())
}

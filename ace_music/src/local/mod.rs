//! Operations on saved compositions that need no models or Metal.
use ace_music::{RATE, Result, ScoreFormat, Session, encode_score, save_audio};
use native::{
    invalid,
    json::{self, Value},
};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub fn recording(dir: &Path) -> Result<PathBuf> {
    for stem in ["music", "song"] {
        for ext in ["wav", "flac", "m4a"] {
            let path = dir.join(format!("{stem}.{ext}"));
            if path.is_file() {
                return Ok(path);
            }
        }
    }
    Err(invalid(
        "No music or song recording in the session directory",
    ))
}
pub fn write_score(abc: &str, path: Option<&Path>, format: Option<ScoreFormat>) -> Result<()> {
    let path = path.filter(|p| *p != Path::new("-"));
    let inferred = path
        .and_then(Path::extension)
        .and_then(|s| s.to_str())
        .and_then(|s| s.parse::<ScoreFormat>().ok());
    if inferred.is_some() && format.is_some() && inferred != format {
        return Err(invalid("Conflicting score format and extension"));
    }
    let bytes = encode_score(abc, format.or(inferred).unwrap_or(ScoreFormat::Abc))?;
    if let Some(path) = path {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, bytes)?;
    } else {
        std::io::stdout().lock().write_all(&bytes)?;
    }
    Ok(())
}

fn describe(path: &Path, detail: bool) -> Result<Value> {
    let session = Session::open(path)?;
    let mut value = json::object([
        ("session", path.display().to_string().into()),
        ("caption", session.caption.into()),
        ("duration", (session.tokens.len() as f64 / 25.).into()),
        ("music_tokens", session.tokens.len().into()),
    ]);
    if detail && let Value::Object(map) = &mut value {
        map.insert("lyrics".into(), session.lyrics.into());
        map.insert("plan".into(), session.plan.map_or(Value::Null, Value::from));
        map.insert(
            "score".into(),
            session.score.map_or(Value::Null, Value::from),
        );
    }
    Ok(value)
}

pub fn execute(args: &[String]) -> Result<()> {
    let mut it = args[1..].iter();
    let mut source = None;
    let mut output = None;
    let mut format = None;
    while let Some(arg) = it.next() {
        let mut next = || {
            it.next()
                .ok_or_else(|| invalid(format!("Missing value after {arg}")))
        };
        match arg.as_str() {
            "-o" | "--output" => output = Some(Path::new(next()?)),
            "--format" | "--score-format" if args[0] == "export-score" => {
                format = Some(next()?.parse()?)
            }
            "--json" if matches!(args[0].as_str(), "list" | "show") => {}
            "--local-files-only" => {}
            s if source.is_none() && !s.starts_with('-') => source = Some(Path::new(s)),
            _ => return Err(invalid(format!("Unexpected argument {arg}"))),
        }
    }
    let src = source.ok_or_else(|| invalid("Provide an input file or session directory"))?;
    match args[0].as_str() {
        "export-score" => {
            let abc = fs::read_to_string(if src.is_dir() {
                src.join("score.abc")
            } else {
                src.to_owned()
            })?;
            write_score(&abc, output, format)
        }
        "export" => {
            let dest =
                output.ok_or_else(|| invalid("Provide -o FILE.wav, FILE.flac or FILE.m4a"))?;
            let path = if src.is_dir() {
                recording(src)?
            } else {
                src.to_owned()
            };
            let audio = native::audio::read_stereo(&path, RATE as u32, Some(RATE * 600 + 1))?;
            if audio.rows > RATE * 600 {
                return Err(invalid("Recording exceeds 600 seconds"));
            }
            save_audio(dest, &audio, false)
        }
        _ if output.is_some() => Err(invalid("list and show print JSON to stdout")),
        "show" => {
            println!("{}", json::stringify(&describe(src, true)?));
            Ok(())
        }
        "list" => {
            let mut paths = Vec::new();
            for entry in fs::read_dir(src)? {
                let path = entry?.path();
                if path.join("tokens.json").is_file() {
                    paths.push(path)
                }
            }
            paths.sort();
            let items = paths
                .iter()
                .map(|p| describe(p, false))
                .collect::<Result<_>>()?;
            println!("{}", json::stringify(&Value::Array(items)));
            Ok(())
        }
        _ => unreachable!(),
    }
}

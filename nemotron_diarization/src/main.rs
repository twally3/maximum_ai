use native::{
    invalid,
    json::{self, Value},
};
#[cfg(any(feature = "parakeet", feature = "nemotron"))]
use nemotron_diarization::Recognizer;
use nemotron_diarization::{
    LoadOptions, Mode, Model, Result, SAMPLE_RATE, Segment, Segmenter, Word, releases, segments,
};
use std::{path::PathBuf, time::Instant};

fn help() -> String {
    let backend = if cfg!(feature = "metal") {
        "auto|cpu|metal"
    } else {
        "auto|cpu"
    };
    let mut asr = String::new();
    if let Some((default, _)) = RECOGNIZERS.first() {
        let choices = RECOGNIZERS
            .iter()
            .map(|(name, _)| *name)
            .collect::<Vec<_>>()
            .join("|");
        let usage = format!("--asr [{choices}]");
        asr = format!("  {usage:<27}Include speaker-labeled words (default {default})\n");
        #[cfg(feature = "nemotron")]
        asr.push_str("  --language TAG             Nemotron ASR language (default auto)\n");
    }
    format!(
        "Nemotron 3 Diarization

Usage: nemotron_diarization <audio-file> [options]
       nemotron_diarization - [options]  (stream 16 kHz mono PCM16 LE from stdin)
       nemotron_diarization download [options]

  --mode offline|low_latency|very_low_latency|ultra_low_latency
  --threshold P              Speaker activity probability (default 0.5)
{asr}  --json                     Emit JSON instead of text
  --backend {backend:<17}Compute backend (default auto)
  --model ID_OR_DIRECTORY    Pinned release or verified copy under models/
  --revision COMMIT          Require the pinned revision
  --local-files-only         Never download model files
  -h, --help                 Show this help"
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Asr {
    #[cfg(feature = "parakeet")]
    Parakeet,
    #[cfg(feature = "nemotron")]
    Nemotron,
}

// The first compiled recognizer is the default for a bare --asr.
const RECOGNIZERS: &[(&str, Asr)] = &[
    #[cfg(feature = "parakeet")]
    ("parakeet", Asr::Parakeet),
    #[cfg(feature = "nemotron")]
    ("nemotron", Asr::Nemotron),
];

fn select_asr(name: Option<&str>) -> Result<Asr> {
    let Some(name) = name else {
        return RECOGNIZERS
            .first()
            .map(|(_, asr)| *asr)
            .ok_or_else(|| invalid("--asr requires the 'parakeet' or 'nemotron' Cargo feature"));
    };
    RECOGNIZERS
        .iter()
        .find(|(key, _)| *key == name)
        .map(|(_, asr)| *asr)
        .ok_or_else(|| {
            invalid(format!(
                "--asr {name} requires the '{name}' Cargo feature. Rebuild with --features {name}"
            ))
        })
}

struct Args {
    source: PathBuf,
    load: LoadOptions,
    mode: Mode,
    threshold: f32,
    asr: Option<Asr>,
    #[cfg(feature = "nemotron")]
    language: String,
    json: bool,
}

fn parse(args: impl Iterator<Item = String>) -> Result<Args> {
    let mut args = args.peekable();
    let mut load = LoadOptions::default();
    let mut source = None;
    let mut mode = None;
    let mut threshold = 0.5f32;
    let mut asr = None;
    #[cfg(feature = "nemotron")]
    let mut language = None;
    let mut json = false;
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| invalid(format!("missing value for {arg}")))
        };
        match arg.as_str() {
            "--mode" => mode = Some(value()?.parse()?),
            "--threshold" => threshold = value()?.parse()?,
            "--asr" => {
                let name = args.next_if(|s| matches!(s.as_str(), "parakeet" | "nemotron"));
                asr = Some(select_asr(name.as_deref())?);
            }
            #[cfg(feature = "nemotron")]
            "--language" => language = Some(value()?),
            #[cfg(not(feature = "nemotron"))]
            "--language" => {
                return Err(invalid("--language requires the 'nemotron' Cargo feature"));
            }
            "--json" => json = true,
            "--backend" => load.backend = value()?.parse()?,
            "--model" => load.model = value()?.into(),
            "--revision" => load.revision = Some(value()?),
            "--local-files-only" => load.local_files_only = true,
            _ if (arg == "-" || !arg.starts_with('-')) && source.is_none() => {
                source = Some(PathBuf::from(arg))
            }
            _ => return Err(invalid(format!("unexpected argument {arg}"))),
        }
    }
    if !(0.0..=1.).contains(&threshold) {
        return Err(invalid("threshold must be between 0 and 1"));
    }
    #[cfg(feature = "nemotron")]
    if language.is_some() && asr != Some(Asr::Nemotron) {
        return Err(invalid("--language requires --asr nemotron"));
    }
    let source = source.ok_or_else(|| invalid(help()))?;
    if source.as_os_str() == "download" && asr.is_some() {
        return Err(invalid(
            "download caches only diarization weights, omit --asr",
        ));
    }
    let stdin = source.as_os_str() == "-";
    if stdin && asr.is_some() {
        return Err(invalid("--asr requires a complete audio file"));
    }
    let mode = mode.unwrap_or(if stdin {
        Mode::LowLatency
    } else {
        Mode::Offline
    });
    Ok(Args {
        source,
        load,
        mode,
        threshold,
        asr,
        #[cfg(feature = "nemotron")]
        language: language.unwrap_or_else(|| "auto".into()),
        json,
    })
}

fn segment_json(s: &Segment) -> Value {
    json::object([
        ("Start", s.start.into()),
        ("End", s.end.into()),
        ("Speaker", s.speaker.into()),
    ])
}

fn stream_pcm(args: &Args) -> Result<()> {
    use std::io::{self, Read, Write};
    let model = Model::from_options(&args.load)?;
    let mut stream = model.stream(args.mode);
    let mut segmenter = Segmenter::new(args.threshold)?;
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut emit = |segments: Vec<Segment>| -> Result<()> {
        for s in segments {
            if args.json {
                writeln!(output, "{}", json::stringify(&segment_json(&s)))?;
            } else {
                writeln!(
                    output,
                    "{:.2}\t{:.2}\tspeaker_{}",
                    s.start, s.end, s.speaker
                )?;
            }
        }
        output.flush()?;
        Ok(())
    };
    let mut bytes = [0u8; 4096];
    let mut pending = 0;
    loop {
        let n = input.read(&mut bytes[pending..])?;
        if n == 0 {
            break;
        }
        let (pairs, tail) = bytes[..pending + n].as_chunks::<2>();
        let audio: Vec<_> = pairs
            .iter()
            .map(|pair| i16::from_le_bytes(*pair) as f32 / 32768.)
            .collect();
        pending = tail.len();
        if let Some(&byte) = tail.first() {
            bytes[0] = byte;
        }
        emit(segmenter.feed(&stream.feed(&audio)?))?;
    }
    if pending != 0 {
        return Err(invalid("incomplete PCM16 sample"));
    }
    emit(segmenter.feed(&stream.finish()?))?;
    emit(segmenter.finish())
}

fn report(segments: &[Segment], words: Option<&[Word]>) -> Value {
    let segments = segments.iter().map(segment_json).collect();
    let mut entries = vec![("segments", Value::Array(segments))];
    if let Some(words) = words {
        entries.push((
            "words",
            Value::Array(
                words
                    .iter()
                    .map(|w| {
                        json::object([
                            ("Start", w.start.into()),
                            ("End", w.end.into()),
                            ("Speaker", w.speaker.map(Value::from).unwrap_or(Value::Null)),
                            ("Text", w.text.as_str().into()),
                        ])
                    })
                    .collect(),
            ),
        ));
    }
    json::object(entries)
}

fn run() -> Result<()> {
    if std::env::args()
        .skip(1)
        .any(|a| matches!(a.as_str(), "-h" | "--help"))
    {
        println!("{}", help());
        return Ok(());
    }
    let args = parse(std::env::args().skip(1))?;
    let load = &args.load;
    if args.source.as_os_str() == "download" {
        let dir = releases::resolve(&load.model, load.revision.as_deref(), load.local_files_only)?;
        println!("{}", dir.display());
        return Ok(());
    }
    if args.source.as_os_str() == "-" {
        return stream_pcm(&args);
    }
    let audio = native::audio::read_mono(&args.source, SAMPLE_RATE as u32, None)?;
    let t = Instant::now();
    let model = Model::from_options(load)?;
    eprintln!(
        "{} loaded in {:.3}s",
        model.backend_name(),
        t.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    let logits = model.logits(&audio, args.mode)?;
    let turns = segments(&logits, args.threshold)?;
    eprintln!(
        "{:?} diarization took {:.3}s for {:.3}s audio",
        args.mode,
        t.elapsed().as_secs_f64(),
        audio.len() as f64 / SAMPLE_RATE as f64
    );
    let words: Option<Vec<Word>> = match args.asr {
        None => None,
        #[cfg(feature = "nemotron")]
        Some(Asr::Nemotron) => {
            let asr = nemotron::Model::from_options(&nemotron::LoadOptions {
                local_files_only: load.local_files_only,
                backend: load.backend,
                ..Default::default()
            })?;
            Some(
                Recognizer::Nemotron {
                    model: &asr,
                    language: &args.language,
                }
                .transcribe(&audio, &logits, args.threshold)?,
            )
        }
        #[cfg(feature = "parakeet")]
        Some(Asr::Parakeet) => {
            let asr = parakeet::Parakeet::from_options(&parakeet::LoadOptions {
                local_files_only: load.local_files_only,
                backend: load.backend,
                ..Default::default()
            })?;
            Some(Recognizer::Parakeet(&asr).transcribe(&audio, &logits, args.threshold)?)
        }
    };
    if args.json {
        println!("{}", json::stringify(&report(&turns, words.as_deref())));
    } else {
        for s in turns {
            println!("{:.2}\t{:.2}\tspeaker_{}", s.start, s.end, s.speaker);
        }
        if let Some(words) = words {
            for w in words {
                let label = w
                    .speaker
                    .map_or_else(|| "unknown".into(), |i| format!("speaker_{i}"));
                println!("{:.3}\t{:.3}\t{label}\t{}", w.start, w.end, w.text);
            }
        }
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("[nemotron_diarization] {e}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn options(line: &str) -> Result<Args> {
        parse(line.split_whitespace().map(str::to_owned))
    }

    #[test]
    fn invalid_arguments_fail_before_loading() {
        for case in [
            "- --asr nemotron",
            "x --language en-US",
            "x --mode other",
            "x --threshold NaN",
            "x --asr invalid",
            "- --asr",
            "download --asr",
            "x --backend bad",
            "x y",
            "--model --json",
        ] {
            assert!(options(case).is_err(), "{case}");
        }
    }

    #[test]
    fn transcription_is_opt_in_and_uses_the_compiled_default() -> Result<()> {
        assert_eq!(options("clip.wav")?.asr, None);
        #[cfg(feature = "parakeet")]
        let expected = Some(Asr::Parakeet);
        #[cfg(all(not(feature = "parakeet"), feature = "nemotron"))]
        let expected = Some(Asr::Nemotron);
        #[cfg(not(any(feature = "parakeet", feature = "nemotron")))]
        let expected: Option<Asr> = None;
        assert_eq!(help().contains("--asr"), expected.is_some());
        for line in ["clip.wav --asr", "--asr clip.wav", "clip.wav --asr --json"] {
            let parsed = options(line);
            if expected.is_some() {
                assert_eq!(parsed?.asr, expected);
            } else {
                assert!(parsed.err().unwrap().to_string().contains("Cargo feature"));
            }
        }
        Ok(())
    }
    #[test]
    fn named_recognizers_and_language_match_features() -> Result<()> {
        for (name, available) in [
            ("parakeet", cfg!(feature = "parakeet")),
            ("nemotron", cfg!(feature = "nemotron")),
        ] {
            let parsed = options(&format!("clip.wav --asr {name}"));
            assert_eq!(parsed.is_ok(), available);
            if !available {
                assert!(
                    parsed
                        .err()
                        .unwrap()
                        .to_string()
                        .contains(&format!("--features {name}"))
                );
            }
        }
        #[cfg(feature = "parakeet")]
        assert_eq!(options("clip.wav --asr parakeet")?.asr, Some(Asr::Parakeet));
        #[cfg(feature = "nemotron")]
        assert_eq!(options("clip.wav --asr nemotron")?.asr, Some(Asr::Nemotron));
        assert_eq!(help().contains("--language"), cfg!(feature = "nemotron"));
        assert_eq!(
            options("clip.wav --asr nemotron --language en-US").is_ok(),
            cfg!(feature = "nemotron")
        );
        assert!(options("clip.wav --asr parakeet --language en-US").is_err());
        Ok(())
    }
}

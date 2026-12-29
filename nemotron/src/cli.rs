use crate::{
    Backend, LoadOptions, Model, Result, audio::read_wav, microphone, recognizer::CONTEXTS,
};
use std::time::Instant;

const HELP: &str = "Usage: nemotron [MODEL.gguf] AUDIO.wav [OPTIONS]
       nemotron --live [MODEL.gguf] [OPTIONS]

File input: 16 kHz mono PCM16 or float32 WAV
  --stream                 Force streaming and print partial results
  --word-times             Print word start and end times in milliseconds
  --live                   Transcribe a microphone until Ctrl-C
  --device N               Select microphone index (-1 for default)
  --seconds N              Stop microphone capture after N seconds
  --list-devices           List microphone inputs
  --list-gpus              List Metal devices
  --language CODE          Language prompt (default auto)
  --right-ctx N            Streaming context: 0, 1 (default), 3, 6, 13 or -1 for preset
                           Also applies when long files switch to streaming
  --backend auto|cpu|metal Select encoder backend (default auto)
  --gpu -1|N               Force CPU or a specific Metal device
  --model ID|DIR           Hub ID or verified local checkpoint under models/
  --revision REV           Checkpoint revision (default pinned release)
  --gguf FILE              GGUF filename for an alternate release
  --local-files-only       Disable checkpoint downloads
  -h, --help               Show this help";

#[derive(Default)]
struct Args {
    load: LoadOptions,
    wav: Option<String>,
    language: String,
    context: i32,
    stream: bool,
    words: bool,
    device: Option<usize>,
    seconds: Option<f64>,
}

impl Args {
    fn parse(mut args: impl Iterator<Item = String>, live: bool) -> Result<Self> {
        let mut opts = Self {
            language: "auto".into(),
            context: 1,
            ..Default::default()
        };
        let mut paths = Vec::new();
        let mut model = None;
        let mut backend = None;
        let mut gpu = None;
        while let Some(flag) = args.next() {
            let mut value = || {
                args.next()
                    .filter(|s| !s.starts_with("--"))
                    .ok_or_else(|| native::invalid(format!("{flag} needs a value")))
            };
            match flag.as_str() {
                "--model" => model = Some(value()?),
                "--revision" => opts.load.revision = Some(value()?),
                "--gguf" => opts.load.gguf = Some(value()?),
                "--local-files-only" => opts.load.local_files_only = true,
                "--backend" => backend = Some(value()?.parse::<Backend>()?),
                "--gpu" => gpu = Some(value()?.parse::<i32>()?),
                "--language" => opts.language = value()?,
                "--right-ctx" | "--right-context" => {
                    opts.context = value()?.parse()?;
                    if opts.context != -1 && !CONTEXTS.contains(&(opts.context as usize)) {
                        return Err("Expected right context -1, 0, 1, 3, 6 or 13".into());
                    }
                }
                "--live" if live => {}
                "--stream" if !live => opts.stream = true,
                "--word-times" if !live => opts.words = true,
                "--device" if live => {
                    let n = value()?.parse::<i32>()?;
                    if n < -1 {
                        return Err("Invalid input device".into());
                    }
                    opts.device = usize::try_from(n).ok();
                }
                "--seconds" if live => {
                    let seconds = value()?.parse::<f64>()?;
                    if !seconds.is_finite() || seconds <= 0. {
                        return Err("--seconds must be finite and positive".into());
                    }
                    opts.seconds = Some(seconds);
                }
                flag if flag.starts_with('-') => {
                    return Err(format!("Unknown option {flag}").into());
                }
                _ => paths.push(flag),
            }
        }
        if let Some(index) = gpu {
            if index < -1 {
                return Err("Expected --gpu -1 or a nonnegative index".into());
            }
            let selected = if index == -1 {
                Backend::Cpu
            } else {
                Backend::Metal
            };
            if backend.is_some_and(|b| b != Backend::Auto && b != selected) {
                return Err("--backend and --gpu conflict".into());
            }
            backend = Some(selected);
            opts.load.gpu = usize::try_from(index).ok();
        }
        opts.load.backend = backend.unwrap_or_default();
        if !live {
            opts.wav = Some(paths.pop().ok_or("WAV input required (see --help)")?);
        }
        if !paths.is_empty() {
            if paths.len() != 1 || model.is_some() || !paths[0].ends_with(".gguf") {
                return Err("Expected at most one positional GGUF path".into());
            }
            model = paths.pop();
        }
        if let Some(model) = model {
            opts.load.model = model.into();
        }
        Ok(opts)
    }
}

pub fn file_main() -> Result<()> {
    run(false)
}

pub fn live_main() -> Result<()> {
    run(true)
}

fn run(live_example: bool) -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.iter().any(|s| s == "--help" || s == "-h") || (args.is_empty() && !live_example) {
        println!("{HELP}");
        return Ok(());
    }
    if args.iter().any(|s| s == "--list-devices") {
        for (i, (_, name)) in microphone::devices()?.iter().enumerate() {
            println!("{i}: {name}");
        }
        return Ok(());
    }
    if args.iter().any(|s| s == "--list-gpus") {
        #[cfg(feature = "metal")]
        for (i, name) in crate::metal::devices().iter().enumerate() {
            println!("{i}: {name}");
        }
        #[cfg(not(feature = "metal"))]
        eprintln!("Built without the 'metal' feature");
        return Ok(());
    }
    let live = live_example || args.iter().any(|s| s == "--live");
    let opts = Args::parse(args.into_iter(), live)?;
    let audio = opts.wav.as_ref().map(read_wav).transpose()?;
    if audio.as_ref().is_some_and(Vec::is_empty) {
        return Err("WAV contains no samples".into());
    }
    let start = Instant::now();
    let model = Model::from_options(&opts.load)?;
    eprintln!(
        "Model verified and loaded in {:.3}s on {:?}",
        start.elapsed().as_secs_f64(),
        model.backend()
    );
    let right = Some(usize::try_from(opts.context).unwrap_or(model.cfg.right));
    let Some(audio) = audio else {
        return microphone::listen(
            model.stream(&opts.language, right)?,
            opts.device,
            opts.seconds,
        );
    };
    let start = Instant::now();
    let result = if opts.stream {
        let mut stream = model.stream(&opts.language, right)?;
        let mut previous = String::new();
        for chunk in audio.chunks(1600) {
            let p = stream.feed(chunk)?;
            if p.text != previous {
                eprint!("\r{}", p.text);
                previous = p.text;
            }
        }
        eprintln!();
        stream.finish()?
    } else {
        model.transcribe_with_context(&audio, &opts.language, right)?
    };
    let elapsed = start.elapsed().as_secs_f64();
    println!("{}", result.text);
    if opts.words {
        for word in result.words {
            println!(
                "{:.0}\t{:.0}\t{}",
                word.start * 1000.,
                word.end * 1000.,
                word.text
            );
        }
    }
    let duration = audio.len() as f64 / 16000.;
    eprintln!(
        "Language: {} | {elapsed:.3}s for {duration:.3}s audio (RTF {:.4})",
        result.languages.join(", "),
        elapsed / duration
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str, live: bool) -> Result<Args> {
        Args::parse(line.split_whitespace().map(String::from), live)
    }

    #[test]
    fn file_and_live_share_checkpoint_and_compute_options() -> Result<()> {
        let file = parse(
            "models/export/model.gguf speech.wav --stream --right-context -1 --gpu -1 --word-times --local-files-only",
            false,
        )?;
        assert_eq!(file.load.model.to_str(), Some("models/export/model.gguf"));
        assert!(file.load.local_files_only && file.words && file.stream);
        assert_eq!(file.context, -1);
        assert_eq!(file.load.backend, Backend::Cpu);
        let live = parse(
            "--device 2 --language en-US --seconds 1.5 --model org/model --revision v1 --gguf speech.gguf --gpu 1 --right-ctx 13",
            true,
        )?;
        assert_eq!(live.load.backend, Backend::Metal);
        assert_eq!(live.load.gpu, Some(1));
        assert_eq!(live.load.revision.as_deref(), Some("v1"));
        assert_eq!(live.load.gguf.as_deref(), Some("speech.gguf"));
        assert_eq!(live.device, Some(2));
        assert_eq!(live.seconds, Some(1.5));
        assert_eq!(live.context, 13);
        assert_eq!(live.language, "en-US");
        Ok(())
    }

    #[test]
    fn rejects_invalid_options_before_loading_or_capturing() {
        for line in [
            "speech.wav --backend cpu --gpu 0",
            "speech.wav --language",
            "speech.wav --right-context 2",
            "speech.wav --gpu -2",
            "model.gguf speech.wav --model another/export",
            "--stream",
        ] {
            assert!(parse(line, false).is_err(), "{line}");
        }
        for line in [
            "--seconds NaN",
            "--seconds -1",
            "--device -2",
            "--word-times",
        ] {
            assert!(parse(line, true).is_err(), "{line}");
        }
    }
}

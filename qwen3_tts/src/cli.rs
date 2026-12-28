use qwen3_tts::{
    Audio, AudioCodes, GenerationOptions, ModelOptions, Qwen3TTSModel, Qwen3TTSTokenizer, Result,
    Source, Voice, audio::Playback, invalid, json,
};
use std::{collections::BTreeMap, fs, path::Path, time::Instant};

const HELP: &str = "Qwen3-TTS speech synthesis and 12 Hz codec

Usage: qwen3_tts COMMAND [OPTIONS] --output NEW_DIRECTORY

  clone         --reference AUDIO --reference-text TEXT --text TEXT
                Use --x-vector-only in place of --reference-text for speaker-only cloning.
                Use --play in place of --output to stream audio to the device.
  custom-voice  --speaker NAME --text TEXT [--instruction TEXT]
  voice-design  --instruction TEXT --text TEXT
  encode        --input AUDIO    Write codes.json
  decode        --input JSON     Read codes.json and write audio.wav

Speech options:
  --language NAME         Default Auto
  --seed N                Fix the random stream for this request
  --max-new-tokens N      Generation limit, at least 2
  --progress              Report generated frames
  --model ID_OR_PATH      Override the speech model for this command
  --revision REV          Select a speech model revision

Common options:
  --tokenizer ID_OR_PATH  Override the speech tokenizer
  --tokenizer-revision REV
  --backend auto|cpu|metal
  --local-files-only      Require verified local checkpoints
  --output DIRECTORY      Fresh directory for audio.wav or codes.json
  --help                  Show this message";

type Flags = BTreeMap<String, String>;
fn required<'a>(flags: &'a Flags, key: &str) -> Result<&'a str> {
    flags
        .get(key)
        .map(String::as_str)
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| invalid(format!("Missing {key}")))
}

fn parse(command: &str, mut args: impl Iterator<Item = String>) -> Result<Flags> {
    let mut allowed = vec![
        "--backend",
        "--local-files-only",
        "--output",
        "--tokenizer",
        "--tokenizer-revision",
    ];
    let speech = !matches!(command, "encode" | "decode");
    if speech {
        allowed.extend([
            "--text",
            "--language",
            "--progress",
            "--seed",
            "--max-new-tokens",
            "--model",
            "--revision",
        ]);
    }
    match command {
        "clone" => allowed.extend([
            "--reference",
            "--reference-text",
            "--x-vector-only",
            "--play",
        ]),
        "custom-voice" => allowed.extend(["--speaker", "--instruction"]),
        "voice-design" => allowed.push("--instruction"),
        "encode" | "decode" => allowed.push("--input"),
        _ => return Err(invalid(format!("Unknown command {command}. See --help"))),
    }
    let mut flags = Flags::new();
    while let Some(key) = args.next() {
        if !allowed.contains(&key.as_str()) {
            return Err(invalid(format!("Unexpected option {key} for {command}")));
        }
        let value = match key.as_str() {
            "--local-files-only" | "--progress" | "--x-vector-only" | "--play" => String::new(),
            _ => args
                .next()
                .filter(|v| !v.starts_with("--") && !v.trim().is_empty())
                .ok_or_else(|| invalid(format!("Missing value for {key}")))?,
        };
        if flags.insert(key.clone(), value).is_some() {
            return Err(invalid(format!("Duplicate {key}")));
        }
    }
    if flags.contains_key("--play") == flags.contains_key("--output") {
        return Err(invalid(if command == "clone" {
            "Specify exactly one of --output or --play"
        } else {
            "Missing --output"
        }));
    }
    if speech {
        required(&flags, "--text")?;
    }
    match command {
        "clone" => {
            required(&flags, "--reference")?;
            if flags.contains_key("--reference-text") == flags.contains_key("--x-vector-only") {
                return Err(invalid(
                    "Specify exactly one of --reference-text or --x-vector-only",
                ));
            }
        }
        "custom-voice" => {
            required(&flags, "--speaker")?;
        }
        "voice-design" => {
            required(&flags, "--instruction")?;
        }
        _ => {
            required(&flags, "--input")?;
        }
    }
    Ok(flags)
}

fn progress(frame: usize, _: &[usize]) {
    if frame == 1 || frame.is_multiple_of(50) {
        eprintln!("Generated {frame} acoustic frames");
    }
}

pub fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_default();
    if matches!(command.as_str(), "" | "--help" | "-h")
        || std::env::args()
            .skip(2)
            .any(|v| matches!(v.as_str(), "--help" | "-h"))
    {
        println!("{HELP}");
        return Ok(());
    }
    let flags = parse(&command, args)?;
    let source = |model: &str, revision: &str| Source {
        model: flags.get(model).map(Into::into),
        revision: flags.get(revision).cloned(),
    };
    let options = ModelOptions {
        voice: match command.as_str() {
            "custom-voice" => Voice::CustomVoice,
            "voice-design" => Voice::VoiceDesign,
            _ => Voice::Base,
        },
        source: source("--model", "--revision"),
        tokenizer: source("--tokenizer", "--tokenizer-revision"),
        backend: flags
            .get("--backend")
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or_default(),
        local_files_only: flags.contains_key("--local-files-only"),
    };
    let generation = GenerationOptions {
        seed: flags.get("--seed").map(|v| v.parse()).transpose()?,
        max_new_tokens: flags
            .get("--max-new-tokens")
            .map(|v| v.parse())
            .transpose()?,
        on_frame: flags.contains_key("--progress").then_some(progress),
        ..Default::default()
    };
    if generation.max_new_tokens.is_some_and(|n| n < 2) {
        return Err(invalid("--max-new-tokens must be at least 2"));
    }
    let output = flags.get("--output").map(Path::new);
    if let Some(path) = output
        && path.try_exists()?
    {
        return Err(invalid("Choose a fresh output directory"));
    }
    let start = Instant::now();
    let audio = match command.as_str() {
        "encode" => {
            let input = Audio::read(&flags["--input"])?;
            let codec = Qwen3TTSTokenizer::load(&options)?;
            let codes = codec.encode(&input)?;
            let rows = codes
                .data
                .chunks_exact(codes.quantizers)
                .map(json::ids)
                .collect();
            let value = json::object([("audio_codes", json::Value::Array(rows))]);
            let path = destination(output.unwrap(), "codes.json")?;
            json::write(&path, &value)?;
            println!("{}", path.display());
            return Ok(());
        }
        "decode" => {
            let codes = AudioCodes::from_json(&json::read(&flags["--input"])?)?;
            Qwen3TTSTokenizer::load(&options)?.decode(&codes)?
        }
        _ => {
            let language = flags.get("--language").map_or("Auto", String::as_str);
            let instruction = flags.get("--instruction").map_or("", String::as_str);
            let text = flags["--text"].as_str();
            let reference = flags.get("--reference").map(Audio::read).transpose()?;
            let model = Qwen3TTSModel::load(&options)?;
            let mut waves = match options.voice {
                Voice::Base => {
                    let transcript = flags.get("--reference-text").map_or("", String::as_str);
                    let prompts = model.create_voice_clone_prompt(
                        &[reference.unwrap()],
                        &[transcript],
                        &[flags.contains_key("--x-vector-only")],
                    )?;
                    if flags.contains_key("--play") {
                        let mut playback =
                            Playback::new(model.speech_tokenizer.output_sample_rate)?;
                        model.stream_voice_clone_with_prompt(
                            text,
                            language,
                            &prompts[0],
                            &generation,
                            |chunk| playback.enqueue(&chunk),
                        )?;
                        return playback.finish();
                    }
                    model.generate_voice_clone_with_prompt(
                        &[text],
                        &[language],
                        &prompts,
                        &generation,
                    )?
                }
                Voice::CustomVoice => model.generate_custom_voice(
                    &[text],
                    &[language],
                    &[&flags["--speaker"]],
                    &[instruction],
                    &generation,
                )?,
                Voice::VoiceDesign => model.generate_voice_design(
                    &[text],
                    &[language],
                    &[instruction],
                    &generation,
                )?,
            };
            waves.pop().ok_or_else(|| invalid("No speech generated"))?
        }
    };
    let path = destination(output.unwrap(), "audio.wav")?;
    audio.write_wav(&path)?;
    println!(
        "{} ({:.2}s of audio, {:.2}s including loading)",
        path.display(),
        audio.samples.len() as f64 / audio.sample_rate as f64,
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn destination(directory: &Path, filename: &str) -> Result<std::path::PathBuf> {
    if let Some(parent) = directory.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(directory)?;
    Ok(directory.join(filename))
}

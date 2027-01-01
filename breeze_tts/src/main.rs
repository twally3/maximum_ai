#![forbid(unsafe_code)]
mod server;
use breeze_tts::*;
use native::{invalid, json};
use std::{
    io::{Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const HELP: &str = r#"Breeze TTS 2
  breeze_tts download [MODEL]
  breeze_tts [generate|codes] [MODEL] --text TEXT [--output PATH]
  breeze_tts continue [MODEL] --ref-audio FILE --ref-text TRANSCRIPT --text NEW_WORDS
                      [--drop-last-frame] [--omit-reference] [--output PATH]
  breeze_tts dialogue [MODEL] --script FILE.json [--output PATH] [--save-session FILE.json]
                      [--import-wav FILE --turn-ends 40,100,130]
  breeze_tts regenerate [MODEL] --session FILE.json --turn N [--line-only]
                        [--text TEXT] [--instruction TEXT] [--cfg-scale N] [--seed N]
                        [--performance NAME] [--negative-performance NAME]
                        [--output PATH] [--save-session FILE.json]
  breeze_tts serve [MODEL] [--host 127.0.0.1] [--port 7860]

MODEL defaults to BreezeBlue/Breeze-TTS-2. Also accepts --model PATH under models/.
  --local-files-only   --revision PINNED_COMMIT   --backend auto|cpu|metal
  --instruction TEXT   --speaker S0   --ref-audio FILE --ref-text TRANSCRIPT
  Repeat --ref-audio with --ref-text or --ref-text-file PATH for generate or codes.
  --performance-audio FILE --performance-text TEXT (or --performance-text-file PATH)
  --negative-performance-audio FILE --negative-performance-text TEXT
                                    (or --negative-performance-text-file PATH)
  --seed 42   --cfg-scale 1   --max-new-tokens 1500   --repetition-penalty 1.1
  --temperature 0.9   --top-k 50   --top-p 1   --greedy
  --cfg-scale-ref N --cfg-scale-ins N   (dual guidance)
  --[no-]fast-all   --[no-]fast-text-encoder   --[no-]fast-backbone-prefill
  --[no-]fast-backbone-decode   --[no-]fast-depth-decoder   --[no-]fast-codec
Fast switches prewarm native inference stages. Generate writes streaming PCM16 WAV.
Continue includes the reference by default. --drop-last-frame removes its last
80 ms codec frame before generation. --omit-reference saves only the new speech.
Dialogue uses a speakers map (S0..S9, ref_audio and ref_text or ref_text_file)
or an ordered references array per speaker. Named performances can be selected
per turn with performance and negative_performance alongside instruction and cfg_scale.
Guides use one spare speaker ID. Contrasting guide lengths must match after encoding.
Turn numbers start at 1. Import uses cumulative 80 ms frame ends. Regenerate
inherits omitted settings. Use an empty performance name to clear it.
Keep the session JSON with its full WAV. --line-only outputs the replacement alone.
Paths in JSON are relative to the script. The frame budget covers the whole script.
BreezeBlue licenses the checkpoint and self-hosted outputs for research and non-commercial use."#;

#[derive(Default)]
struct Clips {
    audio: Vec<PathBuf>,
    text: Vec<String>,
}
impl Clips {
    fn push(&mut self, key: &str, value: String) -> Result<()> {
        if key.ends_with("-audio") {
            self.audio.push(value.into());
        } else if key.ends_with("-text-file") {
            self.text.push(
                std::fs::read_to_string(&value)
                    .map_err(|e| invalid(format!("transcript {value}: {e}")))?,
            );
        } else {
            self.text.push(value);
        }
        Ok(())
    }
    fn check(&self, name: &str) -> Result<()> {
        if self.audio.len() != self.text.len() || self.text.iter().any(|t| t.trim().is_empty()) {
            return Err(invalid(format!(
                "provide one --{name}-text or --{name}-text-file per --{name}-audio"
            )));
        }
        for file in &self.audio {
            if !file.is_file() {
                return Err(invalid(format!("missing {name} audio {}", file.display())));
            }
        }
        Ok(())
    }
    fn prepare(self, model: &Breeze) -> Result<Vec<Reference>> {
        self.audio
            .into_iter()
            .zip(self.text)
            .map(|(audio, transcript)| VoiceFile { audio, transcript }.prepare(model))
            .collect()
    }
}
#[derive(Default)]
struct Cli {
    command: String,
    options: Options,
    g: Generation,
    fast: FastStages,
    continuation: Continuation,
    text: String,
    speaker: String,
    instruction: String,
    refs: Clips,
    positive: Clips,
    negative: Clips,
    save_session: Option<PathBuf>,
    session: Option<PathBuf>,
    import_wav: Option<PathBuf>,
    ends: Option<Vec<usize>>,
    edit: Option<TurnEdit>,
    line_only: bool,
    output: Option<PathBuf>,
    script: Option<PathBuf>,
    host: String,
    port: u16,
}
impl Cli {
    // Derive a distinct WAV for each saved session, including when an edit
    // also requests a standalone line. Never invalidate the source session.
    fn dialogue_output(&self, previous: Option<&DialogueSession>) -> Result<PathBuf> {
        let out = if let Some(path) = &self.output {
            path.clone()
        } else if let Some(path) = self.save_session.as_ref().or(self.session.as_ref()) {
            path.with_extension(if self.line_only {
                "line.wav"
            } else if self.save_session.is_some() {
                "wav"
            } else {
                "edited.wav"
            })
        } else {
            "outputs/breeze-dialogue.wav".into()
        };
        let mut outputs = vec![out.clone()];
        if let Some(save) = &self.save_session {
            outputs.push(save.clone());
            if self.line_only {
                outputs.push(save.with_extension("wav"));
            }
        }
        let mut paths = std::collections::BTreeSet::new();
        for input in [
            self.session.as_deref(),
            previous.and_then(DialogueSession::source_wav),
            self.import_wav.as_deref(),
            self.script.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            paths.insert(input.canonicalize()?);
        }
        for path in outputs {
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            std::fs::create_dir_all(parent)?;
            let resolved = if path.exists() {
                path.canonicalize()?
            } else {
                parent.canonicalize()?.join(
                    path.file_name()
                        .ok_or_else(|| invalid("expected output filename"))?,
                )
            };
            if !paths.insert(resolved) {
                return Err(invalid(format!(
                    "choose separate dialogue inputs and outputs: {}",
                    path.display()
                )));
            }
        }
        Ok(out)
    }

    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self> {
        let mut cli = Self {
            command: "generate".into(),
            speaker: "S0".into(),
            host: "127.0.0.1".into(),
            port: 7860,
            ..Default::default()
        };
        let mut all = None;
        let mut reference = None;
        let mut instruction = None;
        let mut first = true;
        let mut edit = TurnEdit::new(0);
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .ok_or_else(|| invalid(format!("missing value for {arg}")))
            };
            let flag = !arg.starts_with("--no-");
            match arg.replace("--no-fast-", "--fast-").as_str() {
                "download" | "generate" | "serve" | "codes" | "dialogue" | "continue"
                | "regenerate"
                    if first =>
                {
                    cli.command = arg
                }
                "--drop-last-frame" if cli.command == "continue" => {
                    cli.continuation.drop_last_frame = true
                }
                "--omit-reference" if cli.command == "continue" => {
                    cli.continuation.omit_reference = true
                }
                "--script" if cli.command == "dialogue" => cli.script = Some(value()?.into()),
                "--save-session" if matches!(cli.command.as_str(), "dialogue" | "regenerate") => {
                    cli.save_session = Some(value()?.into())
                }
                "--import-wav" if cli.command == "dialogue" => {
                    cli.import_wav = Some(value()?.into())
                }
                "--turn-ends" if cli.command == "dialogue" => {
                    cli.ends = Some(
                        value()?
                            .split(',')
                            .map(|s| s.trim().parse())
                            .collect::<std::result::Result<_, _>>()?,
                    )
                }
                "--session" if cli.command == "regenerate" => cli.session = Some(value()?.into()),
                "--turn" if cli.command == "regenerate" => edit.turn = value()?.parse()?,
                "--line-only" if cli.command == "regenerate" => cli.line_only = true,
                "--performance" if cli.command == "regenerate" => edit.performance = Some(value()?),
                "--negative-performance" if cli.command == "regenerate" => {
                    edit.negative_performance = Some(value()?)
                }
                "--text" if cli.command == "regenerate" => edit.text = Some(value()?),
                "--instruction" if cli.command == "regenerate" => edit.instruction = Some(value()?),
                "--cfg-scale" if cli.command == "regenerate" => {
                    edit.cfg_scale = Some(value()?.parse()?)
                }
                "--seed" if cli.command == "regenerate" => edit.seed = Some(value()?.parse()?),
                "--max-new-tokens"
                | "--temperature"
                | "--top-p"
                | "--top-k"
                | "--greedy"
                | "--repetition-penalty"
                    if cli.command == "regenerate" =>
                {
                    return Err(invalid(format!("{arg} is inherited from the session")));
                }
                "--text" | "--speaker" | "--instruction" | "--cfg-scale-ref"
                | "--cfg-scale-ins"
                    if matches!(cli.command.as_str(), "dialogue" | "regenerate") =>
                {
                    return Err(invalid(format!(
                        "{arg} is not supported by {}",
                        cli.command
                    )));
                }
                "--model" => cli.options.model = Some(value()?.into()),
                "--revision" => cli.options.revision = Some(value()?),
                "--backend" => cli.options.backend = value()?.parse()?,
                "--local-files-only" => cli.options.local_files_only = true,
                "--host" => cli.host = value()?,
                "--port" => cli.port = value()?.parse()?,
                "--text" => cli.text = value()?,
                "--instruction" => cli.instruction = value()?,
                "--speaker" => cli.speaker = value()?,
                "--ref-audio" | "--ref-text" | "--ref-text-file"
                    if matches!(cli.command.as_str(), "generate" | "codes" | "continue") =>
                {
                    cli.refs.push(&arg, value()?)?
                }
                "--performance-audio" | "--performance-text" | "--performance-text-file"
                    if matches!(cli.command.as_str(), "generate" | "codes") =>
                {
                    cli.positive.push(&arg, value()?)?
                }
                "--negative-performance-audio"
                | "--negative-performance-text"
                | "--negative-performance-text-file"
                    if matches!(cli.command.as_str(), "generate" | "codes") =>
                {
                    cli.negative.push(&arg, value()?)?
                }
                "--output" => cli.output = Some(value()?.into()),
                "--cfg-scale" => cli.g.cfg_scale = value()?.parse()?,
                "--cfg-scale-ref" => reference = Some(value()?.parse()?),
                "--cfg-scale-ins" => instruction = Some(value()?.parse()?),
                "--max-new-tokens" => cli.g.max_new_tokens = value()?.parse()?,
                "--seed" => cli.g.seed = value()?.parse()?,
                "--repetition-penalty" => cli.g.backbone.repetition_penalty = value()?.parse()?,
                "--top-k" => {
                    cli.g.backbone.top_k = value()?.parse()?;
                    cli.g.depth.top_k = cli.g.backbone.top_k;
                }
                "--top-p" => {
                    cli.g.backbone.top_p = value()?.parse()?;
                    cli.g.depth.top_p = cli.g.backbone.top_p;
                }
                "--temperature" => {
                    cli.g.backbone.temperature = value()?.parse()?;
                    cli.g.depth.temperature = cli.g.backbone.temperature;
                }
                "--greedy" => {
                    cli.g.backbone.do_sample = false;
                    cli.g.depth.do_sample = false;
                }
                "--fast-all" => all = Some(flag),
                "--fast-text-encoder" => cli.fast.text_encoder = flag,
                "--fast-backbone-prefill" => cli.fast.backbone_prefill = flag,
                "--fast-backbone-decode" => cli.fast.backbone_decode = flag,
                "--fast-depth-decoder" => cli.fast.depth_decoder = flag,
                "--fast-codec" => cli.fast.codec = flag,
                a if !a.starts_with('-') && cli.options.model.is_none() => {
                    cli.options.model = Some(a.into())
                }
                _ => return Err(invalid(format!("unexpected argument {arg}"))),
            }
            first = false;
        }
        if let Some(on) = all {
            cli.fast = FastStages::all(on);
        }
        if cli.command == "dialogue" && cli.script.is_none() {
            return Err(invalid("dialogue requires --script FILE.json"));
        }
        cli.g.dual_cfg = match (reference, instruction) {
            (Some(a), Some(b)) => Some((a, b)),
            (None, None) => None,
            _ => return Err(invalid("set both dual guidance weights")),
        };
        if cli.command == "regenerate" {
            if cli.session.is_none() || edit.turn == 0 {
                return Err(invalid(
                    "regenerate requires --session and a one-based --turn",
                ));
            }
            cli.edit = Some(edit);
        }
        if cli.ends.is_some() != cli.import_wav.is_some()
            || (cli.import_wav.is_some() && cli.save_session.is_none())
        {
            return Err(invalid(
                "use --import-wav, --turn-ends and --save-session together",
            ));
        }
        if cli.command == "continue" && (cli.refs.audio.len() != 1 || cli.g.dual_cfg.is_some()) {
            return Err(invalid("continue requires one reference and ordinary CFG"));
        }
        if matches!(cli.command.as_str(), "generate" | "codes" | "continue") {
            cli.refs.check("ref")?;
            cli.positive.check("performance")?;
            cli.negative.check("negative-performance")?;
            let positive = cli.positive.audio.len();
            let negative = cli.negative.audio.len();
            if positive > 1
                || negative > positive
                || positive > 0
                    && (cli.refs.audio.is_empty()
                        || cli.g.dual_cfg.is_some()
                        || cli.speaker.trim().is_empty())
            {
                return Err(invalid(
                    "use one performance and optionally one negative performance with a labelled target voice and ordinary CFG",
                ));
            }
            if cli.g.cfg_scale <= 0. {
                return Err(invalid("--cfg-scale must be positive"));
            }
            cli.g.validate_for(
                &cli.text,
                &cli.instruction,
                !cli.refs.audio.is_empty(),
                negative == 1,
            )?;
        }
        Ok(cli)
    }
}

fn stream_wav(
    path: &Path,
    model: &Breeze,
    r: &Request,
    g: &Generation,
    chunk_frames: usize,
) -> Result<()> {
    let mut f = std::fs::File::create(path)?;
    f.write_all(b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0")?;
    f.write_all(&RATE.to_le_bytes())?;
    f.write_all(&(RATE * 2).to_le_bytes())?;
    f.write_all(b"\x02\0\x10\0data\0\0\0\0")?;
    let start = Instant::now();
    let mut size = 0u32;
    let result = model.stream_chunks(r, g, chunk_frames, |_, pcm| {
        if size == 0 {
            eprintln!(
                "first audio {:.1} ms",
                start.elapsed().as_secs_f64() * 1000.
            );
        }
        let data = pcm
            .iter()
            .flat_map(|x| ((x * 32768.).floor() as i16).to_le_bytes())
            .collect::<Vec<_>>();
        f.write_all(&data)?;
        size += data.len() as u32;
        Ok(())
    });
    f.seek(SeekFrom::Start(4))?;
    f.write_all(&(size + 36).to_le_bytes())?;
    f.seek(SeekFrom::Start(40))?;
    f.write_all(&size.to_le_bytes())?;
    result?;
    if size == 0 {
        return Err(invalid("model returned no audio"));
    }
    let duration = size as f64 / (2 * RATE) as f64;
    eprintln!(
        "{duration:.2} s audio, RTF {:.3}",
        start.elapsed().as_secs_f64() / duration
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>().into_iter();
    if args.len() == 0 || args.clone().any(|s| s == "--help" || s == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let c = Cli::parse(args)?;
    if c.command == "download" {
        println!(
            "{}",
            releases::resolve(
                c.options
                    .model
                    .as_deref()
                    .unwrap_or_else(|| releases::BREEZE.id.as_ref()),
                c.options.revision.as_deref(),
                c.options.local_files_only
            )?
            .display()
        );
        return Ok(());
    }
    let script = c.script.as_ref().map(DialogueScript::read).transpose()?;
    if let Some(script) = &script {
        script.validate(&c.g)?;
        for (speaker, voice) in script.references().chain(
            script
                .performances
                .iter()
                .map(|(name, v)| (name.as_str(), v)),
        ) {
            if !voice.audio.is_file() {
                return Err(invalid(format!(
                    "speaker {speaker} reference file not found: {}",
                    voice.audio.display()
                )));
            }
        }
    }
    let previous = c.session.as_ref().map(DialogueSession::load).transpose()?;
    let dialogue_output = (script.is_some() || previous.is_some())
        .then(|| c.dialogue_output(previous.as_ref()))
        .transpose()?;
    let start = Instant::now();
    let model = Breeze::load(&c.options)?;
    eprintln!(
        "{:?} loaded in {:.2} s",
        model.backend(),
        start.elapsed().as_secs_f64()
    );
    let start = Instant::now();
    model.warmup(c.fast)?;
    eprintln!("warmup {:.2} s", start.elapsed().as_secs_f64());
    if c.command == "serve" {
        return server::serve(model, &c.host, c.port, c.fast.chunk_frames());
    }
    if let Some(out) = dialogue_output {
        let start = Instant::now();
        let session = if let (Some(previous), Some(edit)) = (previous, &c.edit) {
            model.regenerate_turn(&previous, edit)?
        } else if let Some(script) = script {
            let dialogue = script.prepare(&model)?;
            if let (Some(path), Some(ends)) = (c.import_wav, &c.ends) {
                model.import_dialogue_session(&dialogue, &c.g, Audio::read(path)?, ends)?
            } else {
                model.generate_dialogue_session(&dialogue, &c.g)?
            }
        } else {
            return Err(invalid("missing dialogue or session"));
        };
        let duration = session.audio().samples.len() as f64 / RATE as f64;
        let elapsed = start.elapsed().as_secs_f64();
        if c.edit.is_none() && c.ends.is_none() {
            eprintln!(
                "turn ends {:?} frames, {duration:.2} s audio, RTF {:.3}",
                session.turn_ends(),
                elapsed / duration
            );
        } else {
            eprintln!(
                "turn ends {:?} frames, {duration:.2} s full audio, {elapsed:.2} s elapsed",
                session.turn_ends()
            );
        }
        if c.line_only {
            let turn = c
                .edit
                .as_ref()
                .ok_or_else(|| invalid("expected --turn"))?
                .turn;
            if let Some(save) = &c.save_session {
                session.save(save)?;
            }
            session.turn_audio(turn)?.write_wav(&out)?;
        } else if let Some(save) = &c.save_session {
            session.save_with_wav(save, &out)?;
        } else {
            session.audio().write_wav(&out)?;
        }
        if let Some(save) = c.save_session {
            println!("saved session {}", save.display());
        }
        println!("saved {}", out.display());
        return Ok(());
    }
    let mut r = Request::new(c.text);
    r.speaker = c.speaker;
    r.instruction = c.instruction;
    for reference in c.refs.prepare(&model)? {
        r = r.with_reference(reference);
    }
    if let Some(positive) = c.positive.prepare(&model)?.pop() {
        r.performance = Some(Performance {
            positive,
            negative: c.negative.prepare(&model)?.pop(),
        });
    }
    r.validate(&c.g)?;
    let codes = c.command == "codes";
    let out = c.output.unwrap_or_else(|| {
        if codes {
            "outputs/breeze.json"
        } else if c.command == "continue" {
            "outputs/breeze-continuation.wav"
        } else {
            "outputs/breeze.wav"
        }
        .into()
    });
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    if c.command == "continue" {
        let start = Instant::now();
        let audio = model.continue_speech(&r, &c.g, c.continuation)?;
        audio.write_wav(&out)?;
        eprintln!(
            "{:.2} s audio in {:?}",
            audio.samples.len() as f64 / RATE as f64,
            start.elapsed()
        );
    } else if codes {
        let start = Instant::now();
        let result = model.codes(&[r], &c.g)?;
        let data = json::Value::Array(
            result[0]
                .data
                .as_chunks::<16>()
                .0
                .iter()
                .map(|f| json::ids(f))
                .collect(),
        );
        json::write(&out, &json::object([("audio_codes", data)]))?;
        eprintln!("{} frames in {:?}", result[0].frames, start.elapsed());
    } else {
        stream_wav(&out, &model, &r, &c.g, c.fast.chunk_frames())?;
    }
    println!("saved {}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(s: &str) -> Result<Cli> {
        Cli::parse(s.split_whitespace().map(str::to_owned))
    }
    #[test]
    fn master_overrides_individual_switches() -> Result<()> {
        let c = parse("serve --fast-all --no-fast-codec")?;
        assert!(c.fast.depth_decoder);
        assert_eq!(c.fast.chunk_frames(), 1);
        let c = parse("serve --fast-depth-decoder --no-fast-all --fast-codec")?;
        assert!(!c.fast.depth_decoder);
        assert_eq!(c.fast.chunk_frames(), 2);
        Ok(())
    }
    #[test]
    fn dialogue_uses_script_and_shared_sampling_settings() -> Result<()> {
        let c = parse("dialogue --script lines.json --cfg-scale 2 --seed 91 --max-new-tokens 84")?;
        assert_eq!(c.script.as_deref(), Some(Path::new("lines.json")));
        assert_eq!(c.g.cfg_scale, 2.);
        assert_eq!(c.g.seed, 91);
        assert_eq!(c.g.max_new_tokens, 84);
        Ok(())
    }
    #[test]
    fn continuation_defaults_and_flags() -> Result<()> {
        let cmd = "continue --ref-audio Cargo.toml --ref-text Hello --text world";
        let c = parse(cmd)?;
        assert!(!c.continuation.drop_last_frame && !c.continuation.omit_reference);
        let c = parse(&format!("{cmd} --drop-last-frame --omit-reference"))?;
        assert!(c.continuation.drop_last_frame && c.continuation.omit_reference);
        assert!(parse(&format!("{cmd} --cfg-scale-ref 2 --cfg-scale-ins 3")).is_err());
        Ok(())
    }
    #[test]
    fn rejects_invalid_requests_without_model() {
        for args in [
            "generate",
            "continue --text hi",
            "continue --ref-audio Cargo.toml --ref-text hello",
            "continue --ref-audio Cargo.toml --text world",
            "continue --ref-text hello --text world",
            "generate --text hi --omit-reference",
            "generate --text hi --drop-last-frame",
            "dialogue",
            "dialogue --script lines.json --speaker S0",
            "dialogue --script lines.json --text override",
            "dialogue --script lines.json --cfg-scale-ref 2 --cfg-scale-ins 3",
            "generate --script lines.json --text hi",
            "--text hi --ref-text incomplete",
            "--text hi --ref-audio test.wav",
            "--text hi --cfg-scale 3",
            "--text hi --instruction soft --cfg-scale 0",
            "--text hi --max-new-tokens 1501",
            "--text hi --temperature NaN",
            "--text hi --backend cuda",
            "--text hi --cfg-scale-ref 4",
        ] {
            assert!(parse(args).is_err(), "{args}");
        }
    }
}

#[cfg(test)]
mod prompt_tests {
    use super::*;
    fn parse(s: &str) -> Result<Cli> {
        Cli::parse(s.split_whitespace().map(str::to_owned))
    }
    #[test]
    fn ordered_pairs_and_performance_files() -> Result<()> {
        let c = parse(
            "codes --text hello --ref-audio Cargo.toml --ref-text one --ref-audio README.md --ref-text-file Cargo.toml --performance-audio README.md --performance-text-file README.md --negative-performance-audio Cargo.toml --negative-performance-text other --cfg-scale 2",
        )?;
        assert_eq!(c.refs.text[0], "one");
        assert_eq!(c.refs.text[1], include_str!("../Cargo.toml"));
        assert_eq!(c.positive.text[0], include_str!("../README.md"));
        assert_eq!(c.negative.text[0], "other");
        assert_eq!(c.g.cfg_scale, 2.);
        Ok(())
    }
    #[test]
    fn regeneration_has_no_implicit_overrides() -> Result<()> {
        let c = parse(
            "regenerate --session take.json --turn 2 --line-only --seed 0 --performance fast --save-session new.json",
        )?;
        let edit = c.edit.unwrap();
        assert!(c.line_only);
        assert_eq!(edit.seed, Some(0));
        assert_eq!(edit.cfg_scale, None);
        assert_eq!(edit.text, None);
        assert_eq!(edit.instruction, None);
        let c = parse(
            "dialogue --script s.json --import-wav a.wav --turn-ends 5,12,15 --save-session a.json",
        )?;
        assert_eq!(c.ends.unwrap(), [5, 12, 15]);
        Ok(())
    }
    #[test]
    fn session_paths_are_distinct() -> Result<()> {
        let c = parse("dialogue --script Cargo.toml --save-session demo.session.json")?;
        assert_eq!(c.dialogue_output(None)?, Path::new("demo.session.wav"));
        let c =
            parse("regenerate --session Cargo.toml --turn 1 --save-session new.json --line-only")?;
        assert_eq!(c.dialogue_output(None)?, Path::new("new.line.wav"));
        for cmd in [
            "regenerate --session Cargo.toml --turn 1 --output ./Cargo.toml",
            "dialogue --script Cargo.toml --save-session take.json --output ./take.json",
            "regenerate --session Cargo.toml --turn 1 --line-only --output take.wav --save-session take.json",
        ] {
            assert!(parse(cmd)?.dialogue_output(None).is_err());
        }
        Ok(())
    }
    #[test]
    fn invalid_guides_and_session_options() {
        for s in [
            "generate --text hi --ref-audio Cargo.toml --ref-text hi --ref-text hello",
            "generate --text hi --ref-audio Cargo.toml --ref-text hi --negative-performance-audio Cargo.toml --negative-performance-text hi",
            "generate --text hi --performance-audio Cargo.toml --performance-text hi",
            "codes --text hi --ref-audio Cargo.toml --ref-text hi --performance-audio Cargo.toml",
            "continue --text hi --ref-audio Cargo.toml --ref-text hi --ref-audio Cargo.toml --ref-text hi",
            "dialogue --script s.json --import-wav a.wav",
            "regenerate --session a.json --turn 0",
            "regenerate --turn 2",
            "regenerate --session a.json --turn 1 --temperature 0.1",
            "generate --text hi --save-session a.json",
        ] {
            assert!(parse(s).is_err(), "{s}");
        }
    }
}

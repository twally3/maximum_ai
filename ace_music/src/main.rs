use native::{Result, invalid};

mod local;

const HELP: &str = r#"ACE Music v1 Flash • https://acemusic.ai
ace_music <generate|batch|plan|score|tokens|render|edit|encode|tokenize|lyrics|filter|decode|download> [CAPTION] [options]

retake     DIR --at SEC keeps a prefix and regenerates the ending
replace    DIR --from SEC --to SEC [--length SEC] [--next-line N]
remix      DIR CAPTION keeps the score and lyrics
rerender   DIR [--strength N] renders a saved composition again
reference  FILE --as voice|style [--start SEC] [--separate] --save DIR
separate   FILE_OR_DIR --out DIR [--model htdemucs|htdemucs-6s] [--stem NAME] [--json]
           --backend auto|cpu|metal        Write 48 kHz float WAVs (stems feature)
generate   Write a 48 kHz stereo song (alias run)
batch      FILE.json --out ROOT [--concurrency 1..4] [--stage plan|score|tokens|generate]
examples   List Flash examples [--json]. Select one with --example ID
  --count N --concurrency 1..4            Generate N takes under --out ROOT
plan       Print the model's plan
score      Print the ABC score or write -o FILE.mid or FILE.musicxml
list ROOT | show DIR                    Inspect saved sessions as JSON
export DIR_OR_AUDIO -o FILE             Convert to WAV, FLAC or M4A
export-score DIR_OR_ABC -o FILE         Convert ABC to MIDI or MusicXML
tokens     Print raw 25 Hz music codes as JSON
render     Synthesize --tokens FILE with CAPTION and optional --plan FILE
edit       Use --tokens and --latent with --from SEC --until SEC [--length SEC]
           Add --audio FILE to preserve original PCM outside the joins
encode     Import --audio FILE into --save DIR [--latent-only]
tokenize   Recover music codes from --latent FILE
lyrics     Transcribe --audio FILE into lines, with millisecond times in --json
filter     Apply the hiss filter to --audio FILE
decode     Decode --latent FILE (little-endian float32, 128 values per frame)
download   Verify and load the selected release [--audio-models]

  --lyrics TEXT | --lyrics-file PATH      Default instrumental
  --duration SECONDS --max-duration SEC   0.08 to 600, default automatic
  --seed N --loop-depth 1|2|3             Default random seed, depth 2
  --bpm N --keyscale KEY --timesignature M --language CODE
  --abc | --no-abc                        Generate an ABC score (default on)
  --score PATH | --score-prefix PATH | --cover FILE_OR_DIR
  --score-format abc|midi|musicxml        Score output format
  --score-output PATH                     Save a score with the audio
  --retime BPM                            Recount beats to preserve melody pace
  --score-semitones N --score-octaves N --speed N --melody-only --instrumental
  --plan PATH --plan-caption TEXT         Reuse plan or replace its caption
  --checkpoint FILE --resume FILE         Save or continue a music prefix
  --prefix PATH                           Retain JSON music codes
  --style PATH                            Prepared reference, recording or JSON codes
  --style-latent FILE --style-turn --no-style-slot
  --voice DIR | --voice TOKENS LATENT WORDS             Prepared clip and a UTF-8 lyrics file
  --plan-caption-file FILE                Read a replacement caption
  --style-as slot|turn|both               Select style conditioning
  --plan-caption-prompt                   Use the plan caption after planning
  --no-end                                Disable early music EOS
  --STAGE-temperature N --STAGE-top-k N --STAGE-top-p N
  --STAGE-penalty N --STAGE-window N       STAGE is plan, abc, or music
  --sampler midpoint|ab3|euler --steps N --cfg-scale N   Default midpoint, 32 steps
  --whole-song | --windowed | --fixed-window            Default whole song
  --redo 12|16|32                         Overlap margin in frames (default 16)
  --lora FILE SHA256 SCALE                Local language adapter
  --dit-lora FILE SHA256 SCALE            Local diffusion adapter
  --draft-text N --draft-music N          DSpark caps 0–8 (default 7 and 4, 0 and 0 disable)
  --bits 4|8|16                           Default 16 (BF16)
  --backend auto|metal --local-files-only
  --model ID_OR_PATH --revision COMMIT    Pinned release only
  -o, --output PATH                       WAV, FLAC, M4A or stage text. Use - for stdout
  --format wav|flac|m4a                   Select format for stdout or default path
  --out ROOT                              Create a session directory and print JSON
  -q, --quiet                             Suppress progress on stderr
  --staged                                Release LM before rendering the composition
  --voice-auto FILE --lyrics-audio FILE   Use Parakeet on isolated vocals
  --voice-mix FILE [--voice-lyrics PATH]  Extract vocals, then use supplied words or Parakeet
  --stem-model htdemucs|htdemucs-6s       Model for --voice-mix or reference --separate
  --stem-cache DIR                        Cache vocal WAVs (default outputs/ace_music/vocals)
  --voice-start SEC --style-start SEC     Override automatic clip selection
  --save DIR                              Save plan, ABC, codes and latent as available
  --strength N                            render with --latent for a variation (0,1]
  --style-audio FILE --voice-audio FILE WORDS    Up to 20 s of stereo context
  --hissyfilter N                         Strength 0–1, default 1 for filter
  --raw                                   Skip listening gain and soft clipping
  --json                                  Print a machine-readable summary"#;

fn main() {
    if let Err(e) = run() {
        eprintln!("ace_music: {e}");
        std::process::exit(1)
    }
}
fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|s| matches!(s.as_str(), "-h" | "--help")) {
        println!("{HELP}");
        return Ok(());
    }
    if args[0] == "separate" {
        #[cfg(feature = "stems")]
        return local::separate::run(&args[1..]);
        #[cfg(not(feature = "stems"))]
        return Err(invalid("Separation requires the stems feature"));
    }
    if args[0] == "examples" {
        let entries = ace_music::examples()?;
        if args.len() == 1 {
            for e in entries {
                println!("{}\t{}\t{}\t{}", e.id, e.language, e.family, e.style);
            }
        } else if args.len() == 2 && args[1] == "--json" {
            print!("{}", include_str!("../data/examples.json"));
        } else {
            return Err(invalid("Use examples [--json]"));
        }
        return Ok(());
    }
    if matches!(
        args[0].as_str(),
        "list" | "show" | "export-score" | "export"
    ) {
        return local::execute(&args);
    }
    #[cfg(feature = "metal")]
    {
        cli::execute(args)
    }
    #[cfg(not(feature = "metal"))]
    {
        Err(invalid("ACE requires the metal feature"))
    }
}
#[cfg(feature = "metal")]
mod cli {
    mod batch;
    mod record;
    use super::*;
    use ace_music::*;
    use native::json::{self, Value};
    use std::{
        fs,
        path::{Path, PathBuf},
        time::Instant,
    };

    fn codes(path: &str) -> Result<Vec<usize>> {
        let root = json::read(path)?;
        let data = root
            .optional("tokens")
            .unwrap_or(&root)
            .array()?
            .iter()
            .map(Value::usize)
            .collect::<Result<Vec<_>>>()?;
        validate_tokens(&data)?;
        Ok(data)
    }
    fn read_latent(path: String) -> Result<Vec<f32>> {
        let bytes = fs::read(path)?;
        if !bytes.len().is_multiple_of(512) {
            return Err(invalid("Incomplete latent row"));
        }
        let x: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect();
        validate_latent(&x)?;
        Ok(x)
    }
    fn write(path: &Path, bytes: &[u8]) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?
        }
        fs::write(path, bytes)?;
        Ok(())
    }
    fn save_prefix(
        path: &Path,
        r: &Request,
        plan: &str,
        score: Option<&str>,
        ids: &[usize],
    ) -> Result<()> {
        use std::io::Write;
        let data = json::stringify(&json::object([
            ("revision", releases::REVISION.into()),
            ("caption", r.caption.clone().into()),
            ("lyrics", r.lyrics.clone().into()),
            ("seed", r.seed.into()),
            ("duration", r.duration.map_or(Value::Null, Value::from)),
            ("abc", Value::Bool(r.abc)),
            ("plan", plan.into()),
            ("score", score.map_or(Value::Null, Value::from)),
            ("tokens", json::ids(ids)),
        ]));
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?
        }
        let tmp = path.with_file_name(format!(".ace-prefix-{}.tmp", std::process::id()));
        let mut file = fs::File::create_new(&tmp)?;
        let result = file
            .write_all(data.as_bytes())
            .and_then(|()| fs::rename(&tmp, path));
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        Ok(result?)
    }
    pub fn execute(args: Vec<String>) -> Result<()> {
        let mut args = args.into_iter();
        let command = args.next().unwrap();
        let action = command.as_str();
        let mut queue = batch::Queue::default();
        let mut dir = None;
        let cmd = match action {
            "batch" => {
                let file = args.next().ok_or_else(|| invalid("Use batch FILE.json"))?;
                queue.input = Some(if file == "-" {
                    std::io::read_to_string(std::io::stdin())?
                } else {
                    fs::read_to_string(file)?
                });
                "generate"
            }
            "retake" | "remix" | "rerender" | "replace" => {
                dir =
                    Some(PathBuf::from(args.next().ok_or_else(|| {
                        invalid("Provide a saved composition directory")
                    })?));
                match action {
                    "rerender" => "render",
                    "replace" => "edit",
                    _ => "generate",
                }
            }
            other => other,
        };
        if !matches!(
            cmd,
            "generate"
                | "run"
                | "plan"
                | "score"
                | "tokens"
                | "render"
                | "edit"
                | "decode"
                | "encode"
                | "tokenize"
                | "reference"
                | "lyrics"
                | "filter"
                | "download"
        ) {
            return Err(invalid("Unknown command. See --help"));
        }
        let mut c = Config::default();
        let mut example = None;
        let mut audio = None;
        let mut audio_format = None;
        let mut score_format = None;
        let mut score_output = None;
        let mut given_lyrics = false;
        let mut retained = None;
        let mut at = None;
        let mut reference_kind = None;
        let mut reference_start = None;
        let mut next_line = None;
        let mut voice_start = None;
        let mut style_start = None;
        let mut checkpoint = None;
        let mut resume = None;
        let mut explicit_seed = false;
        let mut quiet = false;
        let mut audio_models = false;
        let mut root = None;
        let mut lyrics_audio = None;
        let mut voice_audio = None;
        let mut mixed = false;
        let mut voice_lyrics = None;
        let mut stem_model = None;
        let mut stem_cache = None;
        let mut style_audio = None;
        let mut latent_only = false;
        let mut hiss = if cmd == "filter" { 1f32 } else { 0. };
        let mut tempo = None;
        let mut remix = ScoreEdit::default();
        let mut r = Request {
            seed: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos() as u32 as u64,
            ..Default::default()
        };
        let (mut output, mut save, mut cover, mut latent, mut tokens) =
            (None, None, None, None, None);
        let (mut raw, mut summary, mut steps) = (false, false, None);
        let (mut from, mut until, mut length, mut strength) = (None, None, None, None);
        while let Some(arg) = args.next() {
            let mut next = || {
                args.next()
                    .ok_or_else(|| invalid(format!("Missing value after {arg}")))
            };
            given_lyrics |= matches!(
                arg.as_str(),
                "--lyrics" | "--lyrics-file" | "--lyrics-audio"
            );
            match arg.as_str() {
                "--stage" if action == "batch" => queue.stage = next()?,
                "--concurrency" => queue.concurrency = Some(next()?.parse()?),
                "--count" if matches!(action, "generate" | "run") => {
                    queue.count = Some(next()?.parse()?)
                }
                "--example" => example = Some(next()?),
                "--score-output" => score_output = Some(PathBuf::from(next()?)),
                "--score-format" | "--format" if cmd == "score" || arg == "--score-format" => {
                    score_format = Some(next()?.parse::<ScoreFormat>()?)
                }
                "--format" => {
                    let format = next()?.to_ascii_lowercase();
                    if !matches!(format.as_str(), "wav" | "m4a" | "flac") {
                        return Err(invalid("Use wav, flac or m4a"));
                    }
                    audio_format = Some(format);
                }
                "--at" if action == "retake" => at = Some(next()?.parse()?),
                "--as" if cmd == "reference" => {
                    reference_kind = Some(match next()?.as_str() {
                        "style" => ReferenceKind::Style,
                        "voice" => ReferenceKind::Voice,
                        _ => return Err(invalid("Use --as style or voice")),
                    })
                }
                "--start" if cmd == "reference" => reference_start = Some(next()?.parse()?),
                "--next-line" if cmd == "edit" => next_line = Some(next()?.parse::<usize>()?),
                "--style-as" => {
                    (r.style_slot, r.style_turn) = match next()?.as_str() {
                        "turn" => (false, true),
                        "slot" => (true, false),
                        "both" => (true, true),
                        _ => return Err(invalid("Use --style-as slot, turn or both")),
                    }
                }
                "--plan-caption-file" => {
                    r.plan_caption = Some(
                        fs::read_to_string(next()?)?
                            .split_whitespace()
                            .collect::<Vec<_>>()
                            .join(" "),
                    )
                }
                "--voice-start" => voice_start = Some(next()?.parse()?),
                "--style-start" => style_start = Some(next()?.parse()?),
                "--audio-models" if cmd == "download" => audio_models = true,
                "--checkpoint" => checkpoint = Some(PathBuf::from(next()?)),
                "--resume" => resume = Some(PathBuf::from(next()?)),
                "-q" | "--quiet" => quiet = true,
                "--staged" => c.staged = true,
                "--out" => root = Some(PathBuf::from(next()?)),
                "--audio" => audio = Some(PathBuf::from(next()?)),
                "--latent-only" => latent_only = true,
                "--hissyfilter" => hiss = next()?.parse()?,
                "--style-audio" => style_audio = Some(PathBuf::from(next()?)),
                "--lyrics-audio" => lyrics_audio = Some(PathBuf::from(next()?)),
                "--separate" if cmd == "reference" => mixed = true,
                "--voice-lyrics" => voice_lyrics = Some(next()?),
                "--stem-model" => stem_model = Some(next()?),
                "--stem-cache" => stem_cache = Some(next()?),
                "--voice-auto" | "--voice-audio" | "--voice-mix" => {
                    if voice_audio.is_some() || r.voice.is_some() || cmd == "reference" {
                        return Err(invalid("Use one voice reference"));
                    }
                    mixed = arg == "--voice-mix";
                    let mut path = PathBuf::from(next()?);
                    if mixed && path.is_dir() {
                        path = local::recording(&path)?;
                    }
                    voice_audio = Some((
                        path,
                        if arg != "--voice-audio" {
                            None
                        } else {
                            Some(fs::read_to_string(next()?)?)
                        },
                    ))
                }
                "--caption" | "--description" => r.caption = next()?,
                "--lyrics" => r.lyrics = next()?,
                "--lyrics-file" => {
                    let file = next()?;
                    r.lyrics = if file == "-" {
                        std::io::read_to_string(std::io::stdin())?
                    } else {
                        fs::read_to_string(file)?
                    }
                }
                "--duration" => r.duration = Some(next()?.parse()?),
                "--max-duration" => r.max_duration = next()?.parse()?,
                "--seed" => {
                    explicit_seed = true;
                    let value = next()?;
                    if value.starts_with('-') && value.parse::<i64>()? < 0 {
                        explicit_seed = false;
                    } else {
                        r.seed = value.parse()?;
                    }
                }
                "--loop-depth" => r.loop_depth = next()?.parse()?,
                "--bpm" => r.bpm = Some(next()?.parse()?),
                "--keyscale" => r.keyscale = Some(next()?),
                "--timesignature" => r.timesignature = Some(next()?),
                "--language" => r.language = Some(next()?.trim().to_ascii_lowercase()),
                "--from" => from = Some(next()?.parse::<f64>()?),
                "--until" | "--to" => until = Some(next()?.parse::<f64>()?),
                "--length" => length = Some(next()?.parse::<f64>()?),
                "--strength" => strength = Some(next()?.parse::<f32>()?),
                "--abc" => r.abc = true,
                "--no-abc" => r.abc = false,
                "--score-prefix" => {
                    r.abc = true;
                    r.score_prefix = Some(fs::read_to_string(next()?)?);
                }
                "--score" => r.score = Some(fs::read_to_string(next()?)?),
                "--cover" | "--cover-audio" => {
                    let src = PathBuf::from(next()?);
                    if src.is_dir() && src.join("score.abc").is_file() {
                        r.score = Some(fs::read_to_string(src.join("score.abc"))?);
                    } else if src
                        .extension()
                        .is_some_and(|v| v.eq_ignore_ascii_case("abc"))
                    {
                        r.score = Some(fs::read_to_string(src)?);
                    } else {
                        let path = if src.is_dir() {
                            local::recording(&src)?
                        } else {
                            src
                        };
                        cover = Some(path.display().to_string());
                    }
                }
                "--plan" => r.plan = Some(fs::read_to_string(next()?)?),
                "--plan-caption" => {
                    r.plan_caption = Some(next()?.split_whitespace().collect::<Vec<_>>().join(" "))
                }
                "--prefix" => r.prefix = codes(&next()?)?,
                "--style" => {
                    let path = PathBuf::from(next()?);
                    if path.is_dir()
                        && let Ok(recording) = local::recording(&path)
                    {
                        style_audio = Some(recording);
                    } else if path.is_dir() {
                        r.style = codes(&path.join("tokens.json").to_string_lossy())?;
                        r.style_latent = Some(read_latent(
                            path.join("latent.f32").to_string_lossy().into_owned(),
                        )?);
                    } else if path.extension().is_some_and(|ext| ext == "json") {
                        r.style = codes(&path.to_string_lossy())?;
                    } else {
                        style_audio = Some(path);
                    }
                }
                "--plan-caption-prompt" => r.plan_caption_prompt = true,
                "--voice" => {
                    if voice_audio.is_some() || r.voice.is_some() || cmd == "reference" {
                        return Err(invalid("Use one voice reference"));
                    }
                    let path = PathBuf::from(next()?);
                    if path.is_dir()
                        && let Ok(recording) = local::recording(&path)
                    {
                        voice_audio = Some((recording, None));
                    } else if path.is_dir() {
                        r.voice = Some(Voice {
                            tokens: codes(&path.join("tokens.json").to_string_lossy())?,
                            latent: read_latent(
                                path.join("latent.f32").to_string_lossy().into_owned(),
                            )?,
                            lyrics: fs::read_to_string(path.join("voice.txt"))?,
                        });
                    } else if path.is_file() && path.extension().is_some_and(|ext| ext != "json") {
                        voice_audio = Some((path, None));
                    } else {
                        r.voice = Some(Voice {
                            tokens: codes(&path.to_string_lossy())?,
                            latent: read_latent(next()?)?,
                            lyrics: fs::read_to_string(next()?)?,
                        });
                    }
                }
                "--style-latent" => r.style_latent = Some(read_latent(next()?)?),
                "--style-turn" => r.style_turn = true,
                "--no-style-slot" => r.style_slot = false,
                "--score-semitones" => remix.semitones = next()?.parse()?,
                "--score-octaves" => remix.vocal_octaves = next()?.parse()?,
                "--retime" => tempo = Some(next()?.parse()?),
                "--speed" => remix.speed = Some(next()?.parse()?),
                "--melody-only" => remix.melody_only = true,
                "--instrumental" => remix.instrumental = true,
                "--no-end" => r.no_end = true,
                "--tokens" => tokens = Some(codes(&next()?)?),
                "--latent" => latent = Some(next()?),
                "--sampler" => r.render.set_sampler(&next()?)?,
                "--steps" => steps = Some(next()?.parse()?),
                "--cfg-scale" => r.render.cfg_scale = next()?.parse()?,
                "--whole-song" | "--windowed" | "--fixed-window" => {
                    r.render.whole_song = arg == "--whole-song";
                    r.render.fixed_window = arg == "--fixed-window";
                }
                "--redo" => r.render.redo = next()?.parse()?,
                "--lora" | "--dit-lora" => {
                    let adapter = Adapter {
                        file: next()?.into(),
                        sha256: next()?,
                        scale: next()?.parse()?,
                    };
                    if arg == "--lora" {
                        c.lora = Some(adapter)
                    } else {
                        c.dit_lora = Some(adapter)
                    }
                }
                "--draft-text" => c.draft_text = next()?.parse()?,
                "--draft-music" => c.draft_music = next()?.parse()?,
                "--bits" => c.bits = next()?.parse()?,
                "--backend" => c.backend = next()?.parse()?,
                "--local-files-only" => c.local_files_only = true,
                "--model" => c.model = next()?.into(),
                "--revision" => {
                    if next()? != releases::REVISION {
                        return Err(invalid("Only the pinned ACE revision is supported"));
                    }
                }
                "-o" | "--output" => output = Some(PathBuf::from(next()?)),
                "--save" => save = Some(PathBuf::from(next()?)),
                "--raw" => raw = true,
                "--json" => summary = true,
                s if !s.starts_with('-') && r.caption.is_empty() => r.caption = arg,
                s => {
                    let (stage, name) = s
                        .trim_start_matches("--")
                        .split_once('-')
                        .ok_or_else(|| invalid(format!("Unknown flag {s}")))?;
                    let sampling = match stage {
                        "abc" => &mut r.score_sampling,
                        "music" => &mut r.music_sampling,
                        "plan" => &mut r.plan_sampling,
                        _ => return Err(invalid(format!("Unknown flag {s}"))),
                    };
                    match name {
                        "temperature" => sampling.temperature = next()?.parse()?,
                        "top-k" => sampling.top_k = next()?.parse()?,
                        "top-p" => sampling.top_p = next()?.parse()?,
                        "penalty" => sampling.penalty = next()?.parse()?,
                        "window" => sampling.window = next()?.parse()?,
                        _ => return Err(invalid(format!("Unknown flag {s}"))),
                    }
                }
            }
        }
        if let Some(id) = example {
            if !r.caption.is_empty() || given_lyrics || queue.input.is_some() {
                return Err(invalid(
                    "Use --example without a separate caption or lyrics",
                ));
            }
            r = r.with_example(&id)?;
        }
        let batching = queue.input.is_some() || queue.count.is_some();
        if !batching && queue.concurrency.is_some() {
            return Err(invalid("Use --concurrency with batch or --count"));
        }
        if batching {
            if output.is_some()
                || save.is_some()
                || checkpoint.is_some()
                || resume.is_some()
                || score_output.is_some()
            {
                return Err(invalid("Use --out ROOT for batch outputs and checkpoints"));
            }
            queue.root = root
                .take()
                .unwrap_or_else(|| PathBuf::from("outputs/ace_music"));
            queue.normalize = !raw;
            queue.format = audio_format.clone().unwrap_or_else(|| "wav".into());
            queue.hiss = hiss;
            queue.score_format = score_format.take();
            queue.validate()?;
        }
        if let Some(dir) = dir {
            let saved = Session::open(&dir)?;
            if save.as_ref().is_some_and(|dst| dst == &dir)
                || resume.is_some()
                || tokens.is_some()
                || latent.is_some()
                || !r.prefix.is_empty()
            {
                return Err(invalid(
                    "Use the saved session as the only source and save into a different directory",
                ));
            }
            if !given_lyrics {
                r.lyrics = saved.lyrics.clone();
            }
            if cmd == "edit" && next_line.is_none() {
                next_line = Some(line_after_edit(&saved.lyrics, &r.lyrics));
            }
            if r.caption.is_empty() {
                if action == "remix" {
                    return Err(invalid("Provide a new description for the remix"));
                }
                r.caption = saved.caption.clone();
            }
            r.duration.get_or_insert(saved.tokens.len() as f64 / 25.);
            if action != "remix" && r.plan.is_none() {
                r.plan = saved.plan.clone();
            }
            let changed = matches!(action, "replace" | "retake")
                && (r.caption != saved.caption || r.lyrics != saved.lyrics);
            if changed && r.caption != saved.caption && r.plan_caption.is_none() {
                r.plan_caption = Some(r.caption.clone());
            }
            if !changed && r.score.is_none() && r.score_prefix.is_none() && cover.is_none() {
                r.score = saved.score.clone();
            }
            r.abc |= r.score.is_some();
            match action {
                "retake" => {
                    r.prefix = saved
                        .retake(at.ok_or_else(|| invalid("retake requires --at SEC"))?)?
                        .prefix;
                    if dir.join("latent.f32").is_file() && !r.prefix.is_empty() {
                        retained = Some((dir.join("latent.f32"), local::recording(&dir).ok()));
                    }
                }
                "remix" => {
                    if r.bpm.is_some() {
                        tempo = r.bpm.take();
                    }
                    if r.score.is_none() && r.score_prefix.is_none() && cover.is_none() {
                        let path = local::recording(&dir)?;
                        cover = Some(path.to_string_lossy().into_owned());
                    }
                }
                _ => {
                    tokens = Some(saved.tokens);
                    if cmd == "edit" || strength.is_some() {
                        latent = Some(dir.join("latent.f32").to_string_lossy().into_owned());
                    }
                    if cmd == "edit" && audio.is_none() {
                        audio = local::recording(&dir).ok();
                    }
                }
            }
        }
        if cmd == "reference" {
            let kind = reference_kind
                .ok_or_else(|| invalid("reference requires --as voice or --as style"))?;
            let mut path = PathBuf::from(&r.caption);
            if path.is_dir() {
                path = local::recording(&path)?;
            }
            if path.as_os_str().is_empty() || save.is_none() || output.is_some() {
                return Err(invalid("Use reference FILE --as voice|style --save DIR"));
            }
            match kind {
                ReferenceKind::Style => {
                    style_audio = Some(path);
                    style_start = reference_start;
                }
                ReferenceKind::Voice => {
                    voice_audio = Some((path, (!r.lyrics.is_empty()).then(|| r.lyrics.clone())));
                    voice_start = reference_start;
                }
            }
        }
        if mixed
            && !matches!(
                cmd,
                "reference" | "generate" | "run" | "tokens" | "score" | "plan"
            )
        {
            return Err(invalid(
                "A mixed voice reference requires a new composition or reference",
            ));
        }
        if !mixed && (voice_lyrics.is_some() || stem_model.is_some() || stem_cache.is_some()) {
            return Err(invalid(
                "Use --voice-mix or reference --as voice --separate for stem options",
            ));
        }
        #[cfg(feature = "stems")]
        let mut separation = stems::VoiceOptions::default();
        if mixed {
            #[cfg(not(feature = "stems"))]
            return Err(invalid("Mixed voice references require the stems feature"));
            #[cfg(feature = "stems")]
            {
                let (_, words) = voice_audio
                    .as_mut()
                    .ok_or_else(|| invalid("Use --separate with --as voice"))?;
                if let Some(file) = voice_lyrics {
                    if words.is_some() {
                        return Err(invalid("Supply only one set of reference lyrics"));
                    }
                    *words = Some(fs::read_to_string(file)?);
                }
                if let Some(name) = stem_model {
                    separation.variant = name.parse()?;
                }
                if let Some(dir) = stem_cache {
                    separation.cache = dir.into();
                }
            }
        }
        if (checkpoint.is_some() || resume.is_some()) && !matches!(cmd, "generate" | "run") {
            return Err(invalid("Use --checkpoint and --resume with generate"));
        }
        if cmd == "lyrics" {
            #[cfg(not(feature = "covers"))]
            return Err(invalid("Transcribing lyrics requires the covers feature"));
            #[cfg(feature = "covers")]
            {
                let path = audio.ok_or_else(|| invalid("lyrics requires --audio FILE"))?;
                if !quiet {
                    eprintln!("Transcribing lyrics");
                }
                let heard = recognize(path, c.local_files_only)?;
                let lines = lyric_lines(&heard.words);
                let text = if summary {
                    json::stringify(&Value::Array(
                        lines
                            .into_iter()
                            .map(|line| {
                                json::object([
                                    ("start_ms", u64::from(line.start_ms).into()),
                                    ("end_ms", u64::from(line.end_ms).into()),
                                    ("text", line.text.into()),
                                ])
                            })
                            .collect(),
                    ))
                } else {
                    lines
                        .into_iter()
                        .map(|line| line.text)
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                if let Some(dest) = output
                    && dest != Path::new("-")
                {
                    write(&dest, text.as_bytes())?;
                } else {
                    println!("{text}");
                }
                return Ok(());
            }
        }
        if let Some(path) = &resume {
            if r.plan.is_some() || r.score.is_some() || cover.is_some() || !r.prefix.is_empty() {
                return Err(invalid("Resume provides the plan, score and prefix"));
            }
            let state = json::read(path)?;
            if state.get("revision")?.string()? != releases::REVISION {
                return Err(invalid("Incompatible ACE checkpoint"));
            }
            if !explicit_seed {
                r.seed = state.get("seed")?.u64()?;
            }
            if r.caption.is_empty() {
                r.caption = state.get("caption")?.string()?.into()
            }
            if !given_lyrics {
                r.lyrics = state.get("lyrics")?.string()?.into()
            }
            r.plan = Some(state.get("plan")?.string()?.into());
            r.abc = state.get("abc")?.boolean()?;
            if let Value::String(s) = state.get("score")? {
                r.score = Some(s.clone())
            }
            r.prefix = state
                .get("tokens")?
                .array()?
                .iter()
                .map(Value::usize)
                .collect::<Result<Vec<_>>>()?;
            if r.duration.is_none() && !matches!(state.get("duration")?, Value::Null) {
                r.duration = Some(state.get("duration")?.f64()?)
            }
        }
        if lyrics_audio.is_some()
            && (!r.lyrics.trim().is_empty() || matches!(cmd, "download" | "filter" | "decode"))
        {
            return Err(invalid(
                "Choose one lyrics source for composition or import",
            ));
        }
        if voice_start.is_some() && voice_audio.is_none()
            || style_start.is_some() && style_audio.is_none()
        {
            return Err(invalid(
                "Reference start requires the corresponding audio file",
            ));
        }
        if (root.is_some() || c.staged) && !matches!(cmd, "generate" | "run") {
            return Err(invalid("Use --out and --staged with generate"));
        }
        let recording = root.is_some();
        if let Some(root) = root {
            if save.is_some() || output.is_some() {
                return Err(invalid("--out sets both --save and --output"));
            }
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos();
            let dir = root.join(format!("ace-{now}-{}", r.seed));
            output = Some(dir.join(format!(
                "music.{}",
                audio_format.as_deref().unwrap_or("wav")
            )));
            checkpoint.get_or_insert_with(|| dir.join("checkpoint.json"));
            save = Some(dir);
            summary = true;
        }
        if let Some(steps) = steps {
            r.render.steps = steps;
        }
        if cmd != "edit" && matches!(cmd, "encode" | "filter") != audio.is_some()
            || latent_only && cmd != "encode"
        {
            return Err(invalid(
                "Use --audio FILE with encode, filter or edit, and --latent-only with encode",
            ));
        }
        if cmd == "encode" && (save.is_none() || output.is_some()) {
            return Err(invalid("encode writes to --save DIR"));
        }
        if !(0.0..=1.).contains(&hiss)
            || (hiss != 0.
                && !matches!(
                    cmd,
                    "filter" | "decode" | "edit" | "render" | "generate" | "run"
                ))
        {
            return Err(invalid(
                "Use --hissyfilter with strength in [0,1] for audio output",
            ));
        }
        if style_audio.is_some() && (!r.style.is_empty() || r.style_latent.is_some())
            || voice_audio.is_some() && r.voice.is_some()
        {
            return Err(invalid("Use one source per reference"));
        }
        if !matches!(
            cmd,
            "encode" | "filter" | "tokenize" | "decode" | "download" | "reference"
        ) && queue.input.is_none()
        {
            r.validate()?;
        }
        if r.score_prefix.is_some()
            && (cover.is_some()
                || r.score.is_some()
                || resume.is_some()
                || !matches!(cmd, "score" | "generate" | "run" | "tokens"))
        {
            return Err(invalid(
                "Use --score-prefix to continue a score without another score input",
            ));
        }
        if cmd == "score" && !r.abc || cover.is_some() && r.score.is_some() {
            return Err(invalid("Conflicting score settings"));
        }
        if matches!(cmd, "render" | "edit") != tokens.is_some() {
            return Err(invalid("render and edit require --tokens"));
        }
        if (matches!(cmd, "decode" | "edit" | "tokenize") || cmd == "render" && strength.is_some())
            != latent.is_some()
        {
            return Err(invalid(
                "Use --latent for decode, tokenize, edit or render with --strength",
            ));
        }
        if cmd != "render" && strength.is_some()
            || cmd != "edit" && (from.is_some() || until.is_some() || length.is_some())
        {
            return Err(invalid("Unexpected edit or variation arguments"));
        }
        let stdout = output.as_deref() == Some(Path::new("-"));
        if stdout && summary {
            return Err(invalid("Cannot combine -o - with --json"));
        }
        let audio_command = matches!(
            cmd,
            "generate" | "run" | "edit" | "render" | "decode" | "filter"
        );
        if !audio_command && audio_format.is_some() {
            return Err(invalid("--format requires audio output"));
        }
        if audio_command && !stdout {
            let dest = output.get_or_insert_with(|| {
                PathBuf::from(format!(
                    "outputs/ace_music/song.{}",
                    audio_format.as_deref().unwrap_or("wav")
                ))
            });
            let ext = dest
                .extension()
                .and_then(|v| v.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !matches!(ext.as_str(), "flac" | "m4a" | "wav")
                || audio_format.as_ref().is_some_and(|format| *format != ext)
            {
                return Err(invalid("Output must match .wav, .flac or .m4a"));
            }
        }
        if score_output.is_some() || (cmd != "score" && score_format.is_some()) {
            if !audio_command || matches!(cmd, "decode" | "filter") {
                return Err(invalid("Use --score-output with a composition"));
            }
            if score_output.is_none() && !stdout {
                let ext = match score_format.unwrap() {
                    ScoreFormat::Abc => "abc",
                    ScoreFormat::Midi => "mid",
                    ScoreFormat::MusicXml => "musicxml",
                };
                score_output = Some(output.as_ref().unwrap().with_extension(ext));
            }
            if score_output.is_none()
                || score_output == output
                || score_output.as_deref() == Some(Path::new("-")) && summary
            {
                return Err(invalid("Choose a separate score output path"));
            }
            if matches!(cmd, "generate" | "run") {
                r.abc = true
            }
        }
        if (r.voice.is_some()
            || r.style_latent.is_some()
            || voice_audio.is_some()
            || style_audio.is_some())
            && matches!(
                cmd,
                "edit" | "render" | "decode" | "download" | "tokenize" | "encode" | "filter"
            )
        {
            return Err(invalid("Prepared references require a new composition"));
        }
        let latent = latent.map(read_latent).transpose()?;
        let t = Instant::now();
        if !quiet && !batching {
            eprintln!("ACE Music • https://acemusic.ai • seed {}", r.seed);
        }
        let mut model = Model::new(c.clone())?;
        if !quiet {
            model.set_progress_handler(|message| eprintln!("{message}"));
        }
        if let Some(path) = style_audio {
            let clip = model.reference_at(&path, ReferenceKind::Style, "", style_start)?;
            r.style = clip.tokens;
            r.style_latent = Some(clip.latent);
        }
        if let Some(path) = lyrics_audio {
            #[cfg(feature = "covers")]
            {
                if !quiet {
                    eprintln!("Transcribing lyrics");
                }
                let heard = recognize(path, c.local_files_only)?;
                if heard.text.trim().is_empty() {
                    return Err(invalid("No lyrics recognized"));
                }
                r.lyrics = lyric_lines(&heard.words)
                    .into_iter()
                    .map(|line| line.text)
                    .collect::<Vec<_>>()
                    .join("\n");
            }
            #[cfg(not(feature = "covers"))]
            return Err(invalid(format!(
                "Recognizing {} requires the covers feature",
                path.display()
            )));
        }
        if let Some((path, words)) = voice_audio {
            #[cfg(feature = "stems")]
            let voice = if mixed {
                model.voice_from_mix(&path, words.as_deref(), voice_start, &separation)?
            } else {
                model.voice_from_audio(&path, words.as_deref(), voice_start)?
            };
            #[cfg(not(feature = "stems"))]
            let voice = model.voice_from_audio(&path, words.as_deref(), voice_start)?;
            r.voice = Some(voice);
        }
        if let Some(path) = cover {
            #[cfg(feature = "covers")]
            {
                if !quiet {
                    eprintln!("Transcribing cover with SheetSage2");
                }
                let result = transcribe(path, c.local_files_only)?;
                r.score = Some(result.abc.ok_or_else(|| {
                    invalid(
                        result
                            .abc_error
                            .unwrap_or_else(|| "No score generated".into()),
                    )
                })?);
                r.duration.get_or_insert(result.duration_seconds.min(600.));
            }
            #[cfg(not(feature = "covers"))]
            return Err(invalid(format!(
                "Transcribing {path} requires the covers feature"
            )));
        }
        if let Some(bpm) = tempo {
            if remix.speed.is_some() || r.bpm.is_some() {
                return Err(invalid("Choose one of --retime, --bpm and --speed"));
            }
            let abc = r
                .score
                .as_deref()
                .ok_or_else(|| invalid("Use --retime with a score or cover"))?;
            let (moved, rate) = retime(abc, bpm)?;
            r.score = Some(moved);
            r.duration = r
                .duration
                .map(|d| ((d / rate * 100.).round() / 100.).min(r.max_duration));
        }
        if remix != ScoreEdit::default() {
            remix.apply(&mut r)?;
        }
        if batching {
            queue.run(&mut model, &r, quiet)?;
            if !quiet {
                eprintln!("Finished in {:.2}s", t.elapsed().as_secs_f64());
            }
            return Ok(());
        }
        let mut plan = None;
        let mut score = None;
        let mut samples = None;
        let mut data = None;
        match cmd {
            "reference" => {
                if let Some(v) = &r.voice {
                    tokens = Some(v.tokens.clone());
                    data = Some(v.latent.clone());
                } else {
                    tokens = Some(r.style);
                    data = r.style_latent;
                }
            }
            "download" => {
                model.preload()?;
                if audio_models {
                    model.cache_audio_models()?;
                }
            }
            "encode" | "filter" => {
                let pcm = read_audio(audio.unwrap())?;
                if cmd == "filter" {
                    samples = Some(pcm);
                } else if latent_only {
                    data = Some(model.encode_latent(&pcm)?);
                } else {
                    let imported = model.encode(&pcm, &r.caption, &r.lyrics)?;
                    data = Some(imported.latent);
                    tokens = Some(imported.tokens);
                }
            }
            "tokenize" => tokens = Some(model.tokenize(&latent.unwrap(), &r.caption, &r.lyrics)?),
            "decode" => {
                samples = Some(model.decode(&latent.unwrap())?);
            }
            "edit" => {
                let codes = tokens.as_ref().unwrap();
                let pair = |time: f64| -> Result<usize> {
                    if !(0.0..=600.).contains(&time) {
                        return Err(invalid("Invalid edit time"));
                    }
                    Ok((time * 12.5).round_ties_even() as usize * 2)
                };
                let boundary = |time: Option<f64>| -> Result<usize> {
                    let s = time.ok_or_else(|| invalid("edit requires --from and --until"))?;
                    if s > codes.len() as f64 / 25. + 0.08 {
                        return Err(invalid("Edit outside song"));
                    }
                    if s >= codes.len() as f64 / 25. - 0.02 {
                        Ok(codes.len())
                    } else {
                        pair(s)
                    }
                };
                let (mut a, b) = (boundary(from)?, boundary(until)?);
                if from > until {
                    return Err(invalid("Edit ends before it starts"));
                }
                let mut frames = length.map(pair).transpose()?.unwrap_or(b.saturating_sub(a));
                if a % 2 == 1 && frames > 0 {
                    // Extending an odd-length song starts at its final patch.
                    a -= 1;
                    frames += 1;
                }
                let source = audio.map(read_audio).transpose()?;
                r.next_line = next_line.unwrap_or(0);
                let song = model.edit_with_audio(
                    &r,
                    codes,
                    &latent.unwrap(),
                    a..b,
                    frames,
                    source.as_ref(),
                )?;
                tokens = Some(song.composition.tokens);
                score = song.composition.score;
                plan = Some(song.composition.plan);
                samples = Some(song.audio);
                data = Some(song.latent);
            }
            "render" => {
                let codes = tokens.as_ref().unwrap();
                let condition = if let Some(p) = &r.plan {
                    r.condition(p)?
                } else {
                    Condition {
                        caption: r.caption.clone(),
                        lyrics: r.lyrics.clone(),
                        duration: r.duration.unwrap_or(codes.len() as f64 / 25.),
                        bpm: r.bpm,
                        language: r.language.clone().unwrap_or_default(),
                        keyscale: r.keyscale.clone().unwrap_or_default(),
                        timesignature: r.timesignature.clone().unwrap_or_default(),
                    }
                };
                let x = if let (Some(base), Some(amount)) = (latent, strength) {
                    model.variation(codes, &condition, &base, amount, r.seed, &r.render)?
                } else {
                    model.render(codes, &condition, r.seed, &r.render)?
                };
                samples = Some(model.decode(&x)?);
                score = r.score.clone();
                data = Some(x);
                plan = r.plan.clone();
            }
            "plan" => plan = Some(model.plan(&r)?),
            _ => {
                let composition = match cmd {
                    "score" => model.score(&r)?,
                    "tokens" => model.compose(&r)?,
                    _ => {
                        let log = recording.then(|| record::Record::new(save.as_ref().unwrap(), t));
                        let mut next = 0;
                        let mut update = |plan: &str, score: Option<&str>, ids: &[usize]| {
                            if let Some(path) = &checkpoint
                                && ids.len() >= next
                            {
                                save_prefix(path, &r, plan, score, ids)?;
                                if let Some(log) = &log {
                                    log.progress(plan, score, ids.len())?;
                                }
                                next = ids.len() + 125;
                            }
                            Ok(())
                        };
                        let song = if let Some((path, source)) = retained {
                            let base = read_latent(path.to_string_lossy().into_owned())?;
                            let pcm = if let Some(source) = source {
                                read_audio(source)?
                            } else {
                                model.decode(&base)?
                            };
                            model.retake_with_progress(&r, &base, &pcm, &mut update)?
                        } else if let Some(log) = &log {
                            let mut pcm = Vec::new();
                            let (composition, latent) = model.stream_with_progress(
                                &r,
                                |part| {
                                    log.append(part)?;
                                    pcm.extend_from_slice(part);
                                    Ok(())
                                },
                                &mut update,
                            )?;
                            Song {
                                composition,
                                latent,
                                audio: Tensor::from_vec(pcm.len() / 2, 2, pcm)?,
                            }
                        } else {
                            model.generate_with_progress(&r, &mut update)?
                        };
                        if let Some(log) = &log {
                            log.finish(&song.audio.data, song.composition.tokens.len())?;
                        }
                        if let Some(path) = &checkpoint {
                            let c = &song.composition;
                            save_prefix(path, &r, &c.plan, c.score.as_deref(), &c.tokens)?;
                        }
                        samples = Some(song.audio);
                        data = Some(song.latent);
                        song.composition
                    }
                };
                plan = Some(composition.plan);
                score = composition.score;
                if !composition.tokens.is_empty() {
                    tokens = Some(composition.tokens);
                }
            }
        }
        if let Some(dest) = score_output {
            local::write_score(
                score
                    .as_deref()
                    .ok_or_else(|| invalid("No score available for export"))?,
                Some(&dest),
                score_format,
            )?;
        }
        let frames = samples.as_ref().map_or(0, |a| a.rows);
        let text = match cmd {
            "plan" => plan.clone(),
            "score" => score.clone(),
            "tokens" | "tokenize" => tokens.as_ref().map(|ids| json::stringify(&json::ids(ids))),
            _ => None,
        };
        let mut wav_gain = Value::Null;
        if let Some(mut audio) = samples {
            if hiss > 0. {
                audio = model.filter(&audio, hiss)?;
            }
            let normalize = !raw && cmd != "filter";
            if !quiet {
                eprintln!("Writing {:.2} s of audio", frames as f64 / RATE as f64);
            }
            if stdout {
                let path = std::env::temp_dir().join(format!(
                    "ace-{}-{}.{}",
                    std::process::id(),
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)?
                        .as_nanos(),
                    audio_format.as_deref().unwrap_or("wav")
                ));
                save_audio(&path, &audio, normalize)?;
                let copied = fs::File::open(&path)
                    .and_then(|mut file| std::io::copy(&mut file, &mut std::io::stdout().lock()));
                let _ = fs::remove_file(path);
                copied?;
            } else {
                wav_gain = f64::from(save_audio_with_gain(
                    output.as_ref().unwrap(),
                    &audio,
                    normalize,
                )?)
                .into();
            }
        } else if cmd == "score" && (output.is_some() || !summary) {
            local::write_score(
                score
                    .as_deref()
                    .ok_or_else(|| invalid("Missing ABC score"))?,
                output.as_deref(),
                score_format,
            )?;
        } else if let Some(text) = text {
            if stdout {
                println!("{text}")
            } else if let Some(path) = &output {
                write(path, text.as_bytes())?
            } else if !summary {
                println!("{text}")
            }
        }
        if let Some(dir) = &save {
            if tokens.is_some() && cmd != "reference" {
                write(&dir.join("caption.txt"), r.caption.as_bytes())?;
                write(&dir.join("lyrics.txt"), r.lyrics.as_bytes())?;
            }
            if let Some(v) = &r.voice {
                write(&dir.join("voice.txt"), v.lyrics.as_bytes())?;
            }
            if let Some(p) = &plan {
                write(&dir.join("plan.txt"), p.as_bytes())?
            }
            if let Some(s) = &score {
                write(&dir.join("score.abc"), s.as_bytes())?
            }
            if let Some(ids) = &tokens {
                write(
                    &dir.join("tokens.json"),
                    json::stringify(&json::ids(ids)).as_bytes(),
                )?
            }
            if let Some(x) = &data {
                write(&dir.join("latent.f32"), unsafe { x.align_to::<u8>().1 })?
            }
        }
        let seconds = t.elapsed().as_secs_f64();
        if summary {
            println!(
                "{}",
                json::stringify(&json::object([
                    ("revision", releases::REVISION.into()),
                    ("seed", r.seed.into()),
                    ("elapsed", seconds.into()),
                    ("plan", plan.map_or(Value::Null, Value::from)),
                    ("score", score.map_or(Value::Null, Value::from)),
                    (
                        "tokens",
                        tokens.as_ref().map_or(Value::Null, |ids| json::ids(ids))
                    ),
                    (
                        "session",
                        save.map_or(Value::Null, |s| s.display().to_string().into())
                    ),
                    ("music_tokens", tokens.as_ref().map_or(0, Vec::len).into()),
                    ("samples", frames.into()),
                    ("wav_gain", wav_gain),
                    ("sample_rate", RATE.into()),
                    (
                        "output",
                        output
                            .as_ref()
                            .map_or(Value::Null, |s| s.display().to_string().into())
                    ),
                ]))
            );
        }
        if !quiet {
            if !stdout && let Some(path) = output {
                eprintln!("Wrote {}", path.display())
            }
            eprintln!("Finished in {seconds:.2}s");
        }
        Ok(())
    }
}

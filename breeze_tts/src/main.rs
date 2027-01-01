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
  breeze_tts serve [MODEL] [--host 127.0.0.1] [--port 7860]

MODEL defaults to BreezeBlue/Breeze-TTS-2. Also accepts --model PATH under models/.
  --local-files-only   --revision PINNED_COMMIT   --backend auto|cpu|metal
  --instruction TEXT   --speaker S0   --ref-audio FILE --ref-text TRANSCRIPT
  --seed 42   --cfg-scale 1   --max-new-tokens 1500   --repetition-penalty 1.1
  --temperature 0.9   --top-k 50   --top-p 1   --greedy
  --cfg-scale-ref N --cfg-scale-ins N   (dual guidance)
  --[no-]fast-all   --[no-]fast-text-encoder   --[no-]fast-backbone-prefill
  --[no-]fast-backbone-decode   --[no-]fast-depth-decoder   --[no-]fast-codec
Fast switches prewarm native inference stages. Generate writes streaming PCM16 WAV.
BreezeBlue licenses the checkpoint and self-hosted outputs for research and non-commercial use."#;

#[derive(Default)]
struct Cli {
    command: String,
    options: Options,
    g: Generation,
    fast: FastStages,
    text: String,
    speaker: String,
    instruction: String,
    audio: Option<PathBuf>,
    transcript: String,
    output: Option<PathBuf>,
    host: String,
    port: u16,
}
impl Cli {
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
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .ok_or_else(|| invalid(format!("missing value for {arg}")))
            };
            let flag = !arg.starts_with("--no-");
            match arg.replace("--no-fast-", "--fast-").as_str() {
                "download" | "generate" | "serve" | "codes" if first => cli.command = arg,
                "--model" => cli.options.model = Some(value()?.into()),
                "--revision" => cli.options.revision = Some(value()?),
                "--backend" => cli.options.backend = value()?.parse()?,
                "--local-files-only" => cli.options.local_files_only = true,
                "--host" => cli.host = value()?,
                "--port" => cli.port = value()?.parse()?,
                "--text" => cli.text = value()?,
                "--instruction" => cli.instruction = value()?,
                "--speaker" => cli.speaker = value()?,
                "--ref-audio" => cli.audio = Some(value()?.into()),
                "--ref-text" => cli.transcript = value()?,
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
        cli.g.dual_cfg = match (reference, instruction) {
            (Some(a), Some(b)) => Some((a, b)),
            (None, None) => None,
            _ => return Err(invalid("set both dual guidance weights")),
        };
        if matches!(cli.command.as_str(), "generate" | "codes") {
            if cli.g.cfg_scale <= 0. {
                return Err(invalid("--cfg-scale must be positive"));
            }
            if cli.audio.is_some() == cli.transcript.trim().is_empty() {
                return Err(invalid("provide --ref-audio and --ref-text together"));
            }
            if let Some(path) = &cli.audio
                && !path.is_file()
            {
                return Err(invalid(format!(
                    "reference file not found: {}",
                    path.display()
                )));
            }
            if cli.g.dual_cfg.is_some() && cli.audio.is_none() {
                return Err(invalid("dual guidance requires a reference"));
            }
            let mut r = Request::new(&cli.text);
            r.instruction = cli.instruction.clone();
            let mut settings = cli.g.clone();
            settings.dual_cfg = None;
            r.validate(&settings)?;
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
    let mut r = Request::new(c.text);
    r.speaker = c.speaker;
    r.instruction = c.instruction;
    if let Some(path) = c.audio {
        r.reference = Some(model.reference(&Audio::read(path)?, &c.transcript)?);
    }
    r.validate(&c.g)?;
    let codes = c.command == "codes";
    let out = c.output.unwrap_or_else(|| {
        if codes {
            "outputs/breeze.json"
        } else {
            "outputs/breeze.wav"
        }
        .into()
    });
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    if codes {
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
    fn rejects_invalid_requests_without_model() {
        for args in [
            "generate",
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

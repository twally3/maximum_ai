#[cfg(feature = "covers")]
use crate::pipeline::ArtifactDirectory;
use crate::{
    Result, RuntimeConfig, audio, invalid, json,
    pipeline::{Pipeline, SymbolicPlan},
    protocol::{Cot, SongRequest},
    runtime::NarMode,
};
use std::{collections::BTreeMap, path::PathBuf};

#[cfg(feature = "covers")]
const COVER_HELP: &str =
    "  --cover-audio FILE      Transcribe audio before plan or generate (default melody)
  --sheetsage-model ID    SheetSage2 adapter path or Hub ID
  --sheetsage-revision ID Pin the adapter revision
  --mert-model ID         MERT-v2-FullSong path or Hub ID
";
#[cfg(not(feature = "covers"))]
const COVER_HELP: &str = "";

const TRANSCRIPTION_OPTIONS: &[&str] =
    &["--sheetsage-model", "--sheetsage-revision", "--mert-model"];

fn runtime_config(flags: &BTreeMap<String, String>) -> Result<RuntimeConfig> {
    let mut runtime = RuntimeConfig::default();
    if let Some(value) = flags.get("--backend") {
        runtime.compute.backend = value.parse()?;
    }
    if let Some(value) = flags.get("--attention") {
        runtime.compute.attention = value.parse()?;
    }
    if let Some(value) = flags.get("--ar") {
        runtime.ar = value.parse()?;
    }
    if let Some(value) = flags.get("--nar") {
        runtime.nar = match value.as_str() {
            "auto" => NarMode::Auto,
            "eager" => NarMode::Eager,
            _ => return Err(invalid("--nar must be auto or eager")),
        };
    }
    let size = |flag: &str| {
        flags
            .get(flag)
            .map(|value| {
                value
                    .parse::<usize>()
                    .map_err(|_| invalid(format!("{flag} must be a non-negative integer in MiB")))
            })
            .transpose()
    };
    runtime.cpu_cache_mib = size("--cpu-cache-mib")?;
    runtime.gpu_cache_mib = size("--gpu-cache-mib")?;
    runtime.resolve()
}

pub fn run(default_command: &str) -> Result<i32> {
    let mut args = std::env::args().skip(1).peekable();
    let command = if args.peek().is_some_and(|s| !s.starts_with('-')) {
        args.next().unwrap()
    } else {
        default_command.into()
    };
    let mut flags = BTreeMap::new();
    while let Some(arg) = args.next() {
        if arg == "--help" || arg == "-h" {
            println!(
                "YuE2 native macOS inference

Usage: yue2 [generate|plan|decode] --output PATH [OPTIONS]

  --backend auto|cpu|metal   Select the compute backend (default auto)
  --attention auto|cpu|tiled Select the attention path (default auto)
  --ar auto|cpu|metal     Single-token decoding backend (default auto)
  --nar auto|eager        Acoustic layer execution (default auto)
  --cpu-cache-mib N       CPU weight cache budget in MiB (0 disables)
  --gpu-cache-mib N       GPU weight cache budget in MiB (0 disables)
  --request FILE          JSON song request (default yue2/examples/song.json)
  --abc-file FILE         External ABC score
{COVER_HELP}  --cot full|melody|off    Symbolic planning mode
  --model PATH_OR_ID      YuE2-3B checkpoint (default m-a-p/YuE2-3B)
  --vae PATH_OR_ID        Stereo VAE checkpoint (default m-a-p/YuE2-Vae)
  --local-files-only      Use only cached checkpoints for all stages
  --revision COMMIT       Pin the transformer revision
  --vae-revision COMMIT   Pin the VAE revision
  --seed INTEGER          Request-local seed
  --config FILE           Native generation configuration overrides
  --ode-steps N           Acoustic midpoint steps (overrides config, default 32)
  --plan DIRECTORY        Restore an exact saved plan for generation
  --latent FILE           FP32 latent.npy for decode
  --vae-core-frames N      Decoder tile size (default 512)

Run cargo run --release --example generate -- --output outputs/create"
            );
            return Ok(0);
        }
        if arg == "--local-files-only" {
            if flags.insert(arg, String::new()).is_some() {
                return Err(invalid("Duplicate --local-files-only"));
            }
            continue;
        }
        if arg == "--cover-audio" || TRANSCRIPTION_OPTIONS.contains(&arg.as_str()) {
            if !cfg!(feature = "covers") {
                return Err(invalid(format!("{arg} requires the 'covers' feature")));
            }
        } else if ![
            "--backend",
            "--attention",
            "--ar",
            "--nar",
            "--cpu-cache-mib",
            "--gpu-cache-mib",
            "--output",
            "--request",
            "--abc-file",
            "--cot",
            "--model",
            "--vae",
            "--seed",
            "--config",
            "--ode-steps",
            "--plan",
            "--latent",
            "--vae-core-frames",
            "--revision",
            "--vae-revision",
        ]
        .contains(&arg.as_str())
        {
            return Err(invalid(format!("Unknown option {arg}")));
        }
        let value = args
            .next()
            .filter(|value| !value.starts_with("--"))
            .ok_or_else(|| invalid(format!("Missing value for {arg}")))?;
        if flags.insert(arg, value).is_some() {
            return Err(invalid("Duplicate command-line option"));
        }
    }
    let runtime = runtime_config(&flags)?;
    #[cfg(feature = "covers")]
    let cover = flags.get("--cover-audio");
    #[cfg(feature = "covers")]
    if let Some(source) = cover {
        if !matches!(command.as_str(), "plan" | "generate")
            || ["--abc-file", "--plan", "--latent"]
                .iter()
                .any(|&k| flags.contains_key(k))
        {
            return Err(invalid(
                "--cover-audio requires plan or generate without --abc-file, --plan or --latent",
            ));
        }
        if !std::path::Path::new(source).is_file() {
            return Err(invalid(format!("Missing source audio {source}")));
        }
    } else if TRANSCRIPTION_OPTIONS.iter().any(|&k| flags.contains_key(k)) {
        return Err(invalid("Transcription model options require --cover-audio"));
    }
    let ode_steps = flags
        .get("--ode-steps")
        .map(|value| value.parse::<std::num::NonZeroUsize>())
        .transpose()
        .map_err(|_| invalid("--ode-steps must be a positive integer"))?;
    if ode_steps.is_some() && command != "generate" {
        return Err(invalid("--ode-steps applies only to generate"));
    }
    let output = PathBuf::from(
        flags
            .get("--output")
            .ok_or_else(|| invalid("--output is required"))?,
    );
    if output.exists() {
        return Err(invalid("Choose a fresh output directory"));
    }
    let local_files_only = flags.contains_key("--local-files-only");
    let cache = checkpoints::Cache::workspace(local_files_only)?;
    let model = flags
        .get("--model")
        .map_or(crate::releases::TRANSFORMER.id, String::as_str);
    let vae = flags
        .get("--vae")
        .map_or(crate::releases::VAE.id, String::as_str);
    let core_frames = flags
        .get("--vae-core-frames")
        .map_or(Ok(512), |s| s.parse::<usize>())?;
    if core_frames == 0 {
        return Err(invalid("Decoder tile size must be positive"));
    }
    if command == "decode" {
        let latent = flags
            .get("--latent")
            .ok_or_else(|| invalid("decode requires --latent"))?;
        let snapshot = cache.resolve(
            &crate::releases::VAE,
            std::path::Path::new(vae),
            flags.get("--vae-revision").map(String::as_str),
        )?;
        eprintln!("Matrix backend: {}", runtime.compute.backend_name());
        let decoder = crate::vae::Vae::open_verified(&snapshot, true, runtime)?;
        let mut audio = decoder.decode_tiled(&audio::load_tensor(latent)?, core_frames, 16)?;
        for v in &mut audio.data {
            *v = v.clamp(-1., 1.);
        }
        audio::save_flac(&output, &audio, decoder.sample_rate)?;
        println!("{}", output.display());
        return Ok(0);
    }
    let input = if let Some(path) = flags.get("--request") {
        json::read(path)?
    } else {
        json::parse(include_str!("../examples/song.json"))?
    };
    let mut request = SongRequest::from_json(&input)?;
    if let Some(abc) = flags.get("--abc-file") {
        request.abc = Some(std::fs::read_to_string(abc)?);
    }
    if let Some(cot) = flags.get("--cot") {
        request.cot = Cot::parse(cot)?;
    }
    if let Some(seed) = flags.get("--seed") {
        request.seed = seed.parse()?;
    }
    request.validate()?;
    let generation_config = flags
        .get("--config")
        .map(|path| crate::protocol::GenerationConfig::from_json(&json::read(path)?))
        .transpose()?;
    #[cfg(not(feature = "covers"))]
    let cover_dir = None;
    #[cfg(feature = "covers")]
    let cover_dir = if let Some(source) = cover {
        if request.abc.is_some() {
            return Err(invalid("A cover source conflicts with request ABC"));
        }
        if !flags.contains_key("--cot")
            && (!flags.contains_key("--request") || input.optional("cot").is_none())
        {
            request.cot = Cot::Melody;
        }
        if request.cot == Cot::Off {
            return Err(invalid("--cover-audio requires cot=melody or full"));
        }
        let mut model = sheetsage2::ModelOptions {
            local_files_only,
            compute: runtime.compute,
            ..Default::default()
        };
        if let Some(id) = flags.get("--sheetsage-model") {
            model.model = id.into();
        }
        model.revision = flags.get("--sheetsage-revision").cloned();
        model.base_model = flags.get("--mert-model").map(PathBuf::from);
        let options = sheetsage2::Options {
            melody_only: request.cot == Cot::Melody,
            ..Default::default()
        };
        eprintln!("Transcribing {source} with SheetSage2");
        let result = sheetsage2::SheetSage2::load(&model)?.transcribe(source, &options)?;
        let directory = ArtifactDirectory::create(&output)?;
        let dir = output.join("transcription");
        result.save(&dir)?;
        for warning in &result.warnings {
            eprintln!("SheetSage2: {warning}");
        }
        eprintln!("Transcription saved in {}", dir.display());
        request = request.with_transcription(&result)?;
        Some(directory)
    } else {
        None
    };
    let mut pipe = Pipeline::from_cache(
        &cache,
        model,
        vae,
        flags.get("--revision").map(String::as_str),
        flags.get("--vae-revision").map(String::as_str),
        runtime,
    )?;
    if let Some(config) = generation_config {
        pipe.generation_config = config;
    }
    if let Some(steps) = ode_steps {
        pipe.generation_config.ode_steps = steps.get();
    }
    pipe.vae_core_frames = core_frames;
    match command.as_str() {
        "plan" => {
            let plan = pipe.plan(request, None)?;
            plan.save(&output)?;
            println!("{}", output.display());
            Ok(i32::from(plan.truncated))
        }
        "generate" => {
            if let Some(saved) = flags.get("--plan") {
                if ["--abc-file", "--request", "--cot", "--seed"]
                    .iter()
                    .any(|&k| flags.contains_key(k))
                {
                    return Err(invalid(
                        "Exact --plan reuse cannot override its request; pass edited ABC using --abc-file",
                    ));
                }
                let plan = SymbolicPlan::load(saved)?;
                let result = pipe.render_plan(plan, std::time::Instant::now())?;
                result.save_artifacts(&output)?;
                println!("{}", output.join("audio.flac").display());
                return Ok(i32::from(result.truncated()));
            }
            let song = pipe.generate(request)?;
            match cover_dir {
                Some(directory) => song.write_artifacts(directory)?,
                None => song.save_artifacts(&output)?,
            }
            println!(
                "{}",
                json::stringify(&json::object([
                    (
                        "audio",
                        output
                            .join("audio.flac")
                            .to_string_lossy()
                            .into_owned()
                            .into()
                    ),
                    (
                        "truncated",
                        json::object([
                            ("abc", song.semantic.plan.truncated.into()),
                            ("semantic", song.semantic.truncated.into())
                        ])
                    )
                ]))
            );
            Ok(i32::from(song.truncated()))
        }
        _ => Err(invalid("Command must be generate, plan or decode")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{Attention, Backend};

    #[test]
    fn runtime_defaults_and_overrides() -> Result<()> {
        assert_eq!(
            runtime_config(&BTreeMap::new())?,
            RuntimeConfig::default().resolve()?
        );
        let flags = [
            ("--backend", "cpu"),
            ("--attention", "cpu"),
            ("--ar", "cpu"),
            ("--nar", "eager"),
            ("--cpu-cache-mib", "0"),
        ]
        .map(|(key, value)| (key.to_owned(), value.to_owned()))
        .into();
        let runtime = runtime_config(&flags)?;
        assert_eq!(runtime.compute.backend, Backend::Cpu);
        assert_eq!(runtime.compute.attention, Attention::Cpu);
        assert_eq!(runtime.ar, Backend::Cpu);
        assert_eq!(runtime.nar, NarMode::Eager);
        assert_eq!(runtime.cpu_cache_mib, Some(0));
        assert_eq!(runtime.gpu_cache_mib, None);
        Ok(())
    }
}

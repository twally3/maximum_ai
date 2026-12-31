//! Local MiniMax H3 video and stereo audio generation.
#[cfg(not(target_os = "linux"))]
use native::runtime::{Backend, ComputeConfig};
use native::{Result as NativeResult, invalid};
use std::path::{Path, PathBuf};

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, PartialEq)]
enum Backend {
    Auto,
    Cpu,
    Metal,
    Cuda,
}

#[cfg(target_os = "linux")]
impl std::str::FromStr for Backend {
    type Err = native::Error;
    fn from_str(s: &str) -> NativeResult<Self> {
        match s {
            "auto" => Ok(Self::Auto),
            "cuda" => Ok(Self::Cuda),
            "metal" => Ok(Self::Metal),
            "cpu" => Ok(Self::Cpu),
            _ => Err(invalid("Expected auto or cuda on Linux")),
        }
    }
}

#[cfg(any(h3_metal, all(test, not(h3_cuda))))]
mod budget;
#[cfg(h3_cuda)]
#[path = "cuda/budget.rs"]
mod budget;
pub mod releases;
#[cfg(all(test, any(h3_metal, h3_cuda)))]
#[path = "../../native/src/test_dir.rs"]
mod test_dir;
#[cfg_attr(not(any(h3_metal, h3_cuda)), allow(dead_code))]
mod types;
use types::{Kind, Preset, Spec, Target};
#[cfg(any(h3_metal, h3_cuda))]
mod adapter;
#[cfg(any(h3_metal, h3_cuda))]
mod audio;
#[cfg(any(h3_metal, h3_cuda))]
mod dit;
#[cfg(any(h3_metal, h3_cuda))]
mod encoder;
#[cfg(any(h3_metal, h3_cuda))]
mod gpu;
#[cfg(any(h3_metal, h3_cuda))]
mod image;
#[cfg(any(h3_metal, h3_cuda))]
mod math;
#[cfg(any(h3_metal, h3_cuda))]
mod media;
#[cfg(any(h3_metal, h3_cuda))]
mod model;
#[cfg(any(h3_metal, h3_cuda))]
mod pipeline;
#[cfg(any(h3_metal, h3_cuda))]
mod quant;
#[cfg(any(h3_metal, h3_cuda))]
mod tokenizer;
#[cfg(any(h3_metal, h3_cuda))]
mod video;
#[cfg(any(h3_metal, h3_cuda))]
mod weights;

#[cfg(any(h3_metal, h3_cuda))]
use pipeline::Pool;

#[cfg(target_os = "linux")]
const PLATFORM_BACKEND: Backend = Backend::Cuda;
#[cfg(not(target_os = "linux"))]
const PLATFORM_BACKEND: Backend = Backend::Metal;

#[cfg(target_os = "linux")]
fn require_backend(backend: Backend) -> NativeResult<()> {
    if !cfg!(h3_cuda) || !matches!(backend, Backend::Auto | Backend::Cuda) {
        return Err(invalid(
            "MiniMax H3 on Linux requires --features cuda and --backend auto or cuda",
        ));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn require_backend(backend: Backend) -> NativeResult<()> {
    let compute = ComputeConfig {
        backend,
        ..Default::default()
    }
    .resolve_features(cfg!(h3_metal))?;
    if compute.backend == Backend::Cpu {
        return Err(invalid(
            "MiniMax H3 requires the metal feature and Apple silicon with macOS 15+",
        ));
    }
    Ok(())
}

/// Prepare the small subset used by the tokenizer, audio, block and adapter tests.
/// Downloads are sequential. This does not run the video pipeline.
pub fn prepare_checks(local_files_only: bool) -> NativeResult<()> {
    require_backend(PLATFORM_BACKEND)?;
    #[cfg(any(h3_metal, h3_cuda))]
    {
        let _pool = Pool::new();
        let _guard = gpu::try_init()?;
        model::prepare_checks(local_files_only)
    }
    #[cfg(not(any(h3_metal, h3_cuda)))]
    {
        let _ = local_files_only;
        unreachable!()
    }
}

/// Convert a pinned H3 text or transformer shard without changing the input.
pub fn pack(input: &Path, output: &Path) -> NativeResult<()> {
    require_backend(PLATFORM_BACKEND)?;
    #[cfg(any(h3_metal, h3_cuda))]
    {
        let _pool = Pool::new();
        let _guard = gpu::try_init()?;
        model::pack(input, output)
    }
    #[cfg(not(any(h3_metal, h3_cuda)))]
    {
        let _ = (input, output);
        unreachable!()
    }
}

#[cfg_attr(not(any(h3_metal, h3_cuda)), allow(dead_code))]
pub struct Request {
    root: PathBuf,
    backend: Backend,
    local_files_only: bool,
    download_only: bool,
    dry_run: bool,
    auto_budget: bool,
    output: PathBuf,
    prompt: String,
    refs: Vec<(Kind, PathBuf)>,
    target: Target,
    edge: usize,
    seed: u64,
    #[cfg(h3_cuda)]
    extra_seeds: Vec<u64>,
    reference: bool,
    cache_threshold: f64,
    adapter: Option<Spec>,
}
impl Request {
    /// Parse the same validated mode and options as the executable, without argv[0].
    pub fn parse(args: &[String]) -> Result<Request, String> {
        let mode = args
            .first()
            .ok_or("Expected a generation mode")?
            .to_ascii_lowercase();
        let reference = mode == "ref2va";
        if !matches!(mode.as_str(), "t2va" | "fl2va" | "ref2va") {
            return Err(format!("Unknown mode {mode}"));
        }
        let mut root = PathBuf::from(releases::H3.id);
        let mut backend = Backend::Auto;
        let mut local_files_only = false;
        let mut download_only = false;
        let mut dry_run = false;
        let mut output = PathBuf::from(if cfg!(h3_cuda) {
            "outputs/minimax_h3.avi"
        } else {
            "outputs/minimax_h3.mp4"
        });
        #[cfg(h3_cuda)]
        let mut extra_seeds = vec![];
        let mut prompt = String::new();
        let mut refs = vec![];
        let mut cache_threshold = 0.;
        let mut preset = None;
        let mut max_tokens = None;
        let (mut width, mut height, mut frames, mut steps, mut edge, mut seed) =
            (512, 288, 120, None, 512, 42);
        let mut args = args[1..].iter();
        while let Some(key) = args.next() {
            match key.as_str() {
                "--local-files-only" => {
                    local_files_only = true;
                    continue;
                }
                "--download-only" => {
                    download_only = true;
                    continue;
                }
                "--dry-run" => {
                    dry_run = true;
                    continue;
                }
                _ => {}
            }
            let val = args
                .next()
                .filter(|s| !s.starts_with("--"))
                .ok_or_else(|| format!("Missing value for {key}"))?;
            let number = || {
                val.parse::<usize>()
                    .map_err(|_| format!("Invalid number for {key}"))
            };
            match key.as_str() {
                "--cache-threshold" => {
                    cache_threshold = val.parse::<f64>().map_err(|_| "Invalid cache threshold")?;
                    if !(0.0..=1.0).contains(&cache_threshold) {
                        return Err("Use --cache-threshold between 0 and 1".into());
                    }
                }
                "--backend" => backend = val.parse::<Backend>().map_err(|e| e.to_string())?,
                "--revision" => {
                    if val != releases::H3.revision {
                        return Err(format!("H3 requires revision {}", releases::H3.revision));
                    }
                }
                "--model" => root = val.into(),
                "--output" => output = val.into(),
                "--prompt" => prompt = val.clone(),
                "--width" => width = number()?,
                "--height" => height = number()?,
                "--frames" => frames = number()?,
                "--max-tokens" if val == "auto" => max_tokens = None,
                "--max-tokens" => {
                    let value = number()?;
                    if !(1..=Target::MAX_TOKENS).contains(&value) {
                        return Err(format!(
                            "Use --max-tokens auto or a number between 1 and {}",
                            Target::MAX_TOKENS
                        ));
                    }
                    max_tokens = Some(value);
                }
                "--steps" => steps = Some(number()?),
                "--adapter" | "--turbo" => {
                    use Preset::*;
                    if preset.is_some() {
                        return Err("Choose one adapter".into());
                    }
                    preset = Some(match (key.as_str(), val.as_str()) {
                        ("--adapter", "turbo-4") | ("--turbo", "4") => Turbo4,
                        ("--adapter", "turbo-8") | ("--turbo", "8") => Turbo8,
                        ("--adapter", "pdd") => Pdd,
                        _ => return Err("Use --adapter turbo-4, turbo-8 or pdd".into()),
                    });
                }
                "--ref-edge" => edge = number()?,
                "--seed" => seed = number()? as u64,
                #[cfg(h3_cuda)]
                "--also-seed" if mode == "t2va" => extra_seeds.push(number()? as u64),
                "--first" if mode == "fl2va" => refs.push((Kind::First, val.into())),
                "--last" if mode == "fl2va" => refs.push((Kind::Last, val.into())),
                "--image" if reference => refs.push((Kind::Image, val.into())),
                "--video" if reference => refs.push((Kind::Video, val.into())),
                "--audio" if reference => refs.push((Kind::Audio, val.into())),
                _ => return Err(format!("Unknown option {key} for {mode}")),
            }
        }
        #[cfg(h3_cuda)]
        if !download_only
            && !dry_run
            && output
                .extension()
                .is_none_or(|ext| !ext.eq_ignore_ascii_case("avi"))
        {
            return Err(
                "CUDA output requires an .avi path (uncompressed video and stereo PCM)".into(),
            );
        }
        #[cfg(h3_cuda)]
        if !extra_seeds.is_empty() {
            if download_only {
                return Err("--also-seed requires generation or --dry-run".into());
            }
            let mut seen = std::collections::HashSet::from([seed]);
            if extra_seeds.iter().any(|s| !seen.insert(*s)) {
                return Err("Each requested seed must be distinct".into());
            }
        }
        if dry_run && download_only {
            return Err("Cannot combine --dry-run and --download-only".into());
        }
        if !download_only && prompt.trim().is_empty() {
            return Err("Provide --prompt TEXT".into());
        }
        let count = |kind| refs.iter().filter(|(k, _)| *k == kind).count();
        if reference
            && !download_only
            && (count(Kind::Image) + count(Kind::Video) == 0
                || refs.len() > 12
                || count(Kind::Image) > 9
                || count(Kind::Audio) > 3
                || count(Kind::Video) > 3)
        {
            return Err("Ref2VA requires visual input and allows up to 9 images, 3 videos, 3 audio files and 12 references total".into());
        }
        if mode == "fl2va" && !download_only {
            if refs.is_empty() || count(Kind::First) > 1 || count(Kind::Last) > 1 {
                return Err("Supply --first and/or --last once".into());
            }
            refs.sort_by_key(|(k, _)| *k == Kind::Last);
        }
        if [width, height, edge]
            .iter()
            .any(|n| !(32..=2048).contains(n) || n % 32 != 0)
            || width * height > 1344 * 768
        {
            return Err("Use multiples of 32 from 32 to 2048 and at most 1344×768 pixels".into());
        }
        let steps = if let Some(p) = preset {
            let points = p.passes() + 1;
            if steps.is_some_and(|n| n != points) {
                return Err(format!(
                    "This adapter needs {} passes. Omit --steps or use --steps {points}.",
                    p.passes()
                ));
            }
            points
        } else {
            steps.unwrap_or(50)
        };
        if !(22..=345).contains(&frames) || !(2..=101).contains(&steps) {
            return Err("Use 22–345 frames and 2–101 schedule points".into());
        }
        frames = (frames - 5).div_ceil(17) * 17 + 5;
        let target = Target {
            grid: [height / 32, width / 32],
            frames,
            steps,
            // Parsing is hardware-independent. Resolve auto before checkpoint setup.
            max_tokens: max_tokens.unwrap_or(Target::MAX_TOKENS),
        };
        let request = Request {
            root,
            backend,
            local_files_only,
            download_only,
            dry_run,
            auto_budget: max_tokens.is_none(),
            output,
            prompt,
            refs,
            target,
            seed,
            #[cfg(h3_cuda)]
            extra_seeds,
            edge,
            reference,
            cache_threshold,
            adapter: preset.map(|p| p.select(reference, width * height)),
        };
        if !download_only {
            request.check_minimum()?;
        }
        Ok(request)
    }

    #[cfg(h3_cuda)]
    fn outputs(&self) -> Vec<PathBuf> {
        let mut paths = vec![self.output.clone()];
        for seed in &self.extra_seeds {
            let mut name = self.output.file_stem().unwrap_or_default().to_owned();
            name.push(format!("-seed-{seed}.avi"));
            paths.push(self.output.with_file_name(name));
        }
        paths
    }

    fn check_minimum(&self) -> Result<(), String> {
        // Count stills once for the VAE and again for the visual tower.
        let stills = self
            .refs
            .iter()
            .map(|(kind, _)| match kind {
                Kind::First | Kind::Last => self.target.grid.iter().product::<usize>(),
                Kind::Image => (self.edge / 32).pow(2),
                _ => 0,
            })
            .sum::<usize>();
        if self.dry_run {
            // Allow an over-budget preview, but still enforce absolute limits.
            self.target
                .check_limits(stills, stills + 1, Target::MAX_TOKENS)
        } else {
            self.target.check_budget(stills, stills + 1)
        }
    }

    pub fn run(self) -> NativeResult<()> {
        require_backend(self.backend)?;
        #[cfg(any(h3_metal, h3_cuda))]
        return pipeline::run(self);
        #[cfg(not(any(h3_metal, h3_cuda)))]
        unreachable!()
    }
}

// Print reproducible component fingerprints with --nocapture.
// Rounding can vary between devices, so compare them on the same GPU.
#[cfg(all(test, any(h3_metal, h3_cuda)))]
fn report_digest(label: &str, bytes: impl Iterator<Item = u8>) {
    let dir = test_dir::TestDir::new();
    let path = dir.0.join("result");
    let data = bytes.collect::<Vec<_>>();
    std::fs::write(&path, &data).unwrap();
    let hash = checkpoints::sha256_file(path).unwrap();
    eprintln!("SHA-256 {label} {} {hash}", data.len());
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse_args(args: &str) -> Result<Request, String> {
        Request::parse(
            &args
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>(),
        )
    }
    #[cfg(h3_cuda)]
    #[test]
    fn independent_cuda_seed_outputs() {
        let r = parse_args(
            "t2va --prompt pan --also-seed 91 --seed 2 --also-seed 0 --output clips/train.v1.avi",
        )
        .unwrap();
        assert_eq!(r.seed, 2);
        assert_eq!(r.extra_seeds, [91, 0]);
        assert_eq!(
            r.outputs(),
            [
                "clips/train.v1.avi",
                "clips/train.v1-seed-91.avi",
                "clips/train.v1-seed-0.avi"
            ]
            .map(PathBuf::from)
        );
        for args in [
            "t2va --also-seed 42",
            "t2va --also-seed 91 --also-seed 91",
            "fl2va --first x --also-seed 91",
            "t2va --download-only --also-seed 91",
        ] {
            assert!(parse_args(&format!("{args} --prompt pan")).is_err());
        }
    }

    #[test]
    fn generation_budget_uses_rounded_duration_and_conditioning() {
        let large = "--width 1344 --height 768 --max-tokens 65536";
        for frames in [210, 345] {
            let error = parse_args(&format!("t2va --prompt pan {large} --frames {frames}"))
                .err()
                .unwrap();
            assert!(error.contains("65536"));
        }
        let r = parse_args(&format!("t2va --prompt pan {large} --frames 209")).unwrap();
        let remaining = 65536 - (1008 * 62 + 2 * 348);
        assert!(r.target.check_budget(100, remaining - 100).is_ok());
        assert!(r.target.check_budget(100, remaining - 99).is_err());
        assert!(
            parse_args(&format!(
                "fl2va --first a --last b --prompt pan {large} --frames 209"
            ))
            .is_err()
        );
        assert!(parse_args(&format!("t2va --download-only {large} --frames 345")).is_ok());
        let small = parse_args("t2va --prompt pan").unwrap();
        assert!(small.target.check_budget(0, 16384).is_ok());
        assert!(small.target.check_budget(0, 16385).is_err());
    }

    #[test]
    fn token_override_is_per_request() {
        let args = "t2va --width 1344 --height 768 --frames 345 --adapter turbo-4 --prompt pan";
        assert!(parse_args(args).unwrap().auto_budget);
        assert!(
            parse_args(&format!("{args} --max-tokens auto --dry-run"))
                .unwrap()
                .auto_budget
        );
        assert!(parse_args("t2va --dry-run --download-only").is_err());
        let request = parse_args(&format!("{args} --max-tokens 131072")).unwrap();
        assert!(!request.auto_budget);
        assert_eq!(request.target.max_tokens, 131072);
        assert!(request.target.check_budget(0, 42).is_ok());
        assert!(request.target.check_budget(0, 16385).is_err());
        let exact = parse_args(&format!("{args} --max-tokens 104008")).unwrap();
        assert!(exact.target.check_budget(0, 42).is_ok());
        assert!(exact.target.check_budget(1, 42).is_err());
        assert!(exact.target.check_packed(104009).is_err());
        for value in ["0", "-1", "many", "131073", "103966"] {
            assert!(parse_args(&format!("{args} --max-tokens {value}")).is_err());
        }
        assert!(parse_args("t2va --prompt pan --max-tokens 100").is_err());
        assert!(parse_args("t2va --prompt pan --max-tokens 131072 --frames 346").is_err());
        assert!(parse_args(args).unwrap().auto_budget);
    }

    #[test]
    fn adapter_options() {
        let base = parse_args("t2va --prompt a").unwrap();
        assert!(base.adapter.is_none());
        assert_eq!(base.target.steps, 50);
        let small = parse_args("t2va --turbo 4 --prompt a").unwrap();
        assert_eq!(small.target.steps, 5);
        assert_eq!(small.adapter.unwrap().video_shift, 12.);
        let native =
            parse_args("fl2va --first img --width 1344 --height 768 --adapter turbo-4 --prompt a")
                .unwrap();
        assert_eq!(native.adapter.unwrap().video_shift, 6.);
        let large =
            parse_args("t2va --width 1344 --height 768 --adapter turbo-8 --steps 9 --prompt a")
                .unwrap();
        assert_eq!(large.adapter.unwrap().video_shift, 12.);
        let reference = parse_args("ref2va --image img --adapter pdd --prompt a").unwrap();
        assert_eq!(reference.target.steps, 9);
        assert!(reference.adapter.unwrap().file.contains("Ref2VA"));
        for opts in [
            "--turbo 6",
            "--adapter unknown",
            "--adapter turbo-4 --steps 4",
            "--steps 8 --adapter pdd",
            "--adapter pdd --turbo 8",
        ] {
            assert!(parse_args(&format!("t2va --prompt a {opts}")).is_err());
        }
    }
    #[test]
    fn ordered_inputs() {
        let r = parse_args("FL2VA --last b --first a --prompt pan").unwrap();
        assert_eq!(r.refs[0].0, Kind::First);
        assert_eq!(r.target.frames, 124);
        assert_eq!(r.cache_threshold, 0.);
        let r = parse_args("t2va --cache-threshold 0.08 --prompt pan").unwrap();
        assert_eq!(r.cache_threshold, 0.08);
        let r = parse_args("ref2va --video a --audio b --image c --prompt pan").unwrap();
        assert!(r.reference);
        assert_eq!(r.refs[0].0, Kind::Video);
        assert_eq!(r.refs[1].0, Kind::Audio);
    }
    #[test]
    fn workspace_options_and_features() {
        let r = parse_args(&format!(
            "ref2va --local-files-only --adapter pdd --revision {} --download-only",
            releases::H3.revision
        ))
        .unwrap();
        assert!(r.local_files_only && r.download_only && r.reference);
        assert_eq!(r.target.grid, [9, 16]);
        assert!(Request::parse(&[]).is_err());
        assert!(parse_args("t2va --prompt --local-files-only").is_err());
        assert!(parse_args("t2va --revision main --prompt pan").is_err());
        assert!(require_backend(Backend::Cpu).is_err());
        assert_eq!(
            require_backend(Backend::Auto).is_ok(),
            cfg!(any(h3_metal, h3_cuda))
        );
        assert_eq!(require_backend(Backend::Metal).is_ok(), cfg!(h3_metal));
        #[cfg(target_os = "linux")]
        assert_eq!(
            require_backend(
                parse_args("t2va --backend cuda --prompt pan")
                    .unwrap()
                    .backend
            )
            .is_ok(),
            cfg!(h3_cuda)
        );
    }

    #[test]
    fn pinned_adapter_matrix() {
        use std::collections::BTreeSet;
        let mut selected = BTreeSet::new();
        for reference in [false, true] {
            for area in [960 * 544, 960 * 544 + 1] {
                for preset in [Preset::Turbo4, Preset::Turbo8, Preset::Pdd] {
                    let spec = preset.select(reference, area);
                    assert_eq!(spec.preset, preset);
                    assert_eq!(spec.file.to_lowercase().contains("ref2v"), reference);
                    let large = area > 960 * 544;
                    let shift6 = (reference && preset == Preset::Turbo8)
                        || (!reference && large && preset == Preset::Turbo4);
                    assert_eq!(spec.video_shift, if shift6 { 6. } else { 12. });
                    let release = if preset == Preset::Pdd {
                        &releases::PDD
                    } else {
                        &releases::TURBO
                    };
                    assert!(release.files.iter().any(|&(name, _)| name == spec.file));
                    selected.insert(spec.file);
                }
            }
        }
        assert_eq!(selected.len(), 8);
    }

    #[test]
    fn frame_and_reference_limits() {
        for (requested, rounded) in [(22, 22), (23, 39), (120, 124), (345, 345)] {
            let r =
                parse_args(&format!("t2va --frames {requested} --steps 2 --prompt pan")).unwrap();
            assert_eq!(r.target.frames, rounded);
        }
        let refs = format!(
            "ref2va --prompt pan {} {}",
            "--image a ".repeat(9),
            "--video b ".repeat(3)
        );
        assert!(parse_args(&refs).is_ok());
        assert!(parse_args(&format!("{refs} --audio c")).is_err());
    }

    #[test]
    fn invalid_inputs() {
        for args in [
            "t2va --image a",
            "fl2va",
            "fl2va --last a --last b",
            "ref2va --audio a",
            "t2va --steps 1",
            "t2va --cache-threshold NaN",
            "t2va --cache-threshold -0.1",
            "t2va --cache-threshold 1.01",
            "t2va --cache-threshold fast",
            "t2va --width 123",
            "t2va --frames 346",
        ] {
            assert!(parse_args(&format!("{args} --prompt pan")).is_err());
        }
    }
}

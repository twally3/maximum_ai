use native::invalid;
use qwen_image::{LoadOptions, Request, Result};

const HELP: &str = "qwen_image [options] --prompt TEXT
qwen_image [options] --session  (one JSON request per line on stdin)
  --model MODEL      turbo (default), base, pinned Hub ID or local models/ directory
  --revision SHA     Require the pinned commit
  --local-files-only Disable downloads
  --backend BACKEND  auto or metal (Apple silicon, macOS 15+)
  --weights MODE     DiT weight storage (bf16, q8, q4). Fixed for a session
  --sdpa MODE        Full target attention (mpsgraph default, metal). Fixed for a session
  --image FILE       Reference image, repeat in order up to 10 times
  --ratio W:H        One of 1:1 4:3 3:4 3:2 2:3 16:9 9:16 (2K)
  --size WIDTHxHEIGHT  Explicit dimensions, multiples of 32
  --resolution N     Reference area side and automatic edit size (default 1024)
  --steps N          Base denoising steps (40). Turbo uses its saved schedule
  --attention MODE   Target attention (full, merge). Merge is approximate
  --cache MODE       Reuse predictions within a job (off, light, balanced, taylor)
  --seed N           First CPU random seed (42)
  --variations N     Render N consecutive seeds with shared conditioning (1)
  --batch-size N     Denoise up to N variations together (1)
  --output FILE      Output RGBA PNG (outputs/qwen_image.png)
  --repeat N         Repeat for timing with resident weights (1)";

fn run() -> Result<()> {
    #[cfg(qwen_metal)]
    let start = std::time::Instant::now();
    let args = std::env::args().skip(1);
    let (load, job) = parse(args)?;
    #[cfg(qwen_metal)]
    {
        let session = qwen_image::Session::open(&load)?;
        if let Some(job) = job {
            session.generate_once(&job)?;
            let total = start.elapsed().as_secs_f32();
            if job.variations == 1 {
                eprintln!("Wrote {} in {total:.2}s total", job.output.display());
            } else {
                eprintln!("Wrote {} variations in {total:.2}s total", job.variations);
            }
        } else {
            session.serve()?;
        }
        Ok(())
    }
    #[cfg(not(qwen_metal))]
    {
        let _ = job;
        load.check_backend()
    }
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}\n{HELP}");
        std::process::exit(2);
    }
}
fn parse(mut args: impl Iterator<Item = String>) -> Result<(LoadOptions, Option<Request>)> {
    let mut load = LoadOptions::default();
    let mut session = false;
    let mut job = Vec::new();
    while let Some(key) = args.next() {
        match key.as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "--session" => {
                session = true;
                continue;
            }
            "--local-files-only" => {
                load.local_files_only = true;
                continue;
            }
            _ => {}
        }
        let value = args
            .next()
            .filter(|value| {
                !matches!(
                    value.as_str(),
                    "--help"
                        | "-h"
                        | "--session"
                        | "--local-files-only"
                        | "--model"
                        | "--revision"
                        | "--backend"
                        | "--weights"
                        | "--sdpa"
                        | "--prompt"
                        | "--image"
                        | "--size"
                        | "--ratio"
                        | "--resolution"
                        | "--steps"
                        | "--attention"
                        | "--cache"
                        | "--seed"
                        | "--variations"
                        | "--batch-size"
                        | "--output"
                        | "--repeat"
                )
            })
            .ok_or_else(|| invalid(format!("Missing value for {key}")))?;
        match key.as_str() {
            "--model" if !value.is_empty() => load.model = value.into(),
            "--revision" => load.revision = Some(value),
            "--backend" => load.backend = value.parse()?,
            "--weights" => load.precision = value.parse()?,
            "--sdpa" => load.sdpa = value.parse()?,
            _ => job.push((key, value)),
        }
    }
    if session && !job.is_empty() {
        return Err(invalid("Pass job options in JSON when using --session"));
    }
    Ok((
        load,
        if session {
            None
        } else {
            Some(Request::from_args(job)?)
        },
    ))
}
#[test]
fn sdpa_selection_is_independent_of_query_merging() {
    use qwen_image::{Attention, Sdpa};
    let parse_args = |s: &str| parse(s.split_whitespace().map(String::from)).unwrap();
    assert_eq!(parse_args("--prompt test").0.sdpa, Sdpa::MpsGraph);
    assert_eq!(
        parse_args("--sdpa mpsgraph --session").0.sdpa,
        Sdpa::MpsGraph
    );
    assert_eq!(parse_args("--session --sdpa metal").0.sdpa, Sdpa::Metal);
    let (load, job) = parse_args("--sdpa metal --attention merge --prompt test");
    assert_eq!(load.sdpa, Sdpa::Metal);
    assert_eq!(job.unwrap().attention, Attention::Merge);
}

#[test]
fn session_options_are_process_wide() {
    use qwen_image::{Backend, Precision};
    let args = |s: &str| parse(s.split_whitespace().map(String::from));
    let (load, job) =
        args("--model base --session --local-files-only --weights q8 --backend metal").unwrap();
    assert!(job.is_none() && load.local_files_only);
    assert_eq!(load.backend, Backend::Metal);
    assert_eq!(load.precision, Precision::Q8);
    assert!(args("--session --prompt x").is_err());
    assert!(args("--session --model").is_err());
    assert!(args("--weights q3 --prompt x").is_err());
    assert!(args("--backend x --prompt y").is_err());
}

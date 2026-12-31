fn help() -> String {
    #[cfg(not(target_os = "linux"))]
    let (platform, backend, format) = (
        "Apple silicon",
        "metal (Apple silicon, macOS 15+)",
        "H.264 + AAC file (outputs/minimax_h3.mp4)",
    );
    #[cfg(target_os = "linux")]
    let (platform, backend, format) = (
        "NVIDIA GPUs",
        "cuda (Linux, SM 80+, build with --features cuda)",
        "uncompressed video + stereo PCM (outputs/minimax_h3.avi)",
    );
    let variants = if cfg!(all(target_os = "linux", feature = "cuda")) {
        "\n  --also-seed N    additional t2va seed, repeatable (OUTPUT-seed-N.avi)"
    } else {
        ""
    };
    format!(
        "MiniMax H3 • local generation on {platform}
  minimax_h3 t2va --prompt TEXT [options]
  minimax_h3 fl2va --prompt TEXT --first IMAGE --last IMAGE [options]
  minimax_h3 ref2va --prompt TEXT [--image PATH] [--video PATH] [--audio PATH] [options]
  minimax_h3 prepare-checks [--local-files-only]   Short test fixtures (9 GiB transfer)
  minimax_h3 pack INPUT.safetensors OUTPUT.h3

  --model MODEL      MiniMaxAI/MiniMax-H3 or a local directory under models/
  --revision SHA   require the pinned H3 revision
  --local-files-only  never download missing files
  --download-only  prepare the selected model without rendering
  --backend NAME   auto or {backend}
  --output PATH    {format}
  --width N        pixel width, multiple of 32 (512)
  --height N       pixel height, multiple of 32 (288)
  --frames N       24 fps, rounded up to 17n+5 (120 becomes 124)
  --max-tokens auto|N  hardware-aware joint token budget (default auto, override 1–131072)
  --dry-run        report token and memory estimates offline without generation or export
  --steps N        schedule points, including the endpoint (50)
  --adapter NAME   turbo-4, turbo-8 (LightX2V) or pdd (Alibaba PAI, 8 passes)
  --turbo N        shorthand for --adapter turbo-4 or turbo-8
  --cache-threshold F  approximate residual reuse, 0 disables (default), try 0.08
  --ref-edge N     reference image short edge, multiple of 32 (512)
  --seed N         unsigned 64-bit seed (42){variants}
Ref2VA accepts repeated references in command-line order. FL2VA also works with one endpoint."
    )
}

fn cli() -> native::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        println!("{}", help());
        return Ok(());
    }
    if args[0] == "prepare-checks" {
        return match &args[1..] {
            [] => minimax_h3::prepare_checks(false),
            [flag] if flag == "--local-files-only" => minimax_h3::prepare_checks(true),
            _ => Err(native::invalid(help())),
        };
    }
    if args[0] == "pack" {
        if args.len() != 3 {
            return Err(native::invalid(help()));
        }
        return minimax_h3::pack(args[1].as_ref(), args[2].as_ref());
    }
    minimax_h3::Request::parse(&args)?.run()
}
fn main() {
    if let Err(e) = cli() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

fn main() {
    if let Err(e) = nemotron::cli::live_main() {
        eprintln!("{e}");
        std::process::exit(1)
    }
}

mod cli;
fn main() {
    if let Err(error) = cli::run() {
        eprintln!("qwen3_tts: {error}");
        std::process::exit(2);
    }
}

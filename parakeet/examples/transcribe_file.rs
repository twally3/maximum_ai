#[path = "../src/cli.rs"]
mod cli;
fn main() {
    if let Err(e) = cli::run() {
        eprintln!("[transcribe_file] {e}");
        std::process::exit(2);
    }
}

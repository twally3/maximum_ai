mod cli;
fn main() {
    if let Err(e) = cli::run() {
        eprintln!("[parakeet] {e}");
        std::process::exit(2);
    }
}

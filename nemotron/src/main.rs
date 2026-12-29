fn main() {
    if let Err(e) = nemotron::cli::file_main() {
        eprintln!("{e}");
        std::process::exit(1)
    }
}

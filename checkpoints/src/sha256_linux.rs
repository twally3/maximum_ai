//! Stream files and readers through the system SHA-256 utility.
use native::{Result, invalid};
use std::{
    fs::File,
    io::{self, Read},
    path::Path,
    process::{Command, Output, Stdio},
};

const SHA256SUM: &str = "/usr/bin/sha256sum";

pub fn sha256_file(path: impl AsRef<Path>) -> Result<String> {
    // Feed an open file so filenames cannot affect arguments or output encoding.
    let result = Command::new(SHA256SUM).stdin(File::open(path)?).output()?;
    parse_digest(result)
}

pub fn sha256_reader(mut reader: impl Read) -> Result<String> {
    let mut child = Command::new(SHA256SUM)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let copied = io::copy(&mut reader, child.stdin.as_mut().expect("piped stdin"));
    // Close stdin and reap the child even if reading failed midway.
    let output = child.wait_with_output();
    copied?;
    parse_digest(output?)
}

fn parse_digest(result: Output) -> Result<String> {
    let digest = std::str::from_utf8(&result.stdout)?
        .split_whitespace()
        .next()
        .unwrap_or("");
    if !result.status.success()
        || digest.len() != 64
        || !digest.bytes().all(|c| c.is_ascii_hexdigit())
    {
        return Err(invalid("Could not compute SHA-256"));
    }
    Ok(digest.to_owned())
}

//! Incremental data-only releases. Publish one verified file at a time so
//! mutually exclusive components can share a cache and raw shards can be
//! converted before fetching the next one.
use crate::{Cache, Spec, component, hub, read_marker, reject_link, verify::digest};
use native::{Result, invalid};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::Stdio,
};

pub struct PinnedFiles<'a> {
    spec: &'a Spec,
    directory: PathBuf,
    receipts: PathBuf,
    download: bool,
    _lock: Option<fs::File>,
}

fn exclusive_lock(path: &Path) -> Result<fs::File> {
    reject_link(path)?;
    let file = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)?;
    file.lock()?;
    Ok(file)
}

// Callers serialize updates to the marker. Never expose a partial value,
// even if writing or syncing the temporary file runs out of space.
fn write_marker(path: &Path, value: &str) -> Result<()> {
    let mut attempt = 0;
    let (tmp, mut file) = loop {
        let tmp = path.with_added_extension(format!("{attempt}.tmp"));
        match fs::File::create_new(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => attempt += 1,
            Err(e) => return Err(e.into()),
        }
    };
    let result = (|| {
        file.write_all(value.as_bytes())?;
        file.sync_all()?;
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    Ok(result?)
}

enum Transfer {
    Complete,
    RangeRejected,
}

// Transport errors leave the partial transfer intact. A completed file with
// the wrong hash cannot be repaired by appending more bytes.
fn download_verified(
    part: &Path,
    hash: &str,
    mut transfer: impl FnMut(bool) -> Result<Transfer>,
) -> Result<()> {
    let resume = part.try_exists()?;
    if resume && digest(part, None)?.eq_ignore_ascii_case(hash) {
        return Ok(());
    }
    for resume in [resume, false] {
        if matches!(transfer(resume)?, Transfer::Complete)
            && digest(part, None)?.eq_ignore_ascii_case(hash)
        {
            return Ok(());
        }
        fs::remove_file(part)?;
    }
    Err(invalid(format!(
        "SHA-256 mismatch for {} after retry",
        part.display()
    )))
}

impl Cache {
    /// Select a pinned Hub release or a read-only export under models/.
    /// The file list is an allowlist, not a list of mandatory downloads.
    pub fn pinned_files<'a>(&self, spec: &'a Spec, model: &Path) -> Result<PinnedFiles<'a>> {
        let Some((owner, repo)) = spec.id.split_once('/') else {
            return Err(invalid("Expected an owner/model Hub ID"));
        };
        if !component(owner)
            || !component(repo)
            || spec.id.contains("--")
            || !hub::commit_id(spec.revision)
            || spec.files.iter().any(|(name, sha)| {
                !name.split('/').all(component)
                    || sha.len() != 64
                    || !sha.bytes().all(|b| b.is_ascii_hexdigit())
            })
        {
            return Err(invalid("Invalid pinned release"));
        }
        let remote = model == Path::new(spec.id);
        let download = remote && !self.local_files_only;
        let mut lock = None;
        let directory = if remote {
            let repo = self.root.join(format!("{owner}--{repo}"));
            reject_link(&repo)?;
            let dir = repo.join(spec.revision);
            reject_link(&dir)?;
            if download {
                fs::create_dir_all(&dir)?;
                lock = Some(exclusive_lock(&repo.join(".download.lock"))?);
            }
            dir
        } else {
            let local = self.local_path(model)?.ok_or_else(|| {
                invalid(format!(
                    "Expected {} or a local export under models/",
                    spec.id
                ))
            })?;
            let dir = local.canonicalize()?;
            if !dir.starts_with(&self.root) || !dir.is_dir() {
                return Err(invalid(
                    "Local checkpoints must be directories under models/",
                ));
            }
            dir
        };
        let marker = directory.join("revision.txt");
        match read_marker(&marker)? {
            Some(rev) if rev == spec.revision => {}
            Some(rev) if download && spec.revision.starts_with(&rev) => {
                write_marker(&marker, spec.revision)?;
            }
            Some(_) => return Err(invalid("Wrong pinned revision")),
            None if download => write_marker(&marker, spec.revision)?,
            _ => {}
        }
        Ok(PinnedFiles {
            spec,
            directory,
            download,
            _lock: lock,
            receipts: self.root.join(".derived"),
        })
    }
}

impl PinnedFiles<'_> {
    pub fn downloads_enabled(&self) -> bool {
        self.download
    }
    fn source(&self, name: &str) -> Result<(PathBuf, &str)> {
        let &(_, hash) = self
            .spec
            .files
            .iter()
            .find(|(n, _)| *n == name)
            .ok_or_else(|| invalid(format!("Unpinned file {name}")))?;
        let mut path = self.directory.clone();
        for part in name.split('/') {
            path.push(part);
            reject_link(&path)?;
        }
        Ok((path, hash))
    }

    fn fetch(&self, name: &str, path: &Path, hash: &str) -> Result<PathBuf> {
        if !self.download {
            return Err(invalid(format!(
                "Missing local checkpoint file {}",
                path.display()
            )));
        }
        let part = path.with_file_name(format!(
            ".{}.part",
            path.file_name().unwrap().to_string_lossy()
        ));
        reject_link(&part)?;
        fs::create_dir_all(path.parent().unwrap())?;
        let Spec { id, revision, .. } = self.spec;
        download_verified(&part, hash, |resume| {
            eprintln!("Downloading {id}/{name}");
            let mut curl = hub::curl();
            if resume {
                curl.args(["--continue-at", "-"]);
            }
            let result = curl
                .args(["--write-out", "%{response_code}", "--output"])
                .arg(&part)
                .arg(format!(
                    "https://huggingface.co/{id}/resolve/{revision}/{name}?download=true"
                ))
                .stderr(Stdio::inherit())
                .output()?;
            if result.status.success() {
                Ok(Transfer::Complete)
            } else if resume && (result.status.code() == Some(33) || result.stdout == b"416") {
                // The existing prefix may already span the entire remote file.
                Ok(Transfer::RangeRejected)
            } else {
                Err(invalid(format!(
                    "Incomplete download of {id}/{name}. Run again to resume."
                )))
            }
        })?;
        Ok(part)
    }

    /// Verify an optional cached file without fetching it. Corrupt files
    /// and invalid names remain errors even for an offline preview.
    pub fn cached_file(&self, name: &str) -> Result<Option<PathBuf>> {
        let (path, hash) = self.source(name)?;
        if !path.try_exists()? {
            return Ok(None);
        }
        digest(&path, Some(hash))?;
        Ok(Some(path))
    }

    pub fn file(&self, name: &str) -> Result<PathBuf> {
        let (path, hash) = self.source(name)?;
        if path.exists() {
            digest(&path, Some(hash))?;
        } else {
            fs::rename(self.fetch(name, &path, hash)?, &path)?;
        }
        Ok(path)
    }

    /// Verify a large cached release in parallel against independently pinned
    /// contiguous SHA-256 ranges. The final range can be shorter. A fresh
    /// download must still pass the whole-file digest from the release spec.
    pub fn file_with_parts(&self, name: &str, bytes: u64, parts: &[&str]) -> Result<PathBuf> {
        use std::io::{Read, Seek, SeekFrom};
        let (path, _) = self.source(name)?;
        if bytes == 0 || parts.is_empty() || parts.len() > 64 {
            return Err(invalid(format!("Invalid pinned size or ranges for {name}")));
        }
        let stride = bytes.div_ceil(parts.len() as u64);
        if bytes.div_ceil(stride) != parts.len() as u64 {
            return Err(invalid("Empty checkpoint range"));
        }
        if !path.try_exists()? {
            return self.file(name);
        }
        let meta = path.metadata()?;
        if !meta.is_file() || meta.len() != bytes {
            return Err(invalid(format!("Unexpected size for {name}")));
        }
        std::thread::scope(|scope| -> Result<()> {
            let mut jobs = Vec::new();
            let path = &path;
            for (index, &expected) in parts.iter().enumerate() {
                jobs.push(std::thread::Builder::new().spawn_scoped(
                    scope,
                    move || -> Result<()> {
                        let mut file = fs::File::open(path)?;
                        let start = index as u64 * stride;
                        file.seek(SeekFrom::Start(start))?;
                        let hash = crate::sha256::sha256_reader(file.take(stride))?;
                        if hash != expected {
                            return Err(invalid(format!(
                                "SHA-256 mismatch for {name} part {index}"
                            )));
                        }
                        Ok(())
                    },
                )?);
            }
            for job in jobs {
                job.join()
                    .map_err(|_| invalid("Verification worker failed"))??;
            }
            Ok(())
        })?;
        Ok(path)
    }

    /// Prefer an existing verified conversion or original. For a missing
    /// shard convert the verified staging file and discard only that file.
    pub fn converted(
        &self,
        name: &str,
        extension: &str,
        convert: impl FnOnce(&Path, &Path) -> Result<()>,
    ) -> Result<PathBuf> {
        let (path, hash) = self.source(name)?;
        let receipt = self.receipt(hash, extension)?;
        let output = path.with_extension(extension);
        reject_link(&output)?;
        if output.exists() {
            let expected = read_marker(&receipt)?.ok_or_else(|| {
                invalid(format!(
                    "No trusted conversion digest for {}",
                    output.display()
                ))
            })?;
            digest(&output, Some(&expected))?;
            return Ok(output);
        }
        if path.exists() {
            return self.file(name);
        }
        let part = self.fetch(name, &path, hash)?;
        self.publish(&part, &output, &receipt, convert)?;
        fs::remove_file(part)?;
        Ok(output)
    }

    fn receipt(&self, hash: &str, extension: &str) -> Result<PathBuf> {
        if !component(extension) {
            return Err(invalid("Invalid conversion extension"));
        }
        // Keep trust records separate from arbitrary local exports. A sidecar
        // next to a supplied file cannot authorize it or override a source pin.
        reject_link(&self.receipts)?;
        let path = self.receipts.join(format!("{hash}.{extension}.sha256"));
        reject_link(&path)?;
        Ok(path)
    }

    /// Explicit conversion of a pinned original. Never modify the input.
    pub fn convert_file(
        &self,
        eligible: impl Fn(&str) -> bool,
        input: &Path,
        output: &Path,
        convert: impl FnOnce(&Path, &Path) -> Result<()>,
    ) -> Result<()> {
        let hash = digest(input, None)?;
        if !self
            .spec
            .files
            .iter()
            .any(|&(name, pin)| eligible(name) && pin.eq_ignore_ascii_case(&hash))
        {
            return Err(invalid(format!(
                "Not a pinned shard of {}: {}",
                self.spec.id,
                input.display()
            )));
        }
        let ext = output
            .extension()
            .and_then(|s| s.to_str())
            .ok_or_else(|| invalid("Expected an output extension"))?;
        let receipt = self.receipt(&hash, ext)?;
        self.publish(input, output, &receipt, convert)
    }

    fn publish(
        &self,
        input: &Path,
        output: &Path,
        receipt: &Path,
        convert: impl FnOnce(&Path, &Path) -> Result<()>,
    ) -> Result<()> {
        reject_link(output)?;
        if output.exists() {
            return Err(invalid(format!("Already exists: {}", output.display())));
        }
        fs::create_dir_all(&self.receipts)?;
        let tmp = output.with_file_name(format!(
            ".{}.{}.part",
            output.file_name().unwrap().to_string_lossy(),
            std::process::id()
        ));
        reject_link(&tmp)?;
        if tmp.exists() {
            return Err(invalid(format!("Stale conversion {}", tmp.display())));
        }
        let result = (|| {
            convert(input, &tmp)?;
            let hash = digest(&tmp, None)?;
            // Explicit conversions can race with downloads across repositories.
            // Repair legacy truncated receipts only from a verified source.
            let _lock = exclusive_lock(&self.receipts.join(".publish.lock"))?;
            match read_marker(receipt)? {
                Some(pin) if pin.eq_ignore_ascii_case(&hash) => {}
                Some(pin) if !hash.starts_with(&pin) => {
                    return Err(invalid(format!(
                        "SHA-256 mismatch for {}",
                        output.display()
                    )));
                }
                _ => write_marker(receipt, &hash)?,
            }
            fs::hard_link(&tmp, output)?;
            Ok(())
        })();
        if tmp.exists() {
            fs::remove_file(tmp)?;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{ABC, SPEC, fixture};

    const PARTS: Spec = Spec {
        files: &[("a/model.safetensors", ABC), ("b/model.safetensors", ABC)],
        ..SPEC
    };
    const RAW: &str = "a/model.safetensors";

    #[test]
    fn corrupt_resumes_restart_once_from_zero() -> Result<()> {
        let (_tmp, _, root) = fixture()?;
        let part = root.join(".weights.part");
        for prefix in ["x", "xyz"] {
            fs::write(&part, prefix)?;
            let mut calls = vec![];
            download_verified(&part, ABC, |resume| {
                calls.push(resume);
                if resume {
                    if prefix.len() == 3 {
                        return Ok(Transfer::RangeRejected);
                    }
                    fs::File::options()
                        .append(true)
                        .open(&part)?
                        .write_all(b"bc")?;
                } else {
                    assert!(!part.exists());
                    fs::write(&part, "abc")?;
                }
                Ok(Transfer::Complete)
            })?;
            assert_eq!(calls, [true, false]);
            assert_eq!(fs::read(&part)?, b"abc");
            download_verified(&part, ABC, |_| panic!("already complete"))?;
        }
        let mut attempts = 0;
        fs::remove_file(&part)?;
        let result = download_verified(&part, ABC, |resume| {
            assert!(!resume);
            attempts += 1;
            fs::write(&part, "bad")?;
            Ok(Transfer::Complete)
        });
        assert!(result.is_err());
        assert_eq!(attempts, 2);
        assert!(!part.exists());
        Ok(())
    }

    #[test]
    fn interrupted_transfers_keep_their_prefix() -> Result<()> {
        let (_tmp, _, root) = fixture()?;
        let part = root.join(".weights.part");
        let result = download_verified(&part, ABC, |resume| {
            assert!(!resume);
            fs::write(&part, "ab")?;
            Err(invalid("connection lost"))
        });
        assert!(result.is_err());
        assert_eq!(fs::read(&part)?, b"ab");
        download_verified(&part, ABC, |resume| {
            assert!(resume);
            fs::File::options()
                .append(true)
                .open(&part)?
                .write_all(b"c")?;
            Ok(Transfer::Complete)
        })?;
        assert_eq!(fs::read(&part)?, b"abc");
        Ok(())
    }

    #[test]
    fn interrupted_marker_publication_recovers_without_replacing_pins() -> Result<()> {
        let (_tmp, mut cache, root) = fixture()?;
        cache.local_files_only = false;
        let marker = root.join("revision.txt");
        fs::write(&marker, &SPEC.revision[..5])?;
        let source = Path::new(SPEC.id);
        let files = cache.pinned_files(&SPEC, source)?;
        assert_eq!(fs::read_to_string(&marker)?, SPEC.revision);
        let receipt = files.receipt(ABC, "h3")?;
        fs::create_dir_all(&files.receipts)?;
        let input = root.join("model.safetensors");
        let output = root.join("model.h3");
        let convert = || {
            files.convert_file(
                |_| true,
                &input,
                &output,
                |_, tmp| {
                    fs::write(tmp, "abc")?;
                    Ok(())
                },
            )
        };
        // Leftovers from a stopped atomic write must not block the next writer.
        fs::write(receipt.with_added_extension("0.tmp"), "partial")?;
        for partial in ["", &ABC[..11]] {
            fs::write(&receipt, partial)?;
            convert()?;
            assert_eq!(fs::read_to_string(&receipt)?, ABC);
            fs::remove_file(&output)?;
            convert()?;
            fs::remove_file(&output)?;
        }
        let wrong = "0".repeat(64);
        fs::write(&receipt, &wrong)?;
        assert!(convert().is_err());
        assert!(!output.exists());
        assert_eq!(fs::read_to_string(&receipt)?, wrong);
        drop(files);
        fs::write(&marker, "0".repeat(40))?;
        assert!(cache.pinned_files(&SPEC, source).is_err());
        Ok(())
    }

    #[test]
    fn cached_ranges_verify_the_last_short_part_and_check_pins() -> Result<()> {
        use crate::sha256::sha256_reader;
        let (_tmp, cache, root) = fixture()?;
        fs::create_dir(root.join("a"))?;
        let files = cache.pinned_files(&PARTS, &root)?;
        let first = sha256_reader(&b"ab"[..])?;
        let last = sha256_reader(&b"c"[..])?;
        let parts = [first.as_str(), last.as_str()];
        let check = || files.file_with_parts(RAW, 3, &parts);
        assert!(check().is_err());
        let path = root.join(RAW);
        fs::write(&path, "abc")?;
        assert_eq!(check()?, path);
        assert!(files.file_with_parts(RAW, 3, &[]).is_err());
        assert!(files.file_with_parts(RAW, 3, &[ABC; 4]).is_err());
        assert!(files.file_with_parts("../other", 3, &parts).is_err());
        for contents in ["Abc", "aBc", "abC", "ab", "abcd"] {
            fs::write(&path, contents)?;
            assert!(check().is_err());
        }
        Ok(())
    }
    #[test]
    fn selected_files_only_and_no_local_downloads() -> Result<()> {
        let (_tmp, mut cache, root) = fixture()?;
        cache.local_files_only = false;
        fs::create_dir(root.join("a"))?;
        fs::write(root.join(RAW), "abc")?;
        fs::write(root.join("a/extra.safetensors"), "abc")?;
        let files = cache.pinned_files(&PARTS, &root)?;
        assert!(!files.downloads_enabled());
        assert_eq!(files.cached_file(RAW)?, Some(root.join(RAW)));
        assert!(files.cached_file("b/model.safetensors")?.is_none());
        assert!(files.cached_file("../config.json").is_err());
        assert_eq!(files.file(RAW)?, root.join(RAW));
        assert!(files.file("b/model.safetensors").is_err());
        assert!(files.file("a/extra.safetensors").is_err());
        assert!(files.file("../config.json").is_err());
        fs::write(root.join(RAW), "bad")?;
        assert!(files.cached_file(RAW).is_err());
        assert!(files.file(RAW).is_err());
        std::os::unix::fs::symlink(root.join("a"), root.join("b"))?;
        assert!(files.file("b/model.safetensors").is_err());
        fs::write(root.join("revision.txt"), "bad")?;
        assert!(cache.pinned_files(&PARTS, &root).is_err());
        Ok(())
    }

    #[test]
    fn staged_conversion_retries_and_verifies_offline() -> Result<()> {
        let (_tmp, mut cache, root) = fixture()?;
        let source = Path::new(PARTS.id);
        let raw = root.join("a/.model.safetensors.part");
        let packed = root.join("a/model.h3");
        fs::create_dir(root.join("a"))?;
        fs::write(&raw, "abc")?;
        let offline = cache.pinned_files(&PARTS, source)?;
        assert!(offline.file(RAW).is_err());
        cache.local_files_only = false;
        let online = cache.pinned_files(&PARTS, source)?;
        assert!(
            online
                .converted(RAW, "h3", |_, tmp| {
                    fs::write(tmp, "incomplete")?;
                    Err(invalid("interrupted"))
                })
                .is_err()
        );
        assert!(!packed.exists() && raw.exists());
        let path = online.converted(RAW, "h3", |input, tmp| {
            assert_eq!(fs::read(input)?, b"abc");
            fs::write(tmp, "packed")?;
            Ok(())
        })?;
        assert_eq!(path, packed);
        assert!(!raw.exists() && !root.join(RAW).exists());
        assert!(!root.join("b").exists());
        let cached = || offline.converted(RAW, "h3", |_, _| panic!("unexpected conversion"));
        assert_eq!(cached()?, packed);
        fs::write(&packed, "abc")?;
        fs::write(root.join("a/model.h3.sha256"), ABC)?;
        assert!(cached().is_err());
        Ok(())
    }

    #[test]
    fn explicit_conversion_requires_the_source_pin_and_preserves_inputs() -> Result<()> {
        let (_tmp, cache, root) = fixture()?;
        let files = cache.pinned_files(&SPEC, &root)?;
        let input = root.join("model.safetensors");
        let output = root.join("model.h3");
        let name = "model.safetensors";
        let convert = || {
            files.convert_file(
                |n| n == name,
                &input,
                &output,
                |_, out| {
                    fs::write(out, "converted")?;
                    Ok(())
                },
            )
        };
        fs::write(&input, "wrong")?;
        assert!(convert().is_err());
        assert!(!output.exists());
        fs::write(&input, "abc")?;
        assert_eq!(files.converted(name, "h3", |_, _| unreachable!())?, input);
        convert()?;
        assert!(convert().is_err());
        assert_eq!(fs::read(&input)?, b"abc");
        assert_eq!(fs::read(&output)?, b"converted");
        assert_eq!(files.converted(name, "h3", |_, _| unreachable!())?, output);
        Ok(())
    }
}

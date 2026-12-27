//! Resolve and verify data-only model snapshots under the workspace's models/ directory.
mod hub;
mod sha256;
mod verify;

use native::{Result, invalid, json::Value};
pub use sha256::sha256_file;
use std::{
    fs,
    path::{Path, PathBuf},
};

/// Models own their release pins and the list of files they consume.
pub struct Spec {
    pub id: &'static str,
    pub revision: &'static str,
    /// Required release files and their SHA-256 digests.
    pub files: &'static [(&'static str, &'static str)],
    /// Additional data or license files to download when present.
    pub optional: &'static [&'static str],
}

pub struct Snapshot {
    directory: PathBuf,
    /// Verified weight sizes and digests, plus the configuration digest.
    identity: Value,
}

impl Snapshot {
    pub fn path(&self) -> &Path {
        &self.directory
    }

    pub fn identity(&self) -> &Value {
        &self.identity
    }

    /// Check a parent model against an adapter's digest without reading the weights again.
    pub fn require_weight(&self, name: &str, sha256: &str) -> Result<()> {
        let actual = self
            .identity
            .get("files")?
            .get(name)?
            .get("sha256")?
            .string()?;
        if !actual.eq_ignore_ascii_case(sha256) {
            return Err(invalid(format!(
                "Required SHA-256 does not match {}",
                self.directory.join(name).display()
            )));
        }
        Ok(())
    }
}

pub struct Cache {
    root: PathBuf,
    local_files_only: bool,
}

impl Cache {
    /// Cargo starts binaries at the workspace root and tests in the package directory.
    pub fn workspace(local_files_only: bool) -> Result<Self> {
        let cwd = std::env::current_dir()?;
        let workspace = cwd
            .ancestors()
            .find(|p| p.join("Cargo.toml").is_file() && p.join("checkpoints/Cargo.toml").is_file())
            .ok_or_else(|| invalid("Run from the maximum_ai workspace"))?;
        let root = workspace.join("models");
        reject_link(&root)?;
        Ok(Self {
            root,
            local_files_only,
        })
    }

    pub fn resolve(&self, spec: &Spec, model: &Path, revision: Option<&str>) -> Result<Snapshot> {
        if spec.files.iter().any(|(name, _)| !component(name)) {
            return Err(invalid("Invalid release filename"));
        }
        let local = if model.starts_with("models") {
            self.root.join(model.strip_prefix("models")?)
        } else {
            model.to_owned()
        };
        if model.is_absolute()
            || model.starts_with("models")
            || model.starts_with(".")
            || model.is_dir()
        {
            let directory = local.canonicalize().map_err(|e| {
                invalid(format!("Cannot open checkpoint {} ({e})", local.display()))
            })?;
            if !directory.starts_with(&self.root)
                || !directory.is_dir()
                || directory
                    .file_name()
                    .is_some_and(|s| s.to_string_lossy().ends_with(".part"))
            {
                return Err(invalid(
                    "Local checkpoints must be directories under the workspace models/ directory",
                ));
            }
            let saved = read_marker(&directory.join("revision.txt"))?;
            if let Some(rev) = revision
                && saved.as_deref() != Some(rev)
            {
                return Err(invalid(format!(
                    "Local checkpoint revision does not match {rev}"
                )));
            }
            let official = self
                .root
                .join(spec.id.replace('/', "--"))
                .join(spec.revision);
            if directory == official && saved.as_deref() != Some(spec.revision) {
                return Err(invalid("Missing or mismatched checkpoint revision.txt"));
            }
            return verify::snapshot(spec, &directory, saved.as_deref() == Some(spec.revision));
        }
        let id = model
            .to_str()
            .ok_or_else(|| invalid("Model identifier must be UTF-8"))?;
        let revision = revision.unwrap_or(if id == spec.id { spec.revision } else { "main" });
        hub::resolve(self, spec, id, revision)
    }
}

fn read_marker(path: &Path) -> Result<Option<String>> {
    reject_link(path)?;
    match fs::read_to_string(path) {
        Ok(s) => Ok(Some(s.trim().to_owned())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn reject_link(path: &Path) -> Result<()> {
    if path.is_symlink() {
        return Err(invalid(format!(
            "Unexpected checkpoint symlink {}",
            path.display()
        )));
    }
    Ok(())
}

fn component(name: &str) -> bool {
    !matches!(name, "" | "." | "..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

#[cfg(test)]
mod tests;

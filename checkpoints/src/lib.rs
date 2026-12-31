//! Resolve and verify data-only model snapshots under the workspace's models/ directory.
mod hub;
mod pinned;
pub use pinned::PinnedFiles;
#[cfg_attr(target_os = "linux", path = "sha256_linux.rs")]
mod sha256;
mod verify;

use native::{Result, invalid, json::Value};
pub use sha256::{sha256_file, sha256_reader};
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

impl Spec {
    // Diffusers pipelines list every component shard explicitly. Never discover
    // additional files via directory scans or unverified component indexes.
    fn pipeline(&self) -> bool {
        self.files
            .iter()
            .any(|(name, _)| *name == "model_index.json")
    }

    fn selection(&self) -> Selection<'_> {
        Selection {
            spec: self,
            gguf: self.gguf(),
        }
    }

    // A standalone GGUF embeds its configuration, vocabulary and tensor directory.
    // Select the format from the release, never from untrusted directory contents.
    fn gguf(&self) -> Option<&'static str> {
        match self.files {
            [(name, _)] if name.ends_with(".gguf") => Some(name),
            _ => None,
        }
    }
}

// The release supplies the trust policy. An alternate GGUF filename selects
// one file from a different export without rewriting the release pins.
#[derive(Clone, Copy)]
struct Selection<'a> {
    spec: &'a Spec,
    gguf: Option<&'a str>,
}

impl Selection<'_> {
    fn weight_files(&self, directory: &Path) -> Result<Vec<String>> {
        if let Some(name) = self.gguf {
            Ok(vec![name.to_owned()])
        } else if self.spec.pipeline() {
            Ok(self
                .spec
                .files
                .iter()
                .filter(|(name, _)| name.ends_with(".safetensors"))
                .map(|(name, _)| (*name).to_owned())
                .collect())
        } else {
            native::checkpoint::weight_files(directory)
        }
    }
}

pub struct Snapshot {
    directory: PathBuf,
    /// Verified weight sizes and digests, plus the configuration digest when separate.
    identity: Value,
}

impl Snapshot {
    /// Open only the verified safetensors belonging to one pipeline component.
    pub fn open_component(&self, name: &str) -> Result<native::checkpoint::Weights> {
        if !component(name) {
            return Err(invalid("Invalid component name"));
        }
        let prefix = format!("{name}/");
        let files = self
            .identity
            .get("files")?
            .object()?
            .keys()
            .filter_map(|file| file.strip_prefix(&prefix));
        native::checkpoint::Weights::open_files(&self.directory.join(name), files)
    }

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
        self.resolve_selected(spec.selection(), model, revision)
    }

    /// Resolve one GGUF, returning the exact verified file. A Hub ID may
    /// itself end in .gguf, so only split a filename from a local path.
    pub fn resolve_gguf(
        &self,
        spec: &Spec,
        model: &Path,
        revision: Option<&str>,
        filename: Option<&str>,
    ) -> Result<PathBuf> {
        let default = spec
            .gguf()
            .ok_or_else(|| invalid("Expected a standalone GGUF release"))?;
        let local = self.local_path(model)?;
        let (source, name) = if let Some(path) = local.as_ref()
            && !path.is_dir()
            && path.extension().is_some_and(|ext| ext == "gguf")
        {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| invalid("Expected a UTF-8 GGUF filename"))?;
            if filename.is_some_and(|requested| requested != name) {
                return Err(invalid("GGUF filename conflicts with the local file path"));
            }
            (path.parent().unwrap(), name)
        } else {
            (model, filename.unwrap_or(default))
        };
        if !component(name) || !name.ends_with(".gguf") {
            return Err(invalid("Expected a single .gguf filename"));
        }
        let selection = Selection {
            spec,
            gguf: Some(name),
        };
        let snapshot = self.resolve_selected(selection, source, revision)?;
        Ok(snapshot.path().join(name))
    }

    fn local_path(&self, model: &Path) -> Result<Option<PathBuf>> {
        if model.starts_with("models") {
            Ok(Some(self.root.join(model.strip_prefix("models")?)))
        } else if model.is_absolute() || model.starts_with(".") || model.exists() {
            Ok(Some(model.to_owned()))
        } else {
            Ok(None)
        }
    }

    fn resolve_selected(
        &self,
        selection: Selection<'_>,
        model: &Path,
        revision: Option<&str>,
    ) -> Result<Snapshot> {
        let spec = selection.spec;
        let pipeline = spec.pipeline();
        if spec.files.iter().any(|(name, _)| {
            if pipeline {
                !name.split('/').all(component)
            } else {
                !component(name)
            }
        }) {
            return Err(invalid("Invalid release filename"));
        }
        if pipeline && revision.is_some_and(|rev| rev != spec.revision) {
            return Err(invalid("A pipeline requires its pinned revision"));
        }
        if let Some(local) = self.local_path(model)? {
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
            if pipeline && saved.as_deref().is_some_and(|rev| rev != spec.revision) {
                return Err(invalid("Wrong pipeline revision"));
            }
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
            return verify::snapshot(
                selection,
                &directory,
                pipeline || saved.as_deref() == Some(spec.revision),
            );
        }
        let id = model
            .to_str()
            .ok_or_else(|| invalid("Model identifier must be UTF-8"))?;
        if pipeline && id != spec.id {
            return Err(invalid(
                "Expected a pinned pipeline ID or local directory under models/",
            ));
        }
        let revision = revision.unwrap_or(if id == spec.id { spec.revision } else { "main" });
        hub::resolve(self, selection, id, revision)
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

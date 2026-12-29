use crate::{
    Cache, Selection, Snapshot, component, read_marker, reject_link,
    verify::{self, INDEX, MANIFEST},
};
use native::{
    Result, invalid,
    json::{self, Value},
};
use std::{collections::BTreeMap, fs, path::Path, process::Command};

pub(crate) fn commit_id(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn curl() -> Command {
    let mut command = Command::new("/usr/bin/curl");
    command.args([
        "-q",
        "--proto",
        "=https",
        "--globoff",
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--retry",
        "3",
    ]);
    command
}

fn cached(directory: &Path, selection: Selection<'_>, id: &str, commit: &str) -> Result<Snapshot> {
    if read_marker(&directory.join("revision.txt"))?.as_deref() != Some(commit) {
        return Err(invalid(format!(
            "Invalid revision.txt for {id} at {commit}"
        )));
    }
    let spec = selection.spec;
    verify::snapshot(
        selection,
        directory,
        id == spec.id && commit == spec.revision,
    )
}

pub(crate) fn resolve(
    cache: &Cache,
    selection: Selection<'_>,
    id: &str,
    revision: &str,
) -> Result<Snapshot> {
    let spec = selection.spec;
    // Keep independently selected files from the same commit in separate
    // snapshots, including their staging directories and offline manifests.
    let snapshot_name = |commit: &str| -> Result<String> {
        if let Some(name) = selection.gguf
            && Some(name) != spec.gguf()
        {
            if id == spec.id && commit == spec.revision {
                return Err(invalid(
                    "The pinned release requires its original GGUF filename",
                ));
            }
            Ok(format!("{commit}--{name}"))
        } else {
            Ok(commit.to_owned())
        }
    };
    let (owner, model) = id
        .split_once('/')
        .ok_or_else(|| invalid("Expected an owner/model Hub ID"))?;
    if !component(owner) || !component(model) || id.contains("--") {
        return Err(invalid("Invalid owner/model Hub ID"));
    }
    if !revision.split('/').all(component) {
        return Err(invalid("Invalid Hub revision"));
    }
    let rev = revision.replace('/', "%2F");
    let repo = cache.root.join(format!("{owner}--{model}"));
    let refs = repo.join("refs");
    reject_link(&repo)?;
    reject_link(&refs)?;
    let reference = refs.join(&rev);
    let exact = commit_id(revision);
    let saved = if exact {
        Some(revision.to_owned())
    } else {
        read_marker(&reference)?
    };
    if let Some(commit) = saved {
        if !commit_id(&commit) {
            return Err(invalid(format!("Invalid cached revision for {id}")));
        }
        let directory = repo.join(snapshot_name(&commit)?);
        reject_link(&directory)?;
        if directory.exists() {
            return cached(&directory, selection, id, &commit);
        }
    }
    if cache.local_files_only {
        return Err(invalid(format!(
            "No cached checkpoint for {id} at {revision}"
        )));
    }

    let url = format!("https://huggingface.co/api/models/{id}/revision/{rev}?blobs=true");
    let output = curl().arg(url).output()?;
    if !output.status.success() {
        return Err(invalid(format!(
            "Cannot resolve {id} at {revision}: {}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    let metadata = json::parse(std::str::from_utf8(&output.stdout)?)?;
    let commit = metadata.get("sha")?.string()?;
    if !commit_id(commit) || (exact && commit != revision) {
        return Err(invalid(format!(
            "Unexpected Hub commit for {id} at {revision}"
        )));
    }
    fs::create_dir_all(&repo)?;
    let lock = repo.join(".download.lock");
    reject_link(&lock)?;
    let lock = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(lock)?;
    lock.lock()?;
    let key = snapshot_name(commit)?;
    let directory = repo.join(&key);
    reject_link(&directory)?;
    let snapshot = if directory.exists() {
        cached(&directory, selection, id, commit)?
    } else {
        let pinned = id == spec.id && commit == spec.revision;
        // Keep incomplete files out of the cache namespace, even after interruption.
        let stage = repo.join(format!(".{key}.part"));
        reject_link(&stage)?;
        fs::create_dir_all(&stage)?;
        let mut snapshot = download(selection, id, commit, &metadata, &stage, pinned)?;
        let marker = stage.join("revision.txt");
        reject_link(&marker)?;
        fs::write(marker, format!("{commit}\n"))?;
        fs::rename(&stage, &directory)?;
        snapshot.directory = directory;
        snapshot
    };
    if !exact {
        fs::create_dir_all(&refs)?;
        let temp = repo.join(".ref.part");
        reject_link(&temp)?;
        fs::write(&temp, format!("{commit}\n"))?;
        fs::rename(temp, reference)?;
    }
    Ok(snapshot)
}

fn download(
    selection: Selection<'_>,
    id: &str,
    commit: &str,
    metadata: &Value,
    stage: &Path,
    pinned: bool,
) -> Result<Snapshot> {
    let spec = selection.spec;
    let mut remote = BTreeMap::new();
    for item in metadata.get("siblings")?.array()? {
        let name = item.get("rfilename")?.string()?;
        remote.insert(name, item);
    }
    let fetch = |name: &str| -> Result<()> {
        if !name.split('/').all(component) {
            return Err(invalid("Invalid checkpoint filename"));
        }
        let file = remote
            .get(name)
            .ok_or_else(|| invalid(format!("Missing {id}/{name} at {commit}")))?;
        let mut target = stage.to_owned();
        for part in name.split('/') {
            target.push(part);
            reject_link(&target)?;
        }
        let size = file.get("size")?.u64()?;
        if target.is_file() && target.metadata()?.len() == size {
            return Ok(());
        }
        fs::create_dir_all(target.parent().unwrap())?;
        eprintln!("Downloading {id}/{name}");
        let status = curl()
            .args(["--continue-at", "-", "--output"])
            .arg(&target)
            .arg(format!(
                "https://huggingface.co/{id}/resolve/{commit}/{name}"
            ))
            .status()?;
        if !status.success() || target.metadata()?.len() != size {
            return Err(invalid(format!(
                "Incomplete download of {id}/{name}. Run again to resume."
            )));
        }
        Ok(())
    };
    if selection.gguf.is_none() {
        for &(name, _) in spec.files {
            if !name.ends_with(".safetensors") && (pinned || !spec.optional.contains(&name)) {
                fetch(name)?;
            }
        }
        reject_link(&stage.join(INDEX))?;
        if !spec.pipeline() && remote.contains_key(INDEX) {
            fetch(INDEX)?;
        }
    }
    for name in ["LICENSE", "THIRD_PARTY_NOTICES.md"]
        .into_iter()
        .chain(spec.optional.iter().copied())
    {
        if remote.contains_key(name) {
            fetch(name)?;
        }
    }

    let mut lfs = BTreeMap::new();
    for name in selection.weight_files(stage)? {
        let file = remote
            .get(name.as_str())
            .ok_or_else(|| invalid(format!("Missing {id}/{name}")))?;
        if let Some(info) = file.optional("lfs") {
            lfs.insert(
                name.clone(),
                json::object([
                    ("sha256", info.get("sha256")?.clone()),
                    ("bytes", info.get("size")?.clone()),
                ]),
            );
        }
        fetch(&name)?;
    }
    // A GGUF pin or its Hub LFS record is sufficient. A repository-wide
    // manifest may refer to a different format entirely.
    let use_manifest = !spec.pipeline()
        && remote.contains_key(MANIFEST)
        && (selection.gguf.is_none() || (!pinned && lfs.is_empty()));
    if use_manifest {
        fetch(MANIFEST)?;
    } else if !pinned && !lfs.is_empty() {
        let path = stage.join(MANIFEST);
        reject_link(&path)?;
        fs::write(
            path,
            json::stringify(&json::object([("files", Value::Object(lfs.clone()))])),
        )?;
    }
    let snapshot = verify::snapshot(selection, stage, pinned)?;
    for (name, info) in lfs {
        snapshot.require_weight(&name, info.get("sha256")?.string()?)?;
    }
    Ok(snapshot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Spec,
        tests::{ABC, REV, SPEC, fixture},
    };

    #[test]
    fn completed_transfer_uses_hub_digests_without_a_manifest() -> Result<()> {
        // Every requested file already exists in the staging directory. No network access.
        let (_temp, _cache, stage) = fixture()?;
        let metadata = json::parse(&format!(
            r#"{{"siblings":[
            {{"rfilename":"config.json","size":2}},
            {{"rfilename":"model.safetensors","size":3,"lfs":{{"size":3,"sha256":"{ABC}"}}}},
            {{"rfilename":"tokenizer.txt","size":3}},
            {{"rfilename":"modeling.py","size":1}},
            {{"rfilename":"unrelated.safetensors","size":12}}
        ]}}"#
        ))?;
        let load = || {
            download(
                SPEC.selection(),
                "test/other",
                REV,
                &metadata,
                &stage,
                false,
            )
        };
        let result = load()?;
        result.require_weight("model.safetensors", ABC)?;
        assert!(stage.join(MANIFEST).exists());
        assert!(!stage.join("modeling.py").exists());
        assert!(!stage.join("unrelated.safetensors").exists());
        fs::write(stage.join("model.safetensors"), "bad")?;
        assert!(load().is_err());
        Ok(())
    }

    #[test]
    fn pipeline_download_uses_pins_instead_of_untrusted_shard_indexes() -> Result<()> {
        let (_temp, cache, path) = fixture()?;
        let spec = Spec {
            files: &[
                ("model_index.json", ABC),
                ("encoder/config.json", ABC),
                ("encoder/a.safetensors", ABC),
                ("encoder/b.safetensors", ABC),
            ],
            ..SPEC
        };
        fs::create_dir(path.join("encoder"))?;
        for &(name, _) in spec.files {
            fs::write(path.join(name), "abc")?;
        }
        let metadata = json::parse(&format!(
            r#"{{"siblings":[
                {{"rfilename":"model_index.json","size":3}},
                {{"rfilename":"encoder/config.json","size":3}},
                {{"rfilename":"encoder/a.safetensors","size":3,"lfs":{{"size":3,"sha256":"{ABC}"}}}},
                {{"rfilename":"encoder/b.safetensors","size":3}},
                {{"rfilename":"model.safetensors.index.json"}},
                {{"rfilename":"encoder/model.safetensors.index.json"}},
                {{"rfilename":"weights_manifest.json"}},
                {{"rfilename":"encoder/extra.safetensors"}},
                {{"rfilename":"pipeline.py"}}
            ]}}"#
        ))?;
        let snapshot = download(spec.selection(), spec.id, REV, &metadata, &path, true)?;
        snapshot.require_weight("encoder/a.safetensors", ABC)?;
        cache
            .resolve(&spec, Path::new(spec.id), None)?
            .require_weight("encoder/b.safetensors", ABC)?;
        assert!(!path.join(INDEX).exists() && !path.join(MANIFEST).exists());
        let invalid = Spec {
            files: &[
                ("model_index.json", ABC),
                ("encoder/../foo.safetensors", ABC),
            ],
            ..spec
        };
        assert!(cache.resolve(&invalid, Path::new(spec.id), None).is_err());
        Ok(())
    }

    #[test]
    fn gguf_uses_only_the_selected_weights_and_rechecks_the_pin() -> Result<()> {
        let (_temp, cache, path) = fixture()?;
        let spec = Spec {
            files: &[("speech.gguf", ABC)],
            ..SPEC
        };
        let file = path.join("speech.gguf");
        fs::remove_file(path.join("config.json"))?;
        fs::remove_file(path.join("model.safetensors"))?;
        fs::write(&file, "abc")?;
        let metadata = json::parse(&format!(
            r#"{{"siblings":[
            {{"rfilename":"speech.gguf","size":3,"lfs":{{"size":3,"sha256":"{ABC}"}}}},
            {{"rfilename":"weights_manifest.json"}},
            {{"rfilename":"model.safetensors.index.json","size":32}},
            {{"rfilename":"model.safetensors","size":5}},
            {{"rfilename":"other.gguf","size":8}}
        ]}}"#
        ))?;
        let snapshot = download(spec.selection(), spec.id, REV, &metadata, &path, true)?;
        assert!(!path.join(MANIFEST).exists());
        assert_eq!(snapshot.identity().get("config_sha256")?, &Value::Null);
        snapshot.require_weight("speech.gguf", ABC)?;
        let cached = || cache.resolve(&spec, Path::new(spec.id), None);
        // A previously cached, unrelated manifest must not override the pin.
        fs::write(
            path.join(MANIFEST),
            r#"{"filename":"model.safetensors","bytes":5,"sha256":"other"}"#,
        )?;
        cached()?.require_weight("speech.gguf", ABC)?;
        fs::write(&file, "bad")?;
        assert!(cached().is_err());
        let sha = crate::sha256_file(&file)?;
        fs::write(
            path.join(MANIFEST),
            format!(r#"{{"filename":"speech.gguf","bytes":3,"sha256":"{sha}"}}"#),
        )?;
        assert!(cached().is_err());
        fs::remove_file(&file)?;
        assert!(cached().is_err());
        Ok(())
    }

    #[test]
    fn alternate_gguf_preserves_lfs_digest_over_unrelated_hub_manifest() -> Result<()> {
        let (_temp, cache, _) = fixture()?;
        let spec = Spec {
            files: &[("speech.gguf", ABC)],
            ..SPEC
        };
        let id = "acme/my-model.gguf";
        let name = "alternate.gguf";
        let stage = cache
            .root
            .join("acme--my-model.gguf")
            .join(format!("{REV}--{name}"));
        fs::create_dir_all(&stage)?;
        fs::write(stage.join("revision.txt"), REV)?;
        fs::write(stage.join(name), "abc")?;
        let metadata = json::parse(&format!(
            r#"{{"siblings":[
            {{"rfilename":"{name}","size":3,"lfs":{{"size":3,"sha256":"{ABC}"}}}},
            {{"rfilename":"weights_manifest.json"}}
        ]}}"#
        ))?;
        let selection = Selection {
            spec: &spec,
            gguf: Some(name),
        };
        let snapshot = download(selection, id, REV, &metadata, &stage, false)?;
        snapshot.require_weight(name, ABC)?;
        assert!(stage.join(MANIFEST).exists());
        let cached = || cache.resolve_gguf(&spec, Path::new(id), Some(REV), Some(name));
        assert_eq!(cached()?, stage.join(name));
        assert!(
            cache
                .resolve_gguf(&spec, Path::new(id), Some(REV), None)
                .is_err()
        );
        fs::write(stage.join(name), "bad")?;
        assert!(cached().is_err());
        Ok(())
    }
}

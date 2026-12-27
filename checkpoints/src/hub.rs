use crate::{
    Cache, Snapshot, Spec, component, read_marker, reject_link,
    verify::{self, INDEX, MANIFEST},
};
use native::{
    Result,
    checkpoint::weight_files,
    invalid,
    json::{self, Value},
};
use std::{collections::BTreeMap, fs, path::Path, process::Command};

fn commit_id(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn curl() -> Command {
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

fn cached(directory: &Path, spec: &Spec, id: &str, commit: &str) -> Result<Snapshot> {
    if read_marker(&directory.join("revision.txt"))?.as_deref() != Some(commit) {
        return Err(invalid(format!(
            "Invalid revision.txt for {id} at {commit}"
        )));
    }
    verify::snapshot(spec, directory, id == spec.id && commit == spec.revision)
}

pub(crate) fn resolve(cache: &Cache, spec: &Spec, id: &str, revision: &str) -> Result<Snapshot> {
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
        let directory = repo.join(&commit);
        reject_link(&directory)?;
        if directory.exists() {
            return cached(&directory, spec, id, &commit);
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
    let directory = repo.join(commit);
    reject_link(&directory)?;
    let snapshot = if directory.exists() {
        cached(&directory, spec, id, commit)?
    } else {
        let pinned = id == spec.id && commit == spec.revision;
        // Keep incomplete files out of the cache namespace, even after interruption.
        let stage = repo.join(format!(".{commit}.part"));
        reject_link(&stage)?;
        fs::create_dir_all(&stage)?;
        let mut snapshot = download(spec, id, commit, &metadata, &stage, pinned)?;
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
    spec: &Spec,
    id: &str,
    commit: &str,
    metadata: &Value,
    stage: &Path,
    pinned: bool,
) -> Result<Snapshot> {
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
    for &(name, _) in spec.files {
        if !name.ends_with(".safetensors") && (pinned || !spec.optional.contains(&name)) {
            fetch(name)?;
        }
    }
    for name in [INDEX, MANIFEST, "LICENSE", "THIRD_PARTY_NOTICES.md"]
        .into_iter()
        .chain(spec.optional.iter().copied())
    {
        if remote.contains_key(name) {
            fetch(name)?;
        }
    }
    reject_link(&stage.join(INDEX))?;
    let mut lfs = BTreeMap::new();
    for name in weight_files(stage)? {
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
    // Preserve upstream digests for offline use when no manifest ships with the model.
    if !pinned && !remote.contains_key(MANIFEST) && !lfs.is_empty() {
        let path = stage.join(MANIFEST);
        reject_link(&path)?;
        fs::write(
            path,
            json::stringify(&json::object([("files", Value::Object(lfs.clone()))])),
        )?;
    }
    let snapshot = verify::snapshot(spec, stage, pinned)?;
    for (name, info) in lfs {
        snapshot.require_weight(&name, info.get("sha256")?.string()?)?;
    }
    Ok(snapshot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{ABC, REV, SPEC, fixture};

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
        let result = download(&SPEC, "test/other", REV, &metadata, &stage, false)?;
        result.require_weight("model.safetensors", ABC)?;
        assert!(stage.join(MANIFEST).exists());
        assert!(!stage.join("modeling.py").exists());
        assert!(!stage.join("unrelated.safetensors").exists());
        fs::write(stage.join("model.safetensors"), "bad")?;
        assert!(download(&SPEC, "test/other", REV, &metadata, &stage, false).is_err());
        Ok(())
    }
}

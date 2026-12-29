use crate::{Selection, Snapshot, Spec, reject_link, sha256_file};
use native::{
    Result, invalid,
    json::{self, Value},
};
use std::{collections::BTreeMap, path::Path};

pub(crate) const MANIFEST: &str = "weights_manifest.json";
pub(crate) const INDEX: &str = "model.safetensors.index.json";

pub(crate) fn digest(path: &Path, expected: Option<&str>) -> Result<String> {
    reject_link(path)?;
    if !path.is_file() {
        return Err(invalid(format!(
            "Missing checkpoint file {}",
            path.display()
        )));
    }
    let actual = sha256_file(path)?;
    if let Some(expected) = expected
        && !actual.eq_ignore_ascii_case(expected)
    {
        return Err(invalid(format!("SHA-256 mismatch for {}", path.display())));
    }
    Ok(actual)
}

fn configuration(
    spec: &Spec,
    directory: &Path,
    pinned: bool,
    pins: &BTreeMap<&str, &str>,
) -> Result<Value> {
    if spec.gguf().is_some() {
        return Ok(Value::Null);
    }
    if spec.pipeline() {
        if !pinned {
            return Err(invalid("Pipeline checkpoints require release pins"));
        }
        let index = digest(
            &directory.join("model_index.json"),
            Some(pins["model_index.json"]),
        )?;
        for &(name, hash) in spec.files {
            let mut path = directory.to_owned();
            for part in name.split('/') {
                path.push(part);
                reject_link(&path)?;
            }
            if !name.ends_with(".safetensors") && name != "model_index.json" {
                digest(&path, Some(hash))?;
            }
        }
        return Ok(index.into());
    }
    let config = directory.join("config.json");
    let config_sha = digest(
        &config,
        if pinned {
            pins.get("config.json").copied()
        } else {
            None
        },
    )?;
    for &(name, hash) in spec.files {
        if name != "config.json" && !name.ends_with(".safetensors") {
            let path = directory.join(name);
            reject_link(&path)?;
            if pinned {
                digest(&path, Some(hash))?;
            } else if !path.is_file() && !spec.optional.contains(&name) {
                return Err(invalid(format!("Missing checkpoint file {name}")));
            }
        }
    }

    let index = directory.join(INDEX);
    reject_link(&index)?;
    if pinned && index.exists() && !pins.contains_key(INDEX) {
        return Err(invalid("Unexpected shard index in pinned checkpoint"));
    }
    Ok(config_sha.into())
}

pub(crate) fn snapshot(
    selection: Selection<'_>,
    directory: &Path,
    pinned: bool,
) -> Result<Snapshot> {
    let spec = selection.spec;
    let pins: BTreeMap<_, _> = spec.files.iter().copied().collect();
    let config_sha = configuration(spec, directory, pinned, &pins)?;
    let names = selection.weight_files(directory)?;
    let manifest = directory.join(MANIFEST);
    reject_link(&manifest)?;
    let entries = if !spec.pipeline() && manifest.exists() {
        let value = json::read(manifest)?;
        // Hub exports use both a single file record and a map of shard records.
        let entries = if let Some(files) = value.optional("files") {
            files.object()?.clone()
        } else {
            BTreeMap::from([(value.get("filename")?.string()?.to_owned(), value)])
        };
        if let Some(name) = selection.gguf {
            // Mixed exports may describe only safetensors, or multiple GGUFs.
            // Without a matching entry the pin below is still mandatory.
            entries.contains_key(name).then_some(entries)
        } else {
            if entries.len() != names.len() || names.iter().any(|name| !entries.contains_key(name))
            {
                return Err(invalid(
                    "Weight manifest does not match the safetensors files",
                ));
            }
            Some(entries)
        }
    } else {
        None
    };
    let mut files = BTreeMap::new();
    for name in names {
        let path = directory.join(&name);
        reject_link(&path)?;
        let bytes = path
            .metadata()
            .map_err(|e| invalid(format!("{} ({e})", path.display())))?
            .len();
        let expected = if let Some(files) = &entries {
            let entry = &files[&name];
            if bytes != entry.get("bytes")?.u64()? {
                return Err(invalid(format!("Size mismatch for {}", path.display())));
            }
            Some(entry.get("sha256")?.string()?)
        } else {
            None
        };
        // A manifest shipped beside the weights cannot override a release pin.
        let pin = pins.get(name.as_str()).copied();
        if pinned && pin.is_none() {
            return Err(invalid(format!("No release SHA-256 for {name}")));
        }
        let expected = expected
            .or(pin)
            .ok_or_else(|| invalid(format!("Missing {MANIFEST} for {name}")))?;
        let sha = digest(&path, Some(expected))?;
        if pinned && pin != Some(sha.as_str()) {
            return Err(invalid(format!(
                "Release SHA-256 mismatch for {}",
                path.display()
            )));
        }
        files.insert(
            name,
            json::object([("bytes", bytes.into()), ("sha256", sha.into())]),
        );
    }
    Ok(Snapshot {
        directory: directory.to_owned(),
        identity: json::object([
            ("files", Value::Object(files)),
            ("config_sha256", config_sha),
        ]),
    })
}

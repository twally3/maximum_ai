use super::*;
#[path = "../../native/src/test_dir.rs"]
mod test_dir;
use test_dir::TestDir;

#[test]
fn sha256_matches_known_file_digests() -> Result<()> {
    let dir = TestDir::new();
    let path = dir.0.join("weights");
    fs::write(&path, b"abc")?;
    assert_eq!(
        sha256_file(&path)?,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    // One byte past the read buffer, cross-checked with shasum -a 256.
    fs::write(&path, vec![0; 1_048_577])?;
    let expected = "2cb74edba754a81d121c9db6833704a8e7d417e5b13d1a19f4a52f007d644264";
    assert_eq!(sha256_file(&path)?, expected);
    assert_eq!(sha256_reader(fs::File::open(&path)?)?, expected);
    Ok(())
}

#[test]
fn sha256_reader_respects_limits_and_propagates_read_errors() -> Result<()> {
    use std::io::{self, Read};

    struct Broken;
    impl Read for Broken {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("checkpoint read failed"))
        }
    }

    assert_eq!(sha256_reader(b"abcdef".as_slice().take(3))?, ABC);
    let error = sha256_reader(b"abc".as_slice().chain(Broken)).unwrap_err();
    assert_eq!(error.to_string(), "checkpoint read failed");
    Ok(())
}

pub(crate) const REV: &str = "0123456789abcdef0123456789abcdef01234567";
pub(crate) const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
pub(crate) const SPEC: Spec = Spec {
    id: "test/tiny",
    revision: REV,
    files: &[
        (
            "config.json",
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        ),
        ("model.safetensors", ABC),
        ("tokenizer.txt", ABC),
    ],
    optional: &[],
};

pub(crate) fn fixture() -> Result<(TestDir, Cache, PathBuf)> {
    let dir = TestDir::new();
    let cache = Cache {
        root: dir.0.canonicalize()?.join("models"),
        local_files_only: true,
    };
    let path = cache.root.join("test--tiny").join(REV);
    fs::create_dir_all(&path)?;
    fs::write(path.join("revision.txt"), REV)?;
    fs::write(path.join("config.json"), "{}")?;
    fs::write(path.join("model.safetensors"), "abc")?;
    fs::write(path.join("tokenizer.txt"), "abc")?;
    Ok((dir, cache, path))
}

#[test]
fn pinned_and_named_revisions_resolve_offline() -> Result<()> {
    let (_temp, cache, path) = fixture()?;
    let resolve = |rev| cache.resolve(&SPEC, Path::new(SPEC.id), rev);
    assert_eq!(resolve(None)?.directory, path);
    assert_eq!(resolve(Some(REV))?.directory, path);
    assert!(resolve(Some("main")).is_err());
    let refs = cache.root.join("test--tiny/refs");
    fs::create_dir(&refs)?;
    fs::write(refs.join("main"), REV)?;
    assert_eq!(resolve(Some("main"))?.directory, path);
    fs::write(refs.join("main"), "../other")?;
    assert!(resolve(Some("main")).is_err());
    fs::write(path.join("revision.txt"), "wrong")?;
    assert!(resolve(None).is_err());
    assert!(cache.resolve(&SPEC, &path, None).is_err());
    Ok(())
}

#[test]
fn incomplete_or_modified_release_is_rejected() -> Result<()> {
    let (_temp, cache, path) = fixture()?;
    let resolve = || cache.resolve(&SPEC, Path::new(SPEC.id), None);
    for &(name, _) in SPEC.files {
        let file = path.join(name);
        let bytes = fs::read(&file)?;
        fs::remove_file(&file)?;
        assert!(resolve().is_err(), "missing {name}");
        fs::write(&file, vec![0; bytes.len()])?;
        assert!(resolve().is_err(), "corrupt {name}");
        fs::write(file, bytes)?;
    }
    let file = path.join("model.safetensors");
    fs::write(&file, "bad")?;
    let sha = sha256_file(file)?;
    fs::write(
        path.join(verify::MANIFEST),
        format!(r#"{{"files":{{"model.safetensors":{{"bytes":3,"sha256":"{sha}"}}}}}}"#),
    )?;
    assert!(
        resolve().is_err(),
        "a replaced manifest cannot override a pin"
    );
    Ok(())
}

#[test]
fn manifest_covers_every_shard_and_checks_size_and_digest() -> Result<()> {
    let (_temp, cache, path) = fixture()?;
    let local = cache.root.join("export");
    fs::rename(path, &local)?;
    fs::remove_file(local.join("revision.txt"))?;
    fs::write(
        local.join(verify::INDEX),
        r#"{"weight_map":{"a":"one.safetensors","b":"two.safetensors"}}"#,
    )?;
    for name in ["one.safetensors", "two.safetensors"] {
        fs::write(local.join(name), "abc")?;
    }
    let resolve = || cache.resolve(&SPEC, Path::new("models/export"), None);
    assert!(resolve().is_err());
    let manifest = local.join(verify::MANIFEST);
    let entry = format!(r#"{{"bytes":3,"sha256":"{ABC}"}}"#);
    fs::write(
        &manifest,
        format!(r#"{{"files":{{"one.safetensors":{entry}}}}}"#),
    )?;
    assert!(resolve().is_err());
    fs::write(
        &manifest,
        format!(r#"{{"files":{{"one.safetensors":{entry},"two.safetensors":{entry}}}}}"#),
    )?;
    assert_eq!(resolve()?.identity.get("files")?.object()?.len(), 2);
    for bad in ["abcd", "xyz"] {
        fs::write(local.join("two.safetensors"), bad)?;
        assert!(resolve().is_err());
    }
    Ok(())
}

#[test]
fn paths_stay_under_models() -> Result<()> {
    use std::os::unix::fs::symlink;
    let (temp, cache, path) = fixture()?;
    assert!(cache.resolve(&SPEC, &temp.0, None).is_err());
    symlink(&temp.0, cache.root.join("outside"))?;
    assert!(
        cache
            .resolve(&SPEC, Path::new("models/outside"), None)
            .is_err()
    );
    let file = path.join("tokenizer.txt");
    fs::remove_file(&file)?;
    fs::write(temp.0.join("outside.txt"), "abc")?;
    symlink(temp.0.join("outside.txt"), file)?;
    assert!(cache.resolve(&SPEC, &path, None).is_err());
    for name in ["../tiny", "test/..", "test/bad?name", "test/bad/extra"] {
        assert!(cache.resolve(&SPEC, Path::new(name), None).is_err());
    }
    Ok(())
}

#[test]
fn single_file_manifest_and_parent_digest_are_checked() -> Result<()> {
    let (_temp, cache, path) = fixture()?;
    let local = cache.root.join("alternate");
    fs::rename(path, &local)?;
    fs::remove_file(local.join("revision.txt"))?;
    let manifest = local.join(verify::MANIFEST);
    let entry = format!(r#"{{"filename":"model.safetensors","sha256":"{ABC}","bytes":3}}"#);
    fs::write(&manifest, &entry)?;
    let snapshot = cache.resolve(&SPEC, &local, None)?;
    snapshot.require_weight("model.safetensors", ABC)?;
    assert!(
        snapshot
            .require_weight("model.safetensors", &"0".repeat(64))
            .is_err()
    );
    fs::write(&manifest, entry.replace(ABC, &"0".repeat(64)))?;
    assert!(cache.resolve(&SPEC, &local, None).is_err());
    Ok(())
}

#[test]
fn unexpected_index_cannot_redirect_pinned_weights() -> Result<()> {
    let (_temp, cache, path) = fixture()?;
    fs::write(
        path.join(verify::INDEX),
        r#"{"weight_map":{"w":"outside.safetensors"}}"#,
    )?;
    assert!(cache.resolve(&SPEC, &path, None).is_err());
    for name in [
        "../file.safetensors",
        "/file.safetensors",
        "./file.safetensors",
    ] {
        fs::write(
            path.join(verify::INDEX),
            format!(r#"{{"weight_map":{{"w":"{name}"}}}}"#),
        )?;
        assert!(native::checkpoint::weight_files(&path).is_err());
    }
    Ok(())
}

#[test]
fn local_gguf_selection_uses_only_the_matching_manifest_entry() -> Result<()> {
    let (_temp, cache, _) = fixture()?;
    let spec = Spec {
        files: &[("default.gguf", ABC)],
        ..SPEC
    };
    let export = cache.root.join("mixed.gguf");
    fs::create_dir(&export)?;
    let file = export.join("alternate.gguf");
    fs::write(&file, "abc")?;
    let from_dir = || cache.resolve_gguf(&spec, &export, None, Some("alternate.gguf"));
    let from_file = || {
        cache.resolve_gguf(
            &spec,
            Path::new("models/mixed.gguf/alternate.gguf"),
            None,
            None,
        )
    };
    assert!(from_dir().is_err());
    let manifest = export.join(verify::MANIFEST);
    fs::write(
        &manifest,
        r#"{"files":{"model.safetensors":{"bytes":3,"sha256":"other"}}}"#,
    )?;
    assert!(from_file().is_err());
    fs::write(
        &manifest,
        format!(
            r#"{{"files":{{
        "model.safetensors":{{"bytes":3,"sha256":"other"}},
        "alternate.gguf":{{"bytes":3,"sha256":"{ABC}"}}
    }}}}"#
        ),
    )?;
    assert_eq!(from_file()?, file);
    assert_eq!(from_dir()?, file);
    assert!(
        cache
            .resolve_gguf(&spec, &file, None, Some("default.gguf"))
            .is_err()
    );
    for name in [
        "../alternate.gguf",
        "/alternate.gguf",
        "code.py",
        "folder/a.gguf",
    ] {
        assert!(
            cache
                .resolve_gguf(&spec, &export, None, Some(name))
                .is_err()
        );
    }
    fs::write(&file, "bad")?;
    assert!(from_file().is_err());
    assert!(
        cache
            .resolve_gguf(&spec, Path::new(spec.id), None, Some("alternate.gguf"))
            .is_err()
    );
    Ok(())
}

#[test]
fn pipeline_verifies_every_component_and_ignores_unlisted_shards() -> Result<()> {
    let (_temp, cache, path) = fixture()?;
    let spec = Spec {
        files: &[
            ("model_index.json", ABC),
            ("processor/tokenizer.json", ABC),
            ("encoder/one.safetensors", ABC),
            ("encoder/two.safetensors", ABC),
        ],
        ..SPEC
    };
    for &(name, _) in spec.files {
        let file = path.join(name);
        fs::create_dir_all(file.parent().unwrap())?;
        fs::write(file, "abc")?;
    }
    fs::write(path.join("encoder/extra.safetensors"), "bad")?;
    let resolve = || cache.resolve(&spec, Path::new(spec.id), None);
    let snapshot = resolve()?;
    snapshot.require_weight("encoder/two.safetensors", ABC)?;
    assert_eq!(snapshot.identity().get("files")?.object()?.len(), 2);
    assert!(snapshot.open_component("../encoder").is_err());
    assert!(
        cache
            .resolve(&spec, Path::new(spec.id), Some("main"))
            .is_err()
    );
    assert!(cache.resolve(&spec, Path::new("test/other"), None).is_err());
    for &(name, _) in spec.files {
        fs::write(path.join(name), "bad")?;
        assert!(resolve().is_err(), "{name}");
        fs::write(path.join(name), "abc")?;
    }
    let local = cache.root.join("export");
    fs::rename(&path, &local)?;
    fs::remove_file(local.join("revision.txt"))?;
    let export = || cache.resolve(&spec, &local, None);
    export()?;
    fs::write(local.join("processor/tokenizer.json"), "bad")?;
    assert!(export().is_err());
    fs::write(local.join("processor/tokenizer.json"), "abc")?;
    fs::rename(local.join("encoder"), local.join("elsewhere"))?;
    std::os::unix::fs::symlink(local.join("elsewhere"), local.join("encoder"))?;
    assert!(export().is_err());
    Ok(())
}

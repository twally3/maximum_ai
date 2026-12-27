use super::*;
use crate::test_dir::TestDir;
use std::{fs, process::Command};

fn write_shard(path: &Path, header: &str, data: &[u8]) -> Result<()> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    fs::write(path, bytes)?;
    Ok(())
}

#[test]
fn sharded_weights_share_mappings_and_decode_all_dtypes() -> Result<()> {
    let dir = TestDir::new();
    fs::write(
        dir.0.join("model.safetensors.index.json"),
        r#"{"weight_map":{"layer.a":"one.safetensors","layer.b":"one.safetensors","c":"two.safetensors"}}"#,
    )?;
    write_shard(
        &dir.0.join("one.safetensors"),
        r#"{
        "__metadata__":{"format":"pt"},
        "layer.a":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]},
        "layer.b":{"dtype":"BF16","shape":[2],"data_offsets":[4,8]}
    }"#,
        &[0, 0, 0xa0, 0x3f, 0x80, 0x3f, 0, 0xc0],
    )?;
    assert!(Weights::open(&dir.0).is_err(), "missing second shard");
    write_shard(
        &dir.0.join("two.safetensors"),
        r#"{"c":{"dtype":"F16","shape":[3],"data_offsets":[0,6]}}"#,
        &[0x00, 0x3c, 0x00, 0xbc, 0x01, 0x00],
    )?;

    let weights = Weights::open(&dir.0)?;
    let layer = weights.submodule("layer.");
    assert_eq!(layer.names().collect::<Vec<_>>(), ["a", "b"]);
    assert!(layer.checked("a", &[1]).is_err());
    let a = layer.checked("a", &[1, 1])?;
    let b = layer.checked("b", &[2])?;
    let c = weights.checked("c", &[3])?;
    assert_eq!(
        a.cache_identity(),
        weights.tensor("layer.a")?.cache_identity()
    );
    assert_eq!(a.cache_identity().0, b.cache_identity().0);
    assert_ne!(a.cache_identity().0, c.cache_identity().0);
    drop(layer);
    drop(weights);

    assert_eq!(a.get(0), 1.25);
    assert_eq!(b.values(), [1., -2.]);
    let mut range = [0.; 2];
    c.copy_range(1, 3, &mut range);
    assert_eq!(range, [-1., 2f32.powi(-24)]);
    assert_eq!(c.get(2), range[1]);
    Ok(())
}

#[test]
fn half_conversion_preserves_boundaries() {
    assert_eq!(half_to_float(0x8000).to_bits(), (-0f32).to_bits());
    assert_eq!(half_to_float(0x03ff), 1023. * 2f32.powi(-24));
    assert_eq!(half_to_float(0x0400), 2f32.powi(-14));
    assert_eq!(half_to_float(0x7bff), 65504.);
    assert_eq!(half_to_float(0xfc00), f32::NEG_INFINITY);
    assert!(half_to_float(0x7e00).is_nan());
}

#[test]
fn rejects_invalid_safetensors_before_exposing_views() -> Result<()> {
    let dir = TestDir::new();
    let path = dir.0.join("model.safetensors");
    for bytes in [vec![0; 7], u64::MAX.to_le_bytes().to_vec()] {
        fs::write(&path, bytes)?;
        assert!(Weights::open(&dir.0).is_err());
    }
    for header in [
        r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
        r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#,
        r#"{"a":{"dtype":"F16","shape":[1],"data_offsets":[4,2]}}"#,
        r#"{"a":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,4]}}"#,
        r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F16","shape":[1],"data_offsets":[2,4]}}"#,
    ] {
        write_shard(&path, header, &[0; 4])?;
        assert!(Weights::open(&dir.0).is_err(), "{header}");
    }
    Ok(())
}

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
    assert_eq!(
        sha256_file(&path)?,
        "2cb74edba754a81d121c9db6833704a8e7d417e5b13d1a19f4a52f007d644264"
    );
    Ok(())
}

#[test]
fn offline_resolution_uses_complete_local_revisions() -> Result<()> {
    // Only the child changes working directory. Never touch the real model cache.
    const CHILD: &str = "NATIVE_TEST_CACHE_CHILD";
    if let Some(root) = std::env::var_os(CHILD) {
        assert_eq!(std::env::current_dir()?, Path::new(&root).canonicalize()?);
    } else {
        let dir = TestDir::new();
        let output = Command::new(std::env::current_exe()?)
            .current_dir(&dir.0)
            .env(CHILD, &dir.0)
            .args([
                "--exact",
                "checkpoint::tests::offline_resolution_uses_complete_local_revisions",
            ])
            .output()?;
        assert!(output.status.success(), "{output:?}");
        assert!(dir.0.join("models").is_dir());
        return Ok(());
    }
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let cache = Path::new("models/test--tiny");
    let snapshot = cache.join(commit);
    let resolve = |rev| resolve_model_with_options(Path::new("test/tiny"), rev, true);
    assert!(resolve(None).is_err());
    fs::create_dir_all(cache.join("refs"))?;
    fs::write(cache.join("refs/main"), commit)?;
    fs::create_dir(&snapshot)?;
    fs::write(snapshot.join("revision.txt"), commit)?;
    fs::write(snapshot.join("config.json"), "{}")?;
    assert!(resolve(None).is_err(), "missing weights");
    write_shard(&snapshot.join("model.safetensors"), "{}", &[])?;
    assert_eq!(resolve(None)?, snapshot.canonicalize()?);
    assert!(resolve(Some("unavailable")).is_err());
    fs::remove_file(cache.join("refs/main"))?;
    assert_eq!(resolve(Some(commit))?, snapshot.canonicalize()?);
    assert!(resolve(None).is_err());
    Ok(())
}

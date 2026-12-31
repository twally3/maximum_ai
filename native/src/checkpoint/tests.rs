use super::*;
use crate::test_dir::TestDir;
use std::fs;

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
    let mut row = [0; 2];
    b.read_bytes_at(2, &mut row)?;
    assert_eq!(row, [0, 0xc0]);
    assert!(b.read_bytes_at(3, &mut row).is_err());
    assert!(b.read_bytes_at(usize::MAX, &mut row).is_err());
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
fn fp32_slice_requires_an_aligned_fp32_mapping() -> Result<()> {
    let dir = TestDir::new();
    let mut header=r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]},"c":{"dtype":"F32","shape":[1],"data_offsets":[6,10]}}"#.to_owned();
    while header.len() % 4 != 0 {
        header.push(' ');
    }
    write_shard(
        &dir.0.join("model.safetensors"),
        &header,
        &[0, 0, 128, 63, 128, 63, 0, 0, 0, 64],
    )?;
    let weights = Weights::open(&dir.0)?;
    let a = weights.tensor("a")?;
    assert_eq!(a.as_f32_slice(), Some([1.0].as_slice()));
    assert!(weights.tensor("b")?.as_f32_slice().is_none());
    let c = weights.tensor("c")?;
    assert_eq!(c.as_f32_slice(), None);
    assert_eq!(c.values(), [2.0]);
    Ok(())
}

#[test]
fn explicit_shards_ignore_unverified_indexes_and_extra_files() -> Result<()> {
    let dir = TestDir::new();
    fs::write(dir.0.join("model.safetensors.index.json"), "bad")?;
    fs::write(dir.0.join("other.safetensors"), "bad")?;
    for (name, value) in [("a", 1f32), ("b", 2f32)] {
        write_shard(
            &dir.0.join(format!("{name}.safetensors")),
            &format!(r#"{{"{name}":{{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}}}"#),
            &value.to_le_bytes(),
        )?;
    }
    let weights = Weights::open_files(&dir.0, ["a.safetensors", "b.safetensors"])?;
    assert_eq!(weights.tensor("b")?.get(0), 2.);
    assert!(Weights::open_files(&dir.0, []).is_err());
    assert!(Weights::open_files(&dir.0, ["a.safetensors", "a.safetensors"]).is_err());
    assert!(Weights::open_files(&dir.0, ["../a.safetensors"]).is_err());
    Ok(())
}

#[test]
fn packed_words_are_opt_in_and_keep_their_bytes() -> Result<()> {
    let dir = TestDir::new();
    let file = "model.safetensors";
    let header = r#"{"x":{"dtype":"U32","shape":[1],"data_offsets":[0,4]}}"#;
    write_shard(&dir.0.join(file), header, &[1, 2, 3, 255])?;
    assert!(Weights::open(&dir.0).is_err());
    let (floats, packed) = Weights::open_packed(&dir.0, file)?;
    assert!(!floats.contains("x"));
    assert_eq!(packed["x"].raw_bytes(), &[1, 2, 3, 255]);
    write_shard(
        &dir.0.join("bad.safetensors"),
        &header.replace("[1]", "[2]"),
        &[0; 4],
    )?;
    assert!(Weights::open_packed(&dir.0, "bad.safetensors").is_err());
    Ok(())
}

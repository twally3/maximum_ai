//! Exercise multiple cache policies in the same process without a model download.
use std::fs;
use yue2::{
    Result, RuntimeConfig,
    checkpoint::Weights,
    runtime::ComputeConfig,
    tensor::{Linear, Tensor, weight_cache_bytes},
};

#[test]
fn zero_cpu_budget_bypasses_previously_cached_weights() -> Result<()> {
    let root = std::env::temp_dir().join(format!("yue2-runtime-{}", std::process::id()));
    fs::create_dir(&root)?;
    let header = br#"{"w":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(2f32.to_le_bytes());
    bytes.extend(3f32.to_le_bytes());
    fs::write(root.join("model.safetensors"), bytes)?;
    let weights = Weights::open(&root)?;
    fs::remove_dir_all(root)?;

    let linear = Linear::new(weights.tensor("w")?, None, false)?;
    let input = Tensor::from_vec(1, 2, vec![4., 5.])?;
    for (limit, expected_bytes) in [(1, 8), (0, 0), (1, 8)] {
        let runtime = RuntimeConfig {
            compute: ComputeConfig::CPU,
            cpu_cache_mib: Some(limit),
            ..Default::default()
        }
        .resolve()?;
        assert_eq!(linear.apply(&runtime, &input).data, [23.]);
        assert_eq!(weight_cache_bytes(), expected_bytes);
    }
    Ok(())
}

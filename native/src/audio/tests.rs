use super::*;
use crate::test_dir::TestDir;

#[test]
fn rejects_invalid_flac_before_creating_a_file() {
    let dir = TestDir::new();
    let path = dir.0.join("invalid.flac");
    for (audio, rate) in [
        (Tensor::zeros(0, 1), 24000),
        (Tensor::zeros(1, 9), 24000),
        (Tensor::zeros(1, 1), 0),
        (Tensor::from_vec(1, 1, vec![f32::NAN]).unwrap(), 24000),
    ] {
        assert!(save_flac(&path, &audio, rate).is_err());
        assert!(!path.exists());
    }
}

#[test]
#[ignore = "requires the macOS Core Audio codec service"]
fn flac_round_trip_across_block_boundary() -> Result<()> {
    let dir = TestDir::new();
    let path = dir.0.join("mono.flac");
    let frames = 65536 + 17;
    let samples = (0..frames).map(|i| (i % 113) as f32 / 128. - 0.5).collect();
    let audio = Tensor::from_vec(frames, 1, samples)?;
    save_flac(&path, &audio, 24000)?;
    for limit in [None, Some(0), Some(19), Some(65537)] {
        let decoded = read_mono(&path, 24000, limit)?;
        assert_eq!(decoded.len(), limit.unwrap_or(frames));
        for (i, (actual, expected)) in decoded.iter().zip(&audio.data).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-6,
                "frame {i}: {actual} vs {expected}"
            );
        }
    }
    Ok(())
}

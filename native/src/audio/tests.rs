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

#[test]
#[ignore = "requires the macOS Core Audio codec service"]
fn source_rate_preserves_rate_and_averages_channels() -> Result<()> {
    let dir = TestDir::new();
    let path = dir.0.join("stereo.flac");
    let input = Tensor::from_vec(32769, 2, [0.5, -0.25].repeat(32769))?;
    save_flac(&path, &input, 44100)?;
    let stereo = read_stereo(&path, 44100, Some(32768))?;
    assert_eq!(stereo.data, input.data[..65536]);
    let (samples, rate) = read_mono_at_source_rate(&path)?;
    assert_eq!(rate, 44100);
    assert_eq!(samples.len(), 32769);
    assert!(samples.iter().all(|v| (v - 0.125).abs() < 1e-6));
    Ok(())
}

#[test]
#[ignore = "requires the macOS Core Audio codec service"]
fn aac_stereo_round_trip() -> Result<()> {
    let dir = TestDir::new();
    let path = dir.0.join("stereo.m4a");
    let input = Tensor::from_vec(
        48000,
        2,
        (0..96000).map(|i| (i as f32 * 0.05).sin() * 0.25).collect(),
    )?;
    save_m4a(&path, &input, 48000)?;
    let decoded = read_stereo(&path, 48000, None)?;
    assert_eq!((decoded.rows, decoded.cols), (48000, 2));
    assert!(decoded.finite() && decoded.data.iter().any(|v| v.abs() > 0.1));
    Ok(())
}

#[test]
#[ignore = "requires the macOS Core Audio codec service"]
fn polyphase_decodes_source_channels_and_limits_duration() -> Result<()> {
    let dir = TestDir::new();
    let path = dir.0.join("mono.flac");
    let audio = Tensor::from_vec(16000, 1, vec![0.5; 16000])?;
    save_flac(&path, &audio, 16000)?;
    let stereo = read_stereo_polyphase(&path, 48000, 1)?;
    assert_eq!((stereo.rows, stereo.cols), (48000, 2));
    assert!(stereo.data.as_chunks::<2>().0.iter().all(|[l, r]| l == r));
    assert_eq!(stereo.data[0], 0.5003031);
    let path = dir.0.join("surround.flac");
    let input = Tensor::from_vec(48001, 3, [0.25, -0.5, 0.75].repeat(48001))?;
    save_flac(&path, &input, 48000)?;
    assert!(read_stereo_polyphase(&path, 48000, 1).is_err());
    let stereo = read_stereo_polyphase(&path, 48000, 2)?;
    assert_eq!(stereo.data, [0.25, -0.5].repeat(48001));
    Ok(())
}

#[test]
fn mono_float_header_and_samples() -> Result<()> {
    let dir = TestDir::new();
    let path = dir.0.join("effect.wav");
    assert!(write_mono_float_wav(&path, &[f32::NAN], 48000).is_err());
    assert!(!path.exists());
    write_mono_float_wav(&path, &[-1.25, 0.75], 48000)?;
    let b = std::fs::read(path)?;
    assert_eq!(&b[20..24], &[3, 0, 1, 0]);
    assert_eq!(&b[28..32], &192000u32.to_le_bytes());
    assert_eq!(&b[32..36], &[4, 0, 32, 0]);
    assert_eq!(&b[44..48], &(-1.25f32).to_le_bytes());
    assert_eq!(&b[48..], &0.75f32.to_le_bytes());
    Ok(())
}

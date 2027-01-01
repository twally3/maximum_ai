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
fn stereo_polyphase_matches_scipy() -> Result<()> {
    let input: Vec<f32> = (0..514)
        .map(|i| ((i * 7 % 31) as f32 - 15.) / 16.)
        .collect();
    // SciPy 1.18.1 resample_poly(input.reshape(-1, 2), up, down, axis=0).
    // Both channels at the first frame, frame 55 and the final zero-padded edge.
    #[rustfmt::skip]
    let cases = [
        (16000, 771, [-0.9380683, -0.5003031, -0.6406347, 0.14026242, 0.29772273, 0.3376404]),
        (22050, 560, [-0.9381329, -0.50033754, -0.19084522, 0.71937597, 0.18937112, 0.20381878]),
        (24000, 514, [-0.9379851, -0.50025874, -0.17914644, 0.5185851, 0.4070108, 0.50715137]),
        (32000, 386, [-0.9380683, -0.5003031, 0.21488951, 1.133497, 0.29772273, 0.3376404]),
        (44100, 280, [-0.9381329, -0.50033754, -0.047701366, -0.038893703, 0.4454149, 0.63839847]),
        (44117, 280, [-0.938133, -0.5003376, -0.07829364, -0.06784277, 0.433267, 0.5680229]),
        (96000, 129, [-0.4928814, -0.14468883, -0.045878556, 0.34393993, -0.03798239, 0.29482183]),
    ];
    for (source, len, expected) in cases {
        let output = polyphase::resample(input.clone(), source, 48000)?;
        assert_eq!(output.len(), len * 2);
        let indices = [0, 1, 110, 111, output.len() - 2, output.len() - 1];
        for (i, value) in indices.into_iter().zip(expected) {
            let tolerance = if source == 96000 { 2e-7 } else { 0. };
            assert!(
                (output[i] - value).abs() <= tolerance,
                "{source} Hz sample {i}: {} vs {value}",
                output[i]
            );
        }
    }
    let ptr = input.as_ptr();
    let unchanged = polyphase::resample(input, 48000, 48000)?;
    assert_eq!(unchanged.as_ptr(), ptr);
    assert!(polyphase::resample(vec![], 0, 48000).is_err());
    assert!(polyphase::resample(vec![], 16000, 0).is_err());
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

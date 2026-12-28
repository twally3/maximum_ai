use qwen3_tts::{Audio, AudioCodes, Result, json};

#[test]
fn reads_code_matrices_and_rejects_malformed_codes() -> Result<()> {
    let codes = AudioCodes::from_json(&json::parse(r#"{"audio_codes":[[1,2],[3,4]]}"#)?)?;
    assert_eq!(codes.frame(1), [3, 4]);
    for input in ["[]", "[[]]", "[[1],[2,3]]", "[[0,-1]]", "[[1.5]]"] {
        assert!(AudioCodes::from_json(&json::parse(input)?).is_err());
    }
    Ok(())
}
#[test]
fn resampler_preserves_duration_and_dc_level() -> Result<()> {
    let audio = Audio::new(vec![0.25; 16000], 16000)?;
    let out = audio.resample(24000)?;
    assert_eq!(out.samples.len(), 24000);
    assert!(
        out.samples[200..23800]
            .iter()
            .all(|v| (*v - 0.25).abs() < 1e-4)
    );
    assert!(audio.resample(0).is_err());
    Ok(())
}

//! Fixed-size inference run for comparing changes to model and backend code.
use checkpoints::Cache;
use yue2::{
    Result, json,
    pipeline::Pipeline,
    protocol::{Cot, SongRequest},
    releases,
};

#[test]
#[ignore = "requires the pinned YuE2 and VAE checkpoints and a release build"]
fn fixed_length_inference() -> Result<()> {
    let mut pipe = Pipeline::from_cache(
        &Cache::workspace(true)?,
        releases::TRANSFORMER.id,
        releases::VAE.id,
        None,
        None,
        Default::default(),
    )?;
    let mut request = SongRequest::from_json(&json::parse(include_str!("../examples/song.json"))?)?;
    request.cot = Cot::Off;
    // Use enough frames to make the acoustic stack eligible for Metal execution.
    const FRAMES: usize = 64;
    pipe.generation_config.semantic.min_tokens = FRAMES;
    pipe.generation_config.semantic.max_tokens = FRAMES;
    pipe.generation_config.ode_steps = 2;

    let result = pipe.generate(request)?;
    eprintln!("YuE2 timing {}", json::stringify(&result.timing));
    assert_eq!(result.semantic.tokens.len(), FRAMES);
    assert_eq!((result.latents.rows, result.latents.cols), (FRAMES, 64));
    assert!(result.latents.finite());
    assert_eq!(result.sample_rate, 48000);
    // Stride 5 loses one position to padding before the last 4×4×2×2 upsampling stages.
    assert_eq!(
        (result.audio.rows, result.audio.cols),
        (FRAMES * 1920 - 64, 2)
    );
    assert!(result.audio.finite());
    assert!(result.audio.data.iter().any(|v| v.abs() > 1e-5));
    Ok(())
}

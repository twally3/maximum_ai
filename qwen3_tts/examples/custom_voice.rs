mod common;
use qwen3_tts::{GenerationOptions, Qwen3TTSModel, Result};
fn main() -> Result<()> {
    let root = common::output("custom_voice")?;
    let directory = root.display();
    let tts = Qwen3TTSModel::load(&qwen3_tts::ModelOptions {
        voice: qwen3_tts::Voice::CustomVoice,
        ..Default::default()
    })?;
    let start = std::time::Instant::now();
    let waves = tts.generate_custom_voice(
        &["其实我真的有发现，我是一个特别善于观察别人情绪的人。"],
        &["Chinese"],
        &["Vivian"],
        &["用特别愤怒的语气说"],
        &Default::default(),
    )?;
    println!(
        "[CustomVoice Single] time: {:.3}s",
        start.elapsed().as_secs_f64()
    );
    waves[0].write_wav(root.join("qwen3_tts_test_custom_single.wav"))?;
    let start = std::time::Instant::now();
    let waves = tts.generate_custom_voice(
        &[
            "其实我真的有发现，我是一个特别善于观察别人情绪的人。",
            "She said she would be here by noon.",
        ],
        &["Chinese", "English"],
        &["Vivian", "Ryan"],
        &["", "Very happy."],
        &GenerationOptions {
            max_new_tokens: Some(2048),
            ..Default::default()
        },
    )?;
    common::write(
        "CustomVoice Batch",
        &waves,
        start,
        &format!("{directory}/qwen3_tts_test_custom_batch"),
    )
}

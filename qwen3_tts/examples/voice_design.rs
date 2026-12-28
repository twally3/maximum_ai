mod common;
use qwen3_tts::{GenerationOptions, Qwen3TTSModel, Result};
fn main() -> Result<()> {
    let root = common::output("voice_design")?;
    let directory = root.display();
    let tts = Qwen3TTSModel::load(&qwen3_tts::ModelOptions {
        voice: qwen3_tts::Voice::VoiceDesign,
        ..Default::default()
    })?;
    let text = "哥哥，你回来啦，人家等了你好久好久了，要抱抱！";
    let instruction =
        "体现撒娇稚嫩的萝莉女声，音调偏高且起伏明显，营造出黏人、做作又刻意卖萌的听觉效果。";
    let start = std::time::Instant::now();
    let waves =
        tts.generate_voice_design(&[text], &["Chinese"], &[instruction], &Default::default())?;
    println!(
        "[VoiceDesign Single] time: {:.3}s",
        start.elapsed().as_secs_f64()
    );
    waves[0].write_wav(root.join("qwen3_tts_test_voice_design_single.wav"))?;
    let start = std::time::Instant::now();
    let waves = tts.generate_voice_design(
        &[text, "It's in the top drawer... wait, it's empty? No way, that's impossible! I'm sure I put it there!"],
        &["Chinese", "English"],
        &[instruction, "Speak in an incredulous tone, but with a hint of panic beginning to creep into your voice."],
        &GenerationOptions { max_new_tokens: Some(2048), ..Default::default() },
    )?;
    common::write(
        "VoiceDesign Batch",
        &waves,
        start,
        &format!("{directory}/qwen3_tts_test_voice_design_batch"),
    )
}

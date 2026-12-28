mod common;
use qwen3_tts::{GenerationOptions, Qwen3TTSModel, Result, transformer::Sampling};
fn main() -> Result<()> {
    let root = common::output("base")?;
    let directory = root.display();
    let tts = Qwen3TTSModel::load(&qwen3_tts::ModelOptions {
        voice: qwen3_tts::Voice::Base,
        ..Default::default()
    })?;

    let reference1 = common::audio("clone_2.wav")?;
    let reference2 = common::audio("clone_1.wav")?;
    let references = [reference1, reference2];
    let ref_texts = [
        "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you.",
        "甚至出现交易几乎停滞的情况。",
    ];
    let texts = [
        "Good one. Okay, fine, I'm just gonna leave this sock monkey here. Goodbye.",
        "其实我真的有发现，我是一个特别善于观察别人情绪的人。",
    ];
    let languages = ["Chinese", "English"];
    let options = GenerationOptions {
        max_new_tokens: Some(2048),
        sampling: Some(Sampling::default()),
        subtalker_sampling: Some(Sampling {
            repetition_penalty: 1.,
            ..Default::default()
        }),
        ..Default::default()
    };
    for xvec in [false, true] {
        let tag = if xvec { "xvec_only" } else { "icl" };
        let start = std::time::Instant::now();
        let waves = tts.generate_voice_clone(
            &texts[..1],
            &["Auto"],
            &references[..1],
            &ref_texts[..1],
            &[xvec],
            &options,
        )?;
        common::write(
            &format!("case1_promptSingle_synSingle_direct_{tag}"),
            &waves,
            start,
            &format!("{directory}/case1_promptSingle_synSingle_direct_{tag}"),
        )?;
        let start = std::time::Instant::now();
        let prompts = tts.create_voice_clone_prompt(&references[..1], &ref_texts[..1], &[xvec])?;
        let waves =
            tts.generate_voice_clone_with_prompt(&texts[..1], &["Auto"], &prompts, &options)?;
        common::write(
            &format!("case1_promptSingle_synSingle_promptThenGen_{tag}"),
            &waves,
            start,
            &format!("{directory}/case1_promptSingle_synSingle_promptThenGen_{tag}"),
        )?;
        let start = std::time::Instant::now();
        let waves = tts.generate_voice_clone(
            &texts,
            &languages,
            &references[..1],
            &ref_texts[..1],
            &[xvec],
            &options,
        )?;
        common::write(
            &format!("case2_promptSingle_synBatch_direct_{tag}"),
            &waves,
            start,
            &format!("{directory}/case2_promptSingle_synBatch_direct_{tag}"),
        )?;
        let start = std::time::Instant::now();
        let prompts = tts.create_voice_clone_prompt(&references[..1], &ref_texts[..1], &[xvec])?;
        let waves = tts.generate_voice_clone_with_prompt(&texts, &languages, &prompts, &options)?;
        common::write(
            &format!("case2_promptSingle_synBatch_promptThenGen_{tag}"),
            &waves,
            start,
            &format!("{directory}/case2_promptSingle_synBatch_promptThenGen_{tag}"),
        )?;
        let start = std::time::Instant::now();
        let waves = tts.generate_voice_clone(
            &texts,
            &languages,
            &references,
            &ref_texts,
            &[xvec, xvec],
            &options,
        )?;
        common::write(
            &format!("case3_promptBatch_synBatch_direct_{tag}"),
            &waves,
            start,
            &format!("{directory}/case3_promptBatch_synBatch_direct_{tag}"),
        )?;
        let start = std::time::Instant::now();
        let prompts = tts.create_voice_clone_prompt(&references, &ref_texts, &[xvec, xvec])?;
        let waves = tts.generate_voice_clone_with_prompt(&texts, &languages, &prompts, &options)?;
        common::write(
            &format!("case3_promptBatch_synBatch_promptThenGen_{tag}"),
            &waves,
            start,
            &format!("{directory}/case3_promptBatch_synBatch_promptThenGen_{tag}"),
        )?;
    }
    Ok(())
}

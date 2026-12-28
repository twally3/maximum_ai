//! Short offline comparisons with the original Qwen3-TTS port.
//! Fingerprints are diagnostic. GPU families and BLAS versions can round differently.
use qwen3_tts::{
    Audio, GenerationOptions, ModelOptions, Qwen3TTSModel, Result, Voice, transformer::Sampling,
};
use std::{cell::RefCell, time::Instant};
thread_local! {
    static FRAMES: RefCell<Vec<usize>> = const {RefCell::new(Vec::new())};
}
fn frame(_: usize, x: &[usize]) {
    FRAMES.with_borrow_mut(|ids| ids.extend_from_slice(x))
}
fn frames() -> Vec<usize> {
    FRAMES.take()
}
fn fingerprint(values: impl IntoIterator<Item = u64>) -> u64 {
    values.into_iter().fold(0xcbf29ce484222325u64, |h, x| {
        (h ^ x).wrapping_mul(0x100000001b3)
    })
}
fn floats(x: &[f32]) -> u64 {
    assert!(x.iter().all(|v| v.is_finite()) && x.iter().any(|v| v.abs() > 1e-6));
    fingerprint(x.iter().map(|v| v.to_bits() as u64))
}
fn codes(x: &[usize]) -> u64 {
    assert!(!x.is_empty());
    fingerprint(x.iter().map(|&x| x as u64))
}
fn load(voice: Voice) -> Result<Qwen3TTSModel> {
    let start = Instant::now();
    let model = Qwen3TTSModel::load(&ModelOptions {
        voice,
        local_files_only: true,
        ..Default::default()
    })?;
    eprintln!(
        "load {voice:?} {:?} {:.6}",
        model.backend(),
        start.elapsed().as_secs_f64()
    );
    Ok(model)
}
const TEXT: &str = "Welcome to the library. We are open today.";
fn options() -> GenerationOptions {
    GenerationOptions {
        seed: Some(831001),
        max_new_tokens: Some(20),
        on_frame: Some(frame),
        ..Default::default()
    }
}
#[test]
#[ignore = "requires the cached Base model and tokenizer"]
fn clone_and_stream() -> Result<()> {
    let model = load(Voice::Base)?;
    let opts = options();
    assert_eq!(
        codes(&model.text_tokens("Hello, 世界!")?),
        10501858232440549532
    );
    // Synthetic 16 kHz input also exercises the reference resampler.
    let reference = Audio::new(
        (0..16000)
            .map(|i| ((i as f32) * 0.087).sin() * 0.2)
            .collect(),
        16000,
    )?;
    let start = Instant::now();
    let prompts = model.create_voice_clone_prompt(&[reference], &["Hello"], &[false])?;
    eprintln!("prompt {:.6}", start.elapsed().as_secs_f64());
    let p = &prompts[0];
    let c = p.ref_code.as_ref().unwrap();
    eprintln!(
        "encoded {} embedding {}",
        codes(&c.data),
        floats(&p.ref_spk_embedding)
    );
    let start = Instant::now();
    let decoded = model.speech_tokenizer.decode(c)?;
    eprintln!(
        "decode {:.6} {}",
        start.elapsed().as_secs_f64(),
        floats(&decoded.samples)
    );
    let start = Instant::now();
    let wave = model
        .generate_voice_clone_with_prompt(&[TEXT], &["English"], &prompts, &opts)?
        .remove(0);
    let elapsed = start.elapsed().as_secs_f64();
    let ids = frames();
    assert_eq!(wave.sample_rate, 24000);
    assert_eq!(
        wave.samples.len(),
        ids.len() / c.quantizers * model.speech_tokenizer.upsample_rate
    );
    eprintln!(
        "clone {elapsed:.6} {} {} {}",
        wave.samples.len(),
        floats(&wave.samples),
        codes(&ids)
    );
    let mut samples = Vec::new();
    let mut chunks = Vec::new();
    let start = Instant::now();
    model.stream_voice_clone_with_prompt(TEXT, "English", p, &opts, |wave| {
        if chunks.is_empty() {
            eprintln!("first {:.6}", start.elapsed().as_secs_f64());
        }
        assert_eq!(wave.sample_rate, 24000);
        chunks.push(wave.samples.len());
        samples.extend(wave.samples);
        Ok(())
    })?;
    eprintln!(
        "stream {:.6} {:?} {}",
        start.elapsed().as_secs_f64(),
        chunks,
        floats(&samples)
    );
    assert!(chunks.len() >= 2 && !chunks.contains(&0));
    assert_eq!(samples.len(), wave.samples.len());
    assert_eq!(ids, frames());
    Ok(())
}
#[test]
#[ignore = "requires the cached CustomVoice model and tokenizer"]
fn custom_voice_and_batch() -> Result<()> {
    let model = load(Voice::CustomVoice)?;
    let opts = options();
    let start = Instant::now();
    let waves = model.generate_custom_voice(&[TEXT], &["English"], &["Ryan"], &[""], &opts)?;
    eprintln!(
        "custom {:.6} {} {} {}",
        start.elapsed().as_secs_f64(),
        waves[0].samples.len(),
        floats(&waves[0].samples),
        codes(&frames())
    );
    // A sampling seed or on_frame callback can force sequential generation.
    let greedy = Sampling {
        do_sample: false,
        ..Default::default()
    };
    let batch = GenerationOptions {
        sampling: Some(greedy.clone()),
        subtalker_sampling: Some(greedy),
        on_frame: None,
        ..opts
    };
    let start = Instant::now();
    let waves = model.generate_custom_voice(
        &[TEXT, "Good morning, everyone."],
        &["English"],
        &["Ryan", "Vivian"],
        &[""],
        &batch,
    )?;
    assert_eq!(waves.len(), 2);
    eprintln!(
        "batch {:.6} {} {}",
        start.elapsed().as_secs_f64(),
        floats(&waves[0].samples),
        floats(&waves[1].samples)
    );
    Ok(())
}
#[test]
#[ignore = "requires the cached VoiceDesign model and tokenizer"]
fn voice_design() -> Result<()> {
    let model = load(Voice::VoiceDesign)?;
    let start = Instant::now();
    let waves = model.generate_voice_design(
        &[TEXT],
        &["English"],
        &["A calm, warm adult voice."],
        &options(),
    )?;
    eprintln!(
        "design {:.6} {} {} {}",
        start.elapsed().as_secs_f64(),
        waves[0].samples.len(),
        floats(&waves[0].samples),
        codes(&frames())
    );
    Ok(())
}

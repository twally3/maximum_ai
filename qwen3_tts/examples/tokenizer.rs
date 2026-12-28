mod common;
use qwen3_tts::{AudioCodes, Qwen3TTSTokenizer, Result, json::Value};

fn main() -> Result<()> {
    let root = common::output("tokenizer")?;
    let directory = root.display();
    let tokenizer = Qwen3TTSTokenizer::load(&Default::default())?;
    let audio1 = common::audio("tokenizer_demo_1.wav")?;
    let audio2 = common::audio("tokenizer_demo_2.wav")?;
    let start = std::time::Instant::now();
    let single = tokenizer.encode(&audio1)?;
    println!(
        "[Encode Single] time: {:.3}s, shape=[{},{}]",
        start.elapsed().as_secs_f64(),
        single.frames,
        single.quantizers
    );
    let start = std::time::Instant::now();
    tokenizer
        .decode(&single)?
        .write_wav(root.join("decoded_single_12hz.wav"))?;
    println!(
        "[Decode Single] time: {:.3}s",
        start.elapsed().as_secs_f64()
    );
    let batch = tokenizer.encode_batch(&[audio1, audio2.clone()])?;
    let start = std::time::Instant::now();
    common::write(
        "Decode Batch",
        &tokenizer.decode_batch(&batch)?,
        start,
        &format!("{directory}/decoded_batch_12hz"),
    )?;
    let dict = codes_dict(&batch[0]);
    tokenizer.decode_json(&dict)?[0].write_wav(root.join("decoded_dict_12hz.wav"))?;
    let list_dict = Value::Array(batch.iter().map(codes_dict).collect());
    let start = std::time::Instant::now();
    common::write(
        "Decode List Dict",
        &tokenizer.decode_json(&list_dict)?,
        start,
        &format!("{directory}/decoded_listdict_12hz"),
    )?;
    // Vec<usize> is the native Rust equivalent of a serialized NumPy code array.
    let serialized = batch
        .iter()
        .map(|c| AudioCodes::new(c.frames, c.quantizers, c.data.clone()))
        .collect::<Result<Vec<_>>>()?;
    let start = std::time::Instant::now();
    common::write(
        "Decode Serialized Codes",
        &tokenizer.decode_batch(&serialized)?,
        start,
        &format!("{directory}/decoded_listdict_numpy_12hz"),
    )?;
    let codes = tokenizer.encode(&audio2)?;
    tokenizer
        .decode(&codes)?
        .write_wav(root.join("decoded_numpy_12hz.wav"))?;
    Ok(())
}

fn codes_dict(codes: &AudioCodes) -> Value {
    let matrix = Value::Array(
        (0..codes.frames)
            .map(|frame| {
                Value::Array(
                    codes
                        .frame(frame)
                        .iter()
                        .map(|&id| Value::from(id))
                        .collect(),
                )
            })
            .collect(),
    );
    Value::Object([("audio_codes".into(), matrix)].into_iter().collect())
}

//! Synthesize independent English and Chinese sentences in input order.
mod common;
use breeze_tts::{Generation, Request, Result};

fn main() -> Result<()> {
    let (model, dir) = common::setup("batch")?;
    let requests = [
        Request::new("Good morning!"),
        Request::new("欢迎来到今晚的故事时间。"),
        Request::new("The library will open in five minutes."),
    ];
    let clips = model.batch(&requests, &Generation::default())?;
    for (index, (request, audio)) in requests.iter().zip(clips).enumerate() {
        let path = dir.join(format!("{}.wav", index + 1));
        println!("{}    {}", path.display(), request.text);
        audio.write_wav(path)?;
    }
    Ok(())
}

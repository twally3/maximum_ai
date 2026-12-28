# Parakeet TDT 0.6B v3

Transcribe prerecorded speech on macOS with NVIDIA's multilingual Parakeet model.
Run from the [maximum_ai](../README.md) workspace root with Rust 2024 and
Apple's Command Line Tools.

## Transcribe a file

Use a **16 kHz mono WAV** with PCM16 or float32 samples. The reader rejects
other rates and channel counts. To convert a recording, use the macOS
`afconvert` utility and a fresh output path.

```sh
mkdir -p outputs
afconvert -f WAVE -d LEI16@16000 -c 1 recording.wav outputs/speech-16k.wav
cargo run --release -p parakeet -- outputs/speech-16k.wav --word-times
```

Text goes to stdout. Word start and end times in milliseconds, the backend
and timing information go to stderr. Language detection is automatic.
`--language CODE` is accepted for compatibility and has no effect.
Use `--runs 4` to transcribe the same input four times with one loaded model.
The real-time factor (RTF) is inference time divided by audio duration.

```sh
cargo run --release -p parakeet -- --help
cargo run --release -p parakeet -- outputs/speech-16k.wav --backend cpu --local-files-only
cargo run --release -p parakeet --example transcribe_file -- outputs/speech-16k.wav --runs 4
```

The encoder uses Metal and Metal Performance Shaders when available.
Each encoder layer releases its CPU weights after upload. If Metal
initialization or upload fails, `--backend auto` verifies the cached checkpoint
again and reloads the encoder for Accelerate.
`--backend metal` requires Metal. `--backend cpu` forces Accelerate.
The legacy `--gpu 0` and `--gpu -1` select Metal and CPU respectively.
Build with `cargo build --release -p parakeet --no-default-features` to
exclude Metal. The predictor and joint decoder run on the CPU in both builds.

The model uses full-utterance attention. Recordings longer than the
5,000-frame window (roughly 400 seconds) split near quiet points. Each window
starts with a fresh predictor and no pending frame skip. Word timestamps use
the window's absolute starting sample and round to the nearest millisecond.
A partial frame ends at the window boundary. A cut through continuous speech
can still affect words and punctuation near the boundary.

Parakeet transcribes prerecorded audio only. Speaker diarization requires a
separate model.

## Checkpoint

The first run downloads the [pinned NVIDIA release](src/releases.rs)
through [checkpoints](../checkpoints/README.md). The 714 MB file
`parakeet-tdt-0.6b-v3.q8_0.gguf` embeds the frontend, vocabulary and weights.
The resolver checks its SHA-256 on each load. Use `--local-files-only`
to prohibit model downloads. Cargo's `--offline` flag only applies to Cargo.

Use `--model owner/model` with `--revision REV` for an alternate Hub release.
IDs ending in `.gguf` work too. To select a different file in an alternate
release, pass `--gguf NAME.gguf` or set `LoadOptions::gguf`. The pinned NVIDIA
revision always uses the release filename and digest.

Local exports belong under the workspace's `models/` directory. These forms
select the same file in a local export with a trusted
[`weights_manifest.json`](../checkpoints/README.md#verify-files).

```sh
cargo run --release -p parakeet -- --model models/my-export --gguf speech.gguf audio.wav
cargo run --release -p parakeet -- models/my-export/speech.gguf audio.wav
```

The loader supports F32, F16, BF16 and block Q8_0 tensors for this
architecture. CUDA planar Q8 is unsupported.

## Rust API

```rust
use parakeet::{LoadOptions, Parakeet, Result, audio};

fn main() -> Result<()> {
    let model = Parakeet::from_options(&LoadOptions::default())?;
    let samples = audio::read_wav("outputs/speech-16k.wav")?;
    let result = model.transcribe(&samples)?;
    println!("{}", result.text);
    for word in result.words {
        println!("{}–{} ms  {}", word.start_ms, word.end_ms, word.text);
    }
    Ok(())
}
```

Reuse the recognizer for multiple calls. Each call resets decoder state.
`Transcript::tokens` includes token IDs, pieces, start frames and durations.
One encoder frame spans 80 ms with the pinned release. `Token::start_frame`
rounds to the nearest frame on the recording timeline. For precise offsets
across cuts between frames, use `Word::start_ms` and `Word::end_ms`.

## Tests

The standard tests require no downloads or weights.

```sh
cargo test --offline --locked -p parakeet --all-targets
cargo test --offline --locked -p parakeet --all-targets --no-default-features
```

After caching the checkpoint, run the offline inference tests. The default
build tests both CPU and Metal and requires a compatible GPU. Append
`--no-default-features` before the final `--` to test CPU alone.

```sh
cargo test --release --offline --locked -p parakeet --test inference -- --ignored --test-threads=1
```

The [speech fixture](tests/fixtures/welcome.wav) is the 1.36-second Ryan
recording from the [Qwen3-TTS example](../qwen3_tts/README.md), converted
to 16 kHz mono PCM16. The tests check text, token IDs and word times. The
long-recording tests repeat the clip 300 and 610 times in memory to exercise
two and three encoder windows. They check every word in the third window
against an independent transcription of the same samples.

See [migration results](../BASELINE.md#parakeet) for speech and long-file comparisons.

## Attribution

The Rust port comes from `parakeet_rs` revision
`8a80f56bbe6a814595e974e230a933df98cf95c0`. See the [license](LICENSE)
and [upstream notices](NOTICE) for NeMo-Speech.cpp and parakeet.cpp.
NVIDIA distributes the [model weights](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/tree/541d1f99c6b0c3cd0b11a95167540bb8edefd82b)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

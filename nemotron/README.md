# Nemotron 3.5 ASR

Transcribe a WAV or microphone on macOS with NVIDIA's streaming 0.6B FastConformer
and RNNT decoder. Run these commands from the [maximum_ai](../README.md)
workspace root with Rust 2024 and Apple's Command Line Tools.

## Transcribe a file

The [included recording](../parakeet/tests/fixtures/welcome.wav) says
“Welcome to the library.” The first run downloads the pinned checkpoint.

```sh
cargo run --release -p nemotron -- parakeet/tests/fixtures/welcome.wav --word-times
cargo run --release -p nemotron -- parakeet/tests/fixtures/welcome.wav --stream --right-ctx 1 --local-files-only
cargo run --release -p nemotron -- --help
```

Input must be 16 kHz mono PCM16 or float32 WAV. To convert another format,
use a fresh output path.

```sh
mkdir -p outputs
afconvert -f WAVE -d LEI16@16000 -c 1 recording.m4a outputs/mono.wav
cargo run --release -p nemotron -- outputs/mono.wav --language en-US --backend cpu
```

The final text goes to stdout. With `--word-times`, each following line
contains the start and end in milliseconds and the word. With `--stream`,
the CLI also writes one growing line to stderr, appending new text as it
arrives. The CLI reports setup and inference times separately.
`--language` defaults to `auto`. Unrecognized codes use the automatic prompt.
A language tag or final punctuation can be absent, especially on short streams.
When a recording fills the final attention chunk exactly, offline recognition
adds one encoder frame of zero-padded features so the decoder can finish
the last word. Word times stay within the original recording.

The file recognizer switches to cached streaming if the input, including
that extra frame, exceeds 5,000 encoder frames (about 400 seconds). This automatic
switch honors `--right-ctx` and prints only the final result. Use `--stream`
to force streaming and see partial text. The WAV reader loads the file into memory.
The streaming encoder keeps bounded audio, feature and attention history.
The transcript grows with the number of recognized tokens.

## Microphone and streaming

```sh
cargo run --release -p nemotron -- --list-devices
cargo run --release -p nemotron -- --live --device 0 --seconds 10 --language auto
cargo run --release -p nemotron --example transcribe_live -- --right-ctx 3
```

Allow microphone access in macOS when prompted. Omit `--device` to use the
default input. The live CLI writes new text to stdout as it arrives.
Ctrl-C stops capture, drains queued samples and completes the same line.
The file example is named `nemotron_file` to avoid a workspace binary name
collision with Parakeet's `transcribe_file`.

For streaming and live input, set `--right-ctx` (also `--right-context`)
to 0, 1, 3, 6 or 13 for 80, 160, 320, 560 or 1,120 ms encoder chunks.
The default is 1. Use -1 for the checkpoint preset (3). The encoder also
needs initial frontend context. Chunk size alone does not determine latency.

## Checkpoint

[checkpoints](../checkpoints/README.md) checks the SHA-256 of the
[742 MB NVIDIA Q8_0 GGUF](src/releases.rs) on every load. Pass
`--local-files-only` to prohibit downloads. Cargo's `--offline` applies
only to Cargo. The default snapshot lives under
`models/nvidia--nemotron-3.5-asr-streaming-0.6b/ea30d66debe3740a08b573244286791d423d6b3e/`.

Use `--model owner/model --revision REV` for another compatible release.
`--gguf NAME.gguf` selects a file in an alternate release. Local snapshots
must be under the workspace's `models/` directory and pass
[verification](../checkpoints/README.md#verify-files). A verified GGUF path
can also precede the WAV path. These rules apply to the Rust API too.
The loader validates the 0.6B tensor layouts and supports F32, F16, BF16
and block Q8_0. CUDA planar Q8 is unsupported.

## Compute

`--backend auto` uses Metal when available and falls back to Accelerate CPU
if initialization or upload fails. Use `--backend cpu` or `--backend metal`
to require a backend. `--list-gpus` lists devices with dedicated GPUs first.
By default Nemotron selects the first device that supports Metal Performance
Shaders. `--gpu N` requires that exact device and `--gpu -1` selects CPU.
Nemotron releases each CPU encoder tensor as it uploads. If an upload fails
in automatic mode, it verifies the checkpoint again and reloads on CPU. The predictor
and joint decoder always run on CPU. The CPU Q8 kernels use NEON on Apple
silicon and AVX2/FMA when available on Intel. Set `NEMOTRON_CPU_THREADS`
before the first inference to override the default of up to eight threads.

```sh
cargo build --release --locked -p nemotron --bins --examples
cargo build --release --locked -p nemotron --no-default-features --bins --examples
```

## Rust API

```rust
use nemotron::{LoadOptions, Model, Result, audio};

fn main() -> Result<()> {
    let model = Model::from_options(&LoadOptions::default())?;
    let samples = audio::read_wav("parakeet/tests/fixtures/welcome.wav")?;
    println!("{}", model.transcribe(&samples, "auto")?.text);

    let mut stream = model.stream("en-US", None)?;
    for block in samples.chunks(1600) {
        eprint!("{}", stream.feed_text(block)?);
    }
    eprintln!("{}", stream.finish_text()?);
    println!("{}", stream.finish()?.text);
    Ok(())
}
```

Use `model.transcribe_with_context(&samples, "auto", Some(13))` to change
the context for automatic streaming. Short files still use the offline preset.
`Model::transcribe` keeps the default streaming context of 1.

Reuse the model across recordings. `Model::load` retains the standalone
CPU default and `Model::load_with_gpu` accepts a device index. Call
`Model::languages` to list prompts. Each stream has independent caches.
Feed any block size of finite 16 kHz mono samples. `feed_text` and
`finish_text` borrow just the text added by that call. A slice may be empty
or contain part of a word. Append it directly, including any spaces.
Repeated calls to `finish_text` return an empty string.

Use `feed` when you need an owned snapshot of the full transcript on each
update. `finish` returns the complete transcript, including after
`finish_text`. Either finish method closes the stream to further feeds.

`Transcript` contains text, words, emitted language tags and token IDs.
Word times in the Rust API are in seconds on the 80 ms encoder grid.
They approximate token emission times. The last frame can be shorter.
See the [migration comparison](../BASELINE.md#nemotron-35-asr) for changes.

## Tests

The first two commands need no weights or network. The last runs cached
inference on CPU and Metal. Add `--no-default-features` before the final
`--` for CPU only.

```sh
cargo test --offline --locked -p nemotron --all-targets
cargo test --offline --locked -p nemotron --all-targets --no-default-features
cargo test --release --offline --locked -p nemotron --test inference -- --ignored --test-threads=1
```

## Attribution

Migrated from `nemotron_3_5_asr` revision
`acea43ac62d5c608d197509bfcade701f9f647a0`. See the [license](LICENSE)
and [notices](NOTICE) for NVIDIA NeMo-Speech.cpp, parakeet.cpp and ggml.
The [NVIDIA weights](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/tree/ea30d66debe3740a08b573244286791d423d6b3e)
use the separate NVIDIA Open Model License (OpenMDW 1.1).

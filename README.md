# maximum_ai

Run AI models locally on macOS with Rust. The workspace uses the Rust standard library, local crates and Apple system frameworks. It has no third-party Cargo dependencies.

| Package | What you can do |
| --- | --- |
| [YuE2](yue2/README.md) | Generate a song, edit a score, [cover a recording](yue2/README.md#cover-a-recording) or decode saved latents. |
| [SheetSage2](sheetsage2/README.md) | Transcribe audio to ABC, MIDI and timed annotations. |
| [Qwen3-TTS](qwen3_tts/README.md) | Generate or stream speech, clone a voice and encode or decode speech tokens. |
| [Nemotron 3.5 ASR](nemotron/README.md) | Transcribe speech from WAV files or a live microphone with streaming partial results. |
| [Parakeet](parakeet/README.md) | Transcribe speech to text with word timestamps. |
| [checkpoints](checkpoints/README.md) | Download, cache and verify Hugging Face checkpoints. |
| [native](native/README.md) | Use shared tensor operations, safetensors, JSON, Core Audio, Accelerate and Metal. |

## Build and run

Use macOS 12 or later for the full default workspace on Intel or Apple silicon. YuE2 and SheetSage2 target macOS 11 or later. Install Rust with support for the 2024 edition and Apple's Command Line Tools.
Run all commands from the workspace root.

```sh
cargo build --workspace --release --locked
cargo run --release -p yue2 -- --help
cargo run --release -p sheetsage2 -- --help
cargo run --release -p qwen3_tts -- --help
cargo run --release -p parakeet -- --help
cargo run --release -p nemotron -- --help
```

The build and help commands do not download weights. On first use, each model downloads its [pinned checkpoints](checkpoints/README.md) to `models/`. Use `--local-files-only` to run offline. Give each run a new output path under `outputs/`. Git ignores both directories.

### Generate a song and transcribe it

```sh
cargo run --release -p yue2 -- generate --request yue2/examples/song.json --output outputs/song
cargo run --release -p sheetsage2 -- outputs/song/audio.flac --output outputs/score
```

Listen to `outputs/song/audio.flac` and inspect `outputs/score/result.json`. You can also transcribe your own recording by replacing the FLAC path.

### Generate speech

```sh
cargo run --release -p qwen3_tts -- custom-voice --speaker Ryan --text "Welcome to the library." --output outputs/speech
```

Listen to `outputs/speech/audio.wav`. See [Qwen3-TTS](qwen3_tts/README.md) for voice design, cloning, playback and codec examples.

### Transcribe speech

Use a 16 kHz mono WAV (PCM16 or float32). To transcribe the speech generated above, convert it first.

```sh
afconvert -f WAVE -d LEI16@16000 -c 1 outputs/speech/audio.wav outputs/speech-16k.wav
cargo run --release -p parakeet -- outputs/speech-16k.wav --word-times
```

[Parakeet](parakeet/README.md) prints text to stdout and word timings to stderr.

Try [Nemotron](nemotron/README.md) with the included speech clip or list
microphones for live transcription.

```sh
cargo run --release -p nemotron -- parakeet/tests/fixtures/welcome.wav --stream --word-times
cargo run --release -p nemotron -- --list-devices
```

## Build features

The model projects enable `metal` by default. They use Metal on supported devices and Accelerate for CPU operations. To use the CPU for one run, pass `--backend cpu` after `--`. To exclude Metal at build time, use `--no-default-features`. Both builds require macOS.

YuE2 also enables `covers` by default for direct transcription with SheetSage2. See the [YuE2 build combinations](yue2/README.md#build-features) and [shared runtime settings](native/README.md#runtime-settings).

## Tests

Run the standard tests without model weights or network access.

```sh
cargo test --offline --locked --workspace --all-targets
```

The full suite also exercises Metal, Core Audio and inference. It needs the four [music checkpoints](BASELINE.md#reproduce), the four [Qwen3-TTS checkpoints](qwen3_tts/README.md#models-and-runtime-settings), the [Nemotron GGUF](nemotron/README.md#checkpoint), the [Parakeet GGUF](parakeet/README.md#checkpoint) and a compatible Metal GPU. The fused acoustic test requires macOS 15 or later and Apple GPU family 9 or newer. On older Metal devices, append `--skip fused_acoustic_layer`.

```sh
cargo test --offline --locked --release --workspace --all-targets -- --include-ignored --test-threads=1
```

See [Contributing](CONTRIBUTING.md) to add a project and [Inference baseline](BASELINE.md) to compare performance.

## Licenses

See the [Apache 2.0 license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). Each upstream model has separate terms for its weights.

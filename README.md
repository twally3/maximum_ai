# maximum_ai

Run AI models locally with Rust on macOS. [MiniMax H3 also runs on Linux and WSL2 with CUDA](minimax_h3/README.md#cuda-on-linux-and-wsl2). The workspace uses the Rust standard library, local crates and platform SDKs. It has no third-party Cargo dependencies.

| Package | What you can do |
| --- | --- |
| [ACE Music](https://acemusic.ai) [v1 Flash](ace_music/README.md) | Generate or stream stereo music, work with ABC scores, import recordings, [separate stems](ace_music/README.md#stem-separation), filter hiss and edit sections. |
| [HTDemucs](htdemucs/README.md) | Separate recordings into vocals, drums, bass and other instruments, with optional guitar and piano stems. |
| [MOSS-SoundEffect v2](moss_sfx/README.md) | Generate 48 kHz mono sound effects from one or more prompts. |
| [YuE2](yue2/README.md) | Generate a song, edit a score, [cover a recording](yue2/README.md#cover-a-recording) or decode saved latents. |
| [SheetSage2](sheetsage2/README.md) | Transcribe audio to ABC, MIDI and timed annotations. |
| [Breeze TTS 2](breeze_tts/README.md) | Design, clone and direct voices in English and Chinese. Generate [multi-speaker dialogue](breeze_tts/README.md#multi-speaker-dialogue) from JSON. Stream PCM or synthesize batches over HTTP. |
| [Qwen3-TTS](qwen3_tts/README.md) | Generate or stream speech, clone a voice and encode or decode speech tokens. |
| [Qwen Image 2.1](qwen_image/README.md) | Generate RGBA PNGs and edit up to ten ordered references with base or Turbo. |
| [MiniMax H3](minimax_h3/README.md) | Generate video with stereo audio from text, endpoints or ordered references. Supports LightX2V Turbo and Alibaba PAI PDD. |
| [Nemotron 3 Diarization](nemotron_diarization/README.md) | Identify when up to eight speakers talk in a recording or live stream. Label words from Nemotron or Parakeet ASR. |
| [Nemotron 3.5 ASR](nemotron/README.md) | Transcribe speech from WAV files or a live microphone with streaming partial results. |
| [Parakeet](parakeet/README.md) | Transcribe speech to text with word timestamps. |
| [checkpoints](checkpoints/README.md) | Download, cache and verify Hugging Face checkpoints. |
| [native](native/README.md) | Use shared tensor operations, safetensors, JSON, Core Audio, Accelerate and Metal. |

## Build and run

Install Rust with support for the 2024 edition. Run all commands from the workspace root.

On Linux and WSL2, build MiniMax H3 with the [CUDA prerequisites](minimax_h3/README.md#cuda-on-linux-and-wsl2). The other models require macOS.

```sh
cargo build --release --offline --locked -p minimax_h3 --no-default-features --features cuda
```

On macOS, install Apple's Command Line Tools. ACE Music, MiniMax H3 and Qwen Image inference require Apple silicon and macOS 15 or later. The other models run on Intel or Apple silicon with macOS 12 or later. YuE2 and SheetSage2 target macOS 11 or later.

```sh
cargo build --workspace --release --locked
cargo run --release -p ace_music -- --help
cargo run --release -p htdemucs -- --help
cargo run --release -p moss_sfx -- --help
cargo run --release -p yue2 -- --help
cargo run --release -p sheetsage2 -- --help
cargo run --release -p breeze_tts -- --help
cargo run --release -p qwen3_tts -- --help
cargo run --release -p qwen_image -- --help
cargo run --release -p minimax_h3 -- --help
cargo run --release -p parakeet -- --help
cargo run --release -p nemotron -- --help
cargo run --release -p nemotron_diarization -- --help
```

The build and help commands do not download weights. On first use, each model downloads its [pinned checkpoints](checkpoints/README.md) to `models/`. Use `--local-files-only` to run offline. Give each run a new output path under `outputs/`. Git ignores both directories.

### Generate a short instrumental with ACE Music

```sh
cargo run --release --locked -p ace_music -- generate \
  "Sparse brushed drums and soft piano, intimate instrumental jazz trio, warm acoustic bass" \
  --duration 6 --no-end --seed 123 --save outputs/ace --output outputs/ace/song.wav
```

The [ACE Music guide](ace_music/README.md) covers [batch generation](ace_music/README.md#generating-several-songs), lyrics, scores, importing audio, editing, saved progress and the library API.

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

For bilingual speech with [Breeze TTS 2](breeze_tts/README.md), try

```sh
cargo run --release --locked -p breeze_tts -- generate --fast-all \
  --text "Good morning. Welcome to the show." --output outputs/hello.wav
```

The [Breeze Cargo examples](breeze_tts/README.md#cargo-examples) demonstrate
voice design, performance transfer, dialogue editing and more with synthetic
recordings. BreezeBlue restricts the weights and self-hosted outputs to
research and non-commercial use.

### Generate an image

```sh
cargo run --release --locked -p qwen_image -- --model turbo --size 512x512 --seed 42 \
  --prompt "A red ceramic teapot on a wooden table, soft window light, photograph." --output outputs/teapot.png
```

Each checkpoint takes about 30 GiB. Set a size explicitly for a quick first run. [Qwen Image](qwen_image/README.md) defaults to 2048 × 2048 without references.

Add `--variations 4 --batch-size 2` to [generate four variations](qwen_image/README.md#variations-and-batch-size) in pairs. Leave the batch size at 1 to use less memory. All variations share prompt and reference encoding.

### Generate a video

[MiniMax H3](minimax_h3/README.md) needs tens of GiB for a single workflow. Full-resolution renders can take hours. For Linux or WSL2, see the [CUDA examples](minimax_h3/README.md#cuda-on-linux-and-wsl2). On macOS, try the [component tests](minimax_h3/README.md#short-checks) or make a preview after caching the base model and its small-canvas Turbo 8 adapter.

```sh
cargo run --release --locked -p minimax_h3 -- t2va --adapter turbo-8 --local-files-only \
  --prompt "A steam train rounds a snowy bend. Its whistle echoes through the valley." --output outputs/train.mp4
```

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

For [speaker diarization](nemotron_diarization/README.md#cargo-examples),
try the standalone overlap detector or identify the speaker of each word
with Parakeet or Nemotron. The [bundled recordings](nemotron_diarization/examples/fixtures/README.md)
use synthetic Breeze TTS 2 voices for research and non-commercial use only.

```sh
cargo run --release -p nemotron_diarization --no-default-features --example overlapping_speech
clip=nemotron_diarization/examples/fixtures/dialogue.wav
cargo run --release -p nemotron_diarization -- "$clip" --asr --json
cargo run --release -p nemotron_diarization --no-default-features --features metal,nemotron -- "$clip" --asr --json
```

## Build features

On macOS, the model projects enable `metal` by default. They use Metal on supported devices and Accelerate for CPU operations. ACE Music, MiniMax H3 and Qwen Image require Metal for inference. For the other models, to use the CPU for one run, pass `--backend cpu` after `--`. To exclude Metal at build time, use `--no-default-features`. On Linux, use `--no-default-features --features cuda` for H3.

[Nemotron 3 Diarization](nemotron_diarization/README.md#cargo-features)
enables `parakeet` and `metal` by default. Add `--features nemotron` to
include both recognizers and use `--asr nemotron` to switch at runtime.
With `--no-default-features` alone the build runs on CPU without ASR.

ACE Music and YuE2 also enable `covers` by default for direct transcription with SheetSage2. ACE also uses this feature for Parakeet word recognition. See the [YuE2 build combinations](yue2/README.md#build-features) and [shared runtime settings](native/README.md#runtime-settings).

## Tests

On Linux, follow the [H3 CUDA checks](minimax_h3/README.md#cuda-checks). On macOS, run the standard workspace tests without model weights or network access.

```sh
cargo test --offline --locked --workspace --all-targets
```

The full suite also exercises Metal, Core Audio and inference. It needs the [ACE Music checkpoints and audio components](ace_music/README.md#checkpoints), both [HTDemucs checkpoints](htdemucs/README.md#checkpoints-and-license), the [MOSS checkpoints and replay fixture](moss_sfx/README.md#tests), the four [YuE2 and SheetSage2 checkpoints](BASELINE.md#reproduce), the [Breeze TTS 2 release](breeze_tts/README.md#build-and-checkpoints), the four [Qwen3-TTS checkpoints](qwen3_tts/README.md#models-and-runtime-settings), the two [Qwen Image pipelines](qwen_image/README.md#checkpoints-and-runtime), both [H3 partitions and all eight adapters](minimax_h3/README.md#checkpoints), the [diarization checkpoint and reference fixtures](nemotron_diarization/README.md#reference-tests), the [Nemotron GGUF](nemotron/README.md#checkpoint), the [Parakeet GGUF](parakeet/README.md#checkpoint) and a compatible Metal GPU. The Qwen Image benchmarks include slow 2K workloads. To skip those, append `--skip benchmark_dit_block --skip benchmark_attention_2k --skip full_resolution`. The fused acoustic test requires macOS 15 or later and Apple GPU family 9 or newer. On older Metal devices, append `--skip fused_acoustic_layer`.

```sh
cargo test --offline --locked --release --workspace --all-targets -- --include-ignored --test-threads=1
```

The [ACE Music benchmark](ace_music/bench/README.md) needs the 4-bit, 8-bit and BF16 checkpoints and drafter. Append `--skip speculative_matrix` to omit it.

See [Contributing](CONTRIBUTING.md) to add a project and [Inference baseline](BASELINE.md) to compare performance.

## Licenses

See the [Apache 2.0 license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). Each upstream model has separate terms for its weights. The [synthetic diarization recordings](nemotron_diarization/examples/fixtures/README.md) are excluded from Apache 2.0 and restricted to research and non-commercial use.

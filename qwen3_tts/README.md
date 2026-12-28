# Qwen3-TTS

Generate speech, clone a voice or convert audio to and from 12 Hz speech codes.
Run these commands from the [maximum_ai workspace root](../README.md).
Use macOS 12 or later for the Metal build. The CPU build uses Accelerate.
The crate uses only local workspace dependencies and Apple system libraries.

## Generate speech

Choose a built-in speaker with CustomVoice. This example creates
`outputs/qwen-ryan/audio.wav` at 24 kHz. Use a fresh directory for each run.

```sh
cargo run --release -p qwen3_tts -- custom-voice \
  --speaker Ryan --language English --text "Welcome to the library." \
  --seed 831001 --output outputs/qwen-ryan
```

Describe a voice with VoiceDesign. The instruction controls the delivery.

```sh
cargo run --release -p qwen3_tts -- voice-design \
  --instruction "A calm, warm adult voice." --language English \
  --text "We are open today." --output outputs/qwen-design
```

## Clone a voice

Use a recording you have permission to use. Supply a matching transcript.
The example below reuses the CustomVoice recording from the first command.

```sh
cargo run --release -p qwen3_tts -- clone \
  --reference outputs/qwen-ryan/audio.wav --reference-text "Welcome to the library." \
  --text "The reading room is upstairs." --output outputs/qwen-clone
```

- Replace `--reference-text TEXT` with `--x-vector-only` to use only the speaker embedding.
- Replace `--output DIRECTORY` with `--play` to stream the clone to the audio device.
  Playback uses a single Core Audio queue. The first chunk contains up to
  12 frames. Subsequent chunks grow to 75 frames. Adjacent chunks share
  context and use a short crossfade.
- The input must be a local file that Core Audio can decode. The model
  averages channels at the original rate before resampling.

## Encode and decode

These commands require only the standalone speech tokenizer. Each row of
`audio_codes` in `codes.json` contains the quantizer IDs for one frame.
The decoder also accepts the matrix as a top-level JSON array.

```sh
cargo run --release -p qwen3_tts -- encode \
  --input outputs/qwen-ryan/audio.wav --output outputs/qwen-codes
cargo run --release -p qwen3_tts -- decode \
  --input outputs/qwen-codes/codes.json --output outputs/qwen-decoded
```

## Models and runtime settings

Each speech command downloads its selected 1.7B checkpoint (about 3.8 GB)
and reuses one 682 MB speech tokenizer. To cache all four releases, run the
three speech examples above. The [release definitions](src/releases.rs)
pin the configuration, text vocabulary, merge rules and weights.
The [checkpoint resolver](../checkpoints/README.md) verifies the files on
each load. It stores them under `models/` at the workspace root.

| Option | Effect |
| --- | --- |
| `--backend auto` | Use Metal when available. Otherwise use Accelerate. |
| `--backend cpu` or `--backend metal` | Select a backend for this model. An explicit Metal request requires the feature and a compatible GPU. |
| `--local-files-only` | Require both checkpoints locally for speech, or just the tokenizer for codec commands. |
| `--model`, `--revision` | Override the selected speech model with a matching variant. |
| `--tokenizer`, `--tokenizer-revision` | Override the standalone speech tokenizer. |
| `--language` | Choose a language. The default is `Auto`. |
| `--seed`, `--max-new-tokens` | Set the random seed and the generation limit. The last token can terminate the sequence without producing an audio frame. |
| `--progress` | Print progress during generation. |

For local speech exports use a directory under `models/` with the weight
manifest, `config.json`, `generation_config.json`, `vocab.json`, `merges.txt`
and `tokenizer_config.json`. Supply the speech tokenizer separately.
The shared loader supports FP32, BF16 and FP16. See [source selection](../checkpoints/README.md#select-a-snapshot).

Build with `--no-default-features` to omit the Metal bridge and shaders.

```sh
cargo build --release -p qwen3_tts --no-default-features
cargo run --release -p qwen3_tts -- --help
```

## Rust API

Use [ModelOptions](src/runtime.rs) for per-instance settings and
[GenerationOptions](src/model.rs) for per-request sampling. Keep the model
loaded across requests to reuse the verified weights and device buffers.

```rust
use qwen3_tts::{Audio, GenerationOptions, ModelOptions, Qwen3TTSModel, Result, Voice};

fn speak() -> Result<Vec<Audio>> {
    let model = Qwen3TTSModel::load(&ModelOptions {
        voice: Voice::CustomVoice,
        local_files_only: true,
        ..Default::default()
    })?;
    model.generate_custom_voice(
        &["Welcome to the library."], &["English"], &["Ryan"], &[""],
        &GenerationOptions { seed: Some(831001), ..Default::default() },
    )
}
```

Use `get_supported_languages` and `get_supported_speakers` to inspect a
CustomVoice checkpoint. The [clone example](examples/voice_clone.rs)
shows how to reuse a prompt and stream mono PCM to a callback. The
[Base](examples/base.rs), [CustomVoice](examples/custom_voice.rs) and
[VoiceDesign](examples/voice_design.rs) examples include batch generation.
The [tokenizer example](examples/tokenizer.rs) shows batch encoding and
decoding. Base and tokenizer examples take a directory containing the
reference WAV files named in their source. Example programs write to
`outputs/qwen3_tts/` or to the supplied output path.

## Verification

```sh
cargo test --offline --locked -p qwen3_tts --all-targets
cargo test --offline --locked -p qwen3_tts --no-default-features --all-targets
cargo test --offline --locked --release -p qwen3_tts --all-targets -- --include-ignored --test-threads=1
```

The last command uses all four cached releases and Metal. Add
`--no-default-features` before the separator for CPU-only tests.
See [migration measurements](../BASELINE.md#qwen3-tts) and
[attribution and model licenses](../THIRD_PARTY_NOTICES.md#qwen3-tts).

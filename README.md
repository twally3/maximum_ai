# maximum_ai

Run AI models locally on macOS with Rust. The workspace uses the Rust standard library, local crates and Apple system frameworks. It has no third-party Cargo dependencies.

| Package | What you can do |
| --- | --- |
| [YuE2](yue2/README.md) | Generate a song, edit a score, [cover a recording](yue2/README.md#cover-a-recording) or decode saved latents. |
| [SheetSage2](sheetsage2/README.md) | Transcribe audio to ABC, MIDI and timed annotations. |
| [checkpoints](checkpoints/README.md) | Download, cache and verify Hugging Face checkpoints. |
| [native](native/README.md) | Use shared tensor operations, safetensors, JSON, Core Audio, Accelerate and Metal. |

## Build and run

Use macOS 11 or later on Intel or Apple silicon. Install Rust with support for the 2024 edition and Apple's Command Line Tools.
Run all commands from the workspace root.

```sh
cargo build --workspace --release --locked
cargo run --release -p yue2 -- --help
cargo run --release -p sheetsage2 -- --help
```

The build and help commands do not download weights. On first use, each model downloads its [pinned checkpoints](checkpoints/README.md) to `models/`. Use `--local-files-only` to run offline. Give each run a new output path under `outputs/`. Git ignores both directories.

### Generate a song and transcribe it

```sh
cargo run --release -p yue2 -- generate --request yue2/examples/song.json --output outputs/song
cargo run --release -p sheetsage2 -- outputs/song/audio.flac --output outputs/score
```

Listen to `outputs/song/audio.flac` and inspect `outputs/score/result.json`. You can also transcribe your own recording by replacing the FLAC path.

## Build features

The model projects enable `metal` by default. They use Metal on supported devices and Accelerate for CPU operations. To use the CPU for one run, pass `--backend cpu` after `--`. To exclude Metal at build time, use `--no-default-features`. Both builds require macOS.

YuE2 also enables `covers` by default for direct transcription with SheetSage2. See the [YuE2 build combinations](yue2/README.md#build-features) and [shared runtime settings](native/README.md#runtime-settings).

## Tests

Run the standard tests without model weights or network access.

```sh
cargo test --offline --locked --workspace --all-targets
```

The full suite also exercises Metal, Core Audio and inference. It needs the four cached [baseline checkpoints](BASELINE.md#reproduce) and a compatible Metal GPU. The fused acoustic test requires macOS 15 or later and Apple GPU family 9 or newer. On older Metal devices, append `--skip fused_acoustic_layer`.

```sh
cargo test --offline --locked --release --workspace --all-targets -- --include-ignored --test-threads=1
```

See [Contributing](CONTRIBUTING.md) to add a project and [Inference baseline](BASELINE.md) to compare performance.

## Licenses

See the [Apache 2.0 license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). Each upstream model has separate terms for its weights.

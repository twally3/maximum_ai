# SheetSage2

Transcribe a recording to ABC notation, MIDI and timed annotations on macOS. SheetSage2 provides a standalone CLI and a Rust library. It does not infer lyrics.

## Transcribe a recording

Run from the [workspace root](../README.md). Replace `source.wav` with a recording that Core Audio can read, such as WAV, FLAC, MP3 or M4A. Use a fresh output directory.

```sh
cargo run --release -p sheetsage2 -- source.wav --output outputs/transcription
```

On first use, the [checkpoint resolver](../checkpoints/README.md) downloads the [SheetSage2 adapter and its pinned MERT parent](src/releases.rs). Allow about 2.8 GB for the weights. To run with cached weights, add `--local-files-only`.

For melody only, run

```sh
cargo run --release -p sheetsage2 -- source.wav --melody-only --output outputs/melody-score
```

This keeps the vocal and instrumental melodies. It omits chord symbols and chord-only splits from the score and chord playback from MIDI. The annotations retain the original chord predictions.

## Inspect the output

| Files | Contents |
| --- | --- |
| `result.json` | Summary, warnings and ABC reconstruction errors |
| `score.abc` | Editable score when reconstruction succeeds |
| `transcription.mid` and individual MIDI parts | Playback and separate voices |
| `events.json`, `events.tsv`, `*.lab` | Timed annotations |
| `playback.json`, `tokens.json` | Playback data and decoder tokens |

If the recording has no usable beat grid or key, inspect `abc_error` in `result.json`. The annotations remain available. The CLI exits with an error if a requested melody-only score cannot be built.

To generate audio from a transcription, see [Cover a recording](../yue2/README.md#cover-a-recording).

## Options

- `--model`, `--revision` and `--base-model` select [checkpoint sources](../checkpoints/README.md#select-a-snapshot). For a local merged v1 export, supply `--model` alone.
- `--max-seconds` crops the input. The default processes the entire recording.
- `--preset paper` selects the paper's window and stopping policy. The default pads each window to 300 seconds, including short clips. Long recordings reuse accepted events with 200 seconds of overlap and 100 seconds of lookahead. Use `--overlap` and `--lookahead` to adjust these values.
- `--prompts` selects prediction tasks. The defaults are `timestamp`, `downbeat_meter`, `structure`, `key`, `chord_full` and `melody_full`. Always include `timestamp`. Select at most one chord task and one melody task. Run `cargo run --release -p sheetsage2 -- --help` for alternatives.
- `--export-embeddings`, `--all-layers`, `--export-logits` and `--export-scores` write per-window safetensors under `tensors/`. These files can use several GB per window.

The default build uses Metal and Accelerate. Pass `--backend cpu` for CPU execution or build without Metal.

```sh
cargo build --release -p sheetsage2 --no-default-features
```

See [runtime settings](../native/README.md#runtime-settings) for attention options. Both presets use Core Audio and FP32. Resampling and floating-point arithmetic can differ from the Python implementation.

## Rust API

```rust
use sheetsage2::{ModelOptions, Options, Result, SheetSage2};

fn transcribe() -> Result<()> {
    let model = SheetSage2::load(&ModelOptions::default())?;
    let result = model.transcribe("source.wav", &Options::default())?;
    result.save("outputs/review")?;
    println!("{}", result.score()?);
    Ok(())
}
```

Set `ModelOptions.compute` for per-model backend selection. For in-memory input, `transcribe_pcm` accepts a mono `&[f32]` at 24 kHz. Use `transcribe_to` with `FeatureOptions` to export tensors. The `encode` and `generate` methods expose single-window features and token IDs.

The [encoder](src/encoder.rs) uses the checkpoint's mel filter bank and normalization, ConvNeXt subsampling, 24 rotary Conformer layers with FP32 LoRA updates and learned layer mixing. The [six-layer BART decoder](src/decoder.rs) uses key/value caches and constrained greedy decoding.

## Tests and licenses

```sh
cargo test --offline --locked -p sheetsage2 --all-targets
```

See the [inference baseline](../BASELINE.md) for the pinned transcription test and [third-party notices](../THIRD_PARTY_NOTICES.md#sheetsage2) for source attribution and checkpoint licenses.

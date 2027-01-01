# MOSS-SoundEffect v2

Generate sound effects locally on Apple silicon. The standalone Rust library
and CLI use Accelerate and optional Metal. The model does not require ACE,
Python, audio.cpp or third-party Cargo packages.

## Quick start

Run from the workspace root.

```sh
cargo build --release --locked -p moss_sfx
sfx=target/release/moss_sfx
"$sfx" generate "Heavy rain against a window with distant thunder" \
  --negative-prompt "voices, music" --duration 10 --seed 42 -o outputs/rain.wav

"$sfx" generate "Glass breaking" --also "Keys hitting a table" \
  --bits 16 --duration 3 --steps 32 -o outputs/impact.wav
```

The second command writes `impact.wav` and `impact-2.wav`. Repeat `--also`
for more effects. Each prompt gets the next part of the same seeded noise
stream. The model and negative conditioning stay loaded between sounds.
The CLI writes the paths to stdout. It reports loading, encoding, each
denoising step and decoding to stderr. Use `--quiet` to suppress progress.

Each file contains unnormalized mono 32-bit floating-point samples at 48 kHz.
The default destination is `outputs/moss_sfx/effect.wav`. Existing files with
matching names are replaced.

## Generation settings

| Option | Default | Effect |
| --- | --- | --- |
| `--duration` | 10 | Round to tenths of a second and crop the returned audio. Valid lengths are 0.1 to 30 seconds. |
| `--no-duration-suffix` | off | Omit the training-time ` duration: 10.0s` instruction. The number follows the requested duration. |
| `--steps` | 100 | Set the number of Euler steps. Fewer steps reduce runtime and can change the sound. |
| `--guidance` or `--cfg-scale` | 4 | Set classifier-free guidance. A value of 1 skips the negative prediction. |
| `--negative-prompt` | empty | Describe sounds to exclude. |
| `--sigma-shift` | 5 | Change the spacing of the timesteps. Use a positive number. |
| `--seed` | 0 | Initialize the PyTorch-compatible CPU noise sequence. |
| `--window` | 30 | Set the latent length to 1–30 whole seconds. It must cover the requested duration. |
| `--backend` | auto | Select Metal when available, or force `cpu` or `metal`. |
| `--bits` | 8 | Select Q8_0 or use 16 for BF16. |

Short clips normally cost almost as much as long clips. The transformer
denoises the full 30-second window at 50 frames per second. The decoder
only processes the requested prefix plus its convolution context. A shorter
`--window` saves compute and changes the noise layout and attention context.
Keep 30 for direct comparisons with upstream and audio.cpp.

The tokenizer reads the embedded Qwen3 vocabulary and merges. It limits the
prompt to 512 tokens. It uses ICU, NFC, whitespace cleanup, common HTML
entities and typographic substitutions. Unusual HTML entities and malformed
Unicode can differ from Python's `ftfy` and `html.unescape`.

## Checkpoints and license

The [release definitions](src/releases.rs) pin two GGUF files with the text
encoder, tokenizer, transformer and continuous DAC decoder. The first run
downloads only the selected file. To cache both for offline use, run

```sh
target/release/moss_sfx download --bits 8
target/release/moss_sfx download --bits 16
target/release/moss_sfx generate "A single dry click" --local-files-only
```

Q8_0 needs 4.00 GB on disk. BF16 needs 6.63 GB. Use `--model` for a local
snapshot with the same subdirectory and filenames. The [cache](../checkpoints/README.md)
checks all file bytes against the compiled pins. The
[original model](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0)
uses Apache 2.0. See the [third-party notices](../THIRD_PARTY_NOTICES.md#moss-soundeffect-v2).

The bit setting selects stored weights. Metal expands packed matrices once
into FP16 for MPS, uses FP32 results and residuals, and runs the time
projections and DAC in FP32. Q8 saves disk space. Both formats need working
memory for the expanded weights and temporary buffers. The CPU uses FP32
Accelerate operations. Build with `--no-default-features` to exclude Metal.

## Rust API

```rust
use moss_sfx::{Config, Model, Request, Result, write_wav};

fn main() -> Result<()> {
    let model = Model::load(Config { bits: 16, ..Default::default() })?;
    let request = Request {
        prompt: "Waves lapping against rocks".into(),
        duration: 5.0,
        seed: 17,
        ..Default::default()
    };
    let audio = model.generate_with_progress(&request, |stage| eprintln!("{stage}"))?;
    write_wav("outputs/waves.wav", &audio)?;
    let clips = model.generate_batch(&request, &["Distant gulls".into()])?;
    assert_eq!(clips.len(), 2);
    Ok(())
}
```

`generate` and `generate_batch` return samples in time order. The first
batch item uses `Request::prompt`. Additional items share its settings.
`generate_batch_with_progress` also reports the zero-based clip index.
The model processes one clip at a time and retains all returned waveforms.

## Tests

```sh
cargo test --offline --locked -p moss_sfx
cargo test --offline --locked -p moss_sfx --no-default-features
cargo test --release --offline --locked -p moss_sfx tiled_attention -- --ignored
cargo test --release --offline --locked -p moss_sfx batch_is_reproducible -- --ignored
```

The attention comparison needs Metal. The batch and crop test requires both
cached files. The [validation notes](VALIDATION.md) describe the optional
PyTorch replay. See the [benchmark results](../BASELINE.md#moss-soundeffect-v2).

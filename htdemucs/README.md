# HTDemucs

Separate a recording locally on Apple silicon. The Rust library and CLI use the
workspace [checkpoint cache](../checkpoints/README.md), Accelerate and optional
Metal. They do not require ACE, Python, audio.cpp or third-party Cargo packages.

## Quick start

Run these commands from the workspace root. Substitute a local recording you have permission to process.

```sh
cargo build --release --locked -p htdemucs
ht=target/release/htdemucs
"$ht" separate song.wav --out outputs/four
"$ht" separate song.wav --model htdemucs-6s --out outputs/six
"$ht" separate song.wav --stem vocals -o outputs/vocals.wav
```

| Model | Stems | Download |
| --- | --- | ---: |
| `htdemucs` (default) | drums, bass, other, vocals | 59 MiB |
| `htdemucs-6s` | drums, bass, other, vocals, guitar, piano | 41 MiB |

The CLI prints paths on stdout and window progress and timing on stderr.
`--out` defaults to `outputs/htdemucs`. Each stem gets its own stereo
32-bit float WAV at 44,100 Hz with no gain or clipping. Use a different
directory for each mix. Existing files with matching names are replaced.
Core Audio decodes up to one hour of audio. Mono is duplicated. For multichannel
inputs the first two channels are used. Rate conversion uses the workspace
polyphase filter. Long tracks require memory for each output. `--stem`
limits reconstruction and output storage to one track.

`--backend auto` selects Metal when available. Use `--backend cpu` for
Accelerate or `--backend metal` to require the GPU. Build with
`--no-default-features` to exclude Metal.

## Checkpoints and license

The first use downloads only the selected Q8_0 GGUF. To prepare both offline,
run these commands once with network access.

```sh
target/release/htdemucs download
target/release/htdemucs download --model htdemucs-6s
target/release/htdemucs separate song.wav --local-files-only --out outputs/offline
```

[releases.rs](src/releases.rs) pins the [audio.cpp conversion](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/6cfb9fb92f11caa4c99665eff95f9ed44daad818)
and both SHA-256 digests. Model files stay under `models/`. See
[third-party notices](../THIRD_PARTY_NOTICES.md#htdemucs) and the
[Demucs MIT license](../licenses/Demucs-MIT.txt).

## Library

```rust
use htdemucs::{Config, Model, Result, Variant, read, write_wav};

fn isolate() -> Result<()> {
    let model = Model::load(Config { variant: Variant::Four, ..Default::default() })?;
    let mix = read("song.wav")?;
    let vocal = model.stem(&mix, "vocals", |done, total| eprintln!("{done}/{total}"))?;
    write_wav("vocals.wav", &vocal.audio)
}
```

Reuse the model for multiple inputs. `Model::separate` returns all named
tracks. `separate_with_progress` also reports each completed window. Audio
tensors have one row per frame, with left and right samples in adjacent
columns. The model uses 7.8-second windows with 25% overlap. It runs the
waveform and spectral encoders, exchanges information between them through
attention, then combines the two decoded signals. Metal reuses intermediate
buffers within a session. Accelerate supplies the FFT for both backends.

For 48 kHz outputs and mixed voice conditioning, see
[ACE stem separation](../ace_music/README.md#stem-separation).

## Tests

```sh
cargo test --offline --locked -p htdemucs
cargo test --offline --locked -p htdemucs --no-default-features
```

The regular tests require no weights. With both checkpoints cached, run
`cargo test --release --offline --locked -p htdemucs --lib compare_stems -- --ignored --nocapture`.
It compares single-vocal and full separation across overlapping windows.
Set `HTDEMUCS_FIXTURES` to also compare every track with audio.cpp.
See the [benchmark and fixture instructions](../BASELINE.md#htdemucs).

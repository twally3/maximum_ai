# YuE2

Generate stereo audio from a style description, lyrics and an optional ABC score. YuE2 can also use [SheetSage2](../sheetsage2/README.md) to transcribe a recording before generation.

Run commands from the [workspace root](../README.md) on macOS. Use a new output path for each run. The [checkpoint guide](../checkpoints/README.md) covers downloads, pinned revisions, local exports and offline use.

## Generate the example song

```sh
cargo run --release -p yue2 -- generate \
  --request yue2/examples/song.json \
  --output outputs/example-song
```

The [example request](examples/song.json) supplies the lyrics, style, seed and planning mode. The first run downloads [YuE2-3B and YuE2-Vae](src/releases.rs). Listen to `outputs/example-song/audio.flac`.

| Output | Contents |
| --- | --- |
| `audio.flac` | Lossless 24-bit stereo audio at 48 kHz |
| `score.abc` | The ABC score, when available |
| `plan.json`, `plan_manifest.json`, `abc_tokens.npy`, `prefix.npy` | Saved plan, integrity checks and prompt tokens |
| `semantic.npy`, `latent.npy` | Semantic tokens and acoustic latents |
| `request.json`, `config.json`, `result.json` | Request, generation settings, checkpoint identities, timings and artifact hashes |

Exit code 1 indicates truncation. Check `truncated` in `result.json` before using the output. Exit code 2 indicates an error. Rust callers can also use `audio::save_wav` for floating-point WAV output.

## Cover a recording

To cover the example song, use its FLAC as the source and the same JSON for lyrics and style.

```sh
cargo run --release -p yue2 -- generate \
  --request yue2/examples/song.json \
  --cover-audio outputs/example-song/audio.flac \
  --output outputs/example-cover
```

The default `covers` feature adds SheetSage2 and its MERT parent. The first cover downloads these two checkpoints. YuE2 saves the transcription under `outputs/example-cover/transcription/`, releases the transcriber and generates `outputs/example-cover/audio.flac`. Use `--local-files-only` to require cached files for both stages.

The CLI uses an explicit `--cot` first, then the request's `cot` field. The example specifies `full`, so the cover uses melody and chords. Set `--cot melody` to use the melody without chord symbols. Direct covers default to melody when neither source specifies a mode.

Use a recording you have permission to use. Supply the target style and lyrics in the request. SheetSage2 does not infer lyrics. Use `plan` in place of `generate` to stop after score planning. Direct covers reject `--cot off`, an existing ABC score, `--plan` and `--latent`. If score reconstruction fails, inspect the saved events and `abc_error` in the transcription's `result.json`.

### Review or edit the score first

This [two-stage workflow](https://github.com/multimodal-art-projection/YuE/blob/main/docs/covers.md) also works when YuE2 is built without `covers`.

```sh
cargo run --release -p sheetsage2 -- source.wav --output outputs/cover-score --melody-only
```

Review `outputs/cover-score/score.abc`, both melody voices and any warnings. Edit the score if necessary. Create `cover-request.json` from the [example](examples/song.json) with lyrics aligned to the recording.

```sh
cargo run --release -p yue2 -- generate --request cover-request.json \
  --abc-file outputs/cover-score/score.abc --cot melody --output outputs/edited-cover
```

To retain the harmony, omit `--melody-only` during transcription and use `--cot full` during generation. For custom checkpoints, see [source and revision options](../checkpoints/README.md#select-a-snapshot).

## Plan, generate and decode

Use the included ABC examples to compare melody-only conditioning with two harmonizations.

```sh
cargo run --release -p yue2 -- generate --abc-file yue2/examples/melody.abc --cot melody --output outputs/melody
cargo run --release -p yue2 -- generate --abc-file yue2/examples/score.abc --cot full --output outputs/harmony-original
cargo run --release -p yue2 -- generate --abc-file yue2/examples/score-jazz.abc --cot full --output outputs/harmony-edited
```

Use `--cot off` to skip ABC planning. To save a plan and reuse its exact prompt tokens, run

```sh
cargo run --release -p yue2 -- plan --output outputs/plan
cargo run --release -p yue2 -- generate --plan outputs/plan --output outputs/from-plan
```

An exact plan includes the request. Omit `--request`, `--cot`, `--seed` and `--abc-file` when using `--plan`. To change a score, edit a copy of `score.abc` and pass it with `--abc-file` instead.

Decode the example's saved latents without rerunning the transformer. The second command selects the alternate legacy VAE.

```sh
cargo run --release -p yue2 -- decode --latent outputs/example-song/latent.npy --output outputs/redecoded.flac
cargo run --release -p yue2 -- decode --latent outputs/example-song/latent.npy --vae m-a-p/YuE2-Vae-legacy --output outputs/legacy.flac
```

## Build features

| Configuration | Command |
| --- | --- |
| Metal and covers (default) | `cargo build --release -p yue2` |
| Metal without SheetSage2 | `cargo build --release -p yue2 --no-default-features --features metal` |
| CPU and covers | `cargo build --release -p yue2 --no-default-features --features covers` |
| CPU without SheetSage2 | `cargo build --release -p yue2 --no-default-features` |

External ABC scores work in every build. Use the same feature flags with `cargo run` before the `--` separator. A workspace build selects SheetSage2 independently of YuE2's features.

## Runtime settings

See [shared runtime settings](../native/README.md#runtime-settings) for `--backend` and `--attention`. Both options also apply to the transcription stage of direct covers. YuE2 accepts these additional options.

| Option | Effect |
| --- | --- |
| `--ar auto\|cpu\|metal` | Select the backend for autoregressive single-token decoding. The default considers the GPU memory budget. |
| `--nar auto\|eager` | Select non-autoregressive acoustic execution. The default can run the transformer stack on the GPU. Eager mode evaluates each layer individually and can still use Metal operations. |
| `--cpu-cache-mib N` | Limit the CPU weight cache in MiB. |
| `--gpu-cache-mib N` | Limit each GPU weight cache in MiB, including single-token weights. |
| `--vae-core-frames N` | Adjust the decoder tile size. The default uses 512 core frames and a 16-frame halo on each side. |

Omit cache limits for automatic sizing. Zero disables the corresponding weight cache. Memory limits still apply. Use `--backend cpu` for CPU-only execution.

### Acoustic synthesis speed

Use `--config` for sampling and acoustic settings in the checkpoint's `yue2_generation_config.json` format. The default acoustic solver runs 32 midpoint steps, each with two transformer evaluations. For a faster preview, try 16 or 24 steps. The `--ode-steps` flag overrides only the step count. Fewer steps can change audio quality.

```sh
cargo run --release -p yue2 -- generate --ode-steps 16 --output outputs/preview
cargo run --release -p yue2 -- generate --plan outputs/preview --output outputs/final
```

The second command reuses the score and generates semantic tokens again. For a comparison with identical tokens, call `Pipeline::synthesize` on the same `SemanticResult` after changing `generation_config.ode_steps`. Seeds select request-local random streams. Floating-point differences can still change sampled output.

## Rust API

[Pipeline](src/pipeline.rs) exposes `plan`, `generate_semantic`, `synthesize`, `decode` and `generate`. Use [RuntimeConfig](src/runtime.rs) for per-instance execution settings. The weight stores are shared and apply the active model's limits on access.

```rust
use yue2::{Result, RuntimeConfig, pipeline::Pipeline, releases, runtime::Backend};

fn load_pipeline() -> Result<Pipeline> {
    let runtime = RuntimeConfig {
        ar: Backend::Cpu,
        gpu_cache_mib: Some(2048),
        ..Default::default()
    };
    Pipeline::with_runtime(releases::TRANSFORMER.id, releases::VAE.id, None, None, runtime)
}
```

Use `Pipeline::from_cache` with `checkpoints::Cache::workspace(true)?` to prevent downloads. The [staged example](examples/staged.rs) saves and restores a plan before synthesis.

```sh
cargo run --release -p yue2 --example staged -- outputs/staged
```

With `covers`, YuE2 re-exports `sheetsage2` and provides `SongRequest::with_transcription`. Pass the returned request to `Pipeline::plan` or `Pipeline::generate`.

```rust
use yue2::{Result, json, protocol::SongRequest, sheetsage2::{ModelOptions, Options, SheetSage2}};

fn cover_request() -> Result<SongRequest> {
    let request = SongRequest::from_json(&json::read("cover-request.json")?)?;
    let options = Options { melody_only: true, ..Options::default() };
    let result = SheetSage2::load(&ModelOptions::default())?
        .transcribe("source.wav", &options)?;
    result.save("outputs/review")?;
    request.with_transcription(&result)
}
```

## Implementation and performance

The [transformer](src/model.rs) reads BF16 and FP32 safetensors directly. It uses the frozen NFC/BPE tokenizer with macOS ICU, grouped-query attention, rotary position embeddings and separate AR and NAR attention and MLP paths. Sampling and classifier-free guidance (CFG) are specific to each request. Acoustic synthesis uses full-song noise and the original chunk boundaries. The [Oobleck VAE](src/vae.rs) supports encoding and FP32 decoding.

- [Metal kernels](src/apple) convert uploaded BF16 weights on the device, batch cached layers and keep intermediates on the GPU. Single-token attention splits the visible context into groups of up to 256 keys. A second pass combines multiple groups with a global softmax. The context limit is 24,576 tokens.
- Growing AR key/value caches use a separate budget of at most 3 GiB, subject to physical and recommended GPU memory. The Rust cache releases these buffers when dropped. On Macs with at least 24 GiB of unified memory, the default converted matrix cache can use up to 6 GiB for the 5.25 GiB of acoustic weights.
- For a complete song in one acoustic chunk, `generate` reuses the conditional key/value cache from semantic generation. Staged, truncated and multi-chunk synthesis rebuild the context from the tokens.
- On macOS 15 or later with Apple GPU family 9 or newer, eligible acoustic layers use fused BF16 attention via MPSGraph. Use `--attention tiled` to select tiled Metal attention. The two paths can produce slightly different latents.
- The FP32 VAE graph keeps convolutions, SnakeBeta activations and residuals on the GPU. Each decoder caches up to four graph shapes. The CPU path uses matrix-based convolution. After decoding each tile, Rust discards the overlapping audio and copies the core into the output.

Compare runs with the same release build, checkpoints and request. Use a fresh directory for each run. In `result.json`, `timing.e2e_seconds` includes generation through VAE decoding and excludes checkpoint verification and file export. See the [inference baseline](../BASELINE.md) for repeatable tests.

## Examples and tests

The [generate](examples/generate.rs) and [plan](examples/plan.rs) examples invoke the same CLI. The [music_tools](examples/music_tools.rs) example inspects and compares scores, removes chords, transfers instrumental voices and creates listening bundles. It runs on the CPU without model weights.

```sh
cargo run --release -p yue2 --example music_tools -- --help
cargo test --offline --locked -p yue2 --all-targets
```

The optional YuE2 Music for Rust skill runs the release binary from the workspace root. To make it available to Codex, copy or symlink `.agents/skills/yue2-music-rs` into your local skills directory. Build the binary with `cargo build --release -p yue2`. For the optional score and listening tools, also run `cargo build --release -p yue2 --example music_tools`.

See [workspace tests](../README.md#tests) for GPU and inference checks and [third-party notices](../THIRD_PARTY_NOTICES.md#yue2) for source attribution and model licenses.

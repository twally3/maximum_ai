# maximum_ai

This Rust workspace runs SheetSage2 transcription and YuE2 music generation on macOS. Build from the repository root with Rust 2024 and Apple’s Command Line Tools.

```sh
cargo build --workspace --release
./target/release/sheetsage2 --help
./target/release/yue2 --help
```

| Package | Purpose |
| --- | --- |
| [sheetsage2](sheetsage2) | Recording to ABC, MIDI and timed annotations, with a standalone CLI and Rust library |
| [yue2](yue2) | YuE2 generation, score planning and audio decoding |
| [checkpoints](checkpoints) | Hugging Face downloads, repository-local snapshots and SHA-256 verification |
| [native](native) | Shared memory-mapped safetensors, JSON, Core Audio, Accelerate and Metal kernels |

All dependencies are local workspace crates. Neither executable requires Python, FFmpeg, a package manager or downloaded model code. Commands below use the workspace root as the working directory. The model cache lives under `models/`. Choose a fresh directory for each output.

## Build features

`native`, `sheetsage2` and `yue2` enable `metal` by default. This builds the Metal bridge and keeps Accelerate available for CPU execution. CPU-only builds skip the bridge, shaders and Metal frameworks. They still require macOS.

The [shared Metal bridge](native/src/metal.h) provides the device queue, buffer helpers, matrix multiplication and tiled attention. Keep model-specific operations in their project. [YuE2](yue2/src/apple) owns its transformer kernels, weight and KV caches, and VAE graph. [SheetSage2](sheetsage2/src/ops.rs) uses the shared bridge without building YuE2 or linking MPSGraph.

YuE2 also enables `covers` by default. This adds SheetSage2 for direct audio transcription. External ABC scores work in every build.

| YuE2 build | Command |
| --- | --- |
| Metal and covers (default) | `cargo build --release -p yue2` |
| Metal without SheetSage2 | `cargo build --release -p yue2 --no-default-features --features metal` |
| CPU and covers | `cargo build --release -p yue2 --no-default-features --features covers` |
| CPU without SheetSage2 | `cargo build --release -p yue2 --no-default-features` |

Use `cargo build --release -p sheetsage2 --no-default-features` for standalone CPU transcription. Use `-p` to build a single project. A workspace build selects SheetSage2 independently of YuE2's `covers` feature.

## Runtime settings

Cargo features select which backends are built. Use CLI flags or Rust options to select how each model runs. The old environment variables have no effect. Both CLIs default to automatic selection. For a direct audio cover, the backend and attention settings apply to both stages.

| Option | Effect |
| --- | --- |
| `--backend auto\|cpu\|metal` | Use Metal when available, force Accelerate, or require a compatible Metal device. Individual operations can still fall back to Accelerate. |
| `--attention auto\|cpu\|tiled` | Use the model default, run attention on CPU, or use tiled Metal attention for eligible operations. |
| `--ar auto\|cpu\|metal` | Select the YuE2 single-token decoding backend. |
| `--nar auto\|eager` | Select automatic execution or evaluate YuE2 acoustic layers individually. Eager layers can still use Metal operations. |
| `--cpu-cache-mib N` | Limit the YuE2 CPU weight cache in MiB. |
| `--gpu-cache-mib N` | Limit each YuE2 GPU weight cache in MiB. |

Omit cache limits for automatic sizing. Zero disables the corresponding weight cache. Memory limits still apply. An explicit Metal request requires a build with the `metal` feature and a compatible device.

```sh
cargo run --release -p sheetsage2 -- source.wav --backend cpu --output outputs/score
cargo run --release -p yue2 -- generate --ar cpu --gpu-cache-mib 2048 --output outputs/song
```

Rust callers can set [ComputeConfig](native/src/runtime.rs) on `sheetsage2::ModelOptions` and [RuntimeConfig](yue2/src/runtime.rs) on a YuE2 pipeline. Each instance keeps its own settings. YuE2 shares weight storage and applies the active model's limits on access. The generation JSON controls sampling and acoustic steps separately.

```rust
use yue2::{RuntimeConfig, pipeline::Pipeline, runtime::Backend};

let runtime = RuntimeConfig {
    ar: Backend::Cpu,
    gpu_cache_mib: Some(2048),
    ..Default::default()
};
let pipeline = Pipeline::with_runtime("m-a-p/YuE2-3B", "m-a-p/YuE2-Vae", None, None, runtime)?;
```

## Checkpoints

Run the CLIs from the workspace root. Both use `models/<owner>--<model>/<commit>/`. The [SheetSage2 releases](sheetsage2/src/releases.rs) and [YuE2 releases](yue2/src/releases.rs) specify the default Hub commits, required files and SHA-256 digests. The four defaults match the [inference baseline](BASELINE.md).

On first use, the [checkpoints crate](checkpoints/src/lib.rs) downloads data and license files with macOS `/usr/bin/curl`. It resumes interrupted transfers and publishes a snapshot only after verification. It checks cached weights again on each load. Use `--local-files-only` to prevent network access, including both stages of a direct cover.

```sh
cargo run --release -p sheetsage2 -- source.wav --local-files-only --output outputs/score
cargo run --release -p yue2 -- generate --local-files-only --output outputs/song
```

Use `--model` and `--vae` to select Hub IDs or directories under `models/`. Use `--revision` and `--vae-revision` to override the default commits. Named Hub revisions reuse the first resolved commit from `refs/`. For alternate Hub releases the resolver uses the supplied weight manifest or the Hub's LFS digests.

For a custom export with different weights, supply `weights_manifest.json` from a trusted source. Use a `files` object keyed by each safetensors filename with `bytes` and `sha256` fields. A single-file export can also use a top-level `filename`, `bytes` and `sha256` record. If you specify a revision for a local directory, its `revision.txt` must match. The SheetSage2 adapter also checks its MERT parent's revision and digest.

## Cover a recording

The [reference cover workflow](https://github.com/multimodal-art-projection/YuE/blob/main/docs/covers.md) passes editable ABC between the models. Start by transcribing a recording you have permission to use.

```sh
./target/release/sheetsage2 source.wav --output outputs/cover-score --melody-only
```

Review `outputs/cover-score/score.abc`, the warnings in `result.json` and the timing of the two melody voices against the recording. Supply your own target style and section-aligned lyrics in `cover-request.json` using [the example request](yue2/examples/song.json) as a template. SheetSage2 transcribes music and does not infer the lyrics.

```sh
./target/release/yue2 generate --request cover-request.json \
  --abc-file outputs/cover-score/score.abc --cot melody --output outputs/cover
```

For a fixed harmony, omit `--melody-only` during transcription and use `--cot full` during generation. Melody-only export retains both voices and the original chord predictions in the annotations. It omits chord symbols and chord-only splits in ABC and chord playback in MIDI.

With the `covers` feature, you can run both models sequentially with one command. YuE2 saves the intermediate files under `transcription/` inside the output directory and releases the transcription model before loading the generator.

```sh
./target/release/yue2 generate --request cover-request.json \
  --cover-audio source.wav --cot melody --output outputs/direct-cover
```

Use `plan` in place of `generate` to stop after creating the conditioned YuE2 plan. The CLI honors an explicit `--cot`, then the request’s `cot`, and otherwise uses melody for audio covers. It rejects `off`, conflicting score inputs and reuse of a saved plan with new audio. If reconstruction fails, inspect the saved events and `abc_error` before retrying. YuE2 will not substitute a newly composed score. For local transcription checkpoints use `--sheetsage-model` and `--mert-model`, or select a Hub revision with `--sheetsage-revision`.

## SheetSage2

The standalone CLI defaults to full transcription. Core Audio decodes supported files such as WAV, FLAC, MP3 and M4A to 24 kHz mono. For a local adapter and its parent, run

```sh
cargo run --release -p sheetsage2 -- source.flac --output outputs/transcription \
  --local-files-only
```

Without overrides the loader resolves [SheetSage2 at fc5537d](https://huggingface.co/m-a-p/SheetSage2/tree/fc5537d158e6045d5f45b3410c831fce638ca4c1) and its pinned [MERT-v2-FullSong parent](https://huggingface.co/m-a-p/MERT-v2-FullSong/tree/ef3b0e441d17b9f6ecd3b031d8d6d2d8f25fc683) on first use. Allow about 2.8 GB for these weights. The loader verifies the default adapter and checks the parent against the adapter configuration. A local merged v1 model can be supplied with `--model` alone. Checkpoint licenses apply separately.

The model uses the checkpoint’s mel filter bank and normalization, ConvNeXt subsampling, 24 rotary Conformer layers with FP32 LoRA updates, learned layer mixing and a six-layer BART decoder with key/value caches and constrained greedy decoding. The default 300-second window includes silence padding even for short clips. Long inputs reuse a prefix of accepted events, with 200 seconds of overlap and 100 seconds of lookahead. `--preset paper` selects the paper window and stopping policy. Both presets use Core Audio and FP32. File resampling and floating-point arithmetic can differ from the Python implementation. Use `--backend cpu` for Accelerate-only execution.

- `--max-seconds` explicitly crops the recording. Without it, the whole file is processed.
- `--prompts` selects prediction tasks. Include `timestamp` for timed annotations, plus `downbeat_meter` and `key` for ABC. The default also includes `structure`, `chord_full` and `melody_full`.
- `score.abc`, `transcription.mid`, individual MIDI parts, `playback.json`, LAB files, `events.json`, `events.tsv`, `tokens.json`, `tokens.txt` and `result.json` expose the score and underlying predictions. If no usable beat grid or key is decoded, other artifacts remain available. The standalone CLI exits unsuccessfully when a requested melody-only score cannot be built.
- `--export-embeddings`, `--all-layers`, `--export-logits` and `--export-scores` write optional per-window safetensors under `tensors/`. These can use several GB per window. The optional upstream browser renderer and piano audio previews are outside this port.

### Rust API

Use the `sheetsage2` package on its own or through the re-export in `yue2`. The re-export and `SongRequest::with_transcription` require the `covers` feature.

```rust
use yue2::{json, protocol::SongRequest, sheetsage2::{ModelOptions, Options, Result, SheetSage2}};

fn cover_request() -> Result<SongRequest> {
    let request = SongRequest::from_json(&json::read("cover-request.json")?)?;
    let options = Options { melody_only: true, ..Options::default() };
    let result = SheetSage2::load(&ModelOptions::default())?
        .transcribe("source.wav", &options)?;
    result.save("outputs/review")?;
    request.with_transcription(&result)
}
```

Pass the resulting request to `Pipeline::plan` or `Pipeline::generate`. For in-memory input, `transcribe_pcm` accepts a mono `&[f32]` at 24 kHz. `Transcription::score()` returns an error if the ABC could not be reconstructed. The raw events, windows, LAB text and MIDI bytes remain available. `encode` and `generate` expose single-window encoder features and token IDs. Use `transcribe_to` with `FeatureOptions` to write optional tensors during inference.

### Tests

```sh
cargo test --workspace --all-targets
cargo test --release --workspace --all-targets -- --include-ignored --test-threads=1
```

The first command runs without model weights. The second also runs the Metal, Core Audio and inference tests. It requires the four cached checkpoints listed in the [inference baseline](BASELINE.md), Core Audio and a compatible Metal GPU. The fused acoustic test requires macOS 15 or later and Apple GPU family 9 or newer. The baseline includes commands to reproduce the stage timings.

## YuE2 generation

Native inference for the YuE2-3B AR–NAR Mixture-of-Transformers and YuE2 Oobleck VAE on macOS 11 or later, Intel and Apple Silicon. Large matrix operations use Apple's Metal Performance Shaders when a supported GPU is available, with Accelerate for CPU execution. The frozen tokenizer uses macOS ICU, checkpoint integrity uses CommonCrypto, and FLAC export uses CoreAudio. The small Objective-C bridge to Metal is compiled with the system Clang compiler.

The implementation reads the original BF16/FP32 safetensors checkpoints directly. It preserves the native prompt protocol, Unicode NFC/BPE tokenizer, grouped-query attention and RoPE, separate AR/NAR attention and MLP paths, request-local sampling and CFG, full-song acoustic noise and original chunk boundaries, 32-step midpoint flow matching, and FP32 VAE decoding with exact-core halo cropping. On Metal, an Apple MPSGraph keeps the decoder's convolutions, SnakeBeta activations and residuals on the GPU, transferring only each tile's final audio. The VAE encoder is also available.

Run from the repository root:

```sh
cargo run --release --example generate -- --output outputs/create
cargo run --release --example generate -- --abc-file yue2/examples/melody.abc --cot melody --output outputs/melody
cargo run --release --example generate -- --abc-file yue2/examples/score.abc --cot full --output outputs/harmony-original
cargo run --release --example generate -- --abc-file yue2/examples/score-jazz.abc --cot full --output outputs/harmony-edited
```

These are the four generation examples from the source repository, with the original input files. They retain `audio.flac` (lossless PCM24), `score.abc`, exact planner and semantic token arrays, `latent.npy`, configuration, timings, and checkpoint identities. Existing output directories are refused and truncation produces a nonzero exit status. WAV float output is available through `audio::save_wav`.

See [Checkpoints](#checkpoints) for local paths, revision overrides and offline use. Git ignores checkpoint weights and generated outputs.

Export a composition before rendering, or reuse the exact saved token IDs:

```sh
cargo run --release --example plan -- --output outputs/plan
cargo run --release -p yue2 -- generate --plan outputs/plan --output outputs/from-plan
# Edit a copy of outputs/plan/score.abc, then render it:
cargo run --release --example generate -- --abc-file edited.abc --cot full --output outputs/edited
```

The library exposes `Pipeline::plan`, `generate_semantic`, `synthesize`, `decode`, and `generate`. The staged API example is:

```sh
cargo run --release --example staged -- outputs/staged
```

Decode cached latents with either released VAE:

```sh
cargo run --release -p yue2 -- decode --latent outputs/create/latent.npy --output outputs/redecoded.flac
cargo run --release -p yue2 -- decode --latent outputs/create/latent.npy --vae m-a-p/YuE2-Vae-legacy --output outputs/benchmark-decoder.flac
```

Sampling and ODE overrides use `--config` with the source repository's `yue2_generation_config.json` format. The defaults retain the native generation budgets; no context or token budget is silently shortened. The default VAE tile is 512 latent frames with 16-frame halos; use `--vae-core-frames` to change its memory footprint. Metal keeps acoustic and eligible autoregressive transformer intermediates on the GPU, batches cached layers and grouped-query attention, and converts uploaded BF16 weights on the device. Single-token decoding uses cached BF16 GPU matrix-vector kernels when the device has sufficient memory, with cached Accelerate execution as a fallback. The model retains BF16 rounding and the VAE remains FP32. Weight caches are bounded by available system and GPU memory; immutable acoustic context, growing autoregressive context, and temporary buffers are reused.

Seeds select request-local RNG streams; floating-point kernels can still change sampled output across runs, architectures and implementations.

The VAE graph cache is bounded to four tile shapes per decoder and releases with the VAE. FP32 weights, exact convolution padding and natural output lengths remain unchanged. CPU execution retains the matrix-based decoder.

Single-token Metal attention runs from the first token and splits the full visible context into parallel groups of up to 256 keys. A second pass combines the results using a global softmax when more than one group is needed. The context limit remains 24,576 tokens. Growing autoregressive KV caches use a separate budget of at most 3 GiB, further bounded by physical and recommended GPU memory. The caches reserve request capacity when it fits and release when their Rust cache drops.

On Macs with at least 24 GiB of unified memory, the default GPU cache for converted matrices can use up to 6 GiB. This lets the 5.25 GiB of acoustic transformer weights stay resident across the 64 evaluations in a default render. Use `--gpu-cache-mib N` to trade speed for a smaller cache. This setting also limits the separate cache for single-token weights.

### Acoustic synthesis speed

`generate` uses 32 midpoint steps by default. For faster previews, use `--ode-steps 16` or `--ode-steps 24`. This overrides only the step count in `--config`. Each step runs the acoustic transformer twice. Fewer steps leave the score and semantic sampling settings unchanged and may affect audio quality.

```sh
cargo run --release -p yue2 -- generate --ode-steps 16 --output outputs/preview
cargo run --release -p yue2 -- generate --plan outputs/preview --output outputs/final
```

The second command reuses the preview's score and runs semantic generation again. For an exact comparison on identical semantic tokens, call `Pipeline::synthesize` with the same `SemanticResult` after changing `generation_config.ode_steps`.

For complete songs that fit in one acoustic chunk, `generate` reuses the conditional KV cache from semantic generation. Staged synthesis, truncated generations and multi-chunk songs rebuild the acoustic context from the supplied tokens. On macOS 15 or later with Apple GPU family 9 or newer, eligible acoustic layers use BF16 scaled dot product attention via MPSGraph. Use `--attention tiled` to select the original tiled Metal attention. The two paths can produce slightly different latents.

To compare performance, run the same request with `--release`, the same checkpoints and a fresh output directory for each run. Check `result.json` for stage timings, token counts and audio duration. The reported `e2e_seconds` covers generation through VAE decoding and excludes checkpoint verification and file export. Run `cargo test -p yue2 --release -- --include-ignored` on a Mac supporting fused attention to check all GPU kernels. On older Metal devices add `--skip fused_acoustic_layer`.

The [YuE2 Music for Rust skill](.agents/skills/yue2-music-rs/SKILL.md) guides an LLM through native generation, score editing, instrumental voice transfer, ABC covers and local listening comparisons. It runs from the repository root and calls the release binary directly, so `cargo build --release` is required. Its CPU-only score helpers are a separate example target: build them with `cargo build --release --example music_tools` and run `cargo run --release --example music_tools -- --help` for score inspection, comparison, chord removal, instrumental conversion and listening bundles. The skill treats the helper as optional and skips those steps when it is not built. The skill and helpers need no Python or additional Cargo dependencies. To make the skill discoverable in Codex, copy or symlink `.agents/skills/yue2-music-rs` into your local skills directory and keep the Rust checkout available.

Code retains the source repository's Apache 2.0 license and the VAE component notices in `THIRD_PARTY_NOTICES.md` and `licenses/`. Checkpoint weights retain their upstream model license.

# native

Shared operations for the [maximum_ai workspace](../README.md). This library has no standalone CLI. Run commands from the workspace root.

Linux builds expose `checkpoint`, `gguf`, `json`, `log_mel`, `polyphase`, `riff` and `wav`. The remaining modules use macOS frameworks. The [H3 CUDA backend](../minimax_h3/README.md#cuda-on-linux-and-wsl2) lives in the model crate.

| Module | Responsibility |
| --- | --- |
| [tensor](src/tensor.rs) | Row-major FP32 tensors, BF16 rounding, activations, matrix multiplication and tiled attention |
| [runtime](src/runtime.rs) | Per-model backend and attention settings |
| [checkpoint](src/checkpoint.rs) | Memory-mapped safetensors, shard lists, tensor shapes and FP32, FP16 and BF16 data |
| [gguf](src/gguf.rs) | GGUF metadata, embedded bytes, incremental tensor loading and optional packed Q8_0 retention |
| [log_mel](src/log_mel.rs) | Windowing, pre-emphasis, FFT and sparse mel filters for Parakeet and Nemotron 3 Diarization |
| [riff](src/riff.rs) | Seek over RIFF chunks within their declared container bounds |
| [wav](src/wav.rs) | Read PCM16 and float32, including extensible WAV. Speech recognition still requires 16 kHz mono. |
| [polyphase](src/audio/polyphase.rs) | Resample interleaved stereo and calculate the source frames needed for a given output duration |
| [audio](src/audio.rs) | Core Audio decoding, mono and interleaved stereo resampling, and FLAC and AAC/M4A output |
| [icu](src/icu.rs) | NFC normalization and regular expression matching for YuE2, Qwen3-TTS, Qwen Image and MiniMax H3 |
| [json](src/json.rs) | Parsing, validation and serialization of JSON data |

`audio::read_mono` and `audio::read_stereo` use Core Audio for rate conversion. ACE Music opts into `audio::read_stereo_polyphase` for source-rate decoding followed by [SciPy-compatible stereo resampling](src/audio/polyphase.rs). The filter runs only when the rates differ. HTDemucs uses the same filter. Use `audio::resample_stereo_polyphase` on stereo tensors and `audio::write_float_wav` for stereo float WAV files without gain or clipping.

For mono output, `audio::write_mono_float_wav` writes a slice of finite samples without gain changes. Both float WAV writers use a temporary file and rename the completed output.

`gguf::Gguf::visit` validates the metadata and tensor extents and passes each packed tensor to a callback. Use `gguf::decode` for FP32 host data or upload the packed bytes directly. The metadata parser stores U8 arrays above one million elements in `Value::Bytes`, with a 64 MiB limit. [MOSS](../moss_sfx/README.md) uses this for its embedded tokenizer.

Use [checkpoints](../checkpoints/README.md) to resolve and verify a snapshot before you call `Weights::open`. The loader maps the files in the verified directory. A weight view keeps its mapping alive.

For safetensors containing packed U32 data, `Weights::open_packed` returns ordinary floating-point weights and a separate map of validated U32 views. The model supplies the packing rules. [ACE Music](../ace_music/src/lm.rs) reads the bytes of each affine 4-bit or 8-bit matrix this way. The ordinary loader still rejects U32.

## Runtime settings

With the Metal feature, `runtime::metal_memory()` reads physical memory,
the default device's recommended working set and unified memory flag,
free plus file-backed memory, and the current macOS pressure level.
`tensor::metal_name()` returns the device name. The recommended working
set applies to Metal resources. A model's total process footprint can
include other allocations. Keep per-model estimates and limits in the
model crate.

All model CLIs accept `--backend`. YuE2 and SheetSage2 also accept `--attention`. Both options default to `auto`.

| Option | Behavior |
| --- | --- |
| `--backend auto` | Use Metal when available. Use Accelerate for CPU operations. |
| `--backend cpu` | Run on the CPU even when Metal is available. |
| `--backend metal` | Require a usable Metal device. Individual operations can still use Accelerate. |
| `--attention auto` | Let the model select its attention implementation. |
| `--attention cpu` | Run attention on the CPU. Other operations can use Metal. |
| `--attention tiled` | Select tiled Metal attention for eligible operations. |

[Qwen Image](../qwen_image/README.md) is Metal-only. It checks MPS support and creates a private command queue on Apple silicon before loading the pipeline. Its `--attention full|merge` controls target query merging independently of the shared attention settings. For full target queries, `--sdpa mpsgraph|metal` selects the implementation for the session. Its Diffusers components use `Weights::open_files` through `Snapshot::open_component`.

On macOS, [MiniMax H3](../minimax_h3/README.md) also requires Metal. Its private device queue, BF16 kernels, H3Q8 projection storage and media bridge live in the model crate. It uses shared JSON and ICU for tokenizer input and `tensor::gemm_cpu` for Accelerate projections. It checks its own Metal feature, device, MPS support and queue before requesting any checkpoints.

An explicit Metal request needs the `metal` feature and a compatible device. Tiled Metal attention conflicts with `--backend cpu`.

For a new model, inherit `native.workspace = true` under `[dependencies]`. Forward the project's `metal` feature to `native/metal`. Pass the project's feature setting to `ComputeConfig::resolve` before loading weights. Cargo can enable Metal on the shared crate through another workspace member.

```rust
use native::{Result, runtime::ComputeConfig};

fn compute_for_model(requested: ComputeConfig) -> Result<ComputeConfig> {
    requested.resolve(cfg!(feature = "metal"))
}
```

Models that own a separate Metal queue and select a specific GPU can call
`ComputeConfig::resolve_features` to apply the same feature and backend rules.
Check MPS support and queue creation on the selected device. The shared
`metal_enabled()` query tests the system default GPU.

## Metal operations

[build.rs](build.rs) uses [metal_build.rs](metal_build.rs) to compile the Objective-C bridge with system Clang and embed [attention.metal](src/attention.metal). The CPU-only build skips these steps. Accelerate remains available in both builds.

The [bridge interface](src/metal.h) exposes the device queue, reusable buffers, matrix operations and tiled attention. Hold the shared lock from encoding through completion when using scratch buffers or cached matrix kernels. Use separate buffer slots for values that must remain live together.

Keep model-specific operations in the model crate. For example, [YuE2](../yue2/src/apple) builds its own transformer kernels and VAE graph. [SheetSage2](../sheetsage2/src/ops.rs) uses shared operations without linking MPSGraph. [Qwen3-TTS](../qwen3_tts/src/apple) keeps its device buffers, command batching, codebook operations and sampling kernels local. It uses the shared Accelerate projections and reads audio at the original sample rate before resampling.

[Parakeet](../parakeet/README.md) and [Nemotron](../nemotron/README.md) share WAV input, GGUF parsing, FP16 decoding, Accelerate projections and row normalization. Each model checks its own metadata, selects which tensors retain packed Q8 blocks and implements its encoder, decoder and Metal kernels. Resolve the GGUF with `Cache::resolve_gguf` before calling `Gguf::load`.

## Tests

```sh
cargo test --offline --locked -p native
cargo test --offline --locked -p native --no-default-features
```

Run the [hardware tests](../README.md#tests) on a compatible Mac to check Metal against the CPU reference and test Core Audio.

# Qwen Image 2.1 in Rust

Run the official base and Turbo Diffusers checkpoints locally on Apple silicon. Generate one or more RGBA PNGs from a prompt and up to ten ordered references. The CLI sends your prompt directly to Qwen3-VL.

## Build and run

Use Apple silicon, macOS 15 or later, Apple Command Line Tools and Rust 2024. The test machine has an M3 Max with 48 GiB unified memory. Run these commands from the [workspace root](../README.md). Start at 512 × 512. Omitting the size on a text-only job selects 2048 × 2048 and can take several minutes.

```sh
cargo build --release --offline --locked -p qwen_image
target/release/qwen_image --model turbo \
  --prompt "A red ceramic teapot on a wooden table, soft window light, photograph." \
  --size 512x512 --seed 42 --output outputs/teapot.png
```

### Checkpoints and runtime

The first generation downloads about 30 GiB per variant to `models/`. [checkpoints](../checkpoints/README.md) verifies the [pinned files](src/releases.rs) on every load. This can take several seconds even offline. Use `--local-files-only` to prevent downloads. Cargo's `--offline` controls Cargo alone.

| Model | Pinned Hub release | Schedule |
| --- | --- | --- |
| `turbo` (default) | [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/tree/fc13ba1986fcb905854dc8de2f52eee395f49b5b) | Eight saved sigmas, independent of `--steps` |
| `base` | [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1/tree/d26bb61231c349cf6b7896fa83353113880e1ba3) | 40 steps by default, adjustable with `--steps` |

`--model` also accepts the full Hub ID or the path to an existing official Diffusers export under the workspace `models/` folder. Preserve the component directories. A local export can omit `revision.txt` unless you specify `--revision`. The revision must match the release. Custom weights and additional shards are never loaded. The [model licenses](../THIRD_PARTY_NOTICES.md#qwen-image-21) are separate from the code license.

`--backend auto` and `--backend metal` require a compatible Metal GPU. The source pipeline uses BF16 buffers and MPSGraph throughout. CPU inference is unavailable. A build with `--no-default-features` supports help, request parsing and the checkpoint API. The CLI rejects unsupported backends before downloading data.

### Base generation

```sh
target/release/qwen_image --model base \
  --prompt "A panoramic mountain landscape at sunrise" \
  --size 512x288 --seed 42 --output outputs/mountains.png
```

### Editing

Each `--image` supplies both vision context and VAE latents. Both models support the same options. References may be PNG, JPEG or another format supported by ImageIO. Use PNG for alpha. The vision encoder sees each image over white, and the VAE sees RGBA.

```sh
target/release/qwen_image --model turbo \
  --image outputs/teapot.png --resolution 512 \
  --prompt "Change the red ceramic teapot to bright blue. Keep everything else unchanged." \
  --output outputs/blue.png

target/release/qwen_image --model turbo \
  --image outputs/teapot.png --image outputs/blue.png --resolution 384 --size 640x384 \
  --prompt "A photograph of two ceramic teapots side by side on the table. The red teapot from image 1 on the left and the blue teapot from image 2 on the right." \
  --output outputs/pair.png
```

Use the same prompt conventions as the [official examples](https://github.com/QwenLM/Qwen-Image-2.1), including explicitly asking for transparency when desired. The model determines the alpha values.

### Variations and batch size

To generate four variations of the same prompt in batches of two, run

```sh
target/release/qwen_image --model turbo \
  --prompt "A red ceramic teapot on a wooden table." \
  --size 512x512 --seed 42 --variations 4 --batch-size 2 \
  --output outputs/teapot.png
```

The first batch writes `teapot_1.png` and `teapot_2.png` with seeds 42 and 43. The second writes `teapot_3.png` and `teapot_4.png` with seeds 44 and 45. The original `teapot.png` stays untouched. Add `--image` to make variations of an edit. Both base and Turbo support these options.

| Option | Default | Behavior |
| --- | --- | --- |
| `--variations N` | 1 | Generate N images. A single output keeps the exact requested filename. Multiple outputs add a one-based suffix before the extension. |
| `--batch-size N` | 1 | Denoise up to N variations together. A smaller last batch uses only the remaining seeds. |
| `--seed N` | 42 | Use consecutive seeds starting at N. The final seed must fit in a `u32`. |

Both counts must be positive. The model encodes the prompt and references and builds the diffusion prefix once per request, even with batch size 1. Each variation has independent noise and prediction history. Larger batches combine the diffusion projections and feed-forward layers. Attention stays separate per image, and the VAE decodes one image at a time.

Start with batch size 1 for lower memory use. Larger batches use more memory and may improve throughput depending on the GPU and image size. The largest diffusion projection supports at most 87,381 target tokens per batch. Each 2048 × 2048 image uses 16,384 tokens, so the tensor limit permits five at once. Available memory can impose a lower limit.

Changing the batch size can change pixels because the GPU may round matrix products differently. For reproducible individual images, use batch size 1 and rerun the desired seed with the same settings. To reproduce a batched run, keep the same batch size and variation count. `--repeat` is a benchmark option. It repeats the whole request with the same seeds and overwrites the same files.

### Persistent sessions

Use `--session` to run different requests on one checkpoint. Select `--weights` and `--sdpa` when opening the session. Each JSON request can choose its own `cache` and `attention`. The process reads one JSON object per line on stdin and processes them in order. A later edit can use an earlier output. Close stdin to end the session.

```sh
target/release/qwen_image --model turbo --session <<'EOF'
{"prompt":"A red ceramic teapot on a wooden table.","size":"512x512","seed":42,"output":"outputs/red.png"}
{"prompt":"Change the teapot to blue.","images":["outputs/red.png"],"resolution":512,"output":"outputs/blue.png"}
{"prompt":"Put the two teapots side by side.","images":["outputs/red.png","outputs/blue.png"],"size":"640x384","resolution":384,"seed":123,"output":"outputs/pair.png"}
EOF
```

Every request needs `prompt` and `output` strings. Optional fields are an ordered `images` array of paths, a `ratio` or `size` string, and numeric `seed`, `resolution`, `steps`, `variations` and `batch_size`. Job defaults apply independently on each line. The one-shot CLI defaults to `outputs/qwen_image.png`. Parent output folders are created as needed. Start a new session to switch between base and Turbo.

For shared conditioning, send all variations on one line. This request runs a pair followed by a single image.

```json
{"prompt":"A mountain lake at sunrise","size":"512x512","seed":42,"variations":3,"batch_size":2,"output":"outputs/lake.png"}
```

Each nonblank line produces one flushed stdout response such as `{"line":1,"ok":true,"seconds":16.812}`. Line numbers start at 1. Timing includes image I/O. Diagnostics and progress go to stderr. Invalid JSON, invalid options, oversized prefixes and image I/O errors produce `"ok":false` and leave the session available for the next job. GPU errors can terminate the process.

Session mode keeps the tokenizer, model weights and a bounded cache of compiled graphs. Each new request rebuilds the conditioning, even when the prompt matches the previous line. One response covers all variations in a request. If saving fails, earlier files remain on disk. Session mode uses more memory than a single invocation, which releases the text encoder before denoising.

### Rust API

`generate_once` consumes the session and can free the text encoder early. For consecutive requests, use `Session::generate(&mut self, &Request)`. Only one session can own the GPU queue per process.

```rust
use qwen_image::{LoadOptions, Request, Result, Sdpa, Session};

fn main() -> Result<()> {
    let session = Session::open(&LoadOptions {
        local_files_only: true,
        sdpa: Sdpa::MpsGraph, // Use Sdpa::Metal for the custom kernel.
        ..Default::default()
    })?;
    let request = Request {
        prompt: "A red ceramic teapot on a wooden table".into(),
        size: Some((512, 512)),
        seed: 42,
        variations: 4,
        batch_size: 2,
        output: "outputs/teapot.png".into(),
        ..Default::default()
    };
    session.generate_once(&request)?;
    for i in 0..request.variations {
        println!("{}", request.variation_output(i).display());
    }
    Ok(())
}
```

### Optional speed and memory settings

Both the original base and Turbo checkpoints work with all settings. The defaults are `--weights bf16 --cache off --attention full --sdpa mpsgraph`. All options leave the checkpoint files unchanged.

| Option | Effect |
|---|---|
| `--cache light` | Reuse one of eight Turbo predictions or seven of 40 base predictions. |
| `--cache balanced` | Reuse two of eight Turbo predictions or 14 of 40 base predictions. |
| `--cache taylor` | Use SigmaTaylorSeer for a fast preview. Evaluate the denoiser four times on Turbo or 22 times on a 40-step base job. |
| `--attention merge` | Reduce target attention queries by 25% per layer. This is an independent approximation intended for large images. |
| `--sdpa mpsgraph` | Use Apple's MPSGraph implementation of scaled dot-product attention for full target queries. |
| `--sdpa metal` | Use the custom tiled Metal kernel for full target queries. Floating-point rounding can change pixels even with the same seed. |
| `--weights q8` | Store the large diffusion projections as 8-bit codes with BF16 endpoints for each group of 32 weights. |
| `--weights q4` | Use 4-bit codes with the same group size. This saves more memory and can change fine details and composition. |

Try Taylor for speed or balanced for a more conservative Turbo preview. Use Q8 when memory is tight. On the test Mac, expanding compressed weights to BF16 for each matrix multiplication added time. The options are independent and can be combined.

```sh
target/release/qwen_image --model base --cache taylor \
  --size 512x512 --prompt "A red ceramic teapot on a wooden table" --output outputs/preview.png

target/release/qwen_image --model turbo --weights q8 --session <<'EOF'
{"prompt":"Change the teapot to blue.","images":["outputs/preview.png"],"resolution":512,"cache":"light","output":"outputs/blue.png"}
EOF
```

Both SDPA implementations run on the GPU. The selection applies only to `--attention full` during denoising. With `--attention merge`, the reduced queries always use MPSGraph. Prefix attention, the encoder and the VAE are unchanged. To compare the custom kernel with the default, add `--sdpa metal` to the first generation example.

In a session, each line accepts `cache` and `attention` strings with the same defaults as the CLI. This job requests a 2K Taylor preview.

```json
{"prompt":"A red fishing boat on an alpine lake at dawn","ratio":"16:9","cache":"taylor","attention":"full","output":"outputs/lake-preview.png"}
```

All cache modes perform every Euler update and reset their history on each job and repetition. Schedules shorter than eight steps always compute every prediction.

* Light and balanced reuse the preceding velocity on selected steps. The first two steps and the final quarter use fresh predictions.
* Taylor follows the [SigmaTaylorSeer method](https://github.com/LiuTianjie/mlx-het-turbo/blob/main/src/mlx_het_turbo/optimizations/taylorseer.py) and the [Turbo schedule](https://github.com/LiuTianjie/mlx-het-turbo/blob/main/src/mlx_het_turbo/adapters/qwen21_turbo.py). It evaluates steps 1, 3, 6 and 8, repeats the first velocity on step 2, and extrapolates the rest using the slope between the two latest full predictions in sigma space. Base uses a separate schedule that estimates alternate steps starting at step 3 and keeps the final two steps exact. Turbo compositions can change substantially at the same seed.
* Merged attention finds the closest pair of rotated queries in each 2 × 2 latent tile independently for each head. It averages the pair and shares one attention result between them. All keys, values and reference tokens remain available. The prefix cache is unaffected. This setting is experimental. It changed composition and showed no end-to-end speedup in the [2K comparison](benches/README.md#sigmataylorseer-and-merged-attention-at-2k).

See [quality benchmarks and the offline comparison viewer](benches/README.md#quality-comparison) for timing, memory, and image comparison instructions.

## Dimensions and memory

Without an explicit size, generation defaults to 2048 × 2048. Edits use the last reference's aspect ratio. Each reference is resized independently to approximately `--resolution` squared pixels, preserving its aspect ratio and rounding each dimension to a multiple of 32. This defaults to 1024, matching the Diffusers reference preprocessing. It also controls automatic edit output size. Use `--size WIDTHxHEIGHT` for explicit multiples of 32 or `--ratio` for an official preset.

| Ratio | Width × height |
|---|---|
| 1:1 | 2048 × 2048 |
| 4:3 | 2400 × 1792 |
| 3:4 | 1792 × 2400 |
| 3:2 | 2528 × 1696 |
| 2:3 | 1696 × 2528 |
| 16:9 | 2752 × 1536 |
| 9:16 | 1536 × 2752 |

The diffusion prefix can contain at most 87,381 tokens, including text and reference latents. The pipeline checks the actual resized grids and tokenized prompt before running the encoder. Six square references at `--resolution 2048` exceed this limit. Lower `--resolution`, use fewer images or shorten the prompt. Changing the target size alone does not shrink the prefix.

Available memory can impose a lower limit. The 32-layer prefix cache uses 512 KiB per text or reference latent token. A 1024 × 1024 reference contributes 4096 latent tokens, about 2 GiB of cache. Attention cost also increases with the number of tokens. Start with the small example to check the installation.

## Implementation and validation

* `weights.rs` reads sharded safetensors on demand. The base VAE's F32 weights are rounded to BF16 on load. The token embedding table is accessed by row and the language-model output head is unused.
* `tokenizer.rs` uses the checkpoint's byte-level BPE vocabulary, merge order, Unicode normalization and split pattern. `encoder.rs` implements the vision tower, DeepStack features, interleaved M-RoPE and pre-final-norm decoder states.
* `dit.rs` interleaves reference latents with text, applies the block-causal attention limits, and computes the time-zero prefix once. Subsequent passes use the cached keys and values and, by default, full target attention.
* `packed.rs` transposes BF16 diffusion weights once as each block loads. It combines the three attention projections and the gate and up projections, reducing seven large matrix multiplications to four per block. A Metal kernel normalizes and rotates Q and K and writes target K and V directly after the cached prefix.
* `attention.metal` streams 8-query by 16-key tiles. At 8192 prefix tokens or more, the denoiser first packs K and V into SIMD matrix order. Short prefixes avoid the packing cost. The same tiling is used for full target attention with `--sdpa metal`.
* `sampling.rs` implements the CPU MT19937 and Box-Muller noise order and Euler schedule. `vae.rs` implements the single-frame RGBA encoder and decoder.
* `gpu.rs`, `kernels.metal` and `apple.m` provide BF16 tensor storage, graph caching, matrix multiplication, convolution, attention, normalization and image I/O.

The Rust port comes from `qwen_image_2_1_rs` revision `3e2b36aedf0ccdb24559b6e2abe80a3b5c227424`. It uses the shared native safetensors, JSON, ICU, BF16 rounding and build support. The implementation targets the official model dimensions, one prompt per batch and the default guidance scale of 1. It does not implement prompt rewriting, negative-prompt guidance or LoRA loading. ImageIO resampling, mixed-precision kernels and floating-point rounding can change pixels relative to Diffusers even for identical seeds.

```sh
cargo test --offline --locked -p qwen_image --all-targets
cargo test --offline --locked -p qwen_image --no-default-features --all-targets
cargo clippy --offline --locked -p qwen_image --all-targets --no-deps -- -D warnings

# Small GPU tests without model files
cargo test --release --offline --locked -p qwen_image --lib -- --ignored --test-threads=1 \
  --skip benchmark --skip full_resolution --skip model_schedules --skip matches_processor \
  --skip all_shards --skip session::tests

# Small generation and edit tests, each using an already cached model
cargo test --release --offline --locked -p qwen_image turbo_session_recovers_and_resets -- --ignored
cargo test --release --offline --locked -p qwen_image base_single_shot -- --ignored
```

To benchmark, add `--repeat 2` to the first example. Each iteration recomputes the prompt, prefix, all denoising steps and decoder. The first includes lazy weight reads and graph compilation. The per-run timer waits for GPU completion and excludes PNG writing. The total timer includes checkpoint verification, initialization and output. The [benchmark scripts](benches/README.md) include long 2K runs. Run those explicitly when needed. A normal single run releases the text encoder before denoising. Repeat mode holds both sets of weights, increasing memory demand. Set `MEM=1` to report Metal allocations at phase boundaries.

See [NOTICE](NOTICE) for the upstream implementation credits. Model files are separate and subject to their respective model licenses.

See the [migration measurements](../BASELINE.md#qwen-image-21-migration) and the [standalone benchmark history](benches/README.md).

## Historical standalone comparison

For the 512 × 512 example, use the unmodified local Diffusers pipeline with BF16 on MPS, prefix KV caching enabled, an empty pipeline cache at startup and a CPU generator seeded to 42 for each call. Time model construction and transfer separately, then time two complete calls on the same pipeline. Synchronize MPS before stopping each timer. The Python reference needs the full upstream processor and model metadata in addition to the files required by Rust.

The Apple framework on the test host sometimes prints `Failed to import MPS module` during graph compilation. The GPU tests and complete generations succeeded with this diagnostic. A Metal execution failure stops the CLI before saving the image.

This earlier comparison measured the original Rust implementation at `cbf580e` on the 48 GB M3 Max with the Turbo checkpoint, the teapot prompt above, seed 42, and eight steps. The Rust release binary used `--repeat 3`. The comparison used Diffusers 0477ce95, PyTorch 2.15.0 and Transformers 5.27.1. Times exclude saving the PNG.

| Implementation | First measured call | Warm calls |
|---|---:|---:|
| Rust | 15.89 s including lazy weight reads | 10.54 s, 10.65 s |
| Diffusers on MPS | 15.79 s after 21.15 s of model loading | 11.41 s |

The warm times compare complete inference with previously loaded weights. Startup boundaries differ because Rust opens headers and builds its tokenizer before the timer and loads tensors during inference. These measurements cover one 512 × 512 text-to-image workload. Larger sizes and reference editing have different compute and memory costs.

# Rust inference benchmarks

The timings below are historical measurements from the standalone project. Its comparison used release binaries from commit `cbf580e` and the working tree, built offline on the same 48 GB M3 Max. Both use the same local checkpoint files, default attention settings, CPU noise generator and eight Turbo steps. The scripts run the jobs serially. File system caches, graph compilation and thermal conditions can affect these timings, especially for the first invocation. No caches were flushed.

## Results

| Turbo workload | Original | Updated | Change in elapsed time |
|---|---:|---:|---:|
| 512 × 512, first inference in a three-run process | 19.860 s | 16.711 s | −15.9% |
| 512 × 512, mean of the next two inferences | 10.652 s | 10.195 s | −4.3% |
| 512 × 512, all three including startup and PNG writes | 41.92 s | 37.75 s | −9.9% |
| 512 × 512, one reference, fresh process | 16.87 s | 17.17 s | +1.8% |
| 512 × 512, two 1024 × 1024 references, fresh process | 36.96 s | 34.57 s | −6.5% |
| 2752 × 1536, fresh process | 303.08 s | 328.27 s | +8.3% |
| Three mixed jobs, separate processes | 50.04 s | 48.11 s | −3.9% |
| Three mixed jobs, original processes vs updated session | 50.04 s | 42.03 s | −16.0% |

The warm calls took 10.664 and 10.639 seconds originally, then 9.892 and 10.497 seconds after the change. These are individual runs on a shared machine. The original 2K steps ranged from 33.95 to 38.81 seconds and the updated steps from 33.93 to 42.65 seconds. This comparison did not establish an end-to-end 2K speedup.

The session spent 16.451 s on generation, 12.522 s on the single-reference edit and 12.272 s on the two-reference edit, including image I/O. Reusing the loaded model saved 6.08 s (12.6%) versus the same updated binary launched separately for each job. Mixed workload totals include process startup and teardown.

The square, edit, wide, long and mixed workload PNGs matched byte for byte across builds and execution modes. A separate four-step base-model smoke test at 384 × 256 also matched. These comparisons cover the default path on the test host. They do not guarantee identical output for all devices, prompts or configurations.

### Isolated GPU measurements

| Operation | Original | Updated | Change in elapsed time |
|---|---:|---:|---:|
| Diffusion block, 1,024 queries | 43.97 ms | 39.42 ms | −10.3% |
| Diffusion block, 16,512 queries | 1,318.86 ms | 1,234.62 ms | −6.4% |
| Masked attention, 16,512 queries | 1,182.42 ms | 880.16 ms | −25.6% |

The block benchmark alternates execution order across six pairs, using the same Turbo block weights, synthetic inputs and 24 cached tokens. Medians exclude loading and packing. All BF16 output values matched in both shapes. Single-block timings do not capture the power, memory or loading costs of a complete generation.

For dense attention the MPSGraph median was 600.67 ms and the custom Metal median was 888.18 ms. The default keeps MPSGraph for dense queries. Use `--attention full --sdpa metal` with the workspace CLI to exercise the alternate path. Its floating-point reduction order can affect the output.

## Reproduction

Run from the workspace root. Use a sibling checkout of `qwen_image_2_1_rs` at `3e2b36a` and a verified workspace Turbo snapshot. The following compares the migration with that revision. The historical numbers above used the earlier `cbf580e` baseline. A process launched from this workspace also spends time verifying checkpoint hashes.

```sh
d=outputs/qwen_image/compare
mkdir -p "$d/before" "$d/after"
cargo build --manifest-path ../qwen_image_2_1_rs/Cargo.toml --target-dir "$d/original" --release --offline --locked
cp "$d/original/release/qwen_image_2_1_rs" "$d/before/cli"
cargo build --release --offline --locked -p qwen_image
cp target/release/qwen_image "$d/after/cli"
qwen_image/benches/compare.sh "$d/before" "$d/before/cli" square edit
REFERENCE="$d/before/square.png" qwen_image/benches/compare.sh "$d/after" "$d/after/cli" square edit
for job in square edit; do
    cmp "$d/before/$job.png" "$d/after/$job.png"
done
```

Append `wide long` after `square edit` in both calls to include the slow high-resolution cases.

The square job runs three complete inferences in one process. The edit always reads the same baseline image. The wide job uses the 16:9 preset. The long job uses two 1024 × 1024 references, which activate the tiled attention path. The CLI's `Run` timer excludes initialization and PNG encoding. Process time from `/usr/bin/time -p` includes both.

To compare different jobs in a single session, run the same prompt, single-reference edit and two-reference edit in each configuration. The last job changes both seed and dimensions. The script reads the original images from `outputs/qwen_image/compare/before` in all three cases.

```sh
d=outputs/qwen_image/compare
/usr/bin/time -p qwen_image/benches/session.sh "$d/before/cli" separate "$d/before/separate"
/usr/bin/time -p qwen_image/benches/session.sh "$d/after/cli" session "$d/after/session"
/usr/bin/time -p qwen_image/benches/session.sh "$d/after/cli" separate "$d/after/separate"
for job in a b c; do
    cmp "$d/before/separate/$job.png" "$d/after/session/$job.png"
    cmp "$d/after/separate/$job.png" "$d/after/session/$job.png"
done
```

The first test below benchmarks a complete diffusion block. It now adds merged attention and rotates all three variants through six execution orders. The second isolates attention, runs one warm-up and reports the median of three synchronized calls including KV tiling. It uses 16,512 queries, 16,536 keys, 32 heads of width 128 and a full-length limit on every masked row. Real block-causal prefixes have different limits and can skip work.

```sh
cargo test --release --offline --locked -p qwen_image benchmark_dit_block -- --ignored --nocapture
cargo test --release --offline --locked -p qwen_image benchmark_attention_2k -- --ignored --nocapture
```

## Quality comparison

Run from the repository root with both original checkpoints installed. The optional wide benchmark runs the same 2752 × 1536 scene with different prediction and attention settings. The report generator uses the same ImageIO bridge as the CLI and the macOS base64 tool to embed the PNGs. It requires no third-party packages.

```sh
cargo build --release --offline --locked -p qwen_image
qwen_image/benches/quality.sh
# Optional native 2K comparison
qwen_image/benches/quality.sh wide
cargo run --release --offline --locked -p qwen_image --example quality
open outputs/qwen_image/quality/index.html
```

The offline page offers side-by-side viewing, linked zoom, a draggable divider and the individual PNGs. `outputs/qwen_image/quality/results.csv` contains the metrics. The inputs, session responses and timing logs are saved next to each image. To add only the new modes after creating the BF16 references, run `qwen_image/benches/quality.sh taylor` and `qwen_image/benches/quality.sh wide taylor merge taylor-merge`, then regenerate the report. Each rerun replaces that mode's outputs. All edit runs use the original BF16 red teapot as input.

### Warm session results

One measured job per cell on the 48 GB M3 Max, in seconds, including PNG I/O. Each mode and checkpoint used a fresh process with an unmeasured warm-up before the red teapot. The warm-up used eight Turbo steps or two base steps. The measured jobs used the original schedules of eight and 40 steps respectively. The lake and edit also include any graph compilation for their new shapes. Each column keeps prompt, seed and dimensions fixed across modes.

| Mode | Turbo teapot 512 × 512 | Turbo lake 640 × 384 | Turbo edit 512 × 512 | Base teapot 512 × 512 | Teapot Metal allocation |
|---|---:|---:|---:|---:|---:|
| BF16 | 10.03 | 9.69 | 12.52 | 48.58 | 28.74 GB |
| Light cache | 8.88 | 8.40 | 11.28 | 39.24 | 28.74 GB |
| Balanced cache | 7.65 | 7.34 | 9.98 | 30.97 | 28.74 GB |
| SigmaTaylorSeer | 5.27 | 5.13 | 7.63 | 27.71 | 28.74 GB |
| Q8 | 10.65 | 10.02 | 13.01 | 51.99 | 22.63 GB |
| Q4 | 10.87 | 10.55 | 13.52 | 52.12 | 19.14 GB |

Metal allocation was sampled after preparing the prefix of the warm teapot job, before denoising. It includes the resident text encoder and excludes subsequent working buffers. This figure cannot determine the minimum RAM required to run a model. The quantized modes expand each matrix before its multiplication, which adds work. Only diffusion block projection weights are compressed. The source checkpoint, text encoder and VAE stay unchanged.

### Image similarity

| Mode | Turbo teapot | Turbo lake | Turbo edit | Base teapot |
|---|---:|---:|---:|---:|
| Light cache | 0.956 | 0.905 | 0.999 | 0.982 |
| Balanced cache | 0.939 | 0.888 | 0.999 | 0.973 |
| SigmaTaylorSeer | 0.856 | 0.755 | 0.996 | 0.993 |
| Q8 | 0.984 | 0.971 | 0.999 | 0.998 |
| Q4 | 0.918 | 0.894 | 0.996 | 0.955 |

The table reports mean luma SSIM against each checkpoint's BF16 output. The comparison uses non-overlapping 8 × 8 windows with uniform weights, population covariance, standard 8-bit stabilizers and premultiplied sRGB. The CSV also reports mean absolute RGB and alpha changes in 8-bit units. A lower similarity score may reflect a shifted object or different lighting, even when both pictures look convincing. Scores are not percentages of quality retained.

Taylor evaluated four of eight Turbo velocities and 22 of 40 base velocities. On the base teapot it preserved the framing and most reflections. On Turbo it narrowed the teapot and moved the jetty to the opposite side of the lake. The single-reference edit kept the blue teapot in place. These runs used the original BF16 weights and full attention. The Taylor results were measured in a later session with the same jobs as the earlier baselines.

The balanced cache changed details in the distant jetty and the teapot spout. The colour edit stayed close in every mode. Q8 kept the jetty posts and was the closest compressed mode in these examples. For preview speed, try the balanced cache. For memory pressure, try Q8 first. Keep the defaults for exact reproduction. The measurements cover a small set of prompts and can vary with system load.

### Native 2K result

The Turbo lake at 2752 × 1536, seed 42, took **244.27 s** with balanced caching versus **305.80 s** for BF16 with caching off. That saved 61.53 s (20.1%) including process startup and PNG writing. The reference is the earlier standalone rerun of the release binary at `54a9abc`, using the same prompt, checkpoint, dimensions and seed. These were separate runs, so load and thermal variation affect the result. The cached run performed six denoiser evaluations and eight Euler updates.

Luma SSIM was 0.954 and mean absolute RGB change was 4.52 on a 0–255 scale. The overall landscape stayed similar, but the shape and fittings of the boat changed and two timbers extended past the end of the jetty. Zoom in on the boat to judge the trade-off.

### SigmaTaylorSeer and merged attention at 2K

All runs use the same BF16 Turbo lake job as above. Times include loading, eight Euler updates and PNG writing. The BF16 and balanced rows are the earlier runs. Each new mode ran once in a separate process on the same 48 GB M3 Max. Sustained GPU load and run order can affect these times.

| Mode | Denoiser calls | Seconds | Luma SSIM vs BF16 | RGB MAE |
|---|---:|---:|---:|---:|
| Full | 8 | 305.80 | 1.000 | 0.00 |
| Balanced | 6 | 244.27 | 0.954 | 4.52 |
| Taylor | 4 | 151.36 | 0.856 | 13.20 |
| Merged queries | 8 | 307.81 | 0.692 | 29.01 |
| Taylor + merged queries | 4 | 157.69 | 0.695 | 26.01 |

Taylor halved elapsed time in this comparison. The full reference shows one boat. Taylor added a second red boat between the jetty and the original boat. With all eight predictions, merging moved the boat right up to the jetty and changed its orientation. Its 2.01 second difference from the earlier full run is within the variation seen across runs. Combining Taylor and merged queries produced one boat, a different mountain skyline and a wider jetty. This particular combination took 6.33 seconds longer than Taylor alone. Use full attention with Taylor for previews and keep the defaults when the exact composition matters.

The isolated tests below help separate the cost of attention from the rest of the pipeline. They use the same 24-token prefix length and synthetic inputs as the block benchmarks above. The merged path includes the Metal work to select the closest pair per tile and head, compute the mean query and expand the attention output.

| Operation | Full attention | Merged queries | Time change |
|---|---:|---:|---:|
| Target attention, 16,512 queries | 665.82 ms | 505.07 ms | −24.1% |
| Complete packed block, 16,512 queries | 1,350.69 ms | 1,260.74 ms | −6.7% |
| Complete packed block, 1,024 queries | 42.85 ms | 44.52 ms | +3.9% |

The isolated attention test reports a median of three calls per path after warm-up. The complete block benchmark runs all six permutations of the original, packed and merged paths and reports medians. The result illustrates how much of a block is spent outside attention. End-to-end savings vary with the workload.

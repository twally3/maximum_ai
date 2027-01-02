# MiniMax H3

Generate video at 24 fps with stereo sound at 32 kHz. H3 accepts text
(T2VA), first or last frames (FL2VA), or ordered image, video and audio
references (Ref2VA). The default Apple silicon build uses macOS 15+,
Metal 3.2, MPSGraph and Accelerate and writes H.264/AAC MP4. Linux and
WSL2 can opt into CUDA. Run these commands from the workspace root.

## CUDA on Linux and WSL2

Use a GPU with compute capability 8.0 or later and CUDA memory pool
support. Install the NVIDIA driver and the CUDA Toolkit with `nvcc`,
cuBLAS, nvJPEG and a compatible host C++ compiler. The tested setup used
CUDA 12.8 on an RTX 4090. Put `nvcc` on PATH or set `CUDA_HOME` to the
toolkit root. Make its `lib64` directory available to the dynamic loader.
Checkpoint verification uses `/usr/bin/sha256sum` and downloading uses
`/usr/bin/curl`. There are no new Cargo dependencies.

Build just H3. The other models still require macOS. The default CUDA
target is `sm_80` with PTX for newer devices. Set `H3_CUDA_ARCH=sm_89` at
build time to target the RTX 4090 specifically. The CUDA feature has no
effect on the macOS build.

```sh
cargo build --release --offline --locked -p minimax_h3 --no-default-features --features cuda
target/release/minimax_h3 t2va --backend cuda --dry-run --adapter turbo-4 \
  --prompt 'Morning mist lifts from the lake as birds begin to sing.'
```

The dry run checks free VRAM, local references and the tokenizer if cached.
For generation, omit `--dry-run`. Both `auto` and `cuda` select the NVIDIA
device. Use `CUDA_VISIBLE_DEVICES` to select a specific GPU. As on macOS,
the first generation can download many GiB of [checkpoints](#checkpoints).
For example, with the full base and Turbo 4 cache already present, run

```sh
target/release/minimax_h3 t2va --backend cuda --local-files-only --adapter turbo-4 \
  --prompt 'Morning mist lifts from the lake as birds begin to sing.' \
  --output outputs/lake.avi
```

For several variations of the same text prompt, add one `--also-seed`
per additional output. For example, `--seed 42 --also-seed 43 --also-seed 44`
with `--output outputs/lake.avi` writes `lake.avi`, `lake-seed-43.avi` and
`lake-seed-44.avi` in that directory. Each seed must be distinct. H3 checks
all destination paths before starting. This option is specific to CUDA
`t2va`.

One invocation verifies the files once and keeps the prompt, adapter,
modulation tables and cached projections for all seeds. Each seed has
independent noise and residual state. H3 retains each result's video and
audio latents in RAM until all seeds finish denoising, then releases the
transformer and decodes one output at a time. At 864 × 480 and 124 frames,
allow about 5.6 MiB of additional RAM per latent pair and 197 MiB of disk
space per AVI. The cache ends when the process exits.

All three modes share the sampler, Turbo 4/8 and PDD adapters, seeds,
residual cache, Q8 format and checkpoint verification. Linux has a few
platform-specific differences.

- Use JPEG or uncompressed 24/32-bit BMP for stills, uncompressed 24 fps
  DIB AVI with video first and optional PCM audio second for video, and
  mono or stereo PCM16/float32 WAV for audio. WAV and AVI audio can use
  standard or extensible headers and sample rates from 8 to 384 kHz.
  H3 reads the requested duration plus filter support, duplicates mono,
  and resamples to 32 kHz with the shared polyphase filter. Still files
  and individual decoded source images or AVI frames are limited to
  256 MiB each.
- Linux writes uncompressed BGRA and stereo PCM16 to
  `outputs/minimax_h3.avi` by default. Allow approximately
  `width × height × frames × 4` bytes for the file. Each completed AVI
  is published from a temporary sibling using a hard link. Choose a
  filesystem that supports hard links. Existing files and earlier
  successful seeds are preserved if a later export fails.
- Supply NFC-normalized text. Linux uses the pinned Qwen splitting rules
  with Rust Unicode predicates. Uncommon combining marks and some letter
  categories may tokenize differently from macOS ICU.
- BF16 matrix products use cuBLAS with FP32 accumulation. Attention keeps
  64 queries per block and streams 32 keys at a time through Tensor Cores.
  The sequence length does not require a quadratic score buffer. Fused
  normalization kernels retain the intermediate BF16 rounding step.
  Dense 128-wide heads mask the last partial key tile separately and skip
  rescaling when every row in a warp retains its softmax maximum.
- For rank-64 and rank-128 adapters, a Tensor Core kernel combines the
  LoRA up projection and addition on eligible tiles. It accumulates in
  FP32 and rounds the update to BF16 before scaling. Other shapes use
  separate cuBLAS and addition operations. The feed-forward up projection
  can apply SwiGLU in the same kernel, rounding both halves to BF16 before
  the activation. In the joint blocks, a single warp can apply the adapter,
  normalize and rotate each 128-wide query or key head. The attention
  output and feed-forward down projections can apply the adapter and
  gated residual together. These kernels preserve the separate operations'
  BF16 rounding and reduction order. The feed-forward layers read
  tiles of up to 8,192 rows in place and write each residual directly to
  its output rows.
- A separate CUDA stream uploads new tensors through two pinned host
  buffers. Events let computation overlap transfers while protecting the
  buffers from reuse. Three CPU workers read ahead in 16 MiB chunks.
  Text and decoder reads use two chunks per worker. The transformer uses
  two to sixteen per worker (96 to 768 MiB total), depending on available
  RAM. Its readers start during adapter loading and continue into the
  first pass. Later passes read only missing projections for active layers.
- Checkpoint verification still runs before inference. The reader tries
  aligned direct reads and falls back to buffered reads on filesystems
  without direct I/O.
- On systems with enough free device and host memory, short text prompts
  can run on a separate CUDA stream while H3 builds the transformer
  modulation tables. Reference inputs and prompts over 2,048 tokens
  use sequential setup.
- The automatic budget estimates device memory from free VRAM, schedule
  length, adapters and residual caching. After setup, H3 caches as many
  packed transformer projections as fit the remaining budget. H3 keeps
  additional packed projections in host RAM for the duration of sampling,
  up to 12 GiB or half the estimated available memory above 4 GiB,
  whichever is smaller. Remaining matrices stream from the verified files.
  Packed matrices from RAM or disk share two reusable device buffers.
  A transfer can reuse a buffer once its previous matrix has expanded to
  BF16, even while the matrix multiplication is still running.
- For schedules with at least eight evaluations per seed, H3 can pin
  part of the host cache in one allocation for direct GPU transfers. It
  sizes this region to the expected overflow, up to the amount by which
  the host budget exceeds 6 GiB (at most 6 GiB pinned). Shorter schedules
  and failed pin requests use ordinary RAM with staged transfers. These
  budgets are estimates. Large inputs, other GPU users and host memory
  can still limit runs. The macOS pressure probes and split projections
  apply only to Metal.
- The decoder blends the overlapping spatial tiles and 22-frame windows
  on the GPU and reads back BGRA pixels. For windows requiring over 1 GiB
  of staging or when VRAM is limited, H3 assembles tiles on the CPU.

### CUDA checks

Run the portable and CUDA host tests offline without weights or a GPU.
The H3 build requires the toolkit. The direct I/O test requires a
temporary directory on a filesystem supporting `O_DIRECT`. Set `TMPDIR`
to choose one. The test fails if the reader falls back to buffered I/O.

```sh
cargo test --offline --locked --no-default-features -p native -p checkpoints
cargo test --offline --locked -p minimax_h3 --no-default-features --features cuda
cargo test --offline --locked -p minimax_h3 --no-default-features --features cuda --lib -- --ignored direct_io
```

Run the synthetic GPU tests, including a direct comparison of GPU and CPU
tile assembly. The final two commands prepare and test the same 9 GiB
subset described under [Short checks](#short-checks).

```sh
cargo test --offline --locked -p minimax_h3 --no-default-features --features cuda --lib -- \
  --ignored --test-threads=1 gpu:: quant:: low_rank_update residual_cache streamed_and_cached tiled_windows
target/release/minimax_h3 prepare-checks
cargo test --release --offline --locked -p minimax_h3 --no-default-features --features cuda -- \
  --include-ignored --test-threads=1 --nocapture \
  --skip released_adapters --skip condition_on_image --skip video:: --skip benchmark_cuda
```

The pinned first-block test passed the existing RMS tolerance on the
RTX 4090. These are warm release medians over five synchronized passes.
The [Metal baseline](../BASELINE.md#minimax-h3) used different hardware.
Neither column measures a full render or includes loading and packing.

| Tokens | CUDA 12.8, RTX 4090 | Metal, M3 Max |
| ---: | ---: | ---: |
| 128 | 2.45 ms | 13.33 ms |
| 1,024 | 6.92 ms | 70.79 ms |
| 6,144 | 38.95 ms | 453.91 ms |

CUDA and Metal conversions can produce different Q8 digests. Keep each
conversion with its verified receipt. The CUDA check also passed the
three adapter fixtures and recovered 440 Hz and 660 Hz magnitudes of
0.24786392 and 0.2457376.

To profile one full 480p denoising block (15,500 joint tokens) with the
first verified shard, run the following command. The per-operation profile
inserts synchronization points. The five-pass median times the whole block
without those extra waits.

```sh
H3_CUDA_PROFILE=1 cargo test --release --offline --locked -p minimax_h3 \
  --no-default-features --features cuda --lib -- --ignored --nocapture benchmark_block
```

Set `H3_CUDA_PROFILE=turbo-4` or `H3_CUDA_PROFILE=turbo-8` to include the
first block's 480p adapter factors. This requires the matching adapter
file in the local model cache. The test uses the verified first shard
and deterministic synthetic activations. Compare the printed SHA-256
digests on the same device to check the full BF16 output after changes.
The test excludes checkpoint loading, prompt encoding and host transfers
for weights that would exceed the cache in a full 50-block run.

On the RTX 4090, the medians over three invocations of five warm
15,500-token evaluations each were as follows. The two builds used the
same 480p adapters, FP32 accumulation and synthetic inputs.

| Block 0 | Separate rotary and residual kernels | Fused CUDA kernels and register-cached normalization |
| --- | ---: | ---: |
| Turbo 4 | 125.37 ms | 124.04 ms |
| Turbo 8 | 125.52 ms | 124.06 ms |

The full output digests matched in every run. Each block saved about
1.3–1.5 ms. First-pass loading and host transfers can have a much larger
effect on total render time.

To compare cuBLASLt algorithms for the 480p projection shapes on your GPU,
build the optional diagnostic with the same CUDA Toolkit. Adjust the
architecture for your GPU. No checkpoint files are needed.

```sh
mkdir -p outputs
nvcc -std=c++17 -O3 -arch=sm_89 minimax_h3/scripts/tune.cu \
  -lcublas -lcublasLt -o outputs/h3-tune
outputs/h3-tune >outputs/h3-gemm.csv
```

The diagnostic compares each available candidate against the default
cuBLAS operation using CUDA events and seven alternating measurements.
It counts changed BF16 output words across the entire synthetic matrix.
A best index of `-1` means the default won. The search does not override
inference settings. Different reduction orders can change the generated
clip even when an algorithm is faster on synthetic inputs.

With the full text-to-video weights already cached, time the audio and
video decoders in isolation using synthetic latents for a 124-frame clip.

```sh
cargo test --release --offline --locked -p minimax_h3 \
  --no-default-features --features cuda --lib -- \
  --ignored --test-threads=1 --nocapture benchmark_cuda
```

### CUDA 480p measurements

The cache scheduling trials below preceded the rotary and residual
fusions. Repeating both renders with those fusions gave the following
results. Each AVI matched the corresponding earlier file byte for byte.

| Preset | Warm median | Denoising | Generation excluding verification |
| --- | ---: | ---: | ---: |
| Turbo 4 | 6.32 s | 39.87 s | 66.33 s |
| Turbo 8 | 6.33 s | 51.18 s | 87.39 s |

Turbo 4 had a 13.90 s final step. Turbo 8 saved 0.63 s in denoising
while spending 3.14 s longer on setup. Neither single render demonstrated
a reduction in total generation time.

#### Cache scheduling trials

These single observations used the same 101-token prompt, seed 42,
864 × 480, 120 requested frames (124 delivered), stereo audio and no
approximate reuse. The machine ran WSL2 with 30 GiB guest memory,
an RTX 4090, CUDA 12.8 and a release build targeting `sm_89`. Each
render ran in a fresh process. Generation includes AVI export and
excludes checkpoint verification. Storage performance varies across runs.

| Preset | Generation | Setup | Denoising | Decode and export | Packed GPU / host |
| --- | ---: | ---: | ---: | ---: | ---: |
| Turbo 4 | 52.54 s | 13.28 s | 29.57 s | 9.69 s | 15.18 / 5.01 GiB |
| Turbo 8 | 84.66 s | 23.06 s | 51.81 s | 9.79 s | 15.10 / 5.09 GiB |

Setup includes prompt encoding, adapter loading, modulation tables, cache
allocation and cleanup. It is the elapsed time to decoder start less the
sum of the printed steps. The first pass loads packed projections. The
warm median includes all later passes. The previous build used sequential
setup, separate LoRA and SwiGLU kernels and individual device allocations
for streamed projections.

| Preset | First pass | Warm median | Previous warm median | Previous generation |
| --- | ---: | ---: | ---: | ---: |
| Turbo 4 | 10.44 s | 6.38 s | 6.50 s | 63.06 s |
| Turbo 8 | 7.02 s | 6.40 s | 6.72 s | 92.89 s |

Both AVIs matched their previous CUDA outputs byte for byte. Checkpoint
preparation and verification took another 208.81 s and 184.11 s. These
are individual runs. A separate Turbo 4 trial with the same staging
strategy took 67.45 s with two slow passes. The Turbo 8 measurement used
the single pinned allocation before adding the cutoff for shorter runs.

The cutoff reflects the cost of allocating pinned memory on this machine.
Pinning 4.93 GiB for Turbo 4 took about 16 s and raised generation time
to 71.36 s. Pinning 5.09 GiB for Turbo 8 took about 9 s, and its seven
warm passes all took 6.37–6.42 s. Costs can differ by host and driver.

Two Turbo 4 clips with seeds 42 and 43 took 96.14 s together in a separate
trial using the staged transfers. Both matched the results from rendering
the same seeds in reverse order. This run used one checkpoint verification
and shared the prompt, modulation and projection caches across both seeds.

## Short checks

Build and test without any downloads or GPU access.

```sh
cargo run --offline --locked -p minimax_h3 -- --help
cargo test --offline --locked -p minimax_h3
cargo test --offline --locked -p minimax_h3 --no-default-features
```

For a real checkpoint check **without rendering a clip**, run the commands
below on a compatible Mac. The first command transfers about 9 GiB on an
empty cache, one file at a time, and retains about 7.2 GiB. It prepares the
tokenizer, audio VAE, first base transformer shard and three adapters.
Add `--local-files-only` after `prepare-checks` to verify an existing cache.
The tests themselves always run offline.

```sh
cargo run --release --offline --locked -p minimax_h3 -- prepare-checks
cargo test --release --offline --locked -p minimax_h3 --lib -- \
  --include-ignored --test-threads=1 --nocapture \
  --skip released_adapters --skip condition_on_image --skip video::
cargo test --release --offline --locked -p minimax_h3 --test preflight -- --ignored
```

This exercises real block 0 inference, LoRA updates using Turbo 4 v0.1,
Turbo 8 v1.2 and PDD, PDD audio and video heads, tokenizer IDs and stereo
tone reconstruction. Synthetic tests cover Metal attention, quantization,
residual reuse, conditioning layouts and MP4 encoding and decoding.
See the [migration comparison](../BASELINE.md#minimax-h3) for reference results.

### Full component checks without a render

Once both transformer partitions, all eight adapters, the encoder and video
VAE are cached, run the four additional tests offline.

```sh
cargo test --release --offline --locked -p minimax_h3 --lib -- \
  --ignored --test-threads=1 --nocapture \
  encoder::condition_on_image video::tests:: adapter::tests::released_adapters
```

The encoder runs the vision tower and all 50 language layers used by H3.
The VAE tests compare paired and separate decoder tiles and round-trip 22
synthetic frames at 96×64. Each adapter attaches to its own transformer
partition. The tests verify that it changes the last block's query projection,
and exercise all audio and video output heads for both PDD variants. The
tests print SHA-256 digests for same-machine comparisons. They perform no
diffusion sampling or video export.

### Staged memory benchmark

Use a release build with the base transformer and the 768p Turbo 4 adapter
in the local cache. Run this test by itself from the workspace root.

```sh
H3_MEMORY_PROBE=1 cargo test --release --locked --offline -p minimax_h3 --lib -- \
  --exact dit::memory::staged --ignored --nocapture --test-threads=1
```

Each stage runs in a new process with synthetic inputs at 1344×768 and
real Turbo 4 weights. After transformer block 0 and the video output
projection, the test keeps the recycled buffers for the next input
projection. It records the peak after the tiled input calculation, then
repeats the calculation with the original full matrices in the same process.
It checks every projected video and audio input for exact BF16 agreement.
The first stage also compares both output heads on shorter inputs.

The [memory estimates](../BASELINE.md#h3-input-projection-memory) add the
resident weights and modulation tables of the other 49 blocks to each
measured process peak. The benchmark skips diffusion sampling, decoding
and export. The CLI limits still apply.

The test checks memory pressure, swap and disk space every 100 ms. It stops
if macOS reports elevated pressure, swap grows by 256 MiB, free disk space
falls below 50 GiB or the test exceeds five minutes. It also checks for
4 GiB of spare memory using free and file-backed pages, with an additional
allowance for upcoming allocations. File-backed pages may take time to reclaim.

### Check full transformer residency

Run the following command to preload the packed weights for all 50 blocks,
prepare the modulation tables and project the input at 1344×768 and 345
frames. This uses the cached Turbo 4 adapter and 42 synthetic text tokens.
It skips the text encoder, media decoders and export.

```sh
H3_MEMORY_PROBE=resident cargo test --release --locked --offline -p minimax_h3 --lib -- \
  --exact dit::memory::staged --ignored --nocapture --test-threads=1
```

The test requires another 15 GiB for working buffers plus the 4 GiB reserve
before running block 0. It checks the block output for finite values and
exits. A safety stop returns a nonzero status. See the
[measured headroom](../BASELINE.md#h3-full-transformer-residency).

Set `H3_MEMORY_PROBE=pass` in the same command to continue through the
remaining 49 blocks and both output heads if the checks pass. This mode
runs only the first of four denoising steps. The five-minute time limit
increases to 40 minutes total after the first block passes the checks.
All other safeguards remain active.

For a single-block test under live memory pressure, set
`H3_MEMORY_PROBE=live` in the same command. This mode logs the 15 GiB
workspace estimate and permits block 0 to start with less headroom.
It keeps the 4 GiB reserve, pressure, disk, swap growth and five-minute
limits. It polls every 10 ms and also stops at 64 MiB of swap-ins by the
probe or 256 MiB of system-wide page-outs to swap. These are cumulative
stop thresholds. Counters can lag and paging can continue after exit.
This mode cannot continue to block 1. See the [live test result](../BASELINE.md#h3-live-memory-pressure-test).

### Experimental pressure limits for block 0

Use `H3_MEMORY_PROBE=experimental` in the residency command to allow a
brief macOS memory warning while executing only block 0. This mode can
cause substantial paging and slow other applications. It leaves the
ordinary CLI and the other benchmark modes unchanged.

The monitor samples every 10 ms. It stops at 15 consecutive seconds of
warning pressure. Normal pressure resets the timer. Critical or unknown
pressure stops the test immediately. The following limits stay active
during a warning.

- Keep 2 GiB of free and file-backed memory and 50 GiB of free disk.
- Stop if net system swap usage grows by 2 GiB or cumulative system
  swap-outs reach 2 GiB since the test started.
- Stop if the child reads 64 MiB from swap or the test reaches five minutes.
- Stop if the system counters cannot be read.

The test logs pressure, compression, swap totals and rates each second
and on pressure changes. A nonzero exit can indicate a safety stop. See
the [experimental result](../BASELINE.md#h3-experimental-pressure-limits).
The process swap-in counter measures reads. It does not identify the
owner of pages that macOS writes to swap.

### Monitor other apps during block 0

Use `H3_MEMORY_PROBE=apps` in the residency command to allow up to 8 GiB
of net system swap growth. Cumulative system swap-outs are logged only.
The monitor logs warning pressure for as long as it lasts. Critical or
unknown pressure still stops the test immediately. The 64 MiB H3 swap-in
limit, 2 GiB memory reserve, 50 GiB disk floor and five-minute timeout
remain active. This mode can slow other apps. It runs at most one main
block.

The parent samples the current user's running app bundles before the run,
about every 250 ms during it and two seconds after exit. The local log
includes app names. It aggregates smaller apps, lists Codex separately
from ChatGPT and excludes processes started after the baseline. Each row
reports the number of matching processes, resident memory, the original
resident memory of those same processes and their current footprint.
Process start times protect against PID reuse. Shared pages can appear
in multiple resident sets. A fall in resident memory cannot identify
which pages went to swap. See the [completed block](../BASELINE.md#h3-full-residency-with-warning-logging)
and the [earlier run with a 15-second warning timeout](../BASELINE.md#h3-app-memory-observations).

### Run five consecutive blocks

The [five-block test](../BASELINE.md#h3-five-consecutive-blocks) uses the
same cached weights and app monitoring limits as `apps`.

```sh
H3_MEMORY_PROBE=five cargo test --release --locked --offline -p minimax_h3 --lib -- \
  --exact dit::memory::staged --ignored --nocapture --test-threads=1
```

The test preloads all 50 main blocks and runs blocks 0 through 4 once
at 1344×768 and 345 frames. Each block receives the preceding output and
shares the same best-fit buffer pool. The timer waits for Metal to finish.
Between blocks, the test checks the output shape and every value for
finiteness. Those checks are outside the individual block timings.
The test exits before block 5, the output heads, decoding and export.
The five-minute timeout covers the entire run, including setup.

### Run one denoising pass with app monitoring

```sh
H3_MEMORY_PROBE=apps-pass cargo test --release --locked --offline -p minimax_h3 --lib -- \
  --exact dit::memory::staged --ignored --nocapture --test-threads=1
```

This test uses the same input, full weight preload, best-fit buffer reuse
and live memory safeguards as the five-block test. It allows five minutes
for setup and block 0. After block 0, it checks for finite output and
requires 1 GiB of headroom above the 2 GiB reserve. The time limit then
increases to 40 minutes total, including setup.

The test waits for Metal at each block boundary and checks that all 50
blocks ran in order. It applies both output heads and checks the size and
finiteness of the updated video and audio latents. It stops after the
first of four Turbo 4 steps. It skips text encoding, decoding and export.

For an opt-in experiment, set `H3_MEMORY_PROBE=log-pressure-pass` in the
same command. This mode logs both warning and critical pressure for any
duration. The machine can become unresponsive even if H3 reads no data
from swap. Unknown pressure levels still stop the run. The 64 MiB H3
swap-in limit, 8 GiB net system swap growth limit, 2 GiB memory reserve,
50 GiB disk floor, app sampling and overall time limits remain active.
`apps-pass` still stops immediately at critical pressure.

### Monitor sustained swap reads during one pass

```sh
H3_MEMORY_PROBE=sustained-pass cargo test --release --locked --offline -p minimax_h3 --lib -- \
  --exact dit::memory::staged --ignored --nocapture --test-threads=1
```

This experiment uses the same single Turbo 4 step and safeguards as
`log-pressure-pass` with two changes to the H3 swap-in check. It stops
if the H3 task reads at least 16 MiB/s from swap in each of five
consecutive one-second intervals. It also stops if the H3 task reads
1 GiB in total, even if each burst is brief. The monitor checks the
total on every poll. Each rate uses the actual elapsed time between
samples at least one second apart. A lower rate resets the count.
System-wide swap reads and changes in pressure do not affect the count.
These thresholds are experimental. Critical pressure can persist for
the rest of the test and other apps can slow down.

### Calibrate the automatic token budget

Run the six [single-block calibration stages](../BASELINE.md#h3-token-budget-calibration)
with cached Q8 weights, the 768p Turbo 4 adapter and app monitoring.

```sh
H3_MEMORY_PROBE=calibrate cargo test --release --locked --offline -p minimax_h3 --lib -- \
  --exact dit::memory::staged --ignored --nocapture --test-threads=1
```

Each stage starts a fresh process at 1344×768, preloads all 50 blocks
and runs block 0 once with best-fit buffer reuse. It checks the shape
and finiteness of the hidden state. The stages skip the text encoder,
output heads, decoding and export. Use `H3_MEMORY_PROBE=calibrate-prompt`
for a separate 345-frame test with 4,096 synthetic conditioning tokens.
Use `H3_MEMORY_PROBE=calibrate-max` to run the
[131,072-token block](../BASELINE.md#h3-single-block-at-131072-tokens)
with the cached Ref2VA transformer and its Turbo 4 adapter. It uses
synthetic image latents and conditioning embeddings in the same layout
as the maximum-size dry run. No media files are required.
Each command uses the sustained swap limits and a five-minute overall
watchdog. All modes log warning and critical pressure. These benchmarks
do not run automatically when the CLI selects a budget.

### Benchmark the full-length video decoder

```sh
H3_MEMORY_PROBE=vae cargo test --release --locked --offline -p minimax_h3 --lib -- \
  --exact dit::memory::staged --ignored --nocapture --test-threads=1
```

The isolated test verifies only the cached video VAE. It uses seed 0 to
draw 9,870,336 synthetic normal values for 345 frames at 1344×768.
The timer covers the production decoder, including tile assembly and
conversion to BGRA. Only the total run time includes setup and final
frame checks. The decoder checks for finite channels. The test checks
the output size, opaque alpha, pixel variation within each frame and
differences between adjacent frames. The frames stay in memory. The
test skips text encoding, denoising, audio and export.

This mode uses the app monitoring and resource limits of
`sustained-pass` with a single 15-minute timeout for the decoder
process, including setup and validation. The parent samples the other
apps again two seconds after exit. See the
[full-length decoder results](../BASELINE.md#h3-full-length-video-vae-decode).

### Profile transformer block 0

Use the same cached files and resource limits to time just the 345-frame
case. This mode skips the other stages and both projection comparisons.

```sh
H3_MEMORY_PROBE=profile cargo test --release --locked --offline -p minimax_h3 --lib -- \
  --exact dit::memory::staged --ignored --nocapture --test-threads=1
```

The [profile](../BASELINE.md#h3-block-0-profile) reports elapsed time,
call counts and the shortest and longest call for each operation. The
test waits for Metal at each timing boundary. These waits can affect
overlap and throughput. The profiler is present only in test builds.

### Trace temporary buffers in block 0

Use the same cached files as the timing profile. Run from the workspace root.

```sh
H3_MEMORY_PROBE=allocator cargo test --release --locked --offline -p minimax_h3 --lib -- \
  --exact dit::memory::staged --ignored --nocapture --test-threads=1
```

This mode runs only block 0 of the main transformer at 1344×768 and
345 frames. It keeps the isolated block's memory preflight and the live
test's 10 ms polling, paging limits, 4 GiB reserve, pressure check, 50 GiB
disk floor and five-minute timeout. It skips the other 49 main blocks,
the output heads, media decoding and export.

The [allocator trace](../BASELINE.md#h3-block-0-buffer-allocations)
counts temporary storage from allocation until the last tensor view drops.
It reports new and reused buffers by operation and checks the final pool
size against the real allocator. Weight uploads and the input already
present at the start are outside the temporary totals. During a main
denoising block the Metal pool chooses the smallest available buffer
that fits. Setup, text refinement and decoding retain exact-size reuse
so a small long-lived tensor cannot hold a large scratch buffer.
Tensor views use their logical dimensions and share the original capacity.
After the last view drops, the entire buffer returns to the pool. The test
checks the measured capacity against a separate replay of the requests.

### Compare exact-size and best-fit reuse

Run the [paired benchmark](../BASELINE.md#h3-best-fit-buffer-reuse) with
the same cached files and safeguards.

```sh
H3_MEMORY_PROBE=compare cargo test --release --locked --offline -p minimax_h3 --lib -- \
  --exact dit::memory::staged --ignored --nocapture --test-threads=1
```

Two child processes run the same isolated block sequentially. The first
uses the previous exact-size policy and saves a 1.04 GiB BF16 reference in
the temporary directory. The second uses best-fit reuse and compares every
output word in 1 MiB chunks. The parent removes the reference on exit,
including after a child safety stop. The comparison requires 52 GiB free
before each child starts, keeps the 50 GiB floor during execution, and
shares the five-minute time limit. Timing excludes the file comparison.

## Checkpoints

**A full installation is large.** The standalone project budgeted about
120 GiB for both partitions and up to 10.5 GiB more for all adapters. Even a
single partition needs tens of GiB. The small test cache is insufficient to
generate a video.

By default a generation command fetches missing files. Use `--download-only`
to prepare a particular mode, resolution and adapter without starting a render.
No prompt or reference files are required for this step. For example, choose
one of these commands.

```sh
cargo run --release --locked -p minimax_h3 -- t2va --adapter turbo-8 --download-only
cargo run --release --locked -p minimax_h3 -- ref2va --adapter pdd --download-only
```

- T2VA and FL2VA share `transformer/`. Ref2VA uses `transformer_ref/`.
  All modes share the tokenizer, truncated Qwen3-VL encoder, video VAE and
  audio VAE. Text shards 12 and 13 are unused. Shard 14 contains the vision tower.
- The [pinned releases](src/releases.rs) use the [workspace cache](../checkpoints/README.md#incremental-h3-cache).
  Downloads are sequential and resumable. The loader checks SHA-256 before
  packing a newly fetched text or transformer shard and releases its raw staging
  file after conversion. It verifies cached files again on each load.
  Cargo's `--offline` applies only to Cargo. Pass `--local-files-only` to H3 to
  disable checkpoint downloads.
- `--model` accepts `MiniMaxAI/MiniMax-H3` or a local Diffusers root under
  `models/` with the original pinned component paths. A local export uses
  `adapters/` for the selected adapter and is always read-only. `--revision`
  accepts only the pinned H3 commit. Unlisted files are ignored.
- `target/release/minimax_h3 pack INPUT.safetensors OUTPUT.h3` converts one
  pinned encoder or transformer shard and preserves the input. Use the
  original relative filename with the extension changed to `.h3` for loading.
  The private Q8 format stores 32 codes and two BF16 endpoints per group.
  Converted shards need the corresponding workspace digest in `models/.derived/`.
  The old standalone downloader did not create these records. For an unverified
  legacy cache, use the pinned raw originals or prepare the workspace cache.
  Keep trusted digests separate from untrusted exports.

## Generate

The following macOS commands assume the matching checkpoints are cached. Give each run
a new output filename. H3 creates missing parent directories.

```sh
cargo run --release --locked -p minimax_h3 -- t2va --local-files-only \
  --prompt 'A red steam train rounds a snowy bend. Its whistle echoes through the valley.' \
  --adapter turbo-8 --seed 42 --output outputs/train.mp4

cargo run --release --locked -p minimax_h3 -- fl2va --local-files-only \
  --first dawn.png --last noon.jpg --adapter turbo-4 \
  --prompt 'Morning mist lifts from the lake as birds begin to sing.' --output outputs/lake.mp4

cargo run --release --locked -p minimax_h3 -- ref2va --local-files-only \
  --image teapot.jpg --video pour.mp4 --audio ambience.wav --adapter pdd \
  --prompt 'Steam rises from the teapot in <Picture 1> as tea pours like <Video 1>.' \
  --output outputs/tea.mp4
```

FL2VA needs at least one endpoint. It stretches the first and center-crops
the last. Ref2VA accepts up to nine images, three videos, three audio files
and twelve references total, including at least one visual input. Videos
need at least 22 frames at 24 fps. Reference order is preserved and labels
start at one per modality. A video soundtrack also contributes an audio label.

### Schedules and adapters

Defaults are `--width 512 --height 288 --frames 120 --steps 50 --seed 42 --ref-edge 512`.
Frames round up to `17n + 5`, so 120 requests 124 frames (5.17 seconds).
The base schedule runs 49 passes. For a short diagnostic use
`--width 192 --height 128 --frames 22 --steps 2` without an adapter. This
still needs the whole base model and is outside the trained duration range.

| Option | Passes | T2VA or FL2VA up to 960×544 by area | Above that area | Ref2VA |
| --- | ---: | --- | --- | --- |
| `--adapter turbo-4` | 4 | v0.1 | v1.2 768p | v0.1 |
| `--adapter turbo-8` | 8 | v1.0 | v1.2 768p | v1.0 768p |
| `--adapter pdd` | 8 | FL2VA | FL2VA | Ref2VA |

Use one adapter. `--turbo 4` and `--turbo 8` are shortcuts. Omit `--steps`
with adapters or set it to passes plus one. The high-resolution Turbo 4
and reference Turbo 8 use video shift 6. Other variants use 12. Audio shift
is 3. PDD combines four consecutive fine intervals per pass.

The original M3 Max measurements for 124 frames at 512×288 were about
23 minutes for base, 2 minutes 23 seconds for Turbo 4 and just over four
minutes for Turbo 8 and PDD. At 1344×768 the base run took over five hours.
These are historical timings and exclude workspace verification. Very small
canvases produced visible artifacts in some adapter runs.

### Preview a request without generating media

```sh
cargo run --offline --locked -p minimax_h3 -- t2va --dry-run --adapter turbo-4 \
  --width 1344 --height 768 --frames 345 --prompt "A heron takes flight at dawn."
```

The preview uses the same frame rounding, reference loading and prompt
tokenization as generation. It reads hardware counters and local inputs.
It never downloads files, loads model weights, runs inference or creates
output directories. With the cached pinned tokenizer it reports the exact
joint token count. Without it the preview gives a lower bound and marks the
result incomplete. A known budget violation returns a nonzero exit status.
Do not combine `--dry-run` and `--download-only`.

On macOS, `--max-tokens auto` is the default. It uses the
[H3 memory estimate](../BASELINE.md#h3-token-budget-calibration) and leaves
the greater of 4 GiB and one eighth of physical RAM for other workloads.
If the 28 GiB minimum estimate cannot fit with that reserve, automatic
selection declines the request. If physical memory cannot be detected,
use a numeric override. Otherwise the budget is the smaller of the
calculated hardware capacity and 131,072 tokens on every device.

For example, a 48 GiB Mac has 42 GiB after the reserve. With residual
caching disabled, subtract 26 GiB and divide the remaining 16 GiB by
112 KiB per token. This gives 149,796 tokens before the implementation
limit and 131,072 after it. A 1344×768, 345-frame request uses 103,966
output tokens, leaving 27,106 for conditioning and references combined.
The separate conditioning limit is still 16,384.

The largest complete denoising step tested used 104,008 tokens. A single
block ran at 108,062 tokens with text only and at 131,072 tokens with
synthetic image references. Calibration warnings describe the limits of
these tests. The measurements do not cap the budget.

The estimate uses the Q8 transformer and Turbo 4 measurements. It does
not predict the full pipeline peak or guarantee that a render will fit.
Current memory pressure and free plus file-backed memory can trigger a
warning without changing the limit. The Metal working set recommendation
is shown separately because it covers GPU resources only.

### Runtime controls

- On macOS, `--backend auto` and `--backend metal` both require Metal. A build without
  the default `metal` feature can parse options and run offline policy tests.
- The two axes and `--ref-edge` must be multiples of 32. The canvas limit is
  1344×768 by area. Requests accept 22–345 frames, 2–101 schedule points,
  and at most 16,384 conditioning tokens.
- `--max-tokens N` overrides the automatic joint budget for one request (1–131,072).
  It counts video, audio, the prompt and reference media together. At
  1344×768 and 345 frames, the output needs 103,966 tokens. With 42 prompt
  tokens and no references the minimum budget is 104,008. Larger budgets
  are experimental. This option does not reserve memory or enable the
  benchmark safeguards. The frame and conditioning limits still apply.
- The parser checks the minimum budget using the rounded frame count.
  Generation then decodes references and checks the exact budget with the
  tokenizer before fetching adapters or model shards. `--download-only`
  skips these generation checks.
- `--cache-threshold 0.08` enables approximate reuse of intermediate residuals.
  This can change both sound and motion. The default is zero. `MEM=1` logs
  Metal allocations. `H3_GPU_ONLY=1` disables split CPU/GPU projections.
- The optional `minimax_h3/scripts/benchmark.sh` runs offline and requires
  explicit canvas sizes. For example, `H3_ADAPTER=turbo-8 minimax_h3/scripts/benchmark.sh 512x288`
  renders a full clip. Set `H3_SEED` to override the benchmark default of 86.
  The summary reports checkpoint preparation, generation through export,
  total process wall time and peak host RSS. Host RSS excludes device-only
  allocations. Full logs sit beside each output. Linux uses GNU time
  and writes AVI. On macOS, use `minimax_h3/scripts/inspect.sh outputs/h3/turbo-8/512x288.mp4`
  to inspect timestamps and audio and write a contact sheet.

See [NOTICE](NOTICE) and [third-party notices](../THIRD_PARTY_NOTICES.md#minimax-h3)
for source credits and separate model terms.

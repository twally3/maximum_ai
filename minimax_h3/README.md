# MiniMax H3

Generate H.264 video at 24 fps with stereo AAC at 32 kHz. H3 accepts text
(T2VA), first or last frames (FL2VA), or ordered image, video and audio
references (Ref2VA). Inference runs locally on Apple silicon with macOS 15+,
Metal 3.2, MPSGraph and Accelerate. Use the workspace root for all commands.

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

The commands below assume the matching checkpoints are cached. Give each run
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

### Runtime controls

- `--backend auto` and `--backend metal` both require Metal. A build without
  the default `metal` feature can parse options and run offline policy tests.
- The two axes and `--ref-edge` must be multiples of 32. The canvas limit is
  1344×768 by area. Requests accept 22–345 frames, 2–101 schedule points,
  at most 16,384 conditioning tokens and 65,536 joint tokens. The parser
  checks the minimum budget using the rounded frame count. Generation then
  decodes references and checks the exact budget using only the tokenizer
  before fetching adapters or model shards. `--download-only` skips these
  generation checks.
- `--cache-threshold 0.08` enables approximate reuse of intermediate residuals.
  This can change both sound and motion. The default is zero. `MEM=1` logs
  Metal allocations. `H3_GPU_ONLY=1` disables split CPU/GPU projections.
- The optional `minimax_h3/scripts/benchmark.sh` runs offline and requires
  explicit canvas sizes. For example, `H3_ADAPTER=turbo-8 minimax_h3/scripts/benchmark.sh 512x288`
  renders a full clip. Use `minimax_h3/scripts/inspect.sh outputs/h3/turbo-8/512x288.mp4`
  to inspect timestamps and audio and write a contact sheet.

See [NOTICE](NOTICE) and [third-party notices](../THIRD_PARTY_NOTICES.md#minimax-h3)
for source credits and separate model terms.

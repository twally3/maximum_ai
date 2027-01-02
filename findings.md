# MiniMax H3 CUDA review

**Recommendation — request changes.** Fix reference audio fidelity, RIFF input handling and unbounded reference reads before merging. Verify the production CUDA paths on Linux and repeat the existing Metal benchmark. The other models have no identified macOS inference change.

Compared local `master` at `139bc0f` with `feature/minimax_h3_cuda` at `e75d43e`. The merge base is `139bc0f`. Both worktrees were clean when reviewed. The patch contains `45306e8` for Linux utilities and `e75d43e` for H3. Of 36 changed files, 31 are in H3, three in checkpoints and two in native. The diff adds 4,902 lines and removes 365. All line numbers refer to the feature worktree.

## Findings

### 1. High · Downsampling introduces false frequencies in reference audio

`minimax_h3/src/cuda/media.rs:260–295,307,344`

The reader accepts rates up to 384 kHz and converts to 32 kHz by taking two samples and linearly interpolating. It does not suppress energy above the new 16 kHz Nyquist frequency. This changes the conditioning signal for both WAV and AVI. At integer ratios the code simply discards intervening samples.

I ran the actual Rust reader on a 0.5 s, 48 kHz PCM16 sine at 20 kHz. The absolute 12 kHz sine amplitude after conversion was **0.07866**. On the same PCM, the existing portable implementation in `native/src/audio/polyphase.rs:74` produced **0.000172**. That is about 53 dB less contamination. These are input measurements before inference.

Expose the portable filter independently of the macOS audio module. Bound the source frames before filtering, allow for filter support, then trim to the target duration. Test a passband signal, an out-of-band signal, mono duplication, channel separation and the 32 kHz pass-through.

### 2. High · A short reference can consume memory proportional to the entire recording

`minimax_h3/src/cuda/media.rs:332–345,381–385`, `minimax_h3/src/pipeline.rs:76–85`

The loader reads the whole file before inspecting the header or applying the duration limit. It stops resizing frames at the target length but still walks the entire movie and copies every audio chunk into a second vector. The token check runs after decoding. Even a dry run can exhaust host memory on a large uncompressed recording.

With the same 22-frame target and 512×288, 24 fps BGR24 source, I measured peak process RSS of **12.5 MiB for one second** and **103.6 MiB for ten seconds**. Both returned 22 frames. These measurements come from a standalone macOS process exercising the new reader, separate from model allocations.

Read RIFF headers and chunks through a bounded reader. Seek past unused payloads and stop when both required streams have enough samples. Reject unsupported sizes before allocation. Test that appending unused frames does not change the output or grow the read budget.

### 3. Medium · Valid WAV files fail and invalid RIFF containers pass

`minimax_h3/src/cuda/media.rs:123–144,260–274,297–316`, `minimax_h3/README.md:61–65`

I reproduced rejection of FFmpeg-generated stereo 96 kHz PCM16 and float32 WAVs. Both carry WAVE_FORMAT_EXTENSIBLE (0xfffe) with the corresponding PCM or float subtype. Ordinary 48 kHz files worked. The current match only accepts tags 1 and 3. In the other direction, changing the RIFF signature to XXXX and declaring a four-byte container still let both a WAV and an AVI decode. The iterator also treats truncated chunks as end of input.

Share RIFF extent and WAV format validation with `native/src/wav.rs:9–69`, preserving the speech reader's existing rate and channel restrictions. Validate subtype GUID, block alignment, complete frames and bounds. Add positive and negative offline tests.

### 4. Medium · The CUDA stitching comparison can pass without running the kernel

`minimax_h3/src/cuda/stitch.rs:35–39,91–96`

The synthetic test returns success if the production dispatcher declines GPU assembly. A failed memory query or less than the staging allocation plus 7 GiB free can skip every comparison. That reserve accounts for a real decoder which the synthetic test does not load. Separate dispatch policy from assembly, exercise the GPU implementation directly on the small synthetic input and test the fallback decision independently. A required GPU run should show whether it executed the comparison.

### 5. Medium · An interrupted export leaves a final-looking AVI that blocks retry

`minimax_h3/src/cuda/media.rs:94–120`, `minimax_h3/src/pipeline.rs:60–66,295–317`

The writer creates the destination before writing any frames or the index. A failed write or flush leaves a truncated file. The next invocation rejects that path before generation, including when it is a secondary seed. Use a temporary sibling and publish only after a successful flush with no replacement of an existing destination. Test an injected write failure and a concurrent destination collision. Preserve already completed seeds.

### 6. Low · Linux benchmark summaries omit process wall time

`minimax_h3/scripts/benchmark.sh:9,32,43`, `minimax_h3/src/pipeline.rs:128–132,313–317`

The Linux branch uses GNU time -v. The summary filter matches the macOS real field and misses the GNU elapsed-time line. The Wrote timer starts after verification. The full log remains available, but taking the summary as total latency would omit the 184–209 seconds of preparation reported in the branch's trials. Print preparation, generation and full elapsed time separately, with a stable locale or explicit timing format. Keep host RSS and GPU memory separate.

### 7. Low · Platform documentation conflicts

`README.md:3,24,137`, `native/README.md:50`, `checkpoints/README.md:3`, `minimax_h3/Cargo.toml:7`

The root and native documentation still require Metal for H3. Checkpoints describes only CommonCrypto. Link the H3 Linux build from the root, describe the portable subset and SHA utility, and update the package description. Keep the macOS requirement for the other models.

## Contribution guidelines

| Check | Assessment |
| --- | --- |
| Rust 2024, local dependencies and SDK | Workspace settings retained. No third-party Cargo package or lockfile change. CUDA requires the installed NVIDIA SDK, including nvcc, cuBLAS and nvJPEG. Linux verification uses /usr/bin/sha256sum. |
| Model files and provenance | No model files, generated outputs, new fixtures, downloads of model code or changes to release pins in the diff. Existing checkpoint resolution and receipts remain in use. |
| Backend selection and ownership | CUDA is opt-in on Linux. Metal remains the macOS default. H3 kernels and model operations stay in H3. The new audio parsing and rate conversion overlap existing shared functionality. Factor out the portable parts as recommended above. |
| Standard tests | Formatting and the locked offline workspace suite passed on Apple silicon. No workspace-wide Linux support is claimed by the H3 README. |
| Feature combinations and output checks | Partial. macOS combinations passed. The branch includes useful synthetic attention, adapter, staging, cache and decoder checks. Linux toolkit builds, actual CUDA execution, direct I/O, nvJPEG and Linux SHA verification remain unverified here. |
| Inference baseline | Partial. H3 README lines 138–267 report RTX 4090 measurements, within-CUDA comparisons and output checks. BASELINE.md lines 528 onward give M3 Max reference data. Different devices cannot establish a Metal regression or a same-device CUDA speedup over master. No same-host master versus branch Metal result was found in the diff. |

## Verification performed

- `git diff --check master HEAD` and shell syntax validation passed. The reviewed diff passed forward application checks on master and reverse checks on the feature worktree.
- `cargo fmt --all -- --check` passed.
- `cargo test --offline --locked --workspace --all-targets` passed with 243 passed and 110 ignored.
- Isolated H3 builds with no features, cuda, metal and metal plus cuda passed on macOS. The cuda flag is inactive on this OS. Isolated no-default builds of checkpoints and native passed.
- The additional release run covered 39 normally ignored tests, including the ten H3 tests run in the initial review. See the breakdown below.
- A temporary macOS harness selected the Linux and H3 CUDA Rust branches and linked fail-fast placeholders for unavailable native functions. All 25 non-ignored Rust tests passed. It exercised the buffered reader fallback. It cannot validate Linux ABI, direct I/O, GPU execution or toolkit linking.
- No local H3 model cache or nvcc was available. No checkpoints were downloaded. No tracked source was edited.

## Apple silicon regression coverage

For the default workspace features, every test that passed on master also passed on the CUDA branch. I compared package, test target and test name. Master passed 242 standard tests and 39 additional release checks. The branch added one checkpoint reader test, bringing the total to 282. Both builds had zero failures in the selected tests.

| Crate | Standard passed | Additional release checks passed | Total passed | Remaining |
| --- | ---: | ---: | ---: | ---: |
| `ace_music` | 43 | 6 | 49 | 22 |
| `breeze_tts` | 29 | 0 | 29 | 5 |
| `checkpoints` | 21 | 0 | 21 | 0 |
| `htdemucs` | 5 | 0 | 5 | 1 |
| `minimax_h3` | 36 | 11 | 47 | 10 |
| `moss_sfx` | 7 | 1 | 8 | 2 |
| `native` | 27 | 6 | 33 | 0 |
| `nemotron` | 10 | 0 | 10 | 5 |
| `nemotron_diarization` | 15 | 0 | 15 | 5 |
| `parakeet` | 6 | 0 | 6 | 4 |
| `qwen3_tts` | 6 | 1 | 7 | 6 |
| `qwen_image` | 18 | 9 | 27 | 7 |
| `sheetsage2` | 8 | 0 | 8 | 2 |
| `yue2` | 12 | 5 | 17 | 2 |
| **All packages** | 243 | 39 | 282 | 71 |

The standard suite used all targets. The additional release checks targeted normally ignored library tests that could run without checkpoints, including Metal kernels, AVFoundation, Core Audio and memory counters. Repeated runs, separate feature combinations and the CUDA host harness are excluded from this count.

**71 tests remain unverified.** These require model data, reference fixtures or a configured model-backed probe. The full inference suite has not run. These checks establish functional coverage for the selected cases. They cannot rule out model output or performance regressions.

With the prerequisites in the root README, the complete Apple silicon suite is run from the workspace root with

```sh
cargo test --offline --locked --release --workspace --all-targets -- --include-ignored --test-threads=1
```

## Which code runs on each platform

- Only `minimax_h3` selects `h3_cuda` and compiles the CUDA bridge. Its shared H3 code also changed on Metal.
- On macOS, all other model crates continue to use the same shared implementations. The Linux early return in `native/build.rs` is inactive, the macOS exports in `native/src/lib.rs` stay enabled, and `checkpoints/src/lib.rs` still selects `sha256.rs`.
- On Linux, any consumer of `checkpoints` uses the new `sha256_linux.rs`. This applies to future Linux ports too. The other eleven model crates still rely on macOS-only modules. A dependency on `native` or `checkpoints` does not confer CUDA support.

## Benchmark scope

Cargo's dependency tree and a search for source-file inclusions show that **all 12 model crates directly depend on both shared crates**. No other model includes the changed H3 implementation. The shared edits select Linux hashing, skip the Apple build on Linux and gate Apple modules. The existing macOS hash implementation, native math, attention, codecs and Metal sources are unchanged.

| Priority | Workspace members | Suggested work |
| --- | --- | --- |
| 1 · Inference | minimax_h3 | Compare Metal on both revisions. Establish CUDA performance on the feature revision. Measure prompt encoding, sampling, video and audio decoding, reference handling and export. |
| 2 · Startup | checkpoints | Time the Linux file and reader paths, then full H3 verification with a warm and cold file cache. Retain digest validation. |
| 3 · Compatibility | native | Check Linux portable readers and macOS builds with and without Metal. No changed shared arithmetic kernel warrants a separate throughput run. |
| Optional macOS smoke checks | ace_music, breeze_tts, htdemucs, moss_sfx, nemotron, nemotron_diarization, parakeet, qwen3_tts, qwen_image, sheetsage2, yue2 | No changed macOS inference path identified. For broad verification coverage, ACE Music, Breeze and YuE2 call digest helpers directly and MOSS uses range verification. |

### Initial checks on the CUDA machine

From the workspace root on Linux with the CUDA Toolkit installed, run the following before the model-backed checks in [the H3 guide](minimax_h3/README.md#cuda-checks).

```sh
cargo test --offline --locked --no-default-features -p native -p checkpoints
cargo test --offline --locked -p minimax_h3 --no-default-features --features cuda
cargo test --offline --locked -p minimax_h3 --no-default-features --features cuda --lib -- --ignored --test-threads=1 gpu:: quant:: low_rank_update residual_cache streamed_and_cached tiled_windows
```

Check finding 4 before accepting the stitching result. The first three media findings can also be tested without a GPU by isolating the Rust media functions.

### Suggested benchmark order

1. Use the same Mac, packed shard, compiler and settings for both revisions. Run the pinned block at 128, 1,024 and 6,144 tokens and compare output digests and medians. Repeat a fixed Metal render to catch orchestration or memory regressions beyond block 0.
2. On Linux, test native and checkpoints separately. Testing only H3 does not run dependency unit tests. Run the CUDA checks from the H3 README and explicitly exercise the image tower, all adapters, VAE and both assembly paths. Check representative T2VA, FL2VA and Ref2VA outputs.
3. Establish CUDA timings for the same block shapes and 15,500 tokens. Run 864×480, 124 delivered frames, seed 42, Turbo 4 and 8 with identical prompts. Compare single and repeated seeds, cache off and on, and representative small and large VRAM budgets. Include a forced disk spill and a low-host-memory run. Check each seed against a separate invocation.
4. Use multiple fresh processes and report medians and range. Record exact revision, GPU, driver, toolkit, architecture flag, prompt, Q8 receipt, RAM limits, storage and output format. Keep verification, setup, first step, later steps, decoding, export and total time separate. The branch's 480p table specifies prompt length but omits the exact text, and benchmark.sh defaults to seed 86.

### Reproducing the input probes

The following commands generate synthetic inputs only. Use the indicated rates and durations to exercise the Rust reader directly. FFmpeg was used for independent test data, with no new project dependency.

```sh
mkdir -p outputs/h3-review
cd outputs/h3-review
ffmpeg -v error -f lavfi -i 'sine=frequency=20000:sample_rate=48000:duration=0.5' -c:a pcm_s16le alias.wav
for codec in pcm_s16le pcm_f32le; do
  ffmpeg -v error -f lavfi -i anullsrc=r=96000:cl=stereo -t 0.5 -c:a "$codec" "$codec.wav"
done
for seconds in 1 10; do
  ffmpeg -v error -f lavfi -i color=c=red:size=512x288:rate=24 -t "$seconds" -c:v rawvideo -pix_fmt bgr24 "$seconds.avi"
done
```

Use `media::load` with grid [2, 2], 22 frames and edge 32. For the tone, take the left channel of the 32 kHz output and measure the absolute dot product against a unit 12 kHz sine, scaled by 2/N. For the video comparison, run each input in a fresh process and record maximum RSS.

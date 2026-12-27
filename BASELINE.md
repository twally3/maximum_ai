# Inference baseline

Use these measurements to check changes to shared operations and model kernels.
The starting revision was `bafc9598d90ac9f5ef4f2a2a6ea8b3a77c710df9`
with the phase 1 tests added. The inference code was unchanged.

## Results

Apple M3 Max, 48 GiB, macOS 27.3.1, rustc 1.100.1, release profile.
The runs used the default Metal MPS and Accelerate settings and the Metal
MPSGraph FP32 VAE. Each run started a new test process. Times are in seconds.

| Workload | Run 1 | Run 2 | Run 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| SheetSage2 transcription | 12.206 | 12.238 | 12.188 | 12.206 |
| YuE2 generation, 64 frames | 4.486 | 4.457 | 4.443 | 4.457 |
| YuE2 semantic stage, 64 frames | 2.908 | 2.883 | 2.881 | 2.883 |
| YuE2 acoustic stage, 64 frames | 1.191 | 1.179 | 1.192 | 1.191 |
| YuE2 VAE, 64 frames | 0.346 | 0.353 | 0.330 | 0.346 |
| YuE2 generation in the one-frame cover test | 2.912 | 2.718 | 2.721 | 2.721 |

- SheetSage2 transcribes one second of silent 24 kHz mono PCM with the default
  300-second window. Timing starts after model loading. The test compares token
  IDs with the reference decoder and checks the events.
- The fixed-length YuE2 test uses `yue2/examples/song.json`, seed 831001,
  planning disabled, 64 semantic tokens and two ODE steps. It checks finite
  latents and non-silent stereo output. Each channel has 122,816 samples at
  48 kHz. The test keeps the result in memory.
- The cover test transcribes silence and uses the resulting score for one
  semantic token and one ODE step. It also checks the saved artifacts.
- YuE2 generation times come from `timing.e2e_seconds`. They include lazy model
  loading and decoding. They exclude checkpoint verification, transcription
  and file export. The short runs do not predict full-song throughput.

## Phase 9 comparison

Revision `18bd6ea` ran on the same M3 Max with the same macOS version, Rust
toolchain, release settings and four checkpoint revisions as phase 1. All
nine runs passed. Times are in seconds. The change column compares the two
displayed medians. A negative value means less elapsed time.

| Workload | Run 1 | Run 2 | Run 3 | Median | Phase 1 median | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SheetSage2 transcription | 12.128 | 12.071 | 12.006 | 12.071 | 12.206 | -1.1% |
| YuE2 generation, 64 frames | 4.204 | 4.228 | 4.235 | 4.228 | 4.457 | -5.1% |
| YuE2 semantic stage, 64 frames | 2.760 | 2.758 | 2.766 | 2.760 | 2.883 | -4.3% |
| YuE2 acoustic stage, 64 frames | 1.117 | 1.151 | 1.144 | 1.144 | 1.191 | -3.9% |
| YuE2 VAE, 64 frames | 0.308 | 0.300 | 0.306 | 0.306 | 0.346 | -11.6% |
| YuE2 generation in the one-frame cover test | 2.866 | 2.558 | 2.548 | 2.558 | 2.721 | -6.0% |

No measured median increased. The 64-frame generation median fell by 0.229 s.
Three runs per workload give a regression check. They do not establish the
cause of a timing difference or predict full-song performance.

All 54 default release tests and all 50 CPU-only release tests passed with
`covers` enabled. Both suites included the reference transcription, two-window
inference, direct cover and fixed-length generation tests. The timings above
use the default Metal build.

The standard tests passed for all four YuE2 feature combinations and both
SheetSage2 builds. Inspection with `otool -L` confirmed that the CPU-only
executables had no direct Metal dependencies. Only the Metal builds of YuE2
linked MPSGraph. With `covers` disabled, the YuE2 dependency tree excluded
SheetSage2.

## Reproduce

Use the same local snapshots under `models/<owner>--<model>/<commit>/`.
The inference and cover tests now use the pinned project defaults in offline mode.
Check that the release pins match these values before comparing times.

| Repository | Commit |
| --- | --- |
| m-a-p/SheetSage2 | `fc5537d158e6045d5f45b3410c831fce638ca4c1` |
| m-a-p/MERT-v2-FullSong | `ef3b0e441d17b9f6ecd3b031d8d6d2d8f25fc683` |
| m-a-p/YuE2-3B | `8f24312f187763b9854adeec87e437e2b03bbff1` |
| m-a-p/YuE2-Vae | `152733a19ad43aa67e367f9b5503ef8075bb5126` |

Run from the workspace root with no backend overrides. Keep other GPU work
idle. Compare the printed stage times on the same machine. Cargo's test
duration includes setup and other checks. Use the medians as a reference
and investigate changes across repeated runs. Tests do not enforce time limits.

```sh
for run in 1 2 3; do
    cargo test --release --offline --locked -p sheetsage2 --lib tests::python_reference_silence -- --ignored --exact --nocapture
    cargo test --release --offline --locked -p yue2 --test cover direct_cover_saves_both_stages -- --ignored --exact --nocapture
done
for run in 1 2 3; do
    cargo test --release --offline --locked -p yue2 --test inference -- --ignored --nocapture
done
```

## Verify build features

Run each package separately so that Cargo cannot enable a feature through
another workspace member. These standard tests do not require checkpoints.

```sh
for package in checkpoints native sheetsage2 yue2; do
    cargo test --offline --locked --all-targets -p "$package"
done
for package in native sheetsage2 yue2; do
    cargo test --offline --locked --all-targets -p "$package" --no-default-features
done
for feature in metal covers; do
    cargo test --offline --locked --all-targets -p yue2 --no-default-features --features "$feature"
done
```

Also test both CPU-only model crates with Metal enabled in the shared crate.
Each model must still reject an explicit Metal request.

```sh
cargo test --offline --locked --workspace --all-targets --no-default-features --features native/metal,yue2/covers
```

For inference, run the [default release suite](README.md#tests) and repeat
with Metal disabled. Keep covers enabled to test both models together.

```sh
cargo test --offline --locked --release --workspace --all-targets \
    --no-default-features --features yue2/covers -- --include-ignored --test-threads=1
```

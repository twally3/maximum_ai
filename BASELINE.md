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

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
for package in checkpoints native nemotron parakeet qwen3_tts sheetsage2 yue2; do
    cargo test --offline --locked --all-targets -p "$package"
done
for package in native nemotron parakeet qwen3_tts sheetsage2 yue2; do
    cargo test --offline --locked --all-targets -p "$package" --no-default-features
done
for feature in metal covers; do
    cargo test --offline --locked --all-targets -p yue2 --no-default-features --features "$feature"
done
```

Also test all CPU-only model crates with Metal enabled in the shared crate.
Each model must still reject an explicit Metal request.

```sh
cargo test --offline --locked --workspace --all-targets --no-default-features --features native/metal,yue2/covers
```

For inference, run the [default release suite](README.md#tests) and repeat
with Metal disabled. Keep covers enabled to test YuE2 and SheetSage2 together.

```sh
cargo test --offline --locked --release --workspace --all-targets \
    --no-default-features --features yue2/covers -- --include-ignored --test-threads=1
```

## Qwen3-TTS

The source baseline used `qwen3_tts_rs` at `266a31a`. The comparison used
the same M3 Max, release profile and toolchain as the music benchmarks.
The [Qwen release definitions](qwen3_tts/src/releases.rs) pin the three
1.7B speech models and one 12 Hz tokenizer. The original loader saw the
same files in its expected directory layout through temporary links.
Both runs used the same local files. No download time is included.

The [inference tests](qwen3_tts/tests/inference.rs) exercise these workloads.

- Base uses a one-second 16 kHz synthetic signal. It measures speaker and
  prompt extraction, codec decoding, offline synthesis and streaming with
  the same prompt. First audio is measured from the streaming call, after
  model loading and prompt preparation. The callback collects samples in
  memory. It does not play audio.
- CustomVoice uses Ryan for the single request. The two-request batch uses
  Ryan and Vivian with greedy sampling and no frame callback to exercise
  batched generation.
- VoiceDesign uses a short English instruction. The single-request tests
  use seed 831001 and a 20-token limit. The reference runs produced 19
  frames, or 36,480 mono samples at 24 kHz. These short runs measure
  inference behavior and do not assess voice similarity or naturalness.

For three independent runs with all four Qwen releases cached, run each
test in a fresh process. Use the printed times in seconds. Add
`--no-default-features` before `--test` for the CPU build.

```sh
for run in 1 2 3; do
    for test in clone_and_stream custom_voice_and_batch voice_design; do
        cargo test --release --offline --locked -p qwen3_tts --test inference "$test" -- --ignored --exact --nocapture
    done
done
```

### Migration results

The Metal timings below are medians in seconds from three fresh processes
per model and revision. Each process ran the operations in the order shown.
The streaming test reused a loaded model after offline synthesis.

| Operation | Original | Workspace |
| --- | ---: | ---: |
| Base load | 0.1131 | 1.9550 |
| Prompt extraction | 0.0645 | 0.0674 |
| Codec decode | 0.0817 | 0.0861 |
| Offline clone | 0.9623 | 0.9712 |
| First streaming callback | 0.4322 | 0.4443 |
| Complete stream | 0.6316 | 0.6505 |
| CustomVoice load | 0.1188 | 1.9480 |
| CustomVoice synthesis | 1.0166 | 1.0255 |
| CustomVoice batch of two | 0.6848 | 0.7018 |
| VoiceDesign load | 0.1076 | 1.9447 |
| VoiceDesign synthesis | 1.0339 | 1.0276 |

The workspace loader checks the SHA-256 digests of the local model and
tokenizer on each load. Loading took about 1.8 s longer with these checks.
Reuse the loaded model for repeated requests. Offline cloning produced
19.56 frames/s in the workspace and 19.74 frames/s in the original.
For 1.52 s of audio, the respective real-time factors were 0.639 and 0.633.
Streaming produced 29.21 and 30.08 frames/s, with factors of 0.428 and 0.416.

The following medians use the peak process measurements from
`/usr/bin/time -l` in GiB. They include all operations for each model.
They do not isolate GPU allocations.

| Model | Original footprint | Workspace footprint | Original maximum RSS | Workspace maximum RSS |
| --- | ---: | ---: | ---: | ---: |
| Base | 4.359 | 4.344 | 7.409 | 7.412 |
| CustomVoice | 4.022 | 3.993 | 6.932 | 6.922 |
| VoiceDesign | 3.971 | 3.939 | 6.930 | 6.919 |

The original and migrated implementations produced matching fingerprints
for the tested text IDs, speech codes, speaker embedding and PCM samples
on each backend. Streaming returned 23,040 and 13,440 samples. The CPU
comparison used one correctness run per model and revision. Floating-point
outputs can differ between CPU and Metal.

### Workspace regression checks after adding Qwen3-TTS

All 70 default release tests and all 65 CPU-only release tests passed,
including the offline inference tests. The CPU run kept YuE2 covers enabled.
The following Metal measurements repeat the phase 9 workloads in seconds.

| Workload | Run 1 | Run 2 | Run 3 | Median | Phase 9 median | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SheetSage2 transcription | 12.047 | 12.013 | 12.097 | 12.047 | 12.071 | -0.2% |
| YuE2 generation, 64 frames | 4.277 | 4.285 | 4.329 | 4.285 | 4.228 | +1.3% |
| YuE2 semantic stage, 64 frames | 2.777 | 2.765 | 2.847 | 2.777 | 2.760 | +0.6% |
| YuE2 acoustic stage, 64 frames | 1.163 | 1.166 | 1.151 | 1.163 | 1.144 | +1.6% |
| YuE2 VAE, 64 frames | 0.309 | 0.327 | 0.304 | 0.309 | 0.306 | +1.1% |
| YuE2 generation in the one-frame cover test | 2.856 | 2.598 | 2.731 | 2.731 | 2.558 | +6.8% |

The one-frame cover median rose by 0.173 s. All three measurements fall
within the phase 9 range of 2.548 to 2.866 s. Three runs cannot establish
whether this difference persists.

## Parakeet

Compared `parakeet_rs` at `8a80f56bbe6a814595e974e230a933df98cf95c0`
with the workspace port on Apple M3 Max, macOS 27.3.1, rustc 1.100.1.
Both used release builds and the [same NVIDIA Q8_0 GGUF](parakeet/src/releases.rs)
at `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`. Decoding is greedy with no
random seed. The CPU path uses Accelerate, and the Metal path uses MPS for
the encoder. Both use the packed CPU predictor and joint decoder.

The [test fixture](parakeet/tests/fixtures/welcome.wav) contains 1.36 seconds
of Qwen3-TTS Ryan speech, “Welcome to the library.” The original recording
was converted to 16 kHz mono PCM16 with `afconvert -f WAVE -d LEI16@16000 -c 1`.
The fixture retains those samples in a minimal WAV header. Its SHA-256 is
`1571a2a5fd79979cbf34cf3a0583e4fa52ba1eb9d755055a73add71eb76e90be`.
Expected token IDs are `499 292 7880 1901 366 506 503 2146 4323 7883` and
word intervals are `0–480 480–640 640–720 720–1360` ms.

### Speech across segment boundaries

The original implementation and initial port both dropped the last 33 of
300 repetitions. The first window ended near 363.15 seconds. Reusing its
predictor produced no tokens from the second window. There was no pending
duration skip. Starting fresh on the same encoder output recovered 330 tokens.
In a separate test with two voices, a cut during speech also caused the
carried predictor to skip “at the station before boarding” and resume at
the next sentence. Retrying only completely blank windows would miss that case.

The decoder now starts each independently encoded window with a fresh
predictor. The [inference tests](parakeet/tests/inference.rs) check the full
transcript, IDs, word count and final timestamp with the published
5,000-frame limit. The two-window input lasts 408 seconds.

| Measurement | Original and initial port | Corrected port |
| --- | ---: | ---: |
| Sentences | 267 | 300 |
| Words | 1,068 | 1,200 |
| Tokens | 2,670 | 3,000 |
| Last word end | 363.12 s | 407.945 s |

### Timestamp drift

Each window starts at its absolute sample offset. Rounding the length of
each window up to full encoder frames previously shifted later words.
The three-window regression repeats the fixture 610 times (829.600 s).
It checks 610 sentences, 2,440 words and 6,100 token IDs.

| Measurement | Cumulative frames | Absolute samples |
| --- | ---: | ---: |
| Third window start | 729.120 s | 728.991 s |
| Last word end | 829.680 s | 829.551 s |

The third window starts at sample 11,663,858 (728.991125 s). The test also
transcribes that slice independently and checks the text and both endpoints
of all 296 words after adding 728,991 ms. The standalone final word ends at
100.560 s. These checks run on CPU and Metal.

### Varied speech

A manual check used a 406.56-second recording made by repeating three passages
33 times. The first was the fixture. The next two were English Qwen3-TTS
CustomVoice clips with seed 831001.

- Ryan, 5.28 s — “The train leaves at five. Please pick up your tickets at the station before boarding.”
- Vivian, 5.68 s — “Tomorrow morning we will walk across the bridge. Remember to bring a jacket and a map.”

Both original backends skipped “Welcome to the library. The train leaves at
five.” near 382 seconds. Both corrected backends returned identical text
with all 1,155 words in order when compared to the script ignoring case and
punctuation. The boundary between “to” and “the” fell at 284.00 s on CPU
and 284.08 s on Metal, as in the source. The Metal boundary between “jacket”
and “and” moved from 393.520 s to 393.440 s after the predictor reset and
to 393.385 s after anchoring word times to the window's starting sample.

### Initial migration timings

The benchmark used the six-copy WAV (8.16 s, no gaps). These times in
milliseconds show the median and range across three fresh processes with
`--runs 4`. First inference uses run 1 of each process. Warm inference
pools runs 2 through 4 across processes. Loading includes cached verification
in the workspace. The source opens the GGUF directly. Inference includes
feature extraction, encoding and decoding, excluding WAV input and printing.
Neither timing includes downloads.

| Stage | Original CPU | Workspace CPU | Original Metal | Workspace Metal |
| --- | ---: | ---: | ---: | ---: |
| Load | 260 (260–270) | 538 (534–539) | 450 (450–500) | 745 (711–747) |
| First inference | 205.87 (204.53–206.20) | 202.15 (199.38–202.89) | 131.26 (121.36–131.42) | 130.56 (128.55–132.39) |
| Warm inference | 190.05 (188.42–191.73) | 189.57 (188.03–190.48) | 82.96 (82.14–83.60) | 83.35 (82.61–84.61) |

A separate release helper that only resolved the cached snapshot took
0.28, 0.27 and 0.27 seconds of wall time including process startup. These
timings predate the boundary fix and cover a single encoder window.

To compare implementations, use the same WAV and cached GGUF. Run each
command three times, then repeat with `--backend metal` and `--gpu 0`.

```sh
weights=models/nvidia--parakeet-tdt-0.6b-v3/541d1f99c6b0c3cd0b11a95167540bb8edefd82b/parakeet-tdt-0.6b-v3.q8_0.gguf
cargo run --release --offline --locked -p parakeet -- audio.wav --backend cpu --local-files-only --runs 4
cargo run --release --offline --locked --manifest-path ../parakeet_rs/Cargo.toml -- "$weights" audio.wav --gpu -1 --runs 4
```

### Metal encoder memory

Compared workspace commit `2a31bdd` with a build that frees each CPU encoder
layer after uploading it to Metal. Both used the same M3 Max, cached GGUF,
six-copy fixture and release settings described above. The table shows
medians across three fresh processes per build and backend.

| Measurement | Metal before | Metal after | CPU before | CPU after |
| --- | ---: | ---: | ---: | ---: |
| Footprint after loading (GiB) | 4.96 | 3.09 | 2.68 | 2.68 |
| Peak through loading (GiB) | 4.96 | 3.20 | 2.68 | 2.69 |
| Peak through four transcriptions (GiB) | 5.19 | 3.32 | 2.77 | 2.77 |
| Load time (ms) | 787 | 795 | 553 | 572 |
| Warm inference (ms) | 84.37 | 83.91 | 194.57 | 194.80 |

The measurement helper called macOS `proc_pid_rusage` with `RUSAGE_INFO_V4`
after `Parakeet::from_options` and each call to `transcribe`. Footprint uses
`ri_phys_footprint` and peak uses `ri_lifetime_max_phys_footprint` for the
whole process. Warm timings pool runs 2 through 4. Text, token IDs and
timestamps matched the prior build on each backend across all runs.

## Nemotron 3.5 ASR

Compared the Rust source at `nemotron_3_5_asr` revision
`acea43ac62d5c608d197509bfcade701f9f647a0` with [Nemotron](nemotron/README.md)
on an Apple M3 Max. Both used release builds, the same [pinned GGUF](nemotron/src/releases.rs),
default CPU thread settings, CPU (`--gpu -1`) or Metal (`--gpu 0`), and
16 kHz mono PCM16. The source checkout had no model file. The workspace
resolver verified the download before either recognizer used it.

### Speech and stream boundaries

- The [fixture](parakeet/tests/fixtures/welcome.wav) says “Welcome to the
  library.” Both implementations recognized all four words offline and at
  every streaming context (0, 1, 3, 6 and 13). With 1,600 samples per feed
  and automatic language selection, text, tokens and language tags matched
  the source for each backend. The default stream omits the period and
  language tag on this clip. Offline and context 13 include both.
  The default stream and offline checks also matched with prompt `en-US`.
- The original final word ends at 1.44 s offline and 1.52 s with default
  streaming, past the 1.36 s recording. The port bounds final word times
  to real audio, including the last partial frame. The other times matched.
  Silence (one second) yielded no words or tokens.
- Six consecutive copies exercise attention history rollover. At 300 copies
  (408 s), both implementations switched automatically to cached streaming.
  All 1,200 words matched the script after ignoring punctuation and case.
  On each backend the port reproduced the source text, token IDs, language
  tags and every word time. The last word ended at 407.92 s. The port
  processes large feeds in blocks of at most one second to bound the audio
  and mel buffers. It retains the source's complete-window STFT and mel
  padding at the end of a stream.
- On the [5.68 s Vivian clip](#varied-speech), the original and initial port
  both ended at “ma” offline. Streaming recognized “map”. The 72 offline
  encoder frames filled 18 attention chunks. The decoder emitted “ma”
  in the last chunk and needed the next frame for “p” and the period.
  The port now pads the mel features by one encoder frame when the last
  chunk is full. Both backends return “map.” at 5.60–5.68 s.
- To vary chunk alignment, we prepended 0–310 ms of silence in 10 ms steps
  to the fixture and the Ryan and Vivian passages. Before the fix, 160 ms
  cut “library” to “libra” and 80 ms cut “boarding” to “boar”. After the
  fix, all 96 cases per backend matched the full scripts, including
  punctuation, and returned the `en-US` tag. All word intervals stayed
  within the recording. The inference tests cover the fixture with 80 ms
  and 160 ms delays to exercise partial and full final chunks.

[Inference tests](nemotron/tests/inference.rs) check the words against the
known recording, compare token IDs and timings, vary feed boundaries, interleave
streams, and check empty input, non-finite samples and repeated finalization.
Run after caching the checkpoint.

```sh
cargo test --release --offline --locked -p nemotron --test inference -- --ignored --test-threads=1
```

### Setup and inference

The test input is six gapless copies of the fixture (8.16 s). Read the WAV
once, repeat the samples in memory and use `Model::load_with_gpu` on the same
local file in each release build. The workspace load includes SHA-256
verification. For each model call `transcribe(&samples, "auto")` four times,
then create four independent default streams with 1,600 samples per feed.
Time through `finish` including partial transcript generation. Exclude WAV
input, downloads, model setup and printing from inference. Each of three fresh processes per backend ran the source first and then
the port. The table gives medians in milliseconds. Warm rows pool calls
two through four per mode across the three processes.

| Stage | Original CPU | Workspace CPU | Original Metal | Workspace Metal |
| --- | ---: | ---: | ---: | ---: |
| Load | 316.1 | 765.1 | 573.0 | 1041.7 |
| First offline inference | 424.5 | 428.3 | 180.1 | 169.5 |
| Warm offline inference | 398.7 | 403.5 | 132.3 | 134.0 |
| Warm streaming inference | 1185.8 | 1191.3 | 614.1 | 616.6 |

Cached setup took about 0.45–0.47 s longer with verification and validation.
Warm inference medians increased by 0.4–1.3% with overlapping ranges on
both backends. These short runs do not establish a sustained slowdown.

### Automatic streaming and Metal loading

A follow-up on the same M3 Max used the 408-second fixture above with
`--backend metal --local-files-only --word-times --right-ctx 13`. Without
`--stream`, the original CLI used context 1 and returned the first word at
480 ms. The corrected CLI used context 13 and returned it at 160 ms.
All 1,200 word records and the final text matched explicit streaming at
context 13 byte for byte. Compared with context 1, 871 intervals changed.
Omitting the option preserved the original default output.

| Run | Inference time |
| --- | ---: |
| Automatic before the fix, effective context 1 | 29.71 s |
| Automatic after the fix, context 13 | 16.63 s |
| Explicit streaming, context 13 | 16.73 s |

These single-run times exclude loading. The speed difference reflects
the larger streaming chunks. Context 13 also increases streaming latency.

The Metal loader now releases each host tensor immediately after copying it.
Using three fresh release processes per version, we sampled
`proc_pid_rusage(RUSAGE_INFO_V4)` immediately after `Model::from_options`,
before reading audio. The table gives median physical footprint in GiB.

| Metal upload | Lifetime peak | After loading |
| --- | ---: | ---: |
| Keep all host encoder weights until the last upload | 6.005 | 3.677 |
| Release host weights incrementally | 3.701 | 3.687 |

A temporary test build failed the upload after 100 encoder tensors.
Automatic selection reverified the GGUF and transcribed the fixture on
CPU. Both `--backend metal` and `--gpu 0` reported the failure. The Mac
had one GPU. Unit tests simulated multiple devices with differing MPS support.

### Incremental streaming output

On the 408-second fixture, we redirected stdout and stderr separately for
release builds with `--stream --backend metal --local-files-only --word-times`
and the default context of 1. The original CLI copied the full transcript
on every 100 ms feed and reprinted it whenever the text changed. Appending
only new text, including the final flush, reduced stderr from 6,476,506
to 7,349 bytes including diagnostics. The preview matched the 7,199-byte
final text. Stdout, including all 1,200 word intervals, was byte-identical
across builds. Inference took 29.48 s and 29.44 s respectively in these
single runs.

To isolate the cost of returning partial results, a CPU release build
counted Rust allocations and reallocations after feeding six copies of
the fixture (24 words, 86 tokens so far). On that stream, 1,000 calls
to `feed(&[])` requested 30,000 allocations totaling 3,734,000 bytes.
The same calls to `feed_text(&[])` requested zero. Empty feeds exclude
audio processing and model inference from this comparison.

## Qwen Image 2.1 migration

Source `qwen_image_2_1_rs` at `3e2b36aedf0ccdb24559b6e2abe80a3b5c227424`,
M3 Max with 48 GiB unified memory, release builds, Metal, BF16, seed 42 unless
specified. Both binaries used the same [pinned pipelines](qwen_image/src/releases.rs).
Each row is one observation in seconds from the CLI's `Run` timer. The timer
includes lazy weight uploads, prompt encoding, all Euler updates and decoding.
It excludes verification, tokenizer setup and PNG encoding. Cache warmth and
graph compilation vary between processes.

| Workload | Standalone | Workspace |
| --- | ---: | ---: |
| Base, 384 × 256, four steps | 10.166 | 7.180 |
| Turbo, 512 × 512, first request | 17.376 | 17.204 |
| Turbo, one reference, 256 × 256 | 4.401 | 3.704 |
| Turbo, two references, 320 × 256, Taylor and merged queries | 3.415 | 2.786 |
| Turbo, 512 × 512, repeated first request | 11.268 | 10.117 |

All five RGBA PNGs matched the source byte for byte. In both sessions the
invalid line produced a failure response and subsequent edits succeeded.
The repeated request reproduced the first PNG. Independent checks include
the [GPU reference tests](qwen_image/src/gpu.rs) and [PNG and session checks](qwen_image/src/session.rs).
The four-step base job is a pipeline check. Use the full schedule to assess image quality.

Verification took 14.24 s for base and 13.93 s for Turbo on the workspace
runs. Total elapsed time including process startup and teardown was 10.99 s
and 22.00 s for standalone and workspace base, respectively. The Turbo
sessions took 37.19 s and 48.33 s. Both pipelines stream weight payloads
into Metal buffers. An earlier workspace build that copied the mapped pages
took 42.78 s for the base inference alone.

Run from the workspace root after caching both models. Use a fresh directory
for each binary. To compare with the standalone CLI, substitute its executable
and the local snapshot directories for the two model aliases and omit the
`--local-files-only` flags.

```sh
cargo build --release --locked --offline -p qwen_image
out=outputs/qwen_image/baseline
mkdir -p "$out"
target/release/qwen_image --model base --local-files-only --size 384x256 --steps 4 \
  --prompt "A mountain lake at sunrise" --output "$out/base.png"
target/release/qwen_image --model turbo --local-files-only --session <<JOBS
{"prompt":"A red ceramic teapot on a wooden table, soft window light, photograph.","size":"512x512","output":"$out/first.png"}
bad
{"prompt":"Change the red ceramic teapot to bright blue. Keep everything else unchanged.","images":["$out/first.png"],"resolution":256,"output":"$out/edit.png"}
{"prompt":"Two teapots side by side on a table.","images":["$out/first.png","$out/edit.png"],"resolution":256,"size":"320x256","cache":"taylor","attention":"merge","seed":123,"output":"$out/pair.png"}
{"prompt":"A red ceramic teapot on a wooden table, soft window light, photograph.","size":"512x512","output":"$out/last.png"}
JOBS
cmp "$out/first.png" "$out/last.png"
```

## MiniMax H3

The source was `minimax_h3_rs` at `436db554b2fb7c25b491648916aaae1e8ba64054`.
Both release builds used Metal, Accelerate and the same packed first shard
of `MiniMaxAI/MiniMax-H3` at `12253298adb81e36757eabebb81d2ba1c0cc70cc` on
macOS 27.3.1. The [short checks](minimax_h3/README.md#short-checks) avoid
end-to-end rendering. The benchmark feeds deterministic BF16 activations,
rotary positions and modality rows to transformer block 0. It warms each
shape once and synchronizes each of five timed passes. Median times exclude
downloading, verification, packing and modulation table preparation.

| Rows | Standalone median (ms) | Workspace median (ms) |
| ---: | ---: | ---: |
| 128 | 13.07 | 13.33 |
| 1,024 | 71.53 | 70.79 |
| 6,144 | 459.70 | 453.91 |

The packed file matched byte for byte (SHA-256
`8e3fd3dd6f987e186d6cc4735e55b5f3f434baf6463c1ee7098597caaed2c21b`).
All 688,128 BF16 values of the 128-row output also matched (SHA-256
`ee0da6abcf02cc21a9c0f37db579bce127cef0cf2a736ee12b5b64d72c24bd3d`).
The stereo audio VAE test recovered the same 440 Hz and 660 Hz magnitudes
(0.24786384 and 0.2457375). The raw prompt and visual span tests passed.
The workspace additionally checked block 0 projections using the pinned
Turbo 4 v0.1, Turbo 8 v1.2 and PDD base adapters and all eight pairs of PDD
output heads. See [release pins](minimax_h3/src/releases.rs).

After preparing the test subset, save the 128-row result with

```sh
mkdir -p outputs
H3_COMPARE="$PWD/outputs/block.bf16" cargo test --release --offline --locked \
  -p minimax_h3 --lib benchmark_block -- --ignored --nocapture
shasum -a 256 outputs/block.bf16
```

### H3 component checks

The [offline component tests](minimax_h3/README.md#full-component-checks-without-a-render)
used the same verified cache for the workspace and a copy of the standalone
source with test output capture. The encoder ran all 27 vision blocks and
50 language layers used by H3 on a 256×256 red image with the prompt
`A red wall`. All 75 × 5,120 BF16 values matched (RMS 54.736244). The measured
encoder forward pass took 4.67 s in the workspace and 4.77 s in the standalone
implementation, excluding checkpoint verification and tokenizer setup.

The video VAE encoded and reconstructed 22 synthetic 96×64 frames with
seed 0. The 4,032 FP32 latent values and 540,672 decoded BGRA bytes matched
the original. Mean absolute error against the input was 0.773 on a 0–255
scale. The paired decoder tile output also matched both the original and
two independent tile evaluations.

The six LightX2V Turbo and two Alibaba PAI PDD files all attached to
their respective partitions (five base and three reference). Each changed
the query projection in joint block 49 for the same eight input rows.
The complete 8 × 7,168 BF16 result matched the standalone code for each
adapter. Both PDD variants also matched all eight pairs of video and audio
output heads, with 1,024 FP32 predictions per variant.

The workspace tests took 17.11 s for the encoder, 10.85 s for the two VAE
tests and 37.58 s for all eight adapters. These times include cache digest
checks and exclude compilation, downloading and packing.

These component checks do not establish bit identity on other GPUs.

### H3 end-to-end render

One offline T2VA run used the [benchmark script](minimax_h3/scripts/benchmark.sh)
with the red locomotive prompt, seed 86, LightX2V Turbo 4 v0.1, four passes,
512×288, 124 frames and residual reuse disabled. Use a fresh output directory
to repeat the run.

```sh
H3_ADAPTER=turbo-4 H3_FRAMES=124 H3_OUTPUT=outputs/h3/repeat minimax_h3/scripts/benchmark.sh 512x288
H3_FRAMES=124 minimax_h3/scripts/inspect.sh outputs/h3/repeat/512x288.mp4
```

The executable took 177.18 s wall time, excluding compilation. Checkpoint
preparation and verification took 33.22 s. Generation and MP4 export took
143.68 s, including 100.90 s for the four denoising passes. Peak memory
footprint was 27.51 GiB.

The inspector decoded 124 frames at 24 fps with zero timestamp errors and
no adjacent duplicate luma frames. Decoded stereo audio lasted 5.1667 s
and peaked at −4.50 dBFS. This single render covers one prompt and adapter.

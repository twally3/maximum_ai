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

### H3 memory at 1344×768 before output tiling

The [staged memory benchmark](minimax_h3/README.md#staged-memory-benchmark)
ran on the 48 GiB M3 Max with the cached 768p LightX2V Turbo 4 v1.2 adapter.
Each stage ran in a separate process with synthetic inputs and no reference
media. The 209-frame stage used 2,344 prompt tokens to reach the current
65,536-token limit exactly. The other stages used 42 prompt tokens.

| Frames | Total tokens | Block 0 time (s) | Metal after block (GiB) | Measured process peak (GiB) | Estimated peak with all blocks (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 124 | 37,752 | 6.13 | 11.68 | 14.05 | 33.99 |
| 209 | 65,536 | 15.18 | 14.16 | 17.91 | 37.85 |
| 294 | 88,718 | 27.62 | 18.12 | 23.38 | 43.31 |
| 345 | 104,008 | 36.31 | 19.73 | 25.89 | 45.83 |

The estimate adds 19.935 GiB for the other 49 blocks' packed weights,
normalization parameters and modulation tables. The large AdaLN matrices
stream through memory during setup. Metal allocations overlap the process
footprint and must not be added again. At 345 frames the process peak
increased from 19.71 GiB after block 0 to 25.89 GiB during the video output
projection and host readback.

The standalone 124-frame Turbo 4 render peaked at 35.50 GiB, 1.51 GiB above
the control estimate. This difference can change with sequence length.
The probe omits full denoising, media encoding and decoding, and some
transient allocations. The 345-frame estimate leaves only 2.17 GiB for
macOS, other applications and any omitted allocations on this machine.
The test does not establish that a complete render fits.

The four stages took 158.58 s in total, including offline checkpoint
verification in each process. Memory pressure stayed normal, swap usage
stayed at 3.499 GiB and free disk space stayed above 86 GiB.

### H3 output projection memory

The [staged benchmark](minimax_h3/README.md#staged-memory-benchmark) now calls
the same output projection as generation. It runs normalization, modulation,
BF16 readback, conversion to FP32 and projection in tiles of up to 1,024 rows.
Generation applies each tile's velocity directly to the matching latent rows.
The table compares independent process peaks from the original and tiled
runs on the same 48 GiB M3 Max at 1344×768 with Turbo 4 v1.2.

| Frames | Tokens | Original peak (GiB) | Tiled peak (GiB) | Saved (GiB) | Tiled estimate with all blocks (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 124 | 37,752 | 14.054 | 11.904 | 2.150 | 31.838 |
| 209 | 65,536 | 17.914 | 14.229 | 3.685 | 34.164 |
| 294 | 88,718 | 23.377 | 18.188 | 5.189 | 38.123 |
| 345 | 104,008 | 25.893 | 19.817 | 6.076 | 39.752 |

At 345 frames, the increase in peak footprint during the video projection
fell from 6.182 GiB to 0.107 GiB. The tiled projection took 0.194 s.
The four stages took 153.57 s in total. Pressure stayed normal, swap
usage stayed at 3.499 GiB and free disk space stayed at or above 86.23 GiB.

The control stage compared the tiled and original projections on separate
synthetic inputs with real output weights. All 396,384 video and 36,800
audio FP32 values matched bit for bit. A final tile of one row caused
rounding differences in an earlier trial. For multi-tile inputs the code
now reserves at least 512 rows for the final tile.

The last column adds the same 19.935 GiB of omitted weights and tables as
the original benchmark. A complete render can peak in a different operation,
including the input projection on a later step. These measurements cover
one transformer block and the output projection, with no video generation.

### H3 input projection memory

The [staged benchmark](minimax_h3/README.md#staged-memory-benchmark) now
measures the start of a subsequent pass with the transformer buffers still
in memory. It uses the same 1344×768 configurations, 48 GiB M3 Max and
Turbo 4 adapter as the output test. Both paths use the tiled output head.
Each stage records the process peak after the tiled input, then repeats
the input projection with full matrices in the same process. Both paths
use identical synthetic latents, real weights and the same destination.

| Frames | Tokens | Full input peak (GiB) | Tiled input peak (GiB) | Saved (GiB) | Estimated peak with all blocks, full → tiled (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 124 | 37,752 | 13.052 | 11.927 | 1.125 | 32.987 → 31.862 |
| 209 | 65,536 | 16.163 | 14.277 | 1.885 | 36.097 → 34.212 |
| 294 | 88,718 | 20.513 | 18.192 | 2.321 | 40.448 → 38.126 |
| 345 | 104,008 | 22.619 | 19.821 | 2.798 | 42.554 → 39.756 |

The new input path reuses a 21 MiB FP32 buffer for up to 1,024 rows and
writes BF16 values directly into the shared Metal tensor. All 1,578,092,544
video and audio input values matched the full projection bit for bit.
At 345 frames a single input projection took 0.657 s with tiles and
1.517 s with full matrices. The timings exclude comparison and include
synchronization. The four stages took 162.97 s. Pressure stayed normal,
swap stayed at 3.499 GiB and free disk space stayed at or above 86.23 GiB.

The last column includes 19.935 GiB for omitted weights and tables.
The earlier output test ended before this input allocation. The two
savings occur at different times and cannot be added to predict the
peak of a complete render. No diffusion loop or media export ran.

### H3 block 0 profile

The [block profiler](minimax_h3/README.md#profile-transformer-block-0) ran
one joint transformer block on the 48 GiB M3 Max with Q8 weights, BF16
activations, split CPU/GPU projections and the 768p Turbo 4 v1.2 adapter.
The synthetic input represented 1344×768 at 345 frames, with 102,816 video,
1,150 audio and 42 prompt tokens. All 559,147,008 output values were finite.

| Operation | Wall time (s) | Share |
| --- | ---: | ---: |
| Grouped scaled dot-product attention | 29.3615 | 78.39% |
| Feed-forward up and gate projection | 2.5937 | 6.92% |
| Query, key and value projections | 1.7583 | 4.69% |
| Feed-forward down projection | 1.5183 | 4.05% |
| Attention output projection | 0.6701 | 1.79% |
| LoRA updates | 0.6108 | 1.63% |
| Gather and scatter attention heads | 0.5026 | 1.34% |
| Modulation, normalization, rotary embeddings, SwiGLU, copies and other overhead | 0.3443 | 0.92% |
| Block weight loading | 0.0708 | 0.19% |
| Q8 expansion | 0.0258 | 0.07% |
| **Total** | **37.4562** | **100%** |

The eight attention calls processed seven heads each. Each call took
3.447–4.029 s. The timers wait for Metal after each outer operation and
count nested work only once. Split projections include their CPU work,
GPU work and synchronization. The times include first-use costs inside
the block. They exclude checkpoint verification, adapter setup and input
construction. This synchronized run took 2.4% longer than the 36.576 s
block in the input projection benchmark. One sample cannot separate
the effect of timing barriers from normal run-to-run variation.

The complete test took 54.89 s and peaked at 19.717 GiB for the probe
process. Memory pressure stayed normal, swap remained at 3.445 GiB and
free disk space stayed at or above 86.19 GiB. No video was generated.

The first experiment to try is a comparison of attention group sizes
at the same sequence length. Keep full token visibility and measure
peak memory, execution time and output differences against seven heads
per group. Next, compare feed-forward tile sizes and the split projection
with a Metal-only control. These are proposed experiments.

### H3 full transformer residency

The [residency test](minimax_h3/README.md#check-full-transformer-residency)
ran in `pass` mode on the 48 GiB M3 Max. The request used 1344×768, 345
frames, 42 synthetic prompt tokens and no references. The 104,008 tokens
fit the experimental `--max-tokens 131072` setting. The test used the
cached Q8 transformer and the Turbo 4 v1.2 768p adapter. It prepared all
50 modulation tables and loaded all 50 blocks into the normal weight caches.

| Stage | Process footprint (GiB) | Free and file-backed memory (GiB) |
| --- | ---: | ---: |
| Initial | 0.002 | 34.14 |
| Before block weight preload | 4.100 | 30.13 |
| All 50 blocks loaded | 23.319 | 11.02 |
| After input projection | 24.538 | 9.78 |
| After cleanup | 0.119 | 34.05 |

The process peaked at 24.538 GiB before the first main transformer block.
Metal reported 24.295 GiB allocated. macOS reported a resident set of
7.395 GiB and 16.840 GiB of compressed memory for the process. Loading
all the weights did not keep all their pages resident and uncompressed.
These counters overlap.

The [earlier staged peak](#h3-input-projection-memory) of 19.821 GiB
included 3.917 GiB of setup, about 0.405 GiB for one packed block and
1.042 GiB for the input tensor. Subtracting those allocations gives
about 14.46 GiB of additional workspace. The test rounds this up to
15 GiB and keeps 4 GiB in reserve. Available memory fell 9.218 GiB
short of that threshold. The test stopped before block 0 and returned
a nonzero status. The previous 39.756 GiB full-transformer peak remains
an estimate.

The test took 23.54 s. Memory pressure stayed normal, swap held at
3.429 GiB and free disk space stayed at or above 86.19 GiB. No complete
denoising step, decoding or export ran.

### H3 live memory pressure test

After a reboot, the same 1344×768, 345-frame Turbo 4 test used
`H3_MEMORY_PROBE=live` to start block 0 without requiring 15 GiB of
workspace in advance. The test loaded all 50 blocks and used the same
42 synthetic prompt tokens. The monitor polled every 10 ms.

| Stage | H3 footprint (GiB) | Available (GiB) | H3 compressed (GiB) | Wired, system (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Initial | 0.002 | 33.97 | 0.000 | 3.756 |
| Projected input | 24.538 | 12.39 | 17.001 | 3.890 |
| Pressure warning | 27.506 | 8.19 | 19.160 | 8.023 |

The monitor stopped the child 23.20 s into the test when macOS pressure
rose from normal to warning during block 0. H3 had read 0 MiB from swap.
The last sample showed zero system swap use. Two seconds after exit,
pressure was normal and system swap use was 283.19 MiB, above the
256 MiB stop threshold. The counters cannot identify which apps owned
those pages. Free disk space stayed above 93 GiB.

The 4 GiB reserve did not trigger the stop. H3 itself had a substantial
compressed footprint before the warning. The run did not establish a
full block peak, sustained swap rate or full denoising time.

### H3 block 0 buffer allocations

The original [allocator trace](minimax_h3/README.md#trace-temporary-buffers-in-block-0)
used exact-size reuse for one main transformer block at 1344×768 and 345 frames on the 48 GiB
M3 Max. It used the cached Q8 transformer, Turbo 4 v1.2 768p adapter,
BF16 activations, split projections and 42 synthetic prompt tokens
(104,008 rows). The other 49 blocks' packed weights and modulation tables
were omitted. The temporary pool started empty.

| Operation | New buffers | Reuses | New GiB | Peak live GiB | Pooled GiB at end |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention normalization and modulation | 2 | 0 | 2.0830 | 2.0830 | 1.0415 |
| Q/K/V projections and rotary embeddings | 9 | 16 | 6.5215 | 6.6927 | 3.3970 |
| Grouped attention | 4 | 1 | 0.6943 | 7.2904 | 2.7027 |
| Attention output and residual | 1 | 7 | 1.0415 | 8.7757 | 9.2988 |
| Feed-forward normalization and modulation | 0 | 2 | 0.0000 | 3.1245 | 8.2573 |
| Feed-forward weight expansion | 1 | 1 | 0.2871 | 2.5136 | 8.1138 |
| Feed-forward projections and SwiGLU | 19 | 125 | 3.1101 | 4.8031 | 10.1823 |
| Feed-forward residual | 1 | 0 | 1.0415 | 4.5966 | 13.7375 |

Peak live includes temporary tensors carried into each operation.
The trace counts each storage allocation once, including when several
tensor views share it. A buffer returns to the pool when the last view
drops. Previously submitted Metal commands can still reference it.
These totals exclude the input, weight uploads and Metal's own workspace.

The allocator served 189 temporary requests with 37 new buffers and 152
reuses. At the first live peak, 8.7757 GiB was live and 1.5646 GiB was
pooled. After the attention residual, 9.2988 GiB was pooled. The
feed-forward operations still allocated another 4.4387 GiB. At block
exit the 1.0415 GiB output and 13.7375 GiB in the pool accounted for all
14.7790 GiB. The final pool size matched the allocator's independent count.

Replaying these same lifetimes with the smallest sufficient free buffer
gave 9.7230 GiB of capacity, a simulated reduction of 5.0560 GiB (34.2%).
The simulation preserves the full capacity of each returned buffer. It
does not model subsequent blocks, command timing or physical memory
reclamation. The [paired test](#h3-best-fit-buffer-reuse) measures the
change in process memory and execution time.

Block 0 took 36.664 s and all 559,147,008 outputs were finite. Metal
allocations rose from 3.9565 to 19.7272 GiB. The block uploaded 0.4038 GiB
of weights separately. The process peaked at 19.710 GiB. The 53.99 s
test kept normal pressure, at least 19.64 GiB free plus file-backed and
93.18 GiB free disk. Swap stayed at 153.69 MiB with zero observed probe
swap-ins. No denoising pass, decoding or export ran.

### H3 best-fit buffer reuse

The [comparison](minimax_h3/README.md#compare-exact-size-and-best-fit-reuse)
ran isolated block 0 twice in separate processes on the 48 GiB M3 Max.
Both runs used the same 1344×768, 345-frame layout with 42 synthetic text
tokens, 104,008 rows, the 768p Turbo 4 v1.2 adapter, Q8 weights and split
CPU/GPU projections. The test used the cached files offline and omitted
the other 49 main blocks.

| Measurement | Exact size | Best fit |
| --- | ---: | ---: |
| Temporary capacity (GiB) | 14.7790 | 9.7230 |
| Peak live tensor data in the pool (GiB) | 8.7757 | 8.7757 |
| New buffers | 37 | 11 |
| Reuses | 152 | 178 |
| Metal before block (GiB) | 3.9565 | 3.9565 |
| Metal after block (GiB) | 19.7272 | 14.6711 |
| Process peak through block completion (GiB) | 19.710 | 14.952 |
| Block time (s) | 37.915 | 36.623 |

All 559,147,008 output words were finite and matched bit for bit, including
the sign bit. Best-fit reuse saved 5.0560 GiB of temporary capacity (34.2%)
and 4.758 GiB of peak process memory through block completion (24.1%).
The feed-forward stage served all 149 temporary requests from existing
buffers. The single timing pair cannot establish a sustained speed change.

An initial trial also used best fit during setup. That raised the pre-block
Metal allocation from 3.9565 to 4.4407 GiB. The final implementation confines
best fit to the main denoising blocks so small setup tensors keep exact-size
allocations. The table reports the final implementation.

The pair took 109.68 s. The exact-size process reached 19.711 GiB including
the subsequent reference file write. The monitor observed normal pressure,
at least 19.63 GiB free plus file-backed, at least 92.11 GiB free disk
and no swap growth. The temporary reference was removed. No full denoising
pass, video decoding or export ran. Full-residency memory remains unverified.

### H3 full residency with best-fit reuse

The [live test](minimax_h3/README.md#check-full-transformer-residency)
ran with best-fit reuse at 1344×768, 345 frames and 42 synthetic prompt
tokens (104,008 total). It loaded the packed Q8 weights for all 50 blocks
and the cached Turbo 4 v1.2 768p adapter. After input projection the process
footprint was 24.539 GiB. The live monitor polled every 10 ms.

At 23.15 s overall, macOS raised a memory pressure warning during block 0.
The monitor stopped the child at a process footprint of 30.465 GiB.
H3 reported 17.680 GiB compressed and 0 MiB read back from swap. The
4 GiB reserve and the 50 GiB disk floor did not trigger the stop.

Two seconds after exit, pressure was normal, free plus file-backed memory
was 38.15 GiB and free disk was 93.13 GiB. System swap grew from 145.69
to 411.75 MiB. The 266.06 MiB increase exceeded the 256 MiB stop threshold
by the post-exit sample. A follow-up check showed no further swap-outs.

The run started with 37.76 GiB available versus 33.97 GiB in the
[previous live test](#h3-live-memory-pressure-test). Neither run finished
block 0. The footprints at the two warnings cannot establish peak savings.
The [isolated block comparison](#h3-best-fit-buffer-reuse) remains the
direct measurement of allocator savings. No further blocks, denoising
pass, decoding or video export ran.

### H3 experimental pressure limits

The [experimental test](minimax_h3/README.md#experimental-pressure-limits-for-block-0)
loaded the cached Q8 weights for all 50 blocks with the Turbo 4 v1.2 768p
adapter on the 48 GiB M3 Max. It used best-fit reuse, 1344×768, 345 frames,
42 synthetic prompt tokens and no references (104,008 tokens in total).
The test started with 37.97 GiB of free plus file-backed memory.

| Event | Elapsed (s) | H3 footprint (GiB) | H3 compressed (GiB) | System swap used (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Projected input ready | 22.468 | 24.539 | 10.808 | 0.371 |
| First warning | 24.231 | 32.680 | 17.027 | 0.371 |
| Warning after 1.003 s | 25.234 | 33.368 | 23.770 | 1.906 |
| System swap growth stop | 25.382 | 33.368 | 23.769 | 2.381 |

The child stopped 2.914 s into block 0 with a measured process peak of
33.561 GiB. The system swap growth reached 2 GiB after only 1.151 s of
warning pressure. H3 had read 0 MiB from swap. The last sample reported
7.87 GiB of free plus file-backed memory and 91.13 GiB of free disk.

Two seconds after exit, pressure was normal and 40.40 GiB was available.
System swap usage had fallen to 857.50 MiB from roughly 2.38 GiB at
the stop. The pretest value was 379.69 MiB. Cumulative system swap-outs
reached 2,175.19 MiB by the post-exit sample and then stayed stable at
the follow-up check. These counters cannot attribute writes to individual
apps or establish how much H3 would have read back later. The run did
not establish whether streaming is necessary. No further blocks, full
denoising pass, decoding or video export ran.

### H3 app memory observations

The [app monitoring test](minimax_h3/README.md#monitor-other-apps-during-block-0)
used the same cached 768p Turbo 4 adapter, Q8 transformer and best-fit
allocator at 1344×768 and 345 frames. All 50 blocks were loaded. The 42
synthetic prompt tokens brought the sequence to 104,008 tokens. Net swap
growth was limited to 8 GiB. Cumulative system swap-outs were logged.

Block 0 started at 22.332 s. Warning pressure started at 24.747 s and
lasted 15.003 s. The watchdog stopped the test at 39.749 s, 17.417 s
into the block. H3 peaked at 33.760 GiB of process footprint and recorded
0 MiB of swap-ins. At the stop, 7.63 GiB was free plus file-backed and
92.11 GiB of disk space was available.

| Time from launch (s) | Observation | Cumulative system swap-outs (MiB) |
| ---: | --- | ---: |
| 22.166 | Before block 0 | 0 |
| 24.747 | First warning | 0 |
| 25.748 | Warning after 1 s | 119.62 |
| 26.753 | Warning after 2 s | 524.62 |
| 39.749 | Warning timeout | 524.62 |

Summed resident memory for 85 monitored app processes fell by 522.5 MiB
before block 0, before any recorded swap-outs. One process later dropped
out of the sample. Comparing only the remaining 84 processes, the last
pre-stop reading was 3,660.2 MiB versus their 4,193.4 MiB baseline.
Shared pages may contribute more than once. Neither the resident memory
change nor H3's lack of swap-ins identifies whose pages were written.

Two seconds after exit, pressure was normal and 40.58 GiB was available.
Swap usage was 822.00 MiB versus 657.44 MiB initially. No further swap-outs
were observed on follow-up. The run did not complete block 0 or measure
later weight access. No further main blocks, decoding or export ran.

### H3 full residency with warning logging

The [app monitoring test](minimax_h3/README.md#monitor-other-apps-during-block-0)
completed block 0 with all 50 blocks' packed weights loaded on the 48 GiB
M3 Max. The run used the cached Q8 transformer, 768p Turbo 4 v1.2 adapter,
best-fit reuse, 1344×768 at 345 frames and 42 synthetic prompt tokens
(104,008 rows). Warning pressure was logged without a timeout. All other
app monitoring limits stayed active.

| Metric | Result |
| --- | ---: |
| Block 0 execution | 37.084 s |
| Total including setup, cleanup and follow-up | 62.04 s |
| Process footprint before block 0 | 24.539 GiB |
| Process peak | 35.252 GiB |
| H3 compressed memory at block completion | 19.206 GiB |
| Minimum free plus file-backed memory | 5.66 GiB |
| Minimum free disk | 92.08 GiB |
| H3 swap-ins | 0 MiB |
| System swap-outs | 61.94 MiB |
| System swap usage before and after | 733.94 to 771.88 MiB |

All 559,147,008 output values were finite. The block took 0.461 s longer
than in the [isolated best-fit run](#h3-best-fit-buffer-reuse). This pair
does not establish a sustained speed difference. Warning pressure began
at 28.339 s and cleared at 59.614 s during cleanup. Two seconds after exit
pressure was normal and 40.67 GiB was available.

The parent sampled 86 app processes. One was no longer observable before
block 0. Summed resident memory for the 85 matched processes fell from
3,865.7 MiB before setup to 3,580.3 MiB just before block 0 and 3,555.2 MiB
near completion. The same processes accounted for 3,555.3 MiB after exit.
Shared pages may appear more than once. The measurements cannot attribute
swap writes to specific apps.

The test used only the first block's weights for main transformer computation.
The result leaves later weight access, sustained paging and full-pass timing
unverified. No other main blocks, media decoding or export ran.

### H3 five consecutive blocks

The [five-block benchmark](minimax_h3/README.md#run-five-consecutive-blocks)
ran on the 48 GiB M3 Max with the Q8 weights of all 50 main blocks loaded.
The test used best-fit reuse, the cached 768p Turbo 4 v1.2 adapter,
1344×768 at 345 frames and 42 synthetic text tokens (104,008 rows).
Each block consumed the preceding output. All five outputs had the expected
shape and all 559,147,008 BF16 values in each output were finite.

| Block | Computation (s) | Process footprint at end (GiB) | Process peak so far (GiB) | H3 swap-ins so far (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 37.486 | 34.626 | 34.923 | 0 |
| 1 | 39.572 | 36.016 | 36.318 | 0 |
| 2 | 39.024 | 36.016 | 36.510 | 0 |
| 3 | 39.995 | 36.016 | 36.510 | 0 |
| 4 | 38.985 | 36.017 | 36.510 | 0 |

The blocks took 195.062 s in total, averaging 39.012 s. The full test took
220.73 s including setup, output checks, cleanup and observation after exit.
The process peak stabilized by block 2. At the end of block 4 macOS reported
20.369 GiB compressed for H3. These measurements cover the first five
blocks only. The test skipped blocks 5–49, output heads and media generation.

The monitor logged warning pressure from 55.201 s to 218.296 s. System
swap-outs reached 1,072.50 MiB early in block 1 and stayed there through
the post-exit check. System swap usage started at 755.88 MiB, peaked at
1.778 GiB and settled at 1,019.81 MiB two seconds after exit. Pressure
returned to normal during cleanup. Free plus file-backed memory reached
a minimum of 5.27 GiB and recovered to 40.98 GiB. Free disk stayed at
or above 91.07 GiB.

The parent tracked 86 app processes at startup and matched 82 near the
end of block 4. For those same 82 processes, summed resident memory
fell from 3,569.1 to 3,333.6 MiB. Shared pages may count more than once.
These counters cannot attribute swap writes to specific applications.

### H3 monitored denoising pass

The [single-pass test](minimax_h3/README.md#run-one-denoising-pass-with-app-monitoring)
used the same 48 GiB M3 Max, cached Q8 weights, Turbo 4 adapter, best-fit
buffer pool and 104,008-token input as the five-block test. It loaded all
50 main blocks at 1344×768 and 345 frames. Block 0 took 37.144 s and
produced finite output. At 95.194 s, during block 1, macOS reported
critical memory pressure after 40.361 s at warning pressure. The watchdog
stopped the test immediately. The run did not reach the output heads,
decoding or export. There is no full-pass timing from this run.

| Counter | Observation |
| --- | ---: |
| Peak H3 footprint | 36.290 GiB |
| H3 compressed memory at stop | 21.922 GiB |
| H3 swap-ins | 0 MiB |
| System swap-outs | 737.12 MiB |
| System swap usage at start / highest logged sample | 0.650 / 1.362 GiB |
| Free plus file-backed memory at stop | 5.71 GiB |
| Free disk at stop | 92.06 GiB |

The peak H3 footprint matched the earlier five-block run at the same
point in block 1. The system pressure level differed. The last app sample
before the stop matched 83 of 84 original processes. Their summed resident
memory fell from 3,470.2 to 3,331.6 MiB. Shared pages can count more than
once. These measurements do not identify which processes wrote to swap.
Two seconds after exit, pressure was normal, free plus file-backed memory
was 41.13 GiB and system swap usage was 1,160.50 MiB.

### H3 pass with pressure logging only

The [single-pass benchmark](minimax_h3/README.md#run-one-denoising-pass-with-app-monitoring)
used `H3_MEMORY_PROBE=log-pressure-pass` on the same 48 GiB M3 Max with
all 50 Q8 blocks preloaded, best-fit buffer reuse, Turbo 4, 1344×768 at
345 frames and 42 synthetic prompt tokens. It completed blocks 0–33.
The 34 blocks averaged 42.75 s each. Blocks 10–33 averaged 43.76 s.
The watchdog stopped the run at 1,509.890 s during block 34 because
the H3 task reached the 64 MiB cumulative swap-in limit. The test did
not reach the output heads, decoding or export.

| Elapsed time (s) | Cumulative H3 swap-ins (MiB) |
| ---: | ---: |
| 858.479 | 1.44 |
| 1,344.914 | 3.16 |
| 1,476.856 | 51.83 |
| 1,509.890 | 66.77 |

macOS reported warning pressure from 54.952 s to 470.601 s and normal
pressure thereafter. No critical pressure was observed. Peak H3 footprint
was 36.509 GiB. The lowest logged free plus file-backed memory was
5.38 GiB and the lowest logged free disk space was 91.05 GiB. System
swap usage peaked at a logged 2.345 GiB. System swap-outs totaled
1,834.19 MiB. The task counter measures swap-ins attributed to H3.
It does not identify the source of the system swap-outs.

The final sample before the stop matched 80 of 84 initial app processes.
Their summed resident memory rose from 3,286.5 to 3,401.4 MiB. Shared
pages may count more than once. Two seconds after exit, pressure was
normal and free plus file-backed memory was 40.66 GiB.

### H3 completed pass with sustained swap monitoring

The [sustained swap benchmark](minimax_h3/README.md#monitor-sustained-swap-reads-during-one-pass)
completed the first of four Turbo 4 steps on the 48 GiB M3 Max.
It preloaded all 50 Q8 transformer blocks, used best-fit buffer reuse
and ran the cached 768p Turbo 4 v1.2 adapter at 1344×768 and 345 frames.
The 104,008 rows included 42 synthetic prompt tokens and no references.
All 50 blocks ran in order. Both output heads ran. All 9,870,336 video
and 36,800 audio latent values were finite after the update.

| Measurement | Result |
| --- | ---: |
| Denoising step including both heads | 2,195.97 s |
| Total including setup, cleanup and observation | 2,220.59 s |
| Mean block time including a Metal wait at each boundary | 43.90 s |
| Peak H3 footprint | 36.646 GiB |
| Lowest free plus file-backed memory | 4.76 GiB |
| Minimum disk space available | 92.06 GiB |
| H3 swap-ins at step completion / after cleanup | 490.03 / 490.06 MiB |
| System swap-outs | 935.94 MiB |
| Peak system swap usage | 1.228 GiB |

Seven sampling intervals reached 16 MiB/s of H3 swap-ins. The highest
rate was 168.56 MiB/s. The longest streak was two intervals. Neither
the five-interval stop nor the 1 GiB total limit triggered. Blocks 10–34
averaged 44.57 s and blocks 35–49 averaged 44.79 s. These timings include
the observed paging activity and do not isolate its cost.

macOS reported normal and warning pressure. The final sample before
step completion matched 72 of the original 83 app processes. Their
summed resident memory fell from 3,359.0 to 3,214.2 MiB. Shared pages
may count more than once. The readings cannot attribute system swap
writes to individual apps. Two seconds after exit, pressure was normal
and free plus file-backed memory was 41.46 GiB.

This result covers a single step. It excludes text encoding, later
denoising steps, decoding and export.

### H3 full-length video VAE decode

The [isolated decoder benchmark](minimax_h3/README.md#benchmark-the-full-length-video-decoder)
ran on the 48 GiB M3 Max with the cached H3 video VAE and Metal. The
test used 9,870,336 synthetic normal values generated with seed 0.
The decoder assembled 20 overlapping chunks into 345 frames at 1344×768.
It produced 1,424,424,960 BGRA bytes in memory. All color values were
finite before quantization. All pixels had opaque alpha, each frame had
spatial variation and no adjacent frames were identical. The Metal buffer
pool held zero recycled bytes after trimming.

| Measurement | Result |
| --- | ---: |
| Video decoding and frame assembly | 457.195 s |
| Total including setup, validation, cleanup and observation | 463.91 s |
| Peak process footprint | 7.006 GiB |
| Minimum free plus file-backed memory | 33.81 GiB |
| Minimum available disk space | 92.03 GiB |
| H3 swap-ins | 0 MiB |
| System swap-outs | 0 MiB |

Pressure stayed normal. At the end of decoding, 73 of the original
75 app processes still matched the baseline. Their summed resident memory
fell from 3,311.9 to 3,307.1 MiB. Shared pages may count more than once.
Two seconds after exit, free plus file-backed memory was 40.77 GiB.

This run tested the decoder independently of denoising, audio and export.
The synthetic input does not establish visual quality or peak memory
for a complete generation.

### H3 token budget calibration

The [single-block probes](minimax_h3/README.md#calibrate-the-automatic-token-budget)
used the 48 GiB M3 Max, 1344×768, the cached Q8 transformer and 768p
Turbo 4 v1.2 adapter, best-fit reuse and synthetic text without references.
Each fresh process preloaded all 50 blocks, projected the input, ran only
block 0 and verified the shape and finiteness of the result.

| Frames | Conditioning tokens | Joint tokens | Block 0 (s) | Process peak (GiB) | Lowest free plus file-backed (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 22 | 42 | 7,172 | 0.756 | 26.102 | 13.98 |
| 56 | 42 | 17,364 | 2.012 | 27.245 | 12.91 |
| 124 | 42 | 37,752 | 6.165 | 28.600 | 11.32 |
| 209 | 2,344 | 65,536 | 15.216 | 31.154 | 8.97 |
| 294 | 42 | 88,718 | 27.257 | 33.375 | 6.92 |
| 345 | 42 | 104,008 | 37.239 | 34.924 | 6.29 |
| 345 | 4,096 | 108,062 | 41.009 | 35.433 | 5.87 |

The first six stages took 238.11 s in total. The longer prompt ran in a
separate 66.72 s test. No H3 swap-ins or system swap-outs were observed.
Free disk stayed at or above 91.96 GiB. Only the 345-frame runs reached
warning pressure. Both returned to normal after exit. The parent sampled
other apps during every stage. Near the end of the longest prompt test,
the summed resident memory of 76 matching processes fell from 3,353.4 to
3,271.5 MiB. Shared pages can count more than once.

The [budget policy](minimax_h3/src/budget.rs) estimates the transformer
peak as the greater of 28 GiB and 26 GiB plus 112 KiB per joint token.
The first and sixth data points imply about 96 KiB per token for block 0.
The [complete step](#h3-completed-pass-with-sustained-swap-monitoring)
peaked 1.72 GiB higher at 104,008 tokens. The larger slope and rounded
base cover both measurements. The 28 GiB floor accounts for the earlier
27.51 GiB small render. If the schedule permits residual reuse and the
user enables it, the estimate adds two BF16 rows of width 5,376 per
token to the linear term. These are planning estimates. Only the first
block was tested at 108,062 tokens. Other adapters, reference workloads,
repeated passes and other hardware need separate validation.

### H3 automatic budget dry run

On the 48 GiB M3 Max, the offline dry run reported 42 GiB after the
reserve, an estimated capacity of 149,796 tokens and an automatic budget
of 131,072. At 1344×768 and 345 frames, a 4,097-token prompt brought the
total to 108,063. Automatic selection allowed this with a calibration
warning. A manual limit of 108,062 rejected the same input.

For the boundary check, the dry run used nine copies of the local
1152×864 contact sheet with a reference edge of 1024. The output used
103,966 tokens, the references used 12,384 and conditioning used 14,722.
The request passed at 131,072 and failed with one more prompt token.
The dry run estimated a 40 GiB transformer peak at the boundary. These
checks did not run inference.

### H3 single block at 131072 tokens

The [calibrate-max probe](minimax_h3/README.md#calibrate-the-automatic-token-budget)
ran on the 48 GiB M3 Max. The test preloaded all 50 Q8 Ref2VA blocks
and used the cached LightX2V Ref2V Turbo 4 v0.1 adapter with best-fit
buffer reuse. The earlier text-only calibration used different weights.
The request represented 1344×768 at 345 frames. Synthetic conditioning
embeddings and nine synthetic image latents with 32×43 patches each
reproduced the token counts of the dry run.

| Input | Packed rows |
| --- | ---: |
| Video output | 102,816 |
| Audio output | 1,150 |
| Image references | 12,384 |
| Text and vision conditioning | 14,722 |
| Total | 131,072 |

The probe checked the packed sequence length, projected input and output
shape. All 704,643,072 BF16 values in the 131,072×5,376 output were finite.
Block 0 took 59.135 s including the Metal wait. The total was 88.47 s
including setup, validation, cleanup and observation after exit. No other
main block, output head, media encoder, decoder or export ran.

| Measurement | Result |
| --- | ---: |
| Footprint after loading 50 blocks | 23.643 GiB |
| Footprint with projected input | 25.113 GiB |
| Peak process footprint | 37.946 GiB |
| Lowest free plus file-backed memory | 5.57 GiB |
| Lowest free disk space | 87.87 GiB |
| H3 swap-ins at block check / after cleanup | 1.23 / 1.25 MiB |
| System swap usage at start / peak | 0.545 / 5.474 GiB |
| Cumulative system swap-outs | 5,140.88 MiB |

macOS reported critical pressure from 29.085 s to 30.292 s, then warning
pressure until 85.926 s. No stop condition triggered. The parent sampled
apps 340 times during the run. Just before the output check, 77 of the 78
initial app processes still matched. Summed resident memory for those
processes fell from 3,715.1 to 3,709.0 MiB. Shared pages can count more
than once. These counters cannot identify which processes wrote to swap.
Two seconds after exit, pressure was normal, free plus file-backed memory
was 40.21 GiB and system swap usage was 959.69 MiB.

The observed peak was 2.054 GiB below the estimated 40 GiB. This result
does not establish the peak or swap activity of later blocks or passes.

## ACE Music v1 Flash

The [native implementation](ace_music/README.md) was compared with the
[MLX reference at bfce863](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/bfce8631e4bb70566bf9a6b9f28dfa998af9cfde)
using [Flash revision 24af681](ace_music/src/releases.rs) on the same M3 Max,
48 GiB, macOS 27.3.1, rustc 1.100.1 release build. Reference runs used
Python 3.13, MLX 0.33.0 and mlx-lm 0.32.2 with Winograd convolutions disabled.

The [optimized end-to-end comparison](ace_music/bench/PRECISIONS.md) measures
Q4, Q8 and BF16 language models with matching DSpark drafts. Rust had lower
median wall time and higher median audio throughput in all 20 three-seed
workloads at each precision. Rust also finished sooner on all nine fixed-length
controls. The totals below exclude those controls. Q4 uses the archived MLX
run. Q8 and BF16 use fresh MLX runs.

| Precision | MLX seconds | Rust seconds | Rust / MLX audio throughput | Faster Rust trials |
| --- | ---: | ---: | ---: | ---: |
| [Q4](ace_music/bench/end-to-end-q4-repeat.tsv) | 1,030.74 | 774.72 | 1.334× | 60/60 |
| [Q8](ace_music/bench/end-to-end-q8.tsv) | 1,044.60 | 801.06 | 1.305× | 60/60 |
| [BF16](ace_music/bench/end-to-end-bf16.tsv) | 1,171.79 | 909.62 | 1.271× | 59/60 |

The BF16 eight-second ABC case with seed 1051 took 16.137 seconds in Rust
and 15.748 seconds in MLX. Rust's median for this case was 14.117 seconds
against 16.372 for MLX. Both runtimes wrote eight seconds of audio per trial.

The [original Q4 comparison](ace_music/bench/END_TO_END.md) includes caption
processing through mastered 24-bit WAV output with both models resident.
Over 60 paired queues of 1–16 songs and 1–120 seconds per song, Rust
generated 2,080.52 seconds of audio in 782.70 seconds. MLX generated 2,075.00
seconds in 1,030.74 seconds. Rust delivered 1.320× throughput and finished
first on every pair. The 49 pairs with matching per-song lengths measured
1.307× throughput. The closest individual time difference was 0.100 s on
a roughly 11 s job. See the [per-song lengths and stage timings](ace_music/bench/end-to-end-results.tsv).

The component times below are seconds and exclude weight loading, file integrity checks, mastering
and file output. LM timings are medians of four warm trials after one warm-up
with a fresh cache per trial. The other timings use the second of two runs.
Diffusion reuses the text condition.

| Workload | MLX | Rust | Output comparison |
| --- | ---: | ---: | --- |
| Plan prefill, 55 tokens | 0.035 | 0.032 | 27.89 dB for first logits |
| Plan, 50 greedy decode steps | 0.350 | 0.312 | Same first 50 plan tokens observed |
| Music prefill, 94 tokens | 0.042 | 0.045 | Same first music token |
| Music, 500 greedy decode steps | 3.086 | 2.641 | Same first 5 music tokens observed |
| Diffusion, 25 frames | 0.173 | 0.167 | 37.06 dB |
| Decoder, 25 frames | 0.103 | 0.087 | 47.06 dB |
| Diffusion, 768 frames | 0.989 | 0.972 | 37.61 dB |
| Decoder, 768 frames | 3.871 | 2.955 | 53.02 dB |

Trimming unused context reduced the 768-frame Rust decoder time from
3.480 s. The original and trimmed decoders also produced identical samples
on a 225-frame overlap test with a near-duplicate final chunk.

For the sampled runs below, timings include prefill and sampling. Each
runtime used one request, the 4-bit target, loop depth 2, seed 42 and the
reference plan and music sampling presets. Music EOS was disabled. DSpark
used seven text and four music proposals per round. Both runtimes quantize
the BF16 drafter to four bits at load time. Rust reuses the target's
vocabulary weights.

| Sampled workload | MLX without draft | Rust without draft | MLX with draft | Rust with draft |
| --- | ---: | ---: | ---: | ---: |
| 50 plan tokens | 0.422 | 0.319 | 0.273 | 0.180 |
| 500 music tokens | 3.556 | 2.607 | 2.012 | 1.625 |

At these settings Rust took 1.625 seconds for 500 music tokens with
DSpark, about 19% less time than MLX. Single requests opt into speculation
to avoid an extra checkpoint download. CLI queues enable it by default.

The [broader speculative benchmark](ace_music/bench/README.md) measured
30 configurations over five seeds each. Both runtimes generated 27,200
tokens with the same stage budgets. Total elapsed time was 129.35 s for
MLX and 107.00 s for Rust. Rust had a lower median for every configuration
and lower time on 143 of 150 runs. A repeat of eight cases with changed
run order gave a smaller 1.13× speedup. The two implementations use different
random streams, so sampled sequences and acceptance rates differ. The
results cover single-request LM inference on this machine. They do not
establish overall song generation speed or musical quality. Both audio
decoders received the same reference latent.

The [Flash batch sweep](ace_music/bench/BATCHES.md) tested 37 configurations
at queue lengths 1, 2, 3, 4, 5, 8, 12 and 16, with at most four active songs.
It covered all three precisions and loop depths, all LM stages, unequal lengths
and top-k up to 1,000. Both runtimes generated 56,736 tokens over 111 paired
runs. Rust took 133.437 s and MLX took 151.966 s, or 1.139× throughput.
Rust had lower median latency for all 37 configurations and finished sooner
on 104 of 111 pairs. For four 512-token music requests Rust took a median of
3.337 s compared with 4.080 s for MLX. These times exclude the audio stages.

A one-second stereo excerpt from the quick start gave 81.66 dB for the MS2
latent and 73.94 dB for Hissyfilter at strength 0.7. On the identical MLX
latent the BF16 audio tokenizer agreed on 24 of 25 codes. On the deterministic
sine latent it agreed on all 25.

### Reproduce the Flash measurements

Run from the workspace root. The download command is only needed once.
The regular ignored tests include fixed checks against MLX values, a
rank-one adapter calculation, and a one-second end-to-end test that checks
frame counts, finite non-silent stereo output and exact re-decoding.

```sh
cargo run --release --locked -p ace_music -- download --audio-models --draft-text 7
cargo test --release --offline --locked -p ace_music --lib -- --ignored --skip speculative_matrix --skip end_to_end_matrix --nocapture --test-threads=1
ACE_DRAFT=7 cargo test --release --offline --locked -p ace_music --lib -- --ignored --nocapture sampled_benchmark --test-threads=1
ACE_LONG=1 cargo test --release --offline --locked -p ace_music --lib -- --ignored --nocapture compare_ --test-threads=1
```

Without external arrays, diffusion and decoding each use a deterministic input
`sin(0.123 * i)`. For full-array comparisons, set `ACE_FIXTURES` to the
directory of reference files described below. The tests read flat,
little-endian float32 in row-major order. With `ACE_LONG=1`, prepend
`long-` to the three audio filenames. Signal to error ratio uses
`10 log10(sum(reference²) / sum((reference - output)²))`.

- For [language](ace_music/src/lm.rs), use the 4-bit Flash loop at depth 2,
  no speculative decoding, caption `Sparse brushed drums and soft piano`,
  empty lyrics, no reference, ABC off. Build the standard chat with
  `prepare_user_prompt` and `build_chat_prompt`. Start each run with an empty
  cache. Save the last prompt position's first 248,077 logits to
  `ace-logits.f32`. Greedily evaluate one new token at a time and synchronize
  each step. For music, append the literal plan from `music_benchmark` with
  two trailing newlines and restrict the choice to IDs 248077–280844.
- For sampled timings, use the reference's `LoopLMRuntime.load_models(4)`,
  `select_head` and `generate_one` with mlx-dspark 0.21.3. Use the same
  prompt IDs as above, default truncation and repetition settings and
  `no_end=True`. Pass the proposal count explicitly. Synchronize MLX after
  each sequence. The corresponding Rust test is `lm::sampled_benchmark`.
- For [diffusion](ace_music/src/dit.rs), use the same caption, empty lyrics,
  duration 1 or 31 seconds and no other metadata. Use BF16 text encoders,
  codes 0 through N−1, full context, an empty reference, two midpoint
  intervals (four evaluations), scale 1 and no redo. Feed both models
  `numpy.random.default_rng(123).normal(size=(N,128)).astype(numpy.float32)`
  as `ace-noise.f32`. Save the MLX latent as `ace-latent.f32`.
- For [decoding](ace_music/src/decoder.rs), pass that latent to the FP16
  decoder, synchronize, and save `ace-pcm.f32` as interleaved stereo. N is
  25 or 768, yielding 48,000 or 1,474,560 sample frames per channel.
- For audio import, set `ACE_AUDIO_FIXTURES` to a directory containing
  `input.f32` (48,000 stereo frames), `enc.f32` (25 by 128) and `filtered.f32`
  (48,000 stereo frames). The fixture uses the first second of the original
  seed-123 six-second jazz smoke run, signed 24-bit PCM divided by 8,388,608.
  Use MLX `LatentEncoder` on channels-first input, `Hissyfilter.apply_filter`
  on interleaved stereo and `audio_tokenizer.tokenize` on the reference
  latent without caption or lyrics. The test includes codes for the original
  recording. Without these files the tests use built-in MLX samples from
  a stereo sine wave and the codes for a sine latent.

## HTDemucs

The [standalone Rust separator](htdemucs/README.md) and
[audio.cpp](https://github.com/0xShug0/audio.cpp/tree/b677fc9b75177cc4cafb23a0912c0668f74039ee)
used the same [pinned Q8_0 GGUFs](htdemucs/src/releases.rs). Both ran in release
mode on an Apple M3 Max with 48 GiB of memory, macOS 27.3.1 and Rust 1.100.1.
The reference used GGML Metal and Accelerate, with OpenMP disabled as in its
[macOS release build](https://github.com/0xShug0/audio.cpp/blob/b677fc9b75177cc4cafb23a0912c0668f74039ee/.github/workflows/release.yml#L153-L161).

Each pair starts a new process for each implementation. The model files and
system shader caches were warm. Times are seconds. Separation compares
`metrics.wall_ms` with the Rust window loop, including analysis, inference,
synthesis and overlap. Total measures wall time from process launch to exit,
including model loading, decoding and all float WAV writes. Speedup uses
separation time. The last column shows the lowest signal-to-error ratio in
dB across all tracks relative to the audio.cpp **CPU** outputs for that input.
The final Rust Metal rerun after atomic WAV publication matched all 80
previously measured tracks byte for byte.

The inputs were stereo 44.1 kHz PCM16 WAVs. The 2 s and 7.8 s clips are
prefixes of a 10 s ACE render. The 30 s and 60 s clips repeat that render.
The 3 s piano and 4 s vocal prompts used separate ACE renders. The 10.72 s
mix combines recorded speech with synthesized stereo bass tones and noise.
Repeated material tests overlap and throughput. The inputs do not constitute
a listening panel or an independent multitrack music dataset.

### Metal

Medians of three runs per row. The reference ran first, Rust first, then the
reference first. Rust took less time for both separation and total execution
in all 48 pairs.

| Stems | Input | audio.cpp | Rust | Speedup | Total audio.cpp | Total Rust | Min dB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2 s | 0.522 | 0.187 | 2.79× | 1.082 | 0.357 | 44.9 |
| 4 | 3 s piano | 0.509 | 0.173 | 2.94× | 1.092 | 0.353 | 75.4 |
| 4 | 4 s vocal | 0.507 | 0.178 | 2.85× | 1.094 | 0.356 | 58.4 |
| 4 | 7.8 s | 1.006 | 0.304 | 3.31× | 1.592 | 0.468 | 64.8 |
| 4 | 10 s | 0.996 | 0.312 | 3.19× | 1.588 | 0.494 | 65.1 |
| 4 | 10.72 s mix | 1.008 | 0.327 | 3.08× | 1.596 | 0.513 | 62.3 |
| 4 | 30 s | 3.028 | 0.848 | 3.57× | 3.605 | 1.049 | 65.1 |
| 4 | 60 s | 5.513 | 1.507 | 3.66× | 6.134 | 1.735 | 65.0 |
| 6 | 2 s | 0.953 | 0.168 | 5.67× | 1.072 | 0.297 | 48.6 |
| 6 | 3 s piano | 0.952 | 0.169 | 5.63× | 1.076 | 0.299 | 56.6 |
| 6 | 4 s vocal | 0.951 | 0.171 | 5.56× | 1.073 | 0.307 | 51.6 |
| 6 | 7.8 s | 1.899 | 0.308 | 6.16× | 2.086 | 0.465 | 48.4 |
| 6 | 10 s | 1.898 | 0.316 | 6.01× | 2.085 | 0.473 | 53.4 |
| 6 | 10.72 s mix | 1.899 | 0.317 | 5.99× | 2.086 | 0.469 | 44.0 |
| 6 | 30 s | 5.682 | 0.845 | 6.72× | 6.120 | 1.019 | 51.3 |
| 6 | 60 s | 10.386 | 1.486 | 6.99× | 10.653 | 1.698 | 52.7 |

### CPU

One run per row. Rust took less time for both measurements in all 16 pairs. These single runs are indicative. Some overlapped other validation work.

| Stems | Input | audio.cpp | Rust | Speedup | Total audio.cpp | Total Rust | Min dB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2 s | 3.803 | 1.769 | 2.15× | 3.871 | 2.139 | 69.1 |
| 4 | 3 s piano | 3.790 | 1.785 | 2.12× | 4.125 | 1.899 | 88.4 |
| 4 | 4 s vocal | 3.804 | 1.802 | 2.11× | 4.126 | 1.934 | 85.6 |
| 4 | 7.8 s | 7.600 | 3.478 | 2.19× | 7.671 | 3.594 | 85.2 |
| 4 | 10 s | 7.555 | 3.550 | 2.13× | 7.627 | 3.671 | 86.6 |
| 4 | 10.72 s mix | 7.629 | 3.658 | 2.09× | 7.705 | 3.779 | 88.4 |
| 4 | 30 s | 22.533 | 10.594 | 2.13× | 22.615 | 10.744 | 86.5 |
| 4 | 60 s | 41.357 | 19.417 | 2.13× | 41.455 | 19.600 | 86.7 |
| 6 | 2 s | 3.244 | 1.653 | 1.96× | 3.308 | 1.744 | 87.2 |
| 6 | 3 s piano | 3.265 | 1.673 | 1.95× | 3.615 | 1.780 | 85.8 |
| 6 | 4 s vocal | 3.276 | 1.706 | 1.92× | 3.626 | 1.815 | 79.3 |
| 6 | 7.8 s | 6.388 | 3.362 | 1.90× | 6.460 | 3.462 | 75.8 |
| 6 | 10 s | 6.466 | 3.493 | 1.85× | 6.535 | 3.595 | 76.2 |
| 6 | 10.72 s mix | 6.474 | 3.425 | 1.89× | 6.544 | 3.527 | 70.6 |
| 6 | 30 s | 19.610 | 10.197 | 1.92× | 19.699 | 10.532 | 76.0 |
| 6 | 60 s | 36.449 | 18.620 | 1.96× | 36.603 | 18.828 | 76.9 |

### Signal checks

Signal-to-error ratio is `10 log10(sum(reference²) / sum((test − reference)²))`
over both channels with no time shift or gain adjustment. Rust Metal achieved
at least 43.96 dB and Rust CPU at least 69.08 dB against audio.cpp CPU.
Against audio.cpp Metal directly, the weakest match was 14.41 dB on a
quiet six-stem drum output. The audio.cpp CPU and Metal versions also differed by 14.41 dB on that track. The largest RMS difference over all tracks was
−81.77 dBFS. Vocal agreement was at least 38.09 dB. The two Metal backends'
reconstruction ratios for the sum of the stems against the mix differed by
less than 0.03 dB. These comparisons measure numerical agreement. The CPU
result is a reference calculation and can itself contain separation errors.

The clean speech track provided an independent target. Its ratio was 5.66 dB
before extraction. Both implementations reached 22.65 dB with four stems and
18.92 dB with six. In the ACE 48 kHz path, Parakeet recognized all 33 words
identically after case and punctuation normalization. Median absolute change
in word start time was 0 ms, mean 7.3 ms and maximum 80 ms relative to the
clean recording. This test does not establish recognition accuracy for singing.

ACE exported all ten tracks, reused the cached vocal, recovered a damaged
cache file and produced identical reference codes and latents when given the
same vocal directly. The six-stem path completed a 4 s voice-conditioned
render with supplied passage lyrics. A Metal-only build without `stems` or
`covers` completed an ordinary 3 s render. A build with only `stems` exported 48 kHz vocals on the CPU.

### Reproduce the comparison

Build the reference at the revision above in a separate checkout.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAUDIOCPP_MODEL_SET=custom \
  -DAUDIOCPP_MODELS=htdemucs,htdemucs_6stems -DENGINE_ENABLE_METAL=ON \
  -DENGINE_ENABLE_OPENMP=OFF -DGGML_OPENMP=OFF
cmake --build build --target audiocpp_cli -j 12
```

From this workspace, set `cpp` to that `build/bin/audiocpp_cli` executable
and `input` to a 44.1 kHz stereo PCM16 WAV you may use. Run the following
commands with both checkpoints cached. Use `--backend metal` on both CLIs
for GPU timing. Keep the CPU reference files for the numerical test.

```sh
cargo build --release --offline --locked -p htdemucs
ht=target/release/htdemucs
root=models/audio-cpp--audio.cpp-gguf/6cfb9fb92f11caa4c99665eff95f9ed44daad818
fix=outputs/htdemucs-check
mkdir -p "$fix/4" "$fix/6"
cp "$input" "$fix/input.wav"
for n in 4 6; do
  family=htdemucs
  model=htdemucs
  file=HTDemucs-GGUF/htdemucs-q8_0.gguf
  if [ "$n" = 6 ]; then
    family=htdemucs_6stems
    model=htdemucs-6s
    file=HTDemucs-6stems-GGUF/htdemucs-6stems-q8_0.gguf
  fi
  time "$cpp" --task sep --family "$family" --model "$root/$file" --backend cpu \
    --audio "$fix/input.wav" --out-dir "$fix/$n" --out-format float32 --metrics
  time "$ht" separate "$fix/input.wav" --model "$model" --backend cpu \
    --out "$fix/rust-$n" --local-files-only
done
HTDEMUCS_FIXTURES="$fix" cargo test --release --offline --locked -p htdemucs \
  --lib compare_stems -- --ignored --nocapture
```

Add `--no-default-features` before `--lib` for a CPU-only Rust comparison.
For each track the regression test limits mean square error to 0.001 times
reference mean square plus 1e−10 to accommodate near-silent signals.

## MOSS-SoundEffect v2

The [standalone generator](moss_sfx/README.md) and
[audio.cpp](https://github.com/0xShug0/audio.cpp/tree/b677fc9b75177cc4cafb23a0912c0668f74039ee/src/models/moss_soundeffect)
ran in release mode on an Apple M3 Max with 48 GB of unified memory. Both
used Metal, the same [pinned GGUF files](moss_sfx/src/releases.rs) and the
full 30-second latent window. Each measurement includes process startup,
model loading and mono 48 kHz float WAV output. Rust also verified all
checkpoint bytes. The downloads were complete and the Metal shader caches
were warm. The processes ran separately. These are single measurements
per cell, so short runs are sensitive to startup variation.

| Effect | Clip (s) | Steps | CFG | Shift | Rust Q8 (s) | C++ Q8 (s) | Rust BF16 (s) | C++ BF16 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| click | 0.1 | 1 | 1 | 5 | 1.72 | 2.47 | 2.27 | 4.28 |
| rain | 1 | 2 | 4 | 5 | 2.91 | 3.76 | 3.51 | 5.81 |
| wind | 3 | 4 | 1 | 2.5 | 3.07 | 4.28 | 3.65 | 6.43 |
| glass | 5 | 8 | 4 | 5 | 8.34 | 10.36 | 8.94 | 11.93 |
| surf | 10 | 12 | 3 | 4 | 11.40 | 13.93 | 11.84 | 15.96 |
| train | 15 | 6 | 1 | 5 | 4.33 | 4.78 | 4.94 | 6.83 |
| storm | 30 | 4 | 6 | 7 | 5.63 | 6.81 | 6.16 | 8.33 |
| birds | 2.5 | 32 | 4 | 5 | 27.33 | 33.72 | 27.82 | 34.22 |
| default | 10 | 100 | 4 | 5 | 82.78 | 101.26 | 83.22 | 105.36 |

| Format | Total Rust (s) | Total audio.cpp (s) | End-to-end speedup | Generation speedup |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 | 147.52 | 181.37 | 1.10–1.44× | 1.15–1.45× |
| BF16 | 152.34 | 199.14 | 1.23–1.89× | 1.14–1.49× |

Speedup is audio.cpp time divided by Rust time. Generation uses each CLI's
`session.wall_ms` and excludes startup and file output. All 36 WAV files
had the expected sample rate, channel count and length, with finite,
nonzero output. The benchmarks used single prompts. The train prompt was
in Chinese. Glass and storm used nonempty negative prompts. Guidance of 1
skips the negative pass. The default case is a creek with seed 0.

Rust caches projected text keys and values across steps. It accounts for
repeated padding with one weighted attention entry. An empty negative
prompt therefore needs only one precomputed cross-attention result per
layer. Metal fuses conversion to half precision into GELU and layer
normalization and reuses temporary buffers. The DAC processes overlapping
tiles and only decodes frames that can affect the requested clip.

### MOSS quality checks

The original [OpenMOSS pipeline](https://github.com/OpenMOSS/MOSS-TTS/tree/4cf2dab88fc8711aef93089b3b75c0ae07373e47/moss_soundeffect_v2)
and [original weights](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0/tree/e35df4d82fbe87fcd5d14e5d100e349c0c3c076d)
provided the reference. The two-step PyTorch CPU rain fixture matched
all 22 text token IDs and all 192,000 noise values. Cosine similarities
for the Metal implementation were

| Format | Text context | Final latent | DAC on common latent | End-to-end waveform |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 | 0.999453 | 0.996491 | 1.000000 | 0.984789 |
| BF16 | 0.999756 | 0.996454 | 1.000000 | 0.985749 |

A second comparison ran the original diffusion model using PyTorch MPS
BF16 autocast, with CPU text encoding and FP32 DAC decoding. It used the
same noise, duration, guidance and seed as Rust. The table shows raw
waveform cosine and magnitude STFT cosine without time alignment, gain
adjustment or silence removal.

| Effect | Q8 waveform | Q8 STFT | BF16 waveform | BF16 STFT |
| --- | ---: | ---: | ---: | ---: |
| rain | 0.99578 | 0.99699 | 0.99748 | 0.99838 |
| glass | 0.94537 | 0.97389 | 0.96318 | 0.98206 |
| birds | 0.99366 | 0.99619 | 0.99821 | 0.99893 |
| default | 0.99640 | 0.99830 | 0.99949 | 0.99972 |

The largest difference was the glass transient. Mixed precision and
quantization change the diffusion trajectory. These comparisons measure
signal similarity on specific prompts. They do not demonstrate bitwise
identity, listener preference or equivalence to the CUDA backend.
The [validation instructions](moss_sfx/VALIDATION.md) include all prompts,
settings, reference adaptations and reproduction commands.

## Breeze TTS 2

Measured on Apple M3 Max, macOS 27.3.1, rustc 1.100.1, release mode.
The [BreezeBlue source](https://github.com/breezeblue-ai/breeze-tts/tree/a43d19e718b322e1cb3b2aa66f6d37d7945f4b21)
and Rust used the [same checkpoint](breeze_tts/src/releases.rs), revision
`3e28c5151381a722f1d8661b4118c298caa77aa4`. The source used Python 3.13,
PyTorch 2.9.1, Transformers 4.57.3 and eight Torch CPU threads. Load
`BreezeForConditionalGeneration` with eager attention and call
`.to(torch.float32).eval()` on the whole model. Requesting FP32 at load
alone left the text encoder in BF16, causing a projection dtype error.

Use `update_generation_config_for_breeze`, the S0 templates and
`prepare_inputs`. Time `model.generate` with `output_audio=False`,
`max_new_tokens=3`, `do_sample=False`, `depth_decoder_do_sample=False`,
repetition penalty 1.1 and seed 42. Measure prompt encoding through the
last generated codebook, excluding tokenizer preparation in Python,
model loading, warmup and waveform decoding. Rust includes tokenization.
The values below are medians in seconds with ranges after discarding one
warmup for each prompt.

| Prompt | Runs | PyTorch CPU | Rust CPU | Rust Metal |
| --- | ---: | ---: | ---: | ---: |
| Hello world! | 5 | 1.389 (1.366–1.453) | 1.187 (1.173–1.209) | 0.248 (0.239–0.249) |
| (sigh) Hello. with “Speak clearly.” and CFG 4 | 3 | 5.072 (5.063–5.083) | 2.899 (2.898–2.928) | 0.401 (0.396–0.402) |

The [checkpoint test](breeze_tts/tests/inference.rs) checks all 240
greedy output IDs across five three-frame cases. These include the
two prompts above, Chinese with an inline vocal event, cloning and
direction. The last two cases use a fixed two-frame reference code
matrix in place of audio encoding. Both Rust backends matched all IDs.
The tests also check streamed samples against full decoding to 1e-4.

For a separate end-to-end measurement, the warmed Metal path generated
“Good morning. Welcome to the show.” with seed 42 and default sampling.
The three runs returned 57,600 mono samples each at 24 kHz. First audio
arrived after 150, 171 and 169 ms, with real-time factors of 0.892,
0.901 and 0.892 respectively. These include decoding and exclude setup.
The local Mac cannot run the reference CUDA graphs. The measurements
establish CPU code-generation performance for these inputs only.
The published H100 streaming results use different hardware and precision.

```sh
cargo run --release --offline --locked -p breeze_tts -- download
BREEZE_BACKEND=cpu cargo test --release --offline --locked -p breeze_tts \
  --no-default-features --test inference -- --ignored --nocapture --test-threads=1
BREEZE_BACKEND=metal cargo test --release --offline --locked -p breeze_tts \
  --test inference -- --ignored --nocapture --test-threads=1
```

## Nemotron 3 Diarization

[Reproduction instructions](nemotron_diarization/README.md#reference-tests)
use the FP32 checkpoint at `52a432672732425e4c19765b9fec9b5810e6f4ba` and
the same audio and NeMo probability tensors as Transformers revision
`bca8e2bce57fcb10b418a54c37b8585d35449c16`. All eight speakers were checked
at 10 ms resolution. The reference uses absolute tolerance 0.001 and excludes
the last eight frames because end padding changes the final convolution's
right neighbor. A separate check includes those frames. All 180,160
binary activity decisions at the default threshold of 0.5 agreed with
the reference on both backends.

| Fixture | Frames | Max absolute error, CPU | Max absolute error, Metal |
| --- | ---: | ---: | ---: |
| Offline excerpt | 3,000 | 0.00000626 | 0.00000716 |
| Offline conversation | 9,760 | 0.00001658 | 0.00001705 |
| Low-latency conversation | 9,760 | 0.00001404 | 0.00001404 |

The [benchmark](nemotron_diarization/examples/diarization_bench.rs) used
an Apple M3 Max and a release build. Each measurement is the median of
three runs after one warmup. The input was the 97.6 s mono conversation,
batch size one. Times include feature extraction, encoder, classifier and
cache updates through final logits. Audio decoding, loading, segment
formatting and ASR are excluded. Cached verification and loading took
0.160 s on CPU and 0.305 s on Metal.

| Backend | Offline | Audio seconds/s | Low latency | Audio seconds/s |
| --- | ---: | ---: | ---: | ---: |
| Accelerate | 0.739 s | 132.1 | 15.085 s | 6.5 |
| Metal + Accelerate | 0.110 s | 884.7 | 2.416 s | 40.4 |

The Metal encoder batches the 31 layers into one command buffer per step
and keeps attention output in FP32. Low latency emits 720 ms per step
with 320 ms of look-ahead. The timing measures compute on buffered input
and excludes waiting for live samples.

The workspace prohibits executing model source code. The comparison uses
the upstream test data for numerical parity. There is no matched Transformers
wall-clock measurement. [NVIDIA's published speeds](https://huggingface.co/nvidia/Nemotron-3-Diarization#inference-speed-evaluation)
use NeMo, BF16 and an RTX PRO 5000.

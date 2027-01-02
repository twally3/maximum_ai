# Nemotron 3 Diarization

Identify when up to eight speakers talk, including simultaneous speech. Speaker
IDs start at zero in order of first arrival and are local to a recording.
The Rust library and CLI run on macOS using the system SDK, Accelerate and
optionally Metal. Run these commands from the workspace root.

## Build and run

Try the [three bundled recordings](examples/fixtures/README.md) or substitute
your own file. The synthetic speech was generated with Breeze TTS 2 by
BreezeBlue for **research and non-commercial use only**. You can run these
examples without installing Breeze or downloading its weights.

```sh
cargo build --offline --locked --release -p nemotron_diarization
clip=nemotron_diarization/examples/fixtures/dialogue.wav
cargo run --release -p nemotron_diarization -- "$clip"
cargo run --release -p nemotron_diarization -- "$clip" --asr --json
```

Building needs no weights. The first run downloads the diarization checkpoint
and prints six alternating intervals, beginning with speaker 0 at about
0.29–2.18 seconds. Adding `--asr` downloads Parakeet and labels the words
in each speaker's turn. Use the [Cargo examples](#cargo-examples) to try
overlapping speech and a four-speaker stream.

File input goes through Core Audio for mono conversion and resampling.
For repeatable timing, use mono 16 kHz PCM16 or float32 WAV. Compressed
formats can include decoder delay and trailing padding. Text rows contain
start and end in seconds and the speaker label. With `--json`, the output
object contains a `segments` array with `Start`, `End` and `Speaker` fields.
Intervals include the start and exclude the end. Diagnostics go to stderr.

- `--mode` defaults to `offline` for files. The table below lists all profiles.
- `--threshold` accepts a probability from 0 to 1. A speaker is active when
  the sigmoid of its logit strictly exceeds the threshold, by default 0.5.
- `--backend auto` uses Metal when available. Use `cpu` to select Accelerate
  or `metal` to require GPU support.
- Omit `--asr` to return only speaker intervals. A bare `--asr` transcribes
  the file with Parakeet if compiled, otherwise Nemotron. Choose explicitly
  with `--asr parakeet` or `--asr nemotron`.
- `--language` selects a Nemotron prompt, default `auto`. Only the selected
  recognizer loads ASR weights. It inherits `--backend` and `--local-files-only`.
  Run `--help` to see the options in the current build.

In JSON, the optional `words` array adds `Text` to the interval fields. The recognizer
transcribes the mix once. Each word gets the speaker with the largest sum
of above-threshold probabilities weighted by the time shared with each frame.
Ties favor the lower ID. A word with no active speaker gets `null` (`unknown`
in text). The diarization intervals retain overlaps. Single-stream ASR can
miss overlapping words, and timestamp drift can affect speaker attribution.

## Cargo features

The default build enables `metal` and `parakeet`. Cargo features are additive.
Use `--no-default-features` to exclude Parakeet when selecting Nemotron.
The `metal` feature forwards GPU support only to the enabled recognizers.

| Recognizers | Accelerate only | With Metal | Bare `--asr` |
| --- | --- | --- | --- |
| Parakeet | `--no-default-features --features parakeet` | Default build | Parakeet |
| Nemotron | `--no-default-features --features nemotron` | `--no-default-features --features metal,nemotron` | Nemotron |
| Both | `--no-default-features --features parakeet,nemotron` | `--features nemotron` | Parakeet |
| Neither | `--no-default-features` | `--no-default-features --features metal` | Unavailable |

Pass Cargo flags before the `--` separator. The first command below builds
only Nemotron ASR. The second builds both and overrides the default for
one file. The third runs CPU diarization without either recognizer.

```sh
clip=nemotron_diarization/examples/fixtures/dialogue.wav
cargo run --release -p nemotron_diarization --no-default-features --features metal,nemotron -- "$clip" --asr --language en-US
cargo run --release -p nemotron_diarization --features nemotron -- "$clip" --asr nemotron
cargo run --release -p nemotron_diarization --no-default-features -- "$clip"
```

The library exposes `Recognizer::Parakeet(&model)` with `parakeet` and
`Recognizer::Nemotron { model: &model, language: "auto" }` with `nemotron`.
Both variants borrow a loaded ASR model. With neither feature, `Recognizer`
is absent and the full diarization API remains available. All three WAVs work in
standalone builds.

## Streaming

| Mode | Scored per step | Look-ahead | Nominal input buffer |
| --- | ---: | ---: | ---: |
| `offline` | 27.20 s | 3.20 s | 30.40 s |
| `low_latency` | 720 ms | 320 ms | 1.04 s |
| `very_low_latency` | 480 ms | 160 ms | 640 ms |
| `ultra_low_latency` | 240 ms | 80 ms | 320 ms |

Use `-` for a stream of raw, signed little-endian PCM16 samples at 16 kHz,
one channel, without a WAV header. This defaults to `low_latency`. Each
completed interval is printed immediately in end-time order. With `--json`
each line is a single segment. EOF flushes open intervals. ASR needs a file.

```sh
# Skip the 44-byte PCM header of this specific fixture.
tail -c +45 nemotron_diarization/examples/fixtures/group.wav | \
  cargo run --release -p nemotron_diarization -- - --mode very_low_latency --json
```

The library accepts arbitrary blocks of mono float samples. Each call emits
only newly scored 10 ms frames. The centered 400-sample window requires
40 samples beyond the nominal input buffer. Use `Mode::first_chunk_samples`
for the exact first step. The stream retains bounded audio history, a FIFO
and an arrival-order speaker cache. A new stream starts a new recording.

```rust
use nemotron_diarization::{Mode, Model, Result, Segmenter};

fn replay(model: &Model, audio: &[f32]) -> Result<()> {
    let mut stream = model.stream(Mode::LowLatency);
    let mut segments = Segmenter::new(0.5)?;
    for block in audio.chunks(320) {
        for interval in segments.feed(&stream.feed(block)?) {
            println!("{interval:?}");
        }
    }
    for interval in segments.feed(&stream.finish()?).into_iter().chain(segments.finish()) {
        println!("{interval:?}");
    }
    Ok(())
}
```

For complete recordings, `Model::diarize` returns sorted offline intervals.
`Model::logits` returns eight independent scores per complete 10 ms hop.
Use `probabilities` for the sigmoid and `segments` to change the threshold.
Incomplete final stacks of eight frames are padded internally.

## Cargo examples

Run any example with no input path to use its [bundled fixture](examples/fixtures/README.md).
The JSON files beside the WAVs describe the script and estimated turn times.
Only the WAV enters the model.

| Example | Default recording | What to look for |
| --- | --- | --- |
| [`diarize`](examples/diarize.rs) | dialogue | Two voices take six turns on their way to the station. |
| [`diarize_stream`](examples/diarize_stream.rs) | group | Replay the museum conversation in 20 ms blocks. Closed intervals appear in completion order. |
| [`overlapping_speech`](examples/overlapping_speech.rs) | overlap | Find the three interruptions and count each simultaneous frame once. |
| [`speaker_activity`](examples/speaker_activity.rs) | group | Read a terminal timeline with a row per active speaker and 100 ms per column. |
| [`compare_modes`](examples/compare_modes.rs) | overlap | Compare speaker counts, overlap duration and the fraction of 10 ms frames with the same active speakers as offline, including silence. |
| [`speaker_words`](examples/speaker_words.rs) | dialogue | Print each recognized word with its start time and speaker. Requires ASR. |
| [`speaker_transcript`](examples/speaker_transcript.rs) | group | Group consecutive words from the same speaker into readable turns. Requires ASR. |
| [`diarization_bench`](examples/diarization_bench.rs) | group | Time all four modes with a cached checkpoint, one warmup and three measured runs each. |

### Detect interruptions without ASR

```sh
cargo run --release -p nemotron_diarization --no-default-features --example overlapping_speech
cargo run --release -p nemotron_diarization --example compare_modes
cargo run --release -p nemotron_diarization --example speaker_activity -- nemotron_diarization/examples/fixtures/overlap.wav
```

For the 22.10 s observatory recording, offline inference on CPU produced

```text
12.61–13.28 s  speaker_0 + speaker_1
17.08–17.42 s  speaker_0 + speaker_1
19.94–20.96 s  speaker_0 + speaker_1
Overlap: 2.03 s (9.2% of scored audio)
```

The [script](examples/fixtures/overlap.json) estimates 2.14 s of overlap from
the isolated lines. The difference includes uncertainty at speech boundaries.
The mode comparison measures agreement with offline inference. It does not
measure accuracy against human annotations.

### Choose the input, mode or recognizer

The [shared loader](examples/common/mod.rs) accepts an optional audio path,
`--backend auto|cpu|metal`, `--local-files-only` and `--help`. It uses Core Audio
to downmix and resample, so you can pass a 24 kHz Breeze recording directly.
The stream example defaults to `low_latency` and accepts the same `--mode` values
as the CLI. The benchmark always requires cached weights.

```sh
cargo run --release -p nemotron_diarization --example diarize
cargo run --release -p nemotron_diarization --example diarize_stream -- --mode very_low_latency
cargo run --release -p nemotron_diarization --example speaker_words
cargo run --release -p nemotron_diarization --example speaker_transcript
cargo run --release -p nemotron_diarization --no-default-features --features metal,nemotron --example speaker_transcript
cargo run --release -p nemotron_diarization --example diarization_bench -- --backend metal
```

Both ASR examples prefer Parakeet when both recognizers are compiled.
Use the Nemotron-only build above to compare the group transcript. For
example, a word timestamp that falls in a gap between speakers appears as
`unknown`. For runtime selection with both recognizers, use the CLI.

## Checkpoint and license

[Release pins](src/releases.rs) cover the FP32 safetensors file (397 MB)
and both configurations from [NVIDIA revision 52a4326](https://huggingface.co/nvidia/Nemotron-3-Diarization/tree/52a432672732425e4c19765b9fec9b5810e6f4ba).
The [checkpoint resolver](../checkpoints/README.md) checks SHA-256 on
download and reuse. The implementation uses the geometry and cache policy
of this exact release. Extra weight files and shard indexes are ignored.
Use `download` to populate the cache, `--local-files-only` to prohibit
downloads, `--model` for a verified directory under `models/`, and
`--revision` to require the pinned commit.

```sh
cargo run --release -p nemotron_diarization -- download
cargo run --release -p nemotron_diarization -- nemotron_diarization/examples/fixtures/group.wav --local-files-only
```

The code is Apache 2.0. The three example WAVs are excluded from that license.
See the [fixture terms and provenance](examples/fixtures/README.md#license)
and the [BreezeBlue license](examples/fixtures/LICENSE).

NVIDIA distributes the weights separately under
[OpenMDW 1.1](https://openmdw.ai/license/1-1/). See the [third-party
notices](../THIRD_PARTY_NOTICES.md#nemotron-3-diarization) for attribution
and the separate [Nemotron](../nemotron/README.md) and
[Parakeet](../parakeet/README.md) releases for ASR.

## Tests

The standard tests need neither weights nor network access. Run the
default build and every combination in isolation so that other workspace
members cannot enable features on shared dependencies.

```sh
cargo test --offline --locked -p nemotron_diarization --all-targets
for features in "" metal parakeet nemotron metal,parakeet metal,nemotron parakeet,nemotron metal,parakeet,nemotron
do
  cargo test --offline --locked -p nemotron_diarization --all-targets --no-default-features --features "$features" || exit 1
done
```

The standard fixture test validates WAV format, duration, speaker counts and
overlap timing against the scripts. After caching the checkpoint, run the
fixture inference test to check all three recordings, including each
interruption. The separate `stream_boundaries` test uses the short Parakeet clip.
The `word_attribution` test checks each compiled recognizer and only needs
the corresponding ASR checkpoints. It is omitted in standalone builds.
Run the CLI with the matching `--asr` options once to cache the weights.

```sh
cargo test --offline --locked --release -p nemotron_diarization --test fixtures -- --include-ignored
cargo test --offline --locked --release -p nemotron_diarization --test inference stream_boundaries -- --ignored
cargo test --offline --locked --release -p nemotron_diarization --test inference word_attribution -- --ignored
cargo test --offline --locked --release -p nemotron_diarization --features nemotron --test inference word_attribution -- --ignored
```

## Reference tests

The [Transformers integration tests](https://github.com/huggingface/transformers/blob/bca8e2bce57fcb10b418a54c37b8585d35449c16/tests/models/nemotron3_diarization/test_modeling_nemotron3_diarization.py)
compare against stored NeMo probabilities. The commands below use the same
fixtures. FFmpeg is used only to prepare the optional test WAV, preserving
the gapless 1,561,600-sample decode. Core Audio returned 1,563,264 samples
for this MP3 on the test machine.

```sh
mkdir -p outputs
curl -fL https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/diarization_example.mp3 -o outputs/diarization_example.mp3
curl -fL https://huggingface.co/buckets/hf-internal-testing/nemotron3-diarization-integration-test/resolve/expected_probabilities.safetensors -o outputs/expected_probabilities.safetensors
shasum -a 256 -c <<'HASHES'
a5fe24b583734f019b658b5038adca39fbdb7bd70e85878e0861d2c5be046e16  outputs/diarization_example.mp3
5986f3385a4dbec9b54a3944b6871cd62ee50e99ecefa387754e396915cce6c9  outputs/expected_probabilities.safetensors
HASHES
ffmpeg -i outputs/diarization_example.mp3 -c:a pcm_f32le outputs/reference.wav
cargo test --offline --locked --release -p nemotron_diarization --test inference reference_cpu -- --ignored --nocapture
cargo test --offline --locked --release -p nemotron_diarization --test inference reference_metal -- --ignored --nocapture
cargo run --offline --locked --release -p nemotron_diarization --example diarization_bench -- outputs/reference.wav metal
```

Use `cpu` as the final argument for Accelerate. See the [baseline](../BASELINE.md#nemotron-3-diarization)
for measurements, tolerance and exclusions.

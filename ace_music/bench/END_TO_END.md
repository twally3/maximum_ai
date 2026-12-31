# ACE Music from caption to mastered WAV

This report records the original Q4 baseline at `9c0b2a6`. See the [Q4, Q8 and BF16 follow-up](PRECISIONS.md) for the optimized implementation, individual trials and Q4 regression checks.

On a 48 GiB M3 Max, Rust delivered **1.320× MLX throughput** across 20 workloads with three seeds each. It finished sooner in **60 of 60 paired runs** and delivered more audio per wall second in each pair. Both used speculative decoding. The smallest median lead was 1.161× for eight two-second songs. The largest was 1.612× for four four-second songs with fixed windows.

Each runtime generated 204 songs. Rust wrote 2,080.52 seconds of audio in 782.70 seconds (2.66× real time). MLX wrote 2,075.00 seconds in 1,030.74 seconds (2.01× real time). Rust used 24.1% less wall time. The [raw timings](end-to-end-results.tsv) include stage times and a list of 25 Hz frame counts per song for each backend.

| Stage | MLX seconds | Rust seconds | Time saved |
|---|---:|---:|---:|
| Composition | 388.601 | 310.297 | 20.2% |
| Rendering | 598.901 | 461.635 | 22.9% |
| Mastering and WAV | 43.242 | 10.767 | 75.1% |
| Total | 1,030.744 | 782.699 | 24.1% |

## Paired timings

Each row reports the median elapsed seconds for the entire queue. **Time ratio** divides MLX time by Rust time. **Throughput** divides Rust's median audio seconds per wall second by MLX's. **Wins** counts lower Rust times. The solver column shows intervals. Midpoint evaluates twice per interval and AB3 uses a midpoint start. Scale above one enables guidance.

| Case | Songs × seconds | Mode | Solver | Scale | ABC | MLX s | Rust s | Time ratio | Throughput | Wins |
|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|
| solo | 1 × 2 | whole | euler × 2 | 1 | no | 1.804 | 1.321 | 1.365× | 1.365× | 3/3 |
| duet | 2 × 4 | whole | midpoint × 4 | 1 | no | 5.053 | 4.327 | 1.168× | 1.168× | 3/3 |
| trio | 3 × 6 | whole | ab3 × 4 | 1 | no | 8.749 | 6.430 | 1.361× | 1.361× | 3/3 |
| quartet | 4 × 8 | whole | euler × 4 | 1 | no | 11.524 | 9.369 | 1.230× | 1.230× | 3/3 |
| guided | 1 × 12 | whole | midpoint × 4 | 2 | no | 6.607 | 5.428 | 1.217× | 1.217× | 3/3 |
| queue | 5 × 3 | whole | euler × 2 | 1 | no | 7.990 | 6.622 | 1.207× | 1.207× | 3/3 |
| eight | 8 × 2 | whole | ab3 × 3 | 1 | no | 11.902 | 10.249 | 1.161× | 1.161× | 3/3 |
| sixteen | 16 × 1 | whole | euler × 2 | 1 | no | 18.388 | 15.582 | 1.180× | 1.180× | 3/3 |
| score | 2 × 6 | whole | midpoint × 4 | 1 | yes | 16.477 | 11.571 | 1.424× | 1.424× | 3/3 |
| quality | 1 × 8 | whole | midpoint × 16 | 1 | yes | 12.381 | 10.588 | 1.169× | 1.169× | 3/3 |
| wide | 2 × 16 | whole | euler × 8 | 1.5 | no | 14.763 | 12.439 | 1.187× | 1.187× | 3/3 |
| long | 1 × 30 | whole | ab3 × 15 | 1 | no | 13.039 | 10.717 | 1.217× | 1.217× | 3/3 |
| fixed | 4 × 4 | fixed | euler × 4 | 1 | no | 10.373 | 6.437 | 1.612× | 1.612× | 3/3 |
| default | 1 × 6 | stream | midpoint × 16 | 1 | yes | 16.529 | 10.536 | 1.569× | 1.569× | 3/3 |
| adaptive | 2 × 16 | stream | ab3 × 4 | 1 | no | 17.565 | 12.004 | 1.463× | 1.463× | 3/3 |
| overlap | 1 × 36 | fixed | midpoint × 4 | 2 | no | 19.976 | 15.499 | 1.289× | 1.315× | 3/3 |
| minute | 1 × 60 | stream | euler × 4 | 1 | no | 25.087 | 18.496 | 1.356× | 1.360× | 3/3 |
| ensemble | 8 × 12 | whole | euler × 4 | 1 | no | 30.679 | 24.439 | 1.255× | 1.255× | 3/3 |
| multiwindow | 4 × 32 | fixed | midpoint × 2 | 1 | no | 43.684 | 31.546 | 1.385× | 1.389× | 3/3 |
| extended | 1 × 120 | stream | ab3 × 4 | 1 | no | 49.598 | 37.605 | 1.319× | 1.320× | 3/3 |

The durations above are requested budgets. Sampling uses different random streams and can produce different plans, score lengths and end tokens. The 49 pairs with identical per-song lengths produced 1,089 seconds of audio on each backend. Rust took 488.67 seconds and MLX took 638.60 seconds, giving Rust 1.307× throughput. The other 11 pairs remain in the totals. The biggest difference came from the second row of the four-song, 32-second queue with starting seed 2060. MLX generated 653 frames and Rust generated 800.

The closest individual pair was `quality` with seed 1051, at 10.764 seconds in Rust and 10.864 in MLX. A difference this small can fall within run-to-run variation. These measurements describe this workload mix and machine. They do not establish identical audio, comparative musical quality or a per-seed guarantee.

## Fixed-length controls

These additional single-song runs use seed 42 and suppress early end tokens in both runtimes. Rust took 71.15 seconds and MLX took 94.70 seconds for exactly 216 seconds of audio. These checks are separate from the three-seed totals above.

| Case | Songs × seconds | Mode | Solver | Scale | ABC | MLX s | Rust s | Time ratio | Throughput | Wins |
|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|
| exact-overlap | 1 × 36 | fixed | midpoint × 4 | 2 | no | 19.954 | 15.177 | 1.315× | 1.315× | 1/1 |
| exact-minute | 1 × 60 | stream | euler × 4 | 1 | no | 24.855 | 18.441 | 1.348× | 1.348× | 1/1 |
| exact-extended | 1 × 120 | stream | ab3 × 4 | 1 | no | 49.890 | 37.527 | 1.329× | 1.329× | 1/1 |

## What the timer covers

This measures the two resident libraries on the same [48 GiB M3 Max and pinned Flash release](../../BASELINE.md#ace-music-v1-flash). Each queue starts from captions, optional lyrics, controls and fresh LM state. Neither runtime receives a saved plan, score, music tokens, latent or audio. Each writes one mastered 48 kHz stereo 24-bit WAV per song. Both runtimes use the following stages in order.

1. Compose the plans, apply duration and language controls, optionally write ABC and sample 25 Hz music tokens. DSpark runs against the four-bit loop LM at depth two. Plan/ABC/music proposal caps are 7/7/4 for one or two active songs and 4/7/3 for three or four. Each backend uses its own scheduler for corrections and resumed stages.
2. Render each song in request order. This includes text conditioning, BF16 diffusion, FP16 decoding, inverse STFT, waveform assembly and window crossfades. Whole-song rendering uses full context. Fixed windows start at 768 frames. Adaptive streaming starts at 256 frames. Both windowed modes advance by 512 with up to 256 frames of overlap and 16 revised frames. MLX masks unused positions in its 768-frame streaming pass. Rust runs the valid extent.
3. Compute listening gain, oversampled limiting and PCM conversion, then finish the WAV files. The timer stops after the final file is closed and renamed. File removal and benchmark assertions are outside the timer.

A queue of 16 uses four groups of four. The runtimes never share the GPU concurrently. They load models before timing and first complete a one-second unscored whole-song Euler warm-up with two steps. They can reuse text embeddings within the process. Each timing is wall time for a complete queue. Setup, model verification, downloads, CLI or service startup, JSON session archives and time to first audio are outside this measurement. There is no guarantee for other chips, precisions, renderers or unmeasured combinations.

## Reproduce

From the workspace root with the [verified checkpoints](README.md#reproduction) already cached, run the [Rust harness](end_to_end.rs).

```sh
cargo test --offline --release --locked -p ace_music --lib end_to_end_matrix -- --ignored --nocapture --test-threads=1
```

The default runs every row for seeds 42, 1051 and 2060. Set `ACE_BITS=4` (default), `8` or `16` to select Q4, Q8 or BF16 for both the language model and DSpark. To run the same set of trials as this report, use the following selectors.

```sh
export ACE_CASES=$(awk 'NR > 1 && $9 == 0 { print $1 }' ace_music/bench/end-to-end.tsv | paste -sd, -)
cargo test --offline --release --locked -p ace_music --lib end_to_end_matrix -- --ignored --nocapture --test-threads=1
unset ACE_CASES
ACE_CASES=exact-overlap,exact-minute,exact-extended ACE_RUNS=1 \
  cargo test --offline --release --locked -p ace_music --lib end_to_end_matrix -- --ignored --nocapture --test-threads=1
```

The first seed used an initial MLX sweep of 17 cases followed by the remaining three in a separate process after the Rust run. The second seed ran MLX first. Rust ran seeds two and three in one process. MLX ran last for seed three and for the separate exact-length checks. The initial Rust optimization pass is excluded. Each process warmed up once.

Use `ACE_CASES=duet,wide` to select rows, `ACE_FIRST=1` to skip trial zero or `ACE_RUNS=1` to stop after trial zero. The last two variables set the inclusive start and exclusive end of the zero-based trial range. Each song adds its queue index to the trial seed. The reference can use the first seed of a group for batched LM sampling. Scratch WAVs are written under `outputs/` and removed after verification. Each `TIME` line gives case, trial index, frame counts by song, then seconds for total, composition, rendering and export.

For the [reference checkout](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/bfce8631e4bb70566bf9a6b9f28dfa998af9cfde), use its Python environment with MLX 0.33.0, mlx-lm 0.32.2 and mlx-dspark 0.21.3. Set `MLX_CONV_WINOGRAD=0` for direct convolutions on this GPU. Follow the same [case table](end-to-end.tsv), [prompt rotation](end_to_end.rs) and seed order.

- With `ACEMUSIC_WEIGHT_BITS=4`, construct `AceMusicFlashLoopLM(snapshot / "lm-mlx-4bit", snapshot / "drafter")`. Verify the drafter loaded. Switch to `ACEMUSIC_WEIGHT_BITS=16` and `ACEMUSIC_MLX_ON_DEMAND_ENCODERS=0` before constructing `AceMusicFlashDiT(snapshot / "dit")` and `AceMusicFlashAudioDecoder(snapshot / "decoder")`. This keeps both text towers resident as in Rust.
- Pass each request through `validate_options`. Set the language to `en` for the English lyric prompt. Give each job its own unused cancel path. Synchronize MLX before timing and at each stage boundary. Call `run_group` for groups of two to four and `run` for singletons. Retain each final complete checkpoint. For exact-length singleton controls, set the reference state's `no_end` flag on checkpoint events. Leave it unset for all queues so the reference can batch music.
- Pass checkpoint `music_tokens` and `condition` to `dit.generate` with the song seed, solver, step count and scale. For whole songs, supply a zero-row reference, zero redo and `full_context=True`. Otherwise iterate `Timeline.next_window(len(ids), True)` with its reference and redo. Materialize `decoder.decode(latent)` as NumPy PCM. For windows, concatenate the parts from `Timeline.accept` with codec tail zero and `Timeline.finish`. Call `acemusic.audio_output.write_wav` with automatic gain on each full track.
- Check for nonzero finite stereo PCM and 1,920 samples per channel per token. The local reference environment lacked the language detector and SoundFile. Explicit English avoids detection. An empty import placeholder satisfied the unused SoundFile import. The reference WAV path uses the original SciPy processing and Python's standard `wave` writer.

## Regression checks

The decoder keeps the original 128-frame grid and published seams. It skips overlap outside the receptive field, first at the latent input and then after temporal upsampling. The crop test compares every sample of a 225-frame decode with the original full chunks, including a final chunk shifted back 95 frames. The 768-frame MLX fixture retained 53.02 dB PCM SNR. The mastering test checks the vectorized polyphase filter against a scalar calculation including partial blocks. Further tests exercise successive plan corrections and independent reuse of prompt and lyric projections.

```sh
cargo test --offline --release --locked -p ace_music --lib -- --ignored cropped_decoder_matches_untrimmed_chunks independent_condition_cache --test-threads=1
```

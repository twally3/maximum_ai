# ACE Music caption-to-WAV performance by LM precision

On the 48 GiB M3 Max, Rust had lower median elapsed time and higher median audio throughput in **all 20 workloads at all three precisions**. Rust also finished first on all nine fixed-length controls. Across the 189 individual comparisons there was one slower Rust trial, the BF16 eight-second ABC case with seed 1051.

Each runtime composed from captions and optional lyrics, rendered the songs and wrote mastered 48 kHz stereo 24-bit WAV files. The language model and DSpark draft used the indicated precision and loop depth two. Text encoding and diffusion stayed BF16 and audio decoding stayed FP16. All timings exclude model loading and one warm-up. See the [timing boundaries](END_TO_END.md#what-the-timer-covers) and [solver, guidance, ABC and window settings](end-to-end.tsv).

## Natural endings

Each precision covers 60 queues and 204 songs. The requested budgets were 1–120 seconds per song, with 1–16 songs per queue and up to four composing together. Seeds were 42, 1051 and 2060. Different sampling streams can change the number of music tokens. **Throughput** divides Rust's actual audio seconds per wall second by MLX's. Each frame represents 40 ms of audio.

| LM and raw data | MLX audio s | Rust audio s | MLX wall s | Prior Rust wall s | Rust wall s | Throughput | Faster Rust trials |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Q4](end-to-end-q4-repeat.tsv) | 2,075.00 | 2,080.52 | 1,030.74 | 782.70 | 774.72 | 1.334× | 60/60 |
| [Q8](end-to-end-q8.tsv) | 2,069.08 | 2,071.08 | 1,044.60 | 812.27 | 801.06 | 1.305× | 60/60 |
| [BF16](end-to-end-bf16.tsv) | 2,071.48 | 2,043.76 | 1,171.79 | 931.92 | 909.62 | 1.271× | 59/60 |

The Q4 MLX and prior Rust columns come from the [archived Q4 baseline](end-to-end-results.tsv). Q8 and BF16 used new MLX and Rust runs before optimization. The final Rust build reran the complete matrix at all three precisions. Every Rust song had the same frame count before and after optimization. The raw files preserve the per-song counts and timings for both builds.

| LM | MLX composition s | Rust composition s | MLX rendering s | Rust rendering s | MLX WAV s | Rust WAV s |
|---|---:|---:|---:|---:|---:|---:|
| Q4 | 388.60 | 306.92 | 598.90 | 456.96 | 43.24 | 10.85 |
| Q8 | 413.76 | 336.16 | 587.87 | 454.00 | 42.97 | 10.91 |
| BF16 | 534.68 | 453.34 | 594.09 | 445.70 | 43.02 | 10.59 |

### Checks for differences in generated length

The first three rows below retain only the natural-ending pairs with identical frame counts for every song. The final three rows are independent controls. Both runtimes suppressed early end tokens and generated exactly 36, 60 and 120 seconds with seed 42.

| Comparison | Pairs | Audio s per backend | MLX wall s | Rust wall s | Throughput |
|---|---:|---:|---:|---:|---:|
| Q4 matching lengths | 49 | 1,089.00 | 638.60 | 481.58 | 1.326× |
| Q8 matching lengths | 47 | 1,144.92 | 669.53 | 513.44 | 1.304× |
| BF16 matching lengths | 46 | 1,024.96 | 698.74 | 551.76 | 1.266× |
| Q4 fixed length | 3 | 216 | 94.70 | 75.84 | 1.249× |
| Q8 fixed length | 3 | 216 | 97.69 | 79.68 | 1.226× |
| BF16 fixed length | 3 | 216 | 108.88 | 88.49 | 1.230× |

## Per-configuration medians

Elapsed seconds cover the entire queue. **Time ratio** is MLX time divided by Rust time. Each throughput ratio compares the medians of actual audio seconds per wall second. Each exact-length row has one observation. Q4 timings use the same cases and seeds as the [original comparison](END_TO_END.md#paired-timings).

### Q8

| Case | Songs × seconds | MLX s | Rust s | Time ratio | Throughput | Faster Rust trials |
|---|---:|---:|---:|---:|---:|---:|
| solo | 1 × 2 | 1.810 | 1.410 | 1.283× | 1.283× | 3/3 |
| duet | 2 × 4 | 5.047 | 4.128 | 1.223× | 1.223× | 3/3 |
| trio | 3 × 6 | 8.741 | 6.221 | 1.405× | 1.405× | 3/3 |
| quartet | 4 × 8 | 11.560 | 9.023 | 1.281× | 1.281× | 3/3 |
| guided | 1 × 12 | 6.648 | 5.629 | 1.181× | 1.181× | 3/3 |
| queue | 5 × 3 | 8.168 | 6.693 | 1.220× | 1.220× | 3/3 |
| eight | 8 × 2 | 12.237 | 10.244 | 1.195× | 1.195× | 3/3 |
| sixteen | 16 × 1 | 18.484 | 15.193 | 1.217× | 1.217× | 3/3 |
| score | 2 × 6 | 17.333 | 11.704 | 1.481× | 1.481× | 3/3 |
| quality | 1 × 8 | 15.717 | 12.183 | 1.290× | 1.290× | 3/3 |
| wide | 2 × 16 | 14.275 | 12.059 | 1.184× | 1.184× | 3/3 |
| long | 1 × 30 | 13.355 | 11.305 | 1.181× | 1.155× | 3/3 |
| fixed | 4 × 4 | 10.503 | 6.268 | 1.676× | 1.676× | 3/3 |
| default | 1 × 6 | 20.961 | 9.795 | 2.140× | 2.140× | 3/3 |
| adaptive | 2 × 16 | 17.248 | 11.586 | 1.489× | 1.489× | 3/3 |
| overlap | 1 × 36 | 20.699 | 16.071 | 1.288× | 1.288× | 3/3 |
| minute | 1 × 60 | 25.574 | 19.380 | 1.320× | 1.327× | 3/3 |
| ensemble | 8 × 12 | 30.675 | 24.231 | 1.266× | 1.266× | 3/3 |
| multiwindow | 4 × 32 | 40.779 | 31.496 | 1.295× | 1.353× | 3/3 |
| extended | 1 × 120 | 50.741 | 39.931 | 1.271× | 1.280× | 3/3 |
| exact-overlap | 1 × 36 | 20.433 | 17.948 | 1.138× | 1.138× | 1/1 |
| exact-minute | 1 × 60 | 26.084 | 20.603 | 1.266× | 1.266× | 1/1 |
| exact-extended | 1 × 120 | 51.171 | 41.129 | 1.244× | 1.244× | 1/1 |

### BF16

| Case | Songs × seconds | MLX s | Rust s | Time ratio | Throughput | Faster Rust trials |
|---|---:|---:|---:|---:|---:|---:|
| solo | 1 × 2 | 2.329 | 1.732 | 1.344× | 1.344× | 3/3 |
| duet | 2 × 4 | 5.691 | 4.806 | 1.184× | 1.184× | 3/3 |
| trio | 3 × 6 | 9.798 | 7.163 | 1.368× | 1.368× | 3/3 |
| quartet | 4 × 8 | 12.882 | 10.232 | 1.259× | 1.259× | 3/3 |
| guided | 1 × 12 | 7.649 | 6.488 | 1.179× | 1.179× | 3/3 |
| queue | 5 × 3 | 9.869 | 8.116 | 1.216× | 1.216× | 3/3 |
| eight | 8 × 2 | 13.199 | 11.593 | 1.139× | 1.139× | 3/3 |
| sixteen | 16 × 1 | 21.010 | 17.852 | 1.177× | 1.177× | 3/3 |
| score | 2 × 6 | 21.410 | 17.267 | 1.240× | 1.240× | 3/3 |
| quality | 1 × 8 | 16.372 | 14.117 | 1.160× | 1.160× | 2/3 |
| wide | 2 × 16 | 15.492 | 12.587 | 1.231× | 1.116× | 3/3 |
| long | 1 × 30 | 15.051 | 12.462 | 1.208× | 1.134× | 3/3 |
| fixed | 4 × 4 | 11.161 | 7.171 | 1.556× | 1.556× | 3/3 |
| default | 1 × 6 | 20.776 | 15.587 | 1.333× | 1.333× | 3/3 |
| adaptive | 2 × 16 | 18.704 | 12.315 | 1.519× | 1.383× | 3/3 |
| overlap | 1 × 36 | 22.866 | 17.229 | 1.327× | 1.242× | 3/3 |
| minute | 1 × 60 | 29.246 | 22.589 | 1.295× | 1.297× | 3/3 |
| ensemble | 8 × 12 | 33.488 | 26.531 | 1.262× | 1.262× | 3/3 |
| multiwindow | 4 × 32 | 42.782 | 31.091 | 1.376× | 1.332× | 3/3 |
| extended | 1 × 120 | 58.056 | 45.584 | 1.274× | 1.266× | 3/3 |
| exact-overlap | 1 × 36 | 22.508 | 19.191 | 1.173× | 1.173× | 1/1 |
| exact-minute | 1 × 60 | 29.065 | 23.577 | 1.233× | 1.233× | 1/1 |
| exact-extended | 1 × 120 | 57.309 | 45.727 | 1.253× | 1.253× | 1/1 |

### BF16 score length

The only individual loss was `quality` at seed 1051. Rust took 16.137 seconds and MLX took 15.748 seconds. Composition took 11.797 versus 10.830 seconds. Rendering and export saved 0.578 seconds in Rust. Before optimization Rust took 17.039 seconds for this trial.

A separate run of all three seeds recorded the final plan and ABC text. Both runtimes produced eight seconds of audio for each seed. The following counts come from encoding the final text after trimming trailing whitespace. They exclude rejected proposals. The extra runs do not enter the main totals.

| Seed | MLX plan tokens | Rust plan tokens | MLX ABC tokens | Rust ABC tokens | MLX wall s | Rust wall s |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 177 | 204 | 1,694 | 1,773 | 15.776 | 13.793 |
| 1051 | 168 | 148 | 1,541 | 2,515 | 15.747 | 16.016 |
| 2060 | 181 | 161 | 2,551 | 1,512 | 19.997 | 12.012 |

The amount of generated text varies in both directions. The measurements support a speed advantage by configuration on this machine. They do not guarantee a faster result for every seed.

## Q4 regression check

Relative to the archived Rust build, the 60 natural-ending trials took 1.0% less total time. The three exact-length trials took 6.6% more. The largest increase was on the exact 120-second run, from 37.527 to 42.048 seconds. All 63 trials together took 850.57 seconds versus 853.84 seconds for the original build.

The [back-to-back comparison](end-to-end-q4-guard.tsv) repeated the eight cases whose median or single time increased. The two release binaries used the same benchmark harness. Each measured the five natural-ending workloads for the original three seeds and the three exact-length controls three times at seed 42. The old build ran first in rounds one and three, and the new build ran first in round two. Each process warmed up once. The first round included the controls in the same process. Subsequent control rounds ran separately.

Across 24 pairs, the new build took **430.59 seconds** and the old build took **433.05 seconds**. All song lengths matched. The 12% increase on the two-minute control did not recur. The only higher median was 20 ms on the exact minute. Individual runs varied in both directions on that case.

| Case | Prior Rust median s | New Rust median s | Change in time |
|---|---:|---:|---:|
| duet | 4.296 | 4.231 | -1.53% |
| wide | 12.252 | 12.056 | -1.61% |
| long | 10.595 | 10.524 | -0.68% |
| overlap | 15.221 | 15.105 | -0.76% |
| multiwindow | 31.318 | 31.077 | -0.77% |
| exact-overlap | 15.037 | 14.884 | -1.02% |
| exact-minute | 18.375 | 18.395 | +0.11% |
| exact-extended | 37.203 | 37.166 | -0.10% |

## What changed

- The speculative decoder keeps the last Markov projection for each of 128 cache slots. It checks the full preceding token before reuse. Q8 and BF16 share one cache across the draft's text stages and songs within a model instance. The extra allocation is 60.6 MiB. Each proposal still adds its own logits, applies its own history penalty and samples with the original settings. Q4 skips this allocation.
- For top-k up to 32, four SIMD groups each select 32 candidates, then merge their results. This preserves the lower token ID on ties. Larger values of k follow the existing path.
- BF16 projections unroll the inner loop twice. Diffusion and text encoding now use 16-row tiles for narrow projections and short final tiles. This keeps the former accumulation order and avoids computing up to 16 padded rows per tile.

The [Metal tests](../src/lm/draft.rs) compare uncached and cached projections for both widths, including collisions and reuse between different vocabulary sizes. They compare draft ranking with stable CPU sorting at group boundaries and both full text vocabulary sizes. Across 18 fixed-input music-logit comparisons with MLX, the signal-to-noise ratio was 36.88–43.01 dB. This checks numerical agreement. Timing and length measurements alone do not assess musical quality.

## Reproduce

Use the [verified Flash weights](README.md#reproduction) and the [reference environment and timing boundaries](END_TO_END.md#reproduce). Run this from the workspace root. Each process warms up once. The first trial includes all rows. Trials one and two skip the exact-length controls.

```sh
natural=$(awk 'NR > 1 && $9 == 0 {print $1}' ace_music/bench/end-to-end.tsv | paste -sd, -)
for bits in 4 8 16; do
  for trial in 0 1 2; do
    cases=$natural
    if [ "$trial" = 0 ]; then cases=""; fi
    ACE_BITS=$bits ACE_FIRST=$trial ACE_RUNS=$((trial + 1)) ACE_CASES="$cases" \
      cargo test --offline --locked --release -p ace_music --lib end_to_end_matrix \
      -- --ignored --test-threads=1 --nocapture
  done
done
```

For MLX, set `ACEMUSIC_LOOP_DEPTH=2` and `ACEMUSIC_WEIGHT_BITS` to the matching integer before constructing the LM. In a temporary checkpoint directory, link `config.json` and `model.safetensors` from `lm-mlx-8bit` for Q8 or `lm` for BF16. Link the common `loop` directory and `tokenizer.json` from `lm-mlx-4bit`. Pass the temporary directory and the original `drafter` path to `AceMusicFlashLoopLM`. Verify the selected precision, depth and drafter. Set `ACEMUSIC_WEIGHT_BITS=16` and `ACEMUSIC_MLX_ON_DEMAND_ENCODERS=0` before constructing the audio models. Follow the [same generation and export steps](END_TO_END.md#reproduce) and run one trial per process.

MLX and Rust used the GPU separately. For Q8 and BF16 the initial comparison ran MLX first on seeds 42 and 2060 and Rust first on 1051. The final build repeated all Rust trials against those MLX measurements. The Q4 comparison uses the [archived MLX and Rust measurements](end-to-end-results.tsv) from commit `9c0b2a6`. The final order was Q4 for all seeds, then Q8 and BF16 for 42, BF16 and Q8 for 1051, and Q8 and BF16 for 2060. Separate tuning runs are excluded.

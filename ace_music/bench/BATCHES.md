# Flash batched speculative decoding

On an M3 Max with 48 GiB, Rust and the reference generated 56,736 tokens each in 111 paired trials. Rust took **133.437 s** and MLX took **151.966 s**, giving Rust **1.139× throughput** and **12.2% less time**. Rust had a lower median in 37 of 37 configurations and finished sooner in 104 of 111 pairs. For music codes alone the throughput ratio was 1.128×. The narrowest median difference was 2.0% for three BF16 songs.

These are warm LM measurements including prefill and sampling. A queue of 16 uses four groups of four in succession. The results exclude model setup, tokenization, retries of entire stages, diffusion, waveform decoding, mastering and disk output. Sampling and loop initialization use different random streams across runtimes. The same seed and budget can lead to different music and different numbers of verification rounds. There is no per-seed speed guarantee.

## Music throughput and latency

The table uses 4-bit weights, depth 2 and 128 music tokens per song. Latency covers the whole queue. Throughput divides the generated token count by median queue latency.

| Songs | MLX ms | Rust ms | Speedup | MLX tokens/s | Rust tokens/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 523.7 | 483.1 | 1.084× | 244.4 | 265.0 |
| 2 | 844.9 | 779.9 | 1.083× | 303.0 | 328.2 |
| 3 | 1006.8 | 930.5 | 1.082× | 381.4 | 412.7 |
| 4 | 1198.5 | 1002.7 | 1.195× | 427.2 | 510.6 |
| 5 | 1924.5 | 1588.8 | 1.211× | 332.6 | 402.8 |
| 8 | 2438.4 | 2151.3 | 1.133× | 420.0 | 476.0 |
| 12 | 3730.4 | 3285.2 | 1.136× | 411.8 | 467.6 |
| 16 | 4923.8 | 4586.4 | 1.074× | 415.9 | 446.5 |

For 512 tokens per song, the two-song medians were 3.079 s in MLX and 2.596 s in Rust. Four songs took 4.080 s and 3.337 s, respectively. With 96, 384, 192 and 288 tokens in one group, the medians were 2.502 s and 2.121 s. Rows retired independently in this test.

## All configurations

See the [workloads](batches.tsv), [paired times](batch-results.tsv) and [Rust harness](../src/lm/bench.rs). All 111 pairs matched in prompt length and per-song generated length. Seven Rust trials were slower, including two at BF16 width 2. Times below are summed across trials. Each row groups all tested precisions, stages, lengths, sampling settings and depths for that queue size.

| Songs | Pairs | Tokens per runtime | MLX s | Rust s | Throughput ratio | Faster Rust trials |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15 | 1,488 | 7.058 | 6.431 | 1.098× | 12 |
| 2 | 30 | 9,312 | 31.076 | 26.989 | 1.151× | 27 |
| 3 | 15 | 4,464 | 12.993 | 11.644 | 1.116× | 14 |
| 4 | 33 | 21,504 | 49.864 | 42.951 | 1.161× | 33 |
| 5 | 3 | 1,920 | 5.698 | 4.824 | 1.181× | 3 |
| 8 | 9 | 7,296 | 19.023 | 16.933 | 1.123× | 9 |
| 12 | 3 | 4,608 | 11.234 | 9.878 | 1.137× | 3 |
| 16 | 3 | 6,144 | 15.021 | 13.789 | 1.089× | 3 |

## Repeat with reversed run order

A [repeat of 11 music cases](repeat-results.tsv) covered every case with a slower Rust trial, all three precisions and queue sizes 1, 2, 3, 4 and 8. Rust ran first. MLX then ran BF16, 8-bit and 4-bit in that order. For 11,712 tokens per runtime Rust took 31.409 s and MLX took 35.420 s, or 1.128× throughput. Rust had a lower median in all 11 cases and finished sooner in 29 of 33 pairs. This repeat used the final large-candidate sampling implementation for all tested widths.

## Reproduce

Use the [pinned models and MLX versions](../../BASELINE.md#ace-music-v1-flash) and the [checkpoint setup commands](README.md#reproduction). Then run from the workspace root.

```sh
cargo test --release --offline --locked -p ace_music --lib speculative_matrix_batches -- --ignored --nocapture --test-threads=1
```

`ACE_CASES=music-4b-d2-2,music-4b-d2-4` selects cases. The default `ACE_RUNS=4` includes the warm-up. The harness prints the case, trial, total prompt tokens, generated tokens, elapsed milliseconds and lengths by song. Use `speculative_matrix_batches` for this measurement and `lm::bench::speculative_matrix -- --exact --ignored --nocapture` for the separate single-request sweep.

1. Follow the [single-request instructions](README.md#reproduction) to load the two models. In the reference, call `select_head(stage, False)`. Keep EOS enabled and start with empty histories so the backend actually batches. Use the reference sampling defaults. The wide preset changes music temperature to 1.1, top-k to 150 and top-p to 0.98. The max preset sets only top-k to 1,000.
2. Cycle through piano, vocal, strings, electro and long in the [prompt builder](../src/lm/bench.rs). Use the same fixed plan and ABC opener where applicable. Each trial starts with fresh caches. Use seed 42 for warm-up, then 42, 1051 and 2060. Rust increments the seed by song index. The reference seeds the whole group with the first song's seed.
3. Partition queues in input order at width four. Pass `DRAFT_CAP[stage][width]` from the [reference runtime](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/bfce8631e4bb70566bf9a6b9f28dfa998af9cfde/acemusic/backend/mlx/lm_runtime.py). For widths 1–2 use 7/7/4 proposals for plan/ABC/music. For widths 3–4 use 4/7/3. Use `generate_one` for one row, including a singleton remainder. For two or more rows use [batch_speculate](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/bfce8631e4bb70566bf9a6b9f28dfa998af9cfde/acemusic/backend/mlx/batch_round.py) with the target, tokenizer, drafter, prompts, per-row limits, stage stops, seed, repetition rule, cap, sampling settings and the music-stage vocabulary for music. The mixed preset uses ¼, 1, ½ and ¾ of the listed limit.
4. Synchronize before and after the queue. Measure both runtimes separately. Each comparison used the same machine with no overlapping inference. The initial sweep covered the first 32 configurations. Long, mixed and maximum top-k runs were added separately. The maximum top-k cases use the optimized large-candidate sampler.

## Correctness

The Metal tests compare projections from 2 to 36 rows against individual rows at all precisions. They compare verifier outputs against independent caches after changing row order, dropping completed rows and committing different numbers of proposals. Queue tests check prefix retention, output order, per-song seeds, cancellation and reuse with and without speculation. Other tests check full score distributions and masked music stops at top-k values through 1,000. See [fixed-input logit comparisons](README.md#numerical-checks) for numerical agreement with MLX.

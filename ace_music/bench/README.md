# Flash speculative decoding benchmark

See the [Q4, Q8 and BF16 end-to-end comparison](PRECISIONS.md) for mastered WAV output and the [batched comparison](BATCHES.md) for 1–4 active songs and queues of up to 16. The measurements below cover individual requests.

The [Rust language model](../src/lm.rs) and the [reference MLX runtime](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/bfce8631e4bb70566bf9a6b9f28dfa998af9cfde/acemusic/backend/mlx/lm_runtime.py) both used DSpark on a 48 GiB M3 Max. For 27,200 generated tokens per runtime, total elapsed time was 107.00 s in Rust and 129.35 s in MLX. This is **1.21× throughput** or **17.3% less elapsed time** on this mix. Rust had a lower median in 30 of 30 configurations and was faster on 143 of 150 paired runs.

| Group | Paired runs | Tokens per runtime | MLX s | Rust s | MLX time / Rust time |
|---|---:|---:|---:|---:|---:|
| Plan | 35 | 1,670 | 8.943 | 6.262 | 1.428× |
| ABC | 10 | 1,120 | 3.782 | 2.738 | 1.381× |
| Music | 105 | 24,410 | 116.623 | 98.002 | 1.190× |
| 4-bit | 105 | 21,450 | 93.368 | 78.560 | 1.188× |
| 8-bit | 25 | 3,580 | 18.099 | 15.147 | 1.195× |
| BF16 | 20 | 2,170 | 17.881 | 13.295 | 1.345× |

The first three rows partition the runs by stage. The last three partition the same runs by precision. Ratios use unrounded sums. The geometric mean of the 150 paired speedups was 1.246×.

## Per-configuration medians

[Cases](cases.tsv) holds the prompt name, precision, loop depth, stage, starting seed, proposal cap, generation length, temperature, top-k and top-p. Each median covers five seeds. Speedup divides the two medians. The last column counts pairs with lower Rust time.

| Workload | MLX ms | Rust ms | Rust speedup | Faster seeds |
|---|---:|---:|---:|---:|
| piano-plan | 218.0 | 171.2 | 1.273× | 5/5 |
| vocal-plan | 189.3 | 147.8 | 1.281× | 3/5 |
| strings-plan | 187.8 | 140.0 | 1.342× | 5/5 |
| abc | 410.7 | 286.2 | 1.435× | 5/5 |
| piano | 2015.0 | 1636.5 | 1.231× | 5/5 |
| vocal | 1018.0 | 918.8 | 1.108× | 5/5 |
| strings | 1067.8 | 924.7 | 1.155× | 5/5 |
| fast | 975.3 | 814.8 | 1.197× | 5/5 |
| narrow | 607.5 | 568.4 | 1.069× | 5/5 |
| medium | 2165.5 | 1794.3 | 1.207× | 5/5 |
| wide | 495.6 | 469.2 | 1.056× | 3/5 |
| long | 3154.0 | 2746.7 | 1.148× | 5/5 |
| shallow-plan | 216.1 | 131.0 | 1.650× | 5/5 |
| shallow | 877.9 | 697.3 | 1.259× | 5/5 |
| shallow-vocal | 465.8 | 406.6 | 1.146× | 5/5 |
| deep-plan | 240.7 | 169.0 | 1.425× | 5/5 |
| deep | 1231.2 | 1032.1 | 1.193× | 5/5 |
| deep-vocal | 739.8 | 657.5 | 1.125× | 3/5 |
| eight-plan | 223.3 | 196.7 | 1.136× | 4/5 |
| eight-abc | 339.3 | 257.0 | 1.320× | 5/5 |
| eight | 1189.4 | 1044.0 | 1.139× | 5/5 |
| eight-vocal | 656.4 | 598.9 | 1.096× | 5/5 |
| bf-plan | 502.1 | 294.4 | 1.705× | 5/5 |
| bf | 1155.2 | 837.5 | 1.379× | 5/5 |
| bf-vocal | 1040.1 | 903.6 | 1.151× | 5/5 |
| solo | 684.0 | 609.5 | 1.122× | 5/5 |
| max-draft | 790.7 | 592.4 | 1.335× | 5/5 |
| greedy | 896.8 | 687.6 | 1.304× | 5/5 |
| eight-deep | 1210.4 | 939.0 | 1.289× | 5/5 |
| bf-shallow | 905.8 | 644.6 | 1.405× | 5/5 |

The slower Rust runs were vocal-plan seeds 17 and 3044, wide seeds 7 and 1016, deep-vocal seeds 2035 and 4053, and eight-plan seed 3069. All seven needed more verification passes in Rust. For example, wide seed 1016 required 54 passes including prefill versus 33 in MLX and took 512 ms versus 418 ms. Sampling and loop initialization use different random streams. Matching a seed and configuration does not force identical output or speculative acceptance. Performance is sensitive to GPU clocks, memory pressure and run order. These runs measure single-request LM time, excluding checkpoint setup, tokenization, diffusion and waveform decoding. They do not establish musical quality, service concurrency or speed on other machines.

## Repeat sweep

A separate repeat used the same five seeds for the four cases with any slower Rust trials, the 500-token piano case and the three depth-2 BF16 cases. It ran the MLX precision groups in reverse order with BF16 first. Rust ran the groups in ascending precision order. The 40 pairs generated 5,800 tokens per runtime in 29.30 s on MLX and 25.88 s on Rust, a 1.13× ratio. Rust kept the lower median in all eight cases and was faster for 29 of 40 pairs. In particular, the BF16 advantage was smaller on this repeat. The two sweeps are reported separately.

| Workload | MLX ms | Rust ms | Rust speedup | Faster seeds |
|---|---:|---:|---:|---:|
| vocal-plan | 191.9 | 152.1 | 1.261× | 3/5 |
| piano | 2000.0 | 1650.9 | 1.211× | 5/5 |
| wide | 493.9 | 471.8 | 1.047× | 3/5 |
| deep-vocal | 744.6 | 652.0 | 1.142× | 3/5 |
| eight-plan | 223.0 | 199.6 | 1.117× | 4/5 |
| bf-plan | 366.1 | 299.2 | 1.224× | 4/5 |
| bf | 925.2 | 834.6 | 1.109× | 5/5 |
| bf-vocal | 909.9 | 898.7 | 1.012× | 2/5 |

## Reproduction

Use the environment and model revision in the [inference baseline](../../BASELINE.md#ace-music-v1-flash). Run the following from the workspace root. The first three commands populate the verified cache. Skip those if the files are already present.

```sh
cargo run --release --locked -p ace_music -- download --bits 4 --draft-text 7
cargo run --release --locked -p ace_music -- download --bits 8
cargo run --release --locked -p ace_music -- download --bits 16
cargo test --release --offline --locked -p ace_music --lib -- --ignored --nocapture reference_prompts speculative_matrix --test-threads=1
```

When filtering, select one benchmark by exact test name. Use `ACE_CASES=piano-plan,piano` to filter the single-request test and `ACE_RUNS=6` for the default number of trials. [The Rust harness](../src/lm/bench.rs) prints `BENCH case trial prompt_tokens generated_tokens passes milliseconds`. Trial zero warms the kernels. Trials 1–5 use the starting seed plus 1009 times the zero-based measured trial index. Each trial uses a fresh request cache. Time begins after synchronization, includes cache allocation, prompt prefill, proposal generation, target verification, rejection sampling and all output tokens, and ends after synchronization. The pass count includes prefill. Models stay loaded. Neither runtime runs concurrently with the other.

To reproduce the reference side use the upstream environment with MLX 0.33.0, mlx-lm 0.32.2 and mlx-dspark 0.21.3. Use one process per precision and depth. Set `ACEMUSIC_LOOP_DEPTH` before constructing `LoopLMRuntime(target, drafter)`. Point the target at the selected LM weights and config with the shared 4-bit tokenizer and loop files. Call `load_models(bits)` and check that the drafter loaded. For each row call `select_head(stage, True)`. Build the prompt with the reference's `prepare_user_prompt` and `build_chat_prompt` and the exact caption, lyrics, reference suffix and fixed plan in the [harness](../src/lm/bench.rs). The `reference_prompts` test compares the length and ordered ID checksum against the upstream tokenizer for every distinct prompt.

Use `recipe = {stage: ((temperature, top_k, top_p), rule)}` with `None` for plan, `(1.005, 100)` for ABC and `(1.2, 50)` for music. Time `generate_one(stage, ids, tokens, seed, recipe, proposals, no_end=True)` between calls to `mlx.core.synchronize()` with the same warm-up and seed schedule. Count `num_rounds + 1` to include the prefill token. Require identical generated lengths. The measurements used the reference's single-request entry point. The harness covers fixed stage budgets, including the top-k 1 control. Use the CLI for complete songs with plan retries, early stops and rendering.

## Numerical checks

`speculative_matrix_logits` checks all nine combinations of 4-bit, 8-bit and BF16 weights with loop depths 1, 2 and 3. For the piano music prompt, compare all 32,768 music logits after prefill and again after a verification block containing model IDs `[256907, 254322, 257648, 280099, 260288]`. The reference top token ranked first or tied for first in 16 of 18 rows. It ranked second for 4-bit depth 1 prefill and 8-bit depth 3 verification, respectively 0.125 and 0.0625 below the highest logit. Full-row signal-to-error ratios ranged from 36.88 to 43.01 dB.

The test includes the reference winners and values. For full-array checks set `ACE_LOGIT_FIXTURES` to a directory of little-endian float32 arrays named `BITS-DEPTH-STEP.f32`. In each upstream process use a fresh `make_prompt_cache`, the full model head and the two inputs above in succession. For steps 0 and 1 save the last row's slice `[248077:280845]` without resetting the cache between steps.

The Metal tests also compare projections with two through 36 rows against single-row projections, including nonzero offsets, narrow gates and uneven vocabulary sizes. Sampling checks cover tied logits, masked stops and repeated IDs. The recurrence test checks both rejected tails and three consecutive accepted blocks against ordinary forward passes.

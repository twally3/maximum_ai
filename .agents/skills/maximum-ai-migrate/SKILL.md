---
name: maximum-ai-migrate
description: Plan or carry out the migration of an existing AI inference project into the maximum_ai Rust workspace. Use for porting a model repository, integrating its checkpoints and backends, or verifying an in-progress migration against its source.
---

# Migrate a model into maximum_ai

Find the workspace by its root `Cargo.toml`, `checkpoints/` and `native/`. The checkout name can differ from `maximum_ai`. All paths below are relative to that root. Read `CONTRIBUTING.md` and the workspace manifest first.

## Scope the port

Inspect the source manifest, build scripts, public API, CLI, examples, tests, licenses and weight loader. Record the source revision and relevant local changes. Preserve the original checkout and its cache. Keep unrelated work in both checkouts intact.

Map each supported mode to its inputs, checkpoints, outputs and acceptance test. Identify dependencies that need a local replacement, hardware requirements, model-specific optimisations and features that cannot be preserved. Estimate space for missing weights, staging and builds before downloading large files.

For a **proposal**, give the crate name, mapping, changes to shared code, migration order, risks and verification plan. Stop there. For **implementation**, follow the requested scope or agreed phases. Leave commits and changes to the source repository to explicit requests.

## Establish the reference

Before replacing the source implementation, run its available tests and capture a small representative case for each distinct inference path. Record the exact checkpoint revisions, inputs, seed, decoding settings, dtype, backend and expected results. Include batch or streaming behaviour when exposed. If the source cannot run, identify trusted fixtures or reference results and flag the remaining gap.

Use `BASELINE.md` for benchmark conventions. Compare release builds on the same hardware. Measure download, cached verification, setup, first output and steady-state inference separately where practical. Record what each timer includes. A loader that memory-maps files can defer reads until inference.

## Integrate the project

1. **Make a flat crate.** Choose a root-level snake_case package name. Follow `qwen3_tts/Cargo.toml` for inherited workspace fields and local dependencies. Register the member, update the root lockfile offline and keep one workspace. Bring over the necessary code, tests, examples and notices. Exclude nested Git metadata, caches, build products, weights and generated outputs. Use Rust 2024, workspace crates and system SDKs. Replace third-party packages, including build and test dependencies.
2. **Pin data.** Follow `checkpoints/README.md` and `qwen3_tts/src/releases.rs`. Give each independent model, parent, decoder or tokenizer a `checkpoints::Spec` in the project's `src/releases.rs`. Pin immutable Hub commits and trusted SHA-256 digests for every required file, including configs, vocabulary, indexes and shards. Reuse common snapshots across variants. Resolve only the components a command needs. Never fetch or run model source code.
3. **Verify before loading.** Use `Cache::workspace(local_files_only)` and `Cache::resolve`. Pass the verified snapshot or its path to the loader. Keep cached verification enabled. Use `Snapshot::require_weight` for an adapter's parent digest. A missing digest or mismatch needs investigation against the intended release. Preserve the cache and report the affected file. Keep model data under root `models/`.
4. **Choose ownership by use.** Check `native/README.md` before porting tensors, safetensors, JSON, audio or ICU code. Verify dtype, layout, rounding, normalization and resampling order before substitution. Keep model-specific architecture, caches, sampling, bridges and kernels in the project. Extend the single `native` crate for genuinely shared operations and test their existing callers. Keep downloads in `checkpoints`.
5. **Wire backends per instance.** Use typed Rust options. For a macOS Metal port, forward the default `metal` feature to `native/metal` and gate shaders, frameworks and build steps on the model's feature. Resolve `ComputeConfig` with `cfg!(feature = "metal")` in the model crate before loading weights. Another member can enable Metal in `native`. Test CPU-only builds and reject unavailable explicit backends. Preserve supported paths and document gaps. Add CUDA only when in scope. Follow `yue2/Cargo.toml` for optional model dependencies and weak feature forwarding.
6. **Expose the workflow.** Keep model logic in the library. Provide a root-run `cargo run --release -p <package> -- ...` CLI with relevant backend, source, revision and `--local-files-only` options. Help must work without weights. Write generated files to fresh paths under `outputs/`. Cargo's `--offline` only controls Cargo. Exercise the model's own offline flag.

## Verify the result

Add small tests that need no weights or network. Keep real inference and hardware checks opt-in with clear prerequisites. After updating the lockfile, run the following from the workspace root with `package` set to the new member.

```sh
cargo fmt --all -- --check
cargo metadata --offline --locked --all-features --format-version 1
cargo test --offline --locked -p "$package" --all-targets
cargo test --offline --locked -p "$package" --all-targets --no-default-features
cargo test --offline --locked --workspace --all-targets
```

- Inspect the metadata for dependencies outside the workspace. Use the feature combinations in `BASELINE.md` to test optional dependencies and a CPU-only caller with `native/metal` enabled. Check CPU-only linkage with `otool -L` when changing Apple build logic.
- Check initial download and offline reuse when feasible. Use an isolated cache or a fresh workspace for a cold run. Never clear existing user data for a test. Test malformed or mismatched data with temporary fixtures.
- Run the applicable release suites in `README.md` and `BASELINE.md`. Compare the source and port on each backend with identical inputs. Check intermediate IDs or tensors, final output shape, content and stream boundaries. Use exact comparisons for deterministic results and justified tolerances for floating-point differences. Identify the first divergence.
- Repeat affected benchmarks in fresh processes. Report medians and spread alongside the original results. Recheck existing consumers of changed shared code. Distinguish measured differences from verified causes.

Document commands and limitations in the package README. Update the root README, `checkpoints/README.md`, `THIRD_PARTY_NOTICES.md` and `BASELINE.md` as applicable. Report what migrated, any intentional behaviour changes, checks run or skipped, and a runnable example. Keep unverified claims out of the results.

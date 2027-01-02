# Contributing to maximum_ai

## General rules

- Use Rust 2024.
- Use the Rust standard library and local workspace crates.
- Do not add third-party package dependencies.
- Use the system compiler and the platform SDK.
- Do not download or run model source code.
- Keep model files in `models/`.
- Never commit model files.
- Keep generated files in `outputs/` and out of Git, except for the fixtures below.

## Include a generated fixture

A small, fixed sample and its reference data may be committed under a project's
`examples/fixtures/` or `tests/fixtures/` when they let contributors run an
example or regression test without first running a separate generator.

- Include only the files needed to demonstrate or test the behavior. Keep
  alternate renders, intermediate files and run results in `outputs/`.
- Verify that redistribution is permitted. Identify synthetic media, document
  the source, model revision, generation settings and any processing alongside
  the fixture, and include the applicable terms and attribution.
- Record separate licensing and usage restrictions in
  [third-party notices](THIRD_PARTY_NOTICES.md). Make the restrictions visible
  wherever the fixture is introduced.
- Test the fixture with its consumer and keep the standard tests independent
  of model downloads.

## Add a model project

1. Make a directory in the workspace root.
2. Add the directory to `workspace.members` in [Cargo.toml](Cargo.toml).
3. Use the workspace package settings in the new `Cargo.toml` file.
4. Specify the model revision and the SHA-256 digest of each required file in `src/releases.rs`.
5. Use [checkpoints](checkpoints/README.md) for model downloads and SHA-256 verification.
6. Use Cargo features to select backends and optional components.
7. Use Rust structures to specify runtime settings.
8. Add tests that run without a network connection or model files.
9. Add a `README.md` file with build and test instructions.
10. Include the license information for the model.

## Share code

- Keep model-specific operations and GPU kernels in the model project.
- Put shared native operations in [native](native/README.md).

## Test a change

Run these commands from the workspace root.

```sh
cargo fmt --all -- --check
cargo test --offline --locked --workspace --all-targets
```

1. Test each applicable feature combination.
2. Check the output of each changed inference operation.
3. If you change an inference kernel, compare its performance with the [baseline](BASELINE.md).

---
name: maximum-ai-migrate
description: Plan, implement or verify the migration of an existing AI inference project into the maximum_ai Rust workspace.
---

# Migrate a project into maximum_ai

Read the workspace `CONTRIBUTING.md` and root `Cargo.toml` for project conventions. Preserve the source checkout and its cache.

## Scope the migration

Identify the source revision, supported workflows and behaviour to preserve. Flag dependencies that need local replacements, hardware constraints and any expected gaps.

For a proposal, recommend a crate name, integration approach and verification plan. Stop before making changes. For implementation, follow the agreed scope.

## Establish a reference

Before porting, run representative cases in the source project. Record the inputs, checkpoint revisions, backend and settings needed to reproduce them. If the source cannot run, use trusted fixtures where available and state what remains unverified.

Check correctness and completeness independently of source agreement. Both implementations can share a defect. Choose expectations from known inputs, trusted results or properties the output must satisfy.

## Integrate

- Add a root-level workspace member with no third-party dependencies. Keep model-specific code and kernels in the project. Share operations through `native` when other projects use them and their numerical behaviour is compatible.
- Follow `checkpoints/README.md` for pinned releases, SHA-256 verification and offline reuse. Load only verified model data.
- Follow `native/README.md` for backend selection. Check the model crate's own features because Cargo can enable shared features through another member.

## Verify and document

Compare the port with the source under equivalent conditions and repeat the independent checks. Exercise relevant boundaries and state transitions. Keep regression tests that demonstrate successful inference and catch identified defects.

Use `README.md` and `BASELINE.md` for applicable tests and benchmarks. Test the crate in isolation and recheck affected workspace members. Separate setup costs from inference when comparing performance.

Update usage and license documentation. Report intentional changes, inherited defects, regressions and verification gaps. Include a runnable example from the workspace root.

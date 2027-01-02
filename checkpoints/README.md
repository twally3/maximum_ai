# checkpoints

This [maximum_ai](../README.md) library resolves local exports and Hugging Face snapshots. It checks SHA-256 digests with CommonCrypto on macOS and `/usr/bin/sha256sum` on Linux. Linux verification streams an open file or a bounded reader through standard input. Both platforms use `/usr/bin/curl` for downloads. It has no standalone CLI.

## Download and reuse models

Run the model CLI from the workspace root. A first run downloads model data and the available license files. These are the default releases.

| Project | Checkpoints | Release definitions |
| --- | --- | --- |
| [ACE Music](../ace_music/README.md) | v1 Flash, 4-bit LM by default, BF16 DiT, FP16 decoder, optional DSpark, MS2, audio tokenizer and Hissyfilter | [Flash components](../ace_music/src/releases.rs) |
| [MOSS-SoundEffect](../moss_sfx/README.md) | v2 Q8_0 or BF16 GGUF | [Sound effects](../moss_sfx/src/releases.rs) |
| [YuE2](../yue2/README.md) | YuE2-3B and YuE2-Vae | [Transformer and decoder](../yue2/src/releases.rs) |
| [SheetSage2](../sheetsage2/README.md) | SheetSage2 and MERT-v2-FullSong | [Adapter and parent](../sheetsage2/src/releases.rs) |
| [Breeze TTS 2](../breeze_tts/README.md) | Breeze TTS 2 and its bundled Qwen3 audio tokenizer | [Pinned files](../breeze_tts/src/releases.rs) |
| [Qwen3-TTS](../qwen3_tts/README.md) | Base, CustomVoice, VoiceDesign and Tokenizer-12Hz | [Speech models and tokenizer](../qwen3_tts/src/releases.rs) |
| [Qwen Image 2.1](../qwen_image/README.md) | Turbo (default) or base Diffusers pipeline | [Component releases](../qwen_image/src/releases.rs) |
| [MiniMax H3](../minimax_h3/README.md) | Shared Qwen3-VL and VAEs, base or reference transformer, optional LightX2V Turbo or PDD | [H3 and adapters](../minimax_h3/src/releases.rs) |
| [Nemotron 3 Diarization](../nemotron_diarization/README.md) | FP32 Sortformer, model and processor configurations | [Pinned files](../nemotron_diarization/src/releases.rs) |
| [Nemotron](../nemotron/README.md) | 3.5 ASR Streaming 0.6B Q8_0 GGUF | [Speech recognizer](../nemotron/src/releases.rs) |
| [Parakeet](../parakeet/README.md) | TDT 0.6B v3 Q8_0 GGUF | [Speech recognizer](../parakeet/src/releases.rs) |

The [inference baseline](../BASELINE.md#reproduce) lists the four default YuE2 and SheetSage2 commits. Direct YuE2 covers use all four. ACE Music covers use the two SheetSage2 commits and the [Flash release](../ace_music/src/releases.rs). Automatic ACE word recognition uses the Parakeet GGUF. Run `ace_music download --audio-models` to cache import and filtering assets. Standalone YuE2 decoding only needs the VAE. Qwen speech commands use one speech model and a shared tokenizer. Encoding and decoding need only the tokenizer.

The cache stores default snapshots under `models/<owner>--<model>/<commit>/`. A different GGUF filename uses `<commit>--<filename>` so multiple files at one revision can coexist. It stages downloads in a separate `.part` directory and resumes interrupted transfers. The resolver verifies files before publishing the snapshot. It checks cached weights again on each load.

To prevent downloads, pass `--local-files-only` to the model CLI. For example, after caching both YuE2 checkpoints, run

```sh
cargo run --release -p yue2 -- generate --local-files-only --output outputs/offline-song
```

Cargo's `--offline` flag controls Cargo network access. Use the model CLI flag after `--` to control model downloads.

## Select a snapshot

| CLI | Checkpoint | Source option | Revision option |
| --- | --- | --- | --- |
| ACE Music | Flash components selected by command and `--bits` | `--model` | `--revision` (pinned commit only) |
| MiniMax H3 | Pipeline | `--model` | `--revision` (pinned commit only) |
| Nemotron 3 Diarization | Complete release | `--model` | `--revision` (pinned commit only) |
| Nemotron and Parakeet | Speech recognizer | `--model` | `--revision` |
| Qwen Image 2.1 | Pipeline | `--model` | `--revision` (pinned commit only) |
| Breeze TTS 2 | Complete release | `--model` | `--revision` (pinned commit only) |
| Qwen3-TTS | Speech model | `--model` | `--revision` |
| Qwen3-TTS | Speech tokenizer | `--tokenizer` | `--tokenizer-revision` |
| YuE2 | Transformer | `--model` | `--revision` |
| YuE2 | Decoder | `--vae` | `--vae-revision` |
| SheetSage2 | Adapter | `--model` | `--revision` |
| SheetSage2 | MERT parent | `--base-model` | From adapter configuration |
| YuE2 with `--cover-audio` | Adapter | `--sheetsage-model` | `--sheetsage-revision` |
| YuE2 with `--cover-audio` | MERT parent | `--mert-model` | From adapter configuration |

Specify an `owner/model` ID or a directory under the workspace's `models/`. Default IDs select pinned commits. Other IDs default to `main`. Named revisions reuse the commit saved under `refs/`. Specify a commit to select another version. For local directories, an explicit revision must match `revision.txt`.

Qwen Image accepts `turbo`, `base`, the pinned Hub IDs or an exact local copy under `models/`. Its two releases have different component layouts. Each requires the exact files and digests of one pinned revision.

### Incremental H3 cache

H3 uses [Cache::pinned_files](src/pinned.rs) to select files individually from a pinned release. The model requests only one transformer partition and at most one adapter per job. Each original downloads to a resumable staging file, passes SHA-256 verification and is published or converted before the next transfer. An interrupted transfer keeps its partial file. If a completed transfer fails verification or the server rejects the resume range, the resolver retries once from the beginning. Offline loads recheck the exact files requested. The presence of a revision directory alone does not indicate a complete pipeline.

`PinnedFiles::converted` lets H3 pack newly fetched text and transformer shards into its private Q8 format. The resolver records the packed digest under `models/.derived/<source-sha256>.h3.sha256` before publishing the conversion. The resolver publishes this record and `revision.txt` atomically. Keep this trusted local record with your cache. A packed export without a matching record cannot be loaded. Existing raw files and explicit conversion inputs are preserved. Local exports never trigger downloads.

## Verify files

A Diffusers `Spec` lists `model_index.json`, nested component configurations, the tokenizer and every safetensors file. The resolver rejects symlinked path components and checks every pin even when a local export lacks `revision.txt`. The snapshot records the model index digest in `config_sha256`. Use `Snapshot::open_component("transformer")` to map just the verified shards. Local manifests, extra tensors in other files and shard indexes cannot change that list.


A release that lists a single `.gguf` file stores the configuration and vocabulary inside that file. The resolver selects only that weight file, even when the Hub also offers safetensors or a shard index. The snapshot records its size and digest under `files` and sets `config_sha256` to null.

Nemotron and Parakeet accept `--gguf NAME.gguf` to select one file in an alternate release. Use a filename without directory components. A Hub ID such as `acme/my-model.gguf` is distinct from a local path such as `models/export/my-model.gguf`. The Rust API `Cache::resolve_gguf` returns the verified file path.

For GGUF downloads, the resolver uses the release pin or saves the Hub LFS digest for offline verification. When neither is available, a trusted manifest must cover the selected file. Entries for other files do not participate in GGUF verification. Safetensors manifests still need to cover the exact shard set.

The model project specifies the default commit and required SHA-256 digests. A local manifest cannot override a release pin. The SheetSage2 adapter also specifies its parent's revision and weight digest.

For an alternate Hub revision, the resolver can use the supplied weight manifest or the Hub's LFS digests. For a custom export with different weights, supply a trusted `weights_manifest.json`. The resolver accepts two formats.

- A single file record has `filename`, `bytes` and `sha256` fields.
- A `files` object maps each weight filename to a record with `bytes` and `sha256`. Include exactly the files referenced by `model.safetensors.index.json` for sharded weights.

If verification fails, check the selected revision and the file named in the error. Restore the file from the intended release. Recomputing the expected hash from a suspect file defeats the check.

## Parallel verification

For large cached files, `PinnedFiles::file_with_parts` checks the file length
and every byte against the SHA-256 digests of contiguous ranges. The caller
must pin the lengths and digests at build time. Derive them only from a release
that passed the whole-file SHA-256 check. Divide the file length by the number
of ranges and round up. The last range contains all remaining bytes. A new
download always uses the whole-file release digest. [MOSS](../moss_sfx/src/releases.rs)
uses 16 ranges for each file.

## Rust API

Define a [Spec](src/lib.rs) in the model project. Use the verified path to open the [native safetensors loader](../native/src/checkpoint.rs). This example uses only cached files.

```rust
use checkpoints::{Cache, Spec};
use native::{Result, checkpoint::Weights};
use std::path::Path;

fn load_cached(spec: &Spec) -> Result<Weights> {
    let cache = Cache::workspace(true)?;
    let snapshot = cache.resolve(spec, Path::new(spec.id), None)?;
    Weights::open(snapshot.path())
}
```

Use `Cache::workspace(false)` to allow downloads. `Snapshot::identity()` gives the configuration digest and verified weight records. `Snapshot::require_weight` compares a required digest with the verified record without a second read of the weights.

## Tests

The tests use temporary files and synthetic metadata. They do not need a network connection or model weights.

```sh
cargo test --offline --locked -p checkpoints
```

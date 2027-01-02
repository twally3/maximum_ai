# MiniMax H3 CUDA follow-up review

Reviewed `feature/minimax_h3_cuda` at `044088f` against `master` at `139bc0f`.
The five commits since `5e207ad` address the seven original findings in code.
**Restore piped WAV input before merging.** The shared speech reader now fails
on a valid input that worked on master. Linux CUDA verification is still open.

## Open findings

### Medium — Piped WAV input fails in the speech reader

[read_wav](native/src/wav.rs#L9) passes a file directly to the shared reader.
[Chunks::open](native/src/riff.rs#L18) seeks to the end to validate the RIFF
extent. Pipes and FIFOs cannot seek. With a fresh pipe for each revision,
master decoded 21,760 samples from the Parakeet welcome fixture. The branch
returned OS error 29 (`NotSeekable`, `Illegal seek`). Regular files still work.

This affects [Parakeet](parakeet/src/cli.rs#L94) and
[Nemotron](nemotron/src/cli.rs#L157) when given a path such as `/dev/stdin`.
The [Nemotron diarization library](nemotron_diarization/src/lib.rs#L13)
also exports this reader. Its [CLI](nemotron_diarization/src/main.rs#L264)
uses a separate Core Audio path.

Preserve sequential input in the speech reader while keeping H3's bounded
reads for seekable media. Add a regression test comparing the samples from a
regular file and a pipe. Keep RIFF extent and incomplete-frame checks in both paths.

Run this probe from the branch root without weights or a GPU. It fails on
`044088f` and should exit successfully after the fix.

```sh
probe_dir=$(mktemp -d)
rustc --edition 2024 -Awarnings -o "$probe_dir/wav" - <<'RS'
type Error = Box<dyn std::error::Error + Send + Sync>;
type Result<T> = std::result::Result<T, Error>;
fn invalid(message: impl Into<String>) -> Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message.into()).into()
}
#[path = "native/src/riff.rs"] mod riff;
#[path = "native/src/wav.rs"] mod wav;
fn main() -> Result<()> {
    let regular = wav::read_wav("parakeet/tests/fixtures/welcome.wav")?;
    assert_eq!(regular.len(), 21_760);
    assert_eq!(wav::read_wav("/dev/stdin")?, regular);
    Ok(())
}
RS
cat parakeet/tests/fixtures/welcome.wav | "$probe_dir/wav"
```

### Low — The speech format test can pass without enforcing mono and 16 kHz

[rejects_bad_wav_without_resampling_or_downmixing](native/src/wav.rs#L201)
changes the channel count or sample rate without updating the block alignment,
byte rate or payload. [PCM header validation](native/src/wav.rs#L64) rejects
these inputs before the [speech restrictions](native/src/wav.rs#L15) run.

Add two internally consistent PCM16 inputs with complete frames. Use 16 kHz
stereo with 4-byte alignment and 64,000 bytes/s, and 24 kHz mono with 2-byte
alignment and 48,000 bytes/s. Check that the shared PCM reader accepts each
and the speech reader rejects each. Keep the malformed-header cases separately.

## Benchmark results

### Speech WAV decoding on Apple Silicon

| 10-minute mono input | Master `139bc0f` | Branch `044088f` | Time change |
| --- | ---: | ---: | ---: |
| Float32 | 7.73 ms | 9.89 ms | +2.16 ms (+28%) |
| PCM16 | 5.21 ms | 3.81 ms | −1.40 ms (−27%) |

The optimized Rust probe timed `read_wav` with a warm file cache on macOS
27.3.1 (arm64, rustc 1.100.1, `-O`). Each input contained 9,600,000 silent
samples at 16 kHz. Each of three runs alternated the readers' order over 11
timed calls per reader. The table reports the median of the three run medians.
These measurements cover file reading and decoding only. Full inference
latency remains unmeasured.

Both readers returned identical samples for both synthetic inputs and all
four repository WAV fixtures (`welcome`, `dialogue`, `group` and `overlap`).

### H3 reference media before and after the fixes

| Standalone host probe | Original CUDA branch `e75d43e` | Reviewed branch `044088f` |
| --- | ---: | ---: |
| 12 kHz alias amplitude after 48 to 32 kHz conversion | 0.07866 | 0.000172 |
| Peak RSS for 1 second of AVI | 12.5 MiB | 4.7 MiB |
| Peak RSS for 10 seconds of AVI | 103.6 MiB | 4.7 MiB |

The alias probe used a 0.5-second, 20 kHz sine in PCM16. The unwanted
component fell by about 53 dB. Both 512×288 BGR24 AVI sources ran at 24 fps
and returned the requested 22 frames. RSS covers the macOS reader process
without model or GPU allocations.

The reader also accepted 96 kHz stereo extensible PCM16 and float32 WAVs
and rejected malformed RIFF WAV and AVI inputs. Interrupted export, retry
and destination collision tests passed. The benchmark script reported
preparation, generation, wall time and peak host RSS for sample GNU and BSD
timing logs. The platform documentation now describes both backends.

## Projects to benchmark next

Only MiniMax H3 uses CUDA. Shared audio changes also reach these Apple Silicon paths.

| Priority | Project | Measurement |
| --- | --- | --- |
| High | `minimax_h3` | Run the Linux CUDA checks and full render. Repeat the [Metal baseline](BASELINE.md#minimax-h3) on the same Mac for both revisions. |
| Medium | `parakeet`, `nemotron` | Compare PCM16 and float32 input loading separately from end-to-end transcription. Include a piped input after the fix. |
| Low | `nemotron_diarization` | Check the exported WAV reader and fixture tests. The CLI uses Core Audio. |
| Low | `ace_music`, `htdemucs` | Compare stereo loading and resampling at native and converted rates. The shared polyphase filter math is unchanged. |

## Verification and remaining work

The Apple Silicon workspace run passed **283 tests with zero failures**.
The locked offline all-targets suite passed 244 and ignored 110. A separate
release run passed 39 of those ignored tests, leaving 71 unrun, primarily
because model weights or fixtures were unavailable.

| Workspace package | Standard passes | Additional passes | Total passes | Still skipped |
| --- | ---: | ---: | ---: | ---: |
| `ace_music` | 43 | 6 | 49 | 22 |
| `breeze_tts` | 29 | 0 | 29 | 5 |
| `checkpoints` | 21 | 0 | 21 | 0 |
| `htdemucs` | 5 | 0 | 5 | 1 |
| `minimax_h3` | 36 | 11 | 47 | 10 |
| `moss_sfx` | 7 | 1 | 8 | 2 |
| `native` | 28 | 6 | 34 | 0 |
| `nemotron` | 10 | 0 | 10 | 5 |
| `nemotron_diarization` | 15 | 0 | 15 | 5 |
| `parakeet` | 6 | 0 | 6 | 4 |
| `qwen3_tts` | 6 | 1 | 7 | 6 |
| `qwen_image` | 18 | 9 | 27 | 7 |
| `sheetsage2` | 8 | 0 | 8 | 2 |
| `yue2` | 12 | 5 | 17 | 2 |
| **All packages** | 244 | 39 | 283 | 71 |

Formatting, whitespace and shell syntax checks passed. The four H3 feature
combinations passed on macOS, where the CUDA flag is inactive. No new
third-party Cargo packages, model files or generated outputs were added.
Shared media code lives in `native` and H3 kernels stay in the model project.

A separate macOS harness ran 33 Rust host tests with unavailable CUDA calls
stubbed and buffered I/O. These tests are excluded from the workspace total.
To finish the [contribution checks](CONTRIBUTING.md#test-a-change), run the
[Linux CUDA checks](minimax_h3/README.md#cuda-checks) with the toolkit and a
GPU. Use a filesystem supporting `O_DIRECT` for `TMPDIR`. Confirm that
`direct_io_reads_unaligned_range_through_eof` and `tiled_windows_match_host`
execute. Check real checkpoint verification, nvJPEG and model output, then
record preparation time, generation time, full wall time, host RSS and GPU
memory separately for the render.

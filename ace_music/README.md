# ACE Music v1 Flash

[ACE Music](https://acemusic.ai) generates 48 kHz stereo music from a caption, optional lyrics and an optional ABC score. This [maximum_ai](../README.md) package provides a Rust library and a CLI. It uses Metal for inference, Accelerate for signal processing, ICU for tokenization, Natural Language for vocal language detection and Core Audio for stereo input and FLAC or AAC output. It needs Apple silicon, macOS 15 or newer, Apple's Command Line Tools and Rust 2024. There are no third-party Cargo dependencies or Python runtime requirements.

## Quick start

Run from the workspace root. A first generation with the defaults downloads about 12.7 GiB, including the BF16 language model and DSpark. Build help works offline without weights.

```sh
cargo build --release --locked -p ace_music
target/release/ace_music --help
target/release/ace_music generate \
  "Sparse brushed drums and soft piano, intimate instrumental jazz trio, warm acoustic bass" \
  --duration 6 --no-end --seed 123 --save outputs/ace --output outputs/ace/song.wav
```

Listen to `outputs/ace/song.wav`. The default output path is `outputs/ace_music/song.wav`. Use a new path and save directory for each run. Existing files with those names are replaced. Use `-o - --format wav` for binary stdout. The CLI writes 24-bit WAV, FLAC or AAC in M4A with listening gain targeting −16 LUFS and oversampled soft clipping. Use `--raw` to skip processing. Use `--json` to print a single summary including seed, elapsed time, sample count per channel and available intermediates.

To add vocals, run

```sh
target/release/ace_music generate "Quiet downtempo synth pop, clear female voice, soft electric piano" \
  --lyrics $'[Verse]\nWe drew the sky on a scrap of paper\nFolded the stars and sent them away' \
  --bpm 96 --language en --duration 24 --seed 82 --sampler ab3 \
  --save outputs/verse --output outputs/verse/song.flac
```

During generation the CLI reports model loading, plan and ABC token rates, music tokens against the budget, rendering windows, diffusion steps and decoder chunks on stderr. Music progress includes retained codes. The rate counts new codes and excludes time spent in streaming callbacks. Batch token counts cover the current group of songs. Use `-q` or `--quiet` to suppress progress. JSON, stage text and piped audio stay on stdout.

For a new directory on each run, use `--out outputs/runs` with `generate`. This writes `music.wav` and the composition files in a unique subdirectory, and prints JSON with the session path, token count, samples per channel and listening gain. `--staged` finishes composition and releases the language model before loading the renderers. This reduces peak memory and delays the first audio callback.

### Generation defaults

The CLI and library use the same generation settings for individual songs and batches. Pass only the options you want to change.

| Setting | Default | CLI override | Rust override |
|---|---|---|---|
| Language model precision | BF16 | `--bits 4` or `--bits 8` | `Config.bits` |
| Generate ABC score | On | `--no-abc` | `Request.abc = false` |
| Midpoint intervals | 32 | `--steps 16` | `Request.render.steps = 16` |
| Rendering | Whole song | `--windowed` | `Request.render.whole_song = false` |
| Plan and ABC proposals | 7 | `--draft-text 0` | `Config.draft_text = 0` |
| Music proposals | 4 | `--draft-music 0` | `Config.draft_music = 0` |

To use the previous single-song CLI settings, append `--bits 4 --no-abc --steps 16 --windowed --draft-text 0 --draft-music 0`. For the previous first window with `--out`, use `--fixed-window` in place of `--windowed`. The previous batch settings also used a fixed first window and kept DSpark enabled.

### Generating several songs

Use `batch` with a JSON array of captions or generation objects. A file named `-` reads stdin. This example generates three independent performances and writes one JSON summary per line in input order.

```sh
target/release/ace_music batch - --out outputs/ensemble --concurrency 3 \
  --seed 120 --no-end --duration 6 <<'JSON'
[
  "Sparse brushed drums and soft piano",
  {"caption":"Cello and pizzicato bass", "abc":false, "bpm":88},
  {"caption":"Muted trumpet and piano", "duration":8,
   "sampling":{"music":{"temperature":0.9,"top_k":150}}}
]
JSON
```

For several takes of one prompt, use `target/release/ace_music generate "Fingerpicked guitar with soft strings" --count 4 --concurrency 2 --duration 6 --seed 42 --out outputs/takes`. The base seed increments for each take. A JSON row can override it. Use `ace_music examples` to list the 200 Flash prompts, `examples --json` to inspect their text, and `--example ID` or the JSON field `example` to set the description and lyrics.

- Choose `--stage plan`, `score`, `tokens` or `generate` with `batch`. Generation is the default. The tokens stage saves compositions without loading the audio models. Each song has a separate session directory. The CLI keeps one decoded song in memory at a time.
- CLI controls provide defaults for each row. The [JSON reader](src/prompts.rs) accepts inline `lyrics`, `plan`, `score`, `score_prefix`, unshifted `prefix` or `style` codes, musical metadata, score edits, sampling and render settings. Use underscore names such as `loop_depth`, `no_end` and `cfg_scale`. Select model precision, adapters, prepared recordings, output format and mastering once per queue.
- Concurrency ranges from 1 to 4 and defaults to 4 for queues. Larger queues run in successive groups. The LM shares projections across active songs and independently commits each verified prefix. A finished song drops out of the group. Mixed loop depths use independent steps. Audio rendering follows composition and runs one song at a time.
- `batch` and `--count` enable DSpark by default, requiring the additional drafter checkpoint. With three or four songs in a stage the standard plan and music caps fall from 7 and 4 to 4 and 3. ABC retains 7. `--draft-text 0 --draft-music 0` disables speculation. A different grouping can change the sampled sequence. See the [Q4, Q8 and BF16 caption-to-WAV benchmarks](bench/PRECISIONS.md) and [LM batch measurements](bench/BATCHES.md).
- In a recording session, `audio.f32` holds the unmastered interleaved stereo samples, `events.jsonl` records generation progress and `checkpoint.json` retains a resumable composition. For a single song, `--checkpoint` can redirect this file. Single-song streaming appends PCM as windows complete. Queued songs write PCM on completion. Use a separate destination for resumed audio.

If an unfinished generated score contains complete bars, Flash keeps those bars. With no playable bar it can continue music generation without a score. A score-only request reports the failure.

The library exposes `Request::batch_json`, `Request::with_example`, `examples`, `Model::plan_batch`, `score_batch`, `compose_batch`, `compose_batch_with_progress`, `render_composition` and `generate_batch`. For large queues, collect compositions and render them one at a time to bound waveform memory.

```rust
use ace_music::{Config, Model, Request, Result};

fn compose() -> Result<()> {
    let base = Request {
        duration: Some(6.0),
        abc: false,
        seed: 120,
        ..Default::default()
    };
    let songs = base.batch_json(r#"["Muted piano trio","Acoustic bass and brushes"]"#)?;
    let mut model = Model::new(Config::default())?;
    let tracks = model.compose_batch(&songs, 2)?;
    for (i, track) in tracks.into_iter().enumerate() {
        let song = model.render_composition(&songs[i], track)?;
        println!("Take {i} has {} stereo frames", song.audio.rows);
    }
    Ok(())
}
```

### Planning and composition

The CLI and library generate instrumental music with an ABC score by default. The CLI prints the chosen seed to stderr. Omit the seed or use a negative value for a new seed. The library defaults to seed zero. A duration sets a token budget. The model can finish early unless you use `--no-end`. Without a duration, the plan estimates the length and music can continue up to `--max-duration` (default 600 seconds) or the available 24,576-token context. Use 0.08 to 600 seconds. Each music frame represents 40 ms.

- Supply lyrics directly, via `--lyrics-file PATH` or from stdin with `--lyrics-file -`. The LM sees the first 4,096 characters of the prompt including headings. Empty lyrics and lines containing only bracketed tags count as instrumental.
- Override the plan with `--bpm`, `--timesignature 6/8`, `--keyscale "D minor"` or `--language en`. Use `--plan-caption` to replace the plan description and `--plan-caption-prompt` to also use it as the prompt after planning.
- Use `--abc` to enable score generation or `--no-abc` to skip it. Use `--score FILE` for an existing ABC file or `--cover-audio FILE` to transcribe a recording with [SheetSage2](../sheetsage2/README.md). The cover uses the transcribed score. Supply the words separately for vocals.
- Set `--loop-depth` to 1, 2 (default) or 3. Change sampling by stage, for example `--plan-top-k 1`, `--abc-top-p 0.9`, `--music-temperature 0.9`, `--music-penalty 1.2` or `--music-window 50`. The [sampling presets](src/options.rs) give the defaults.
- DSpark defaults to `--draft-text 7 --draft-music 4`. Set both to zero to skip the drafter download and disable speculation. See the [30-configuration comparison](bench/README.md) for speed and variation across seeds. Each stage accepts 0 to 8. The implementation verifies blocks against the selected target, restores convolution and recurrent state after rejections and samples from the residual distribution. The drafter uses the target precision and shares its vocabulary weights. See the [measured results](../BASELINE.md#ace-music-v1-flash).
- Use `--prefix FILE` to retain the beginning of an earlier composition. The prefix counts toward the duration. Use `--style FILE` for a style reference in the prompt. Both take JSON music codes. Style also accepts a prepared reference directory, a recording or a session containing audio. Choose `--style-as slot|turn|both` to control where it appears. Add `--style-turn` to include an earlier chat turn and `--no-style-slot` to use only that turn.
- Supply `--style-latent FILE` with the matching style codes or `--voice TOKENS LATENT WORDS` with a saved clip and its UTF-8 lyrics file. Prepared clips need an even number of frames, at most 526. Provide new lyrics for a voice reference. Flash generates an ABC guide for a new vocal and uses the voice clip for diffusion when both references are present. The model renders the song in one pass and discards the clip before decoding.

Use `--score-semitones` (−12 to 12) to transpose all voices and chord symbols, or `--score-octaves` (−2 to 2) to change the vocal register. With a supplied score or cover, `--speed` (0.5 to 2) scales the tempo and adjusts the specified duration. `--melody-only` removes chord names and `--instrumental` assigns the vocal melody to an instrument. Use `--bpm` for a literal target tempo or `--retime BPM` to keep the melody near its original speed by changing how beats are counted. Retiming handles simple note and rest lengths, ties and chord symbols. With notation it cannot split safely, it uses the closest half or double tempo. The library exposes [ScoreEdit::apply](src/score.rs) and [retime](src/tempo.rs).

Run stages separately to inspect or reuse the results. Text commands print to stdout unless given an output path.

```sh
ace=target/release/ace_music
caption="Gentle electric piano with a slow brush rhythm"
dir=outputs/stages
"$ace" plan "$caption" --duration 12 --seed 37 -o "$dir/plan.txt"
"$ace" score "$caption" --plan "$dir/plan.txt" --seed 37 -o "$dir/score.abc"
"$ace" tokens "$caption" --plan "$dir/plan.txt" --score "$dir/score.abc" \
  --duration 12 --no-end --seed 37 -o "$dir/tokens.json"
"$ace" render "$caption" --plan "$dir/plan.txt" --tokens "$dir/tokens.json" \
  --seed 37 --save "$dir" -o "$dir/song.wav"
```

### Score files

`--score-prefix FILE` continues a header ending in a key line or a prefix ending at a complete bar. Use `--cover DIR` for a saved composition. This reads the score if present and uses SheetSage2 on the recording otherwise. A standalone ABC file also works.

`score` infers the output format from `.abc`, `.mid` or `.musicxml`. To generate music and export notation together, add `--score-output outputs/melody.mid` or `--score-format musicxml`. A format by itself puts the score next to the audio. To convert an existing score without loading a model, run

```sh
target/release/ace_music export-score outputs/verse -o outputs/verse/melody.mid
target/release/ace_music export-score outputs/verse/score.abc -o outputs/verse/melody.musicxml
```

[encode_score](src/score/export.rs) exports Flash's single-note voices with meter, fixed tempo, key signature, accidentals, lengths, bar rests, ties and chord labels. The MIDI file uses a tempo track and one melodic channel per voice. MusicXML writes one part per voice. Keep the ABC for richer notation such as simultaneous note groups, repeats, tuplets, decorations or changing meters.

### Stem separation

Use `separate` with a file or a session directory containing `music` or `song`
audio. It writes 48 kHz stereo float WAVs with the original frame count and
without listening gain or clipping. Use a separate output directory for each
recording. Files with the same name are replaced.

```sh
ace=target/release/ace_music
"$ace" separate song.wav --out outputs/four --json
"$ace" separate song.wav --model htdemucs-6s --out outputs/six
"$ace" separate song.wav --stem vocals --out outputs/solo
"$ace" reference song.wav --as voice --separate --save outputs/voice
"$ace" generate "A quiet acoustic ballad" --voice-mix song.wav --voice-lyrics passage.txt \
  --lyrics-file new-song.txt --out outputs/runs
```

The default `htdemucs` model extracts vocals, drums, bass and other instruments.
`htdemucs-6s` also extracts guitar and piano. `--json` reports the model,
duration, rate, scale, paths, peaks and RMS levels. Use `--backend cpu` for
separation without Metal. The [standalone CLI](../htdemucs/README.md) exports
at the model rate of 44.1 kHz. Use its `download` command to cache the selected
weights before running with `--local-files-only`.

`--voice-mix` isolates the vocals before passage selection. Supply the words
of the selected passage in `--voice-lyrics` or omit them for Parakeet.
`--lyrics` and `--lyrics-file` still describe the new song. For `reference
--as voice --separate`, use `--lyrics-file` for the passage. Use `--voice-start`
or `reference --start` to choose an offset in seconds. Select the six-stem
separator with `--stem-model htdemucs-6s`. The separator is released before
voice encoding. Isolated vocals and prepared references bypass HTDemucs.

Mixed references save a **full-length isolated vocal** and checksum in
`outputs/ace_music/vocals`. Set `--stem-cache DIR` to choose a private location.
The cache key includes the source file digest, model revision, variant, backend
and processing version. Changing the lyrics or passage reuses the vocal.
Remove the cached WAV and checksum when you no longer need them.

In the library, `stems::separate(mix, config, None, |done, total| {})` takes
a 48 kHz stereo tensor and returns all named tracks. Pass `Some("vocals")`
to reconstruct just the voice. Set `request.voice` to
`Some(model.voice_from_mix(path, words, start, &stems::VoiceOptions::default())?)`
to use a mixture. Pass `None` for automatic words or `Some("…")` for manual
lyrics. `Model::voice_from_audio` takes an isolated recording.

### Importing recordings

Core Audio decodes files at their original sample rate. ACE duplicates mono or keeps the first two channels, then uses a [Rust polyphase filter](../native/src/audio/polyphase.rs) to match upstream SciPy resampling to 48 kHz. Files already at 48 kHz skip the filter. The CLI and library use this path for imports and voice and style references. Call `ace_music::read_audio(path)` to prepare a file for `Model::encode` or `Model::encode_latent`.

Files can be up to ten minutes. Use recordings you have permission to process. These examples reuse the quick start output.

```sh
ace=target/release/ace_music
"$ace" encode --audio outputs/ace/song.wav --save outputs/import
"$ace" tokenize --latent outputs/import/latent.f32 -o outputs/recovered.json
"$ace" filter --audio outputs/ace/song.wav --hissyfilter 0.7 -o outputs/clean.wav
"$ace" generate "A quiet jazz trio at dusk" --style-audio outputs/ace/song.wav \
  --duration 8 --seed 45 --out outputs/runs
```

`encode` stores original-level latents and music codes. It matches the signal to −13 dB RMS for the tokenizer, so `tokenize` on saved original-level latents can give different codes. Use `--latent-only` to skip the tokenizer. Both commands accept an optional caption and lyrics. `--hissyfilter` accepts 0 through 1 before mastering. It defaults to 1 for the standalone filter and 0 for other audio commands.

- `--style-audio FILE` chooses the loudest 20 seconds of the mix, or the available duration for shorter clips.
- `--voice-audio FILE WORDS` takes an **isolated vocal** and the UTF-8 lyrics of the clip. It selects a passage ending at a pause. `--voice-auto FILE` uses [Parakeet](../parakeet/README.md) word times to guide selection and writes the recognized words to `voice.txt` with `--save` or `--out`. `--lyrics-audio FILE` transcribes the lyrics for the new song. Inspect the lines before generating with `target/release/ace_music lyrics --audio vocals.wav --json`. The JSON includes start and end times in milliseconds. Omit `--json` for plain text. Check the result, especially with singing or backing instruments.
- Supply at least three seconds. `--voice-start SEC` and `--style-start SEC` override automatic starts. Each reference is aligned to frame pairs with short fades and 26 silent frames. Use [reference_window](src/reference.rs) to inspect sample bounds.

To cache a style or voice for repeated use, run `target/release/ace_music reference outputs/ace/song.wav --as style --save outputs/style` and pass `--style outputs/style`. For an isolated vocal use `--as voice`, optionally with `--start SEC` and `--lyrics-file WORDS`, then pass the saved directory to `--voice`. Omit the words to run local speech recognition. Use `--separate` if the voice is part of a mix.

The tokenizer uses the caption “Solo singing voice, a cappella, no instruments” with the clip's words for voice references and “A song” without lyrics for style references. Cached references keep their existing tokens and latents. To apply the current resampling and captions, run `reference` again on the source recording and save to a new directory.

For comparisons with MLX, [reuse the original application's saved voice reference](bench/VOICE.md). This preserves the exact tokens, latent rows and words. Encoding the same audio separately can change the composition even with the same seed.

### Saving progress

```sh
ace=target/release/ace_music
"$ace" generate "Quiet fingerpicked guitar" --duration 12 --no-end --seed 44 \
  --checkpoint outputs/guitar.json -o outputs/guitar.wav
"$ace" generate --resume outputs/guitar.json --duration 24 --no-end \
  --checkpoint outputs/longer.json -o outputs/longer.wav
```

`--checkpoint` atomically saves the completed plan and optional score, then updates the committed music prefix roughly every 125 tokens and at completion. `--resume` restores these plus the caption, lyrics, seed and requested duration. Reapply references, adapters, generation flags and sampling settings. Continuation starts a fresh sampling stream and renders the full sequence again. It preserves the prefix codes. The waveform around the join can change. Use `decode` to replay saved latents.

### Working with saved sessions

A [Session](src/session.rs) is a local directory. `--out` saves the recording alongside the model outputs. When using `--save`, put the recording in that directory as `music` or `song` with a WAV, FLAC or M4A extension for automatic discovery. Use a separate destination for every edit.

```sh
ace=target/release/ace_music
"$ace" list outputs
"$ace" show outputs/ace
"$ace" retake outputs/ace --at 3 --raw --save outputs/take -o outputs/take/music.wav
"$ace" replace outputs/take --from 2 --to 4 --length 1.6 --raw \
  --save outputs/changed -o outputs/changed/music.wav
"$ace" rerender outputs/ace --strength 0.5 -o outputs/variation.m4a
"$ace" remix outputs/verse "Jazz trio, walking bass" --speed 1.2 -o outputs/jazz.wav
"$ace" export outputs/ace -o outputs/jazz-original.flac
```

`list` scans one directory level. It and `show` print JSON. `export` converts saved audio without additional gain. These operations and `export-score` need no checkpoints or Metal.

`retake` rounds down to an even frame at 25 Hz. With the original latent it locks the retained prefix and fades the continuation after the cut. It uses the original PCM when available and otherwise decodes the latent. A token-only directory can retain only the codes. Use `--raw` and lossless audio to keep the samples unchanged. The library exposes `Session::retake` and `Model::retake_with_progress`.

`replace` accepts new lyrics and a description. For a middle edit the model can read the kept ending first, followed by the beginning. The CLI infers the line after the changed words, avoiding this rearrangement at verse starts. Override it with `--next-line N` (one-based, 0 disables). The library exposes `line_after_edit` and `Request::next_line`. A remix retains the score and words and makes a new plan. A rerender keeps the music codes.

### Rendering, editing and decoding

`--save DIR` saves `caption.txt` and `lyrics.txt` with a composition and writes available stages as `plan.txt`, `score.abc`, `tokens.json` and `latent.f32`. Plans use the model's flat mapping with wrapped scalar values. Codes are integers from 0 through 32,767. Each latent row contains 128 little-endian float32 values at 25 Hz. Decoding one row produces 1,920 stereo sample frames.

The following commands use the quick start files. The variation starts partway between the saved latent and noise. Strength ranges from greater than zero through one. The edit replaces seconds 2 through 4 with 1.6 seconds of new music. Edit positions round to pairs of frames. Use a zero length to delete a section or equal start and end times to insert music. New music needs a preceding frame. The edit preserves the latent outside its 16-frame crossfade margins. To preserve the source samples as well, add `--audio "$dir/song.wav" --raw` to the edit command. Use a source at the same level as the latent. The editor decodes the changed window, blends the audio over 20 ms at each join and fades exposed ends after a cut. Mastering or filtering the output affects the whole track.

```sh
ace=target/release/ace_music
dir=outputs/ace
"$ace" decode --latent "$dir/latent.f32" -o outputs/replay.wav
"$ace" render "Soft jazz piano" --tokens "$dir/tokens.json" --latent "$dir/latent.f32" \
  --strength 0.45 --cfg-scale 2 --seed 4 -o outputs/variation.wav
"$ace" edit "Soft jazz piano" --plan "$dir/plan.txt" --tokens "$dir/tokens.json" \
  --latent "$dir/latent.f32" --from 2 --until 4 --length 1.6 --seed 4 \
  --save outputs/edit -o outputs/edit/song.flac
```

The default midpoint solver uses 32 intervals. AB3 uses 15 with a midpoint start. Euler uses 16. Set `--steps` to 1–100 and `--cfg-scale` to 1–20. Guidance above one requires two evaluations per velocity.

By default, `--whole-song` waits for all music tokens and runs diffusion on the complete song. Memory and attention cost grow with duration. For long songs or earlier audio callbacks, use `--windowed` to start with 256 frames, or `--fixed-window` to start with 768. Both add 512 frames at a time and carry 256 frames of overlap. Set `--redo 12|16|32` for the overlap margin (default 16). It has no effect on a new whole-song render without reference audio. Streaming crossfades the PCM at window boundaries, so decoding the final latent can sound slightly different there.

## Library

Add `ace_music = { path = "../ace_music" }` to a sibling crate. Run the executable from the workspace so it can find the model cache.

```rust
use ace_music::{Config, Model, Request, Result, save_audio};

fn main() -> Result<()> {
    let mut model = Model::new(Config::default())?;
    let request = Request {
        caption: "Piano and soft brushed drums".into(),
        duration: Some(6.0),
        no_end: true,
        seed: 123,
        ..Request::default()
    };
    let song = model.generate(&request)?;
    save_audio("outputs/ace-library.wav", &song.audio, true)
}
```

Set `Config` fields before calling `Model::new`. For example, `Config { bits: 4, draft_text: 0, draft_music: 0, ..Config::default() }` loads Q4 without DSpark. Set `request.abc = false` to skip score generation. Use `request.render = ace_music::Render { steps: 16, whole_song: false, ..Default::default() }` for adaptive windows. Set `request.render.fixed_window = true` to select fixed windows. This takes precedence over `whole_song`.

The library is silent by default. Call `model.set_progress_handler(|line| eprintln!("{line}"))` for the same stage updates as the CLI. Call `model.clear_progress_handler()` to stop them. Streaming and checkpoint callbacks work independently.

Reuse the [Model](src/model.rs) across requests. Components load on demand. `preload` warms all three. `stream` passes stable blocks of unprocessed interleaved stereo floats to a fallible callback and returns the composition and latent. Returning an error cancels generation at the callback. `plan`, `score`, `compose`, `render`, `variation`, `edit` and `decode` expose individual stages. `stream_with_progress` and `generate_with_progress` report the plan, score and committed codes and support cancellation. `encode_latent`, `tokenize`, `encode`, `reference_at`, `recognize_voice` and `filter` handle recordings. Use `recognize` and `lyric_lines` for timed lyrics. Pass the source PCM to `edit_with_audio` to retain samples outside the joins. `save_audio_with_gain` returns the applied linear gain. Library edit ranges use 25 Hz frame indices with an exclusive end.

## Checkpoints

[Flash revision 24af681](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/24af681c6be59f85cca8213a898de2e0b854ea04) is pinned in [releases.rs](src/releases.rs). The [workspace resolver](../checkpoints/README.md) verifies each required file against its SHA-256 before use. Select the 4-bit, 8-bit or BF16 (default) language model with `--bits 4|8|16`. They share the same tokenizer and loop parameters. The diffusion tower and its two text encoders use BF16 and the decoder uses FP16. The model cache and generated outputs are ignored by Git.

```sh
target/release/ace_music download
target/release/ace_music plan "Lyrical upright bass" --local-files-only --seed 5
```

`--model` accepts the pinned ID or a matching local snapshot under `models/`. `--revision` accepts the pinned commit. Offline covers also need the two SheetSage2 checkpoints. Automatic lyrics require the Parakeet GGUF. For offline audio import and filtering, run `download --audio-models` online once. This also verifies the BF16 LM (about 3.6 GiB), the MS2 encoder (161 MiB), tokenizer adapter and projector (273 MiB) and Hissyfilter (under 1 MiB). The default download includes the 2.9 GiB drafter. Model memory exceeds the on-disk size because projections are packed for matrix multiplication. Validation used a 48 GiB M3 Max.

Local `--lora FILE SHA256 SCALE` and `--dit-lora FILE SHA256 SCALE` accept one safetensors file per tower under `models/`. Use the effective positive scale including any alpha/rank factor, up to 2. The loader checks the digest, supported linear projections, paired A/B shapes and finite values. See [adapter.rs](src/adapter.rs) for supported keys.

## Verification and scope

```sh
cargo test --offline --locked -p ace_music
cargo test --offline --locked -p ace_music --no-default-features
cargo test --offline --locked -p ace_music --no-default-features --features covers
cargo test --offline --locked -p ace_music --no-default-features --features stems
cargo test --offline --locked -p ace_music --no-default-features --features metal,stems
cargo test --offline --locked -p ace_music --no-default-features --features metal
# Cache the default model and optional recording components on a Metal Mac
cargo run --release --locked -p ace_music -- download --audio-models
cargo test --offline --locked --release -p ace_music --lib -- --ignored --skip speculative_matrix --skip end_to_end_matrix --nocapture --test-threads=1
```

Default features are `metal`, `covers` and `stems`. Use `--no-default-features --features metal,covers` to omit HTDemucs. Use `metal,stems` for separation and manual voice lyrics without Parakeet or SheetSage2. Use `metal` alone to omit all three optional models. Without Metal the crate still provides option validation, formats and audio output. The [inference baseline](../BASELINE.md#ace-music-v1-flash) records numerical comparisons and remaining speed differences with the [MLX reference](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/bfce8631e4bb70566bf9a6b9f28dfa998af9cfde).

Equal seeds across implementations can produce different music because the sampler and loop initialization have different random streams. For unspecified vocal language, the port uses the macOS language recognizer on lyrics without section tags and falls back to English if recognition fails. This can differ from the reference classifier. The CLI and library support local queues with up to four active songs. The port omits the resident service's live controls, the external audio.cpp model catalog, automatic stem separation and video export. Audio export supports WAV, FLAC and M4A. The service’s MP3, Vorbis and Opus encoders are absent. Parakeet provides word recognition in place of the external ASR tools. Trained user LoRAs and ten-minute renders remain unverified.

## Licenses

The source follows the Apache 2.0 reference implementation. See the [third-party notices](../THIRD_PARTY_NOTICES.md). The separate [ACE Music](https://acemusic.ai) checkpoint includes its [Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/24af681c6be59f85cca8213a898de2e0b854ea04/LICENSE) and Apache license file.

ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved.

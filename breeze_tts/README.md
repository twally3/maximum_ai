# Breeze TTS 2

Generate English and Chinese speech locally on macOS with a Rust library,
CLI and HTTP server. The port uses the workspace's Qwen3-TTS 12 Hz codec,
Metal and Accelerate. It requires no Python runtime or third-party packages.

The [BreezeBlue license](https://huggingface.co/BreezeBlue/Breeze-TTS-2/blob/3e28c5151381a722f1d8661b4118c298caa77aa4/LICENSE)
restricts the model and self-hosted outputs to research and non-commercial use.
Use only voices and recordings you have permission to use.

## Build and checkpoints

Run from the workspace root with Rust 2024 and Apple's Command Line Tools.

```sh
cargo build --offline --locked --release -p breeze_tts
target/release/breeze_tts --help
target/release/breeze_tts download
target/release/breeze_tts generate --local-files-only --fast-all \
  --text 'Good morning. Welcome to the show.' --output outputs/hello.wav
```

The first inference can also download the [pinned release](src/releases.rs).
Allow about 7.7 GB of disk for the model, bundled codec, tokenizer, configs
and license. The [checkpoint resolver](../checkpoints/README.md) checks
every SHA-256 on each load. Use `--model BreezeBlue/Breeze-TTS-2` (default),
or give the same release as a directory under `models/` with its
`audio_tokenizer/` subdirectory. A positional model argument works too.
Only the pinned revision is accepted. `--local-files-only` disables model
downloads. Cargo's `--offline` applies to the build.

The default `--backend auto` uses Metal when available. Use `--backend cpu`
for Accelerate, or `--backend metal` to require a GPU. Build with
`--no-default-features` for a CPU-only binary. CPU projections cache FP32
weights as needed. Leave extra memory for these and for batched requests.

## Cargo examples

Run any example from the workspace root. Each calls the Rust library directly
and generates its own synthetic recordings. You can run them in any order
without supplying audio or running the CLI first.

```sh
cargo run --release -p breeze_tts --example voice_design
cargo run --release -p breeze_tts --example performance_transfer
```

Replace `voice_design` with any name below. The program prints its output
directory under `outputs/breeze-examples/<name>/`. Repeat runs use fresh
directories such as `voice_design-2`. WAV files are mono 24 kHz PCM16.

| Example | What to try |
| --- | --- |
| [`voice_design`](examples/voice_design.rs) | Compare `deep.wav` and `high.wav` from the same sentence and seed with different voice descriptions. |
| [`voice_clone`](examples/voice_clone.rs) | Compare `single.wav` and `multiple.wav` with one or two ordered reference clips. |
| [`voice_direction`](examples/voice_direction.rs) | Listen to the same speaker whisper and call out a warning in `whisper.wav` and `urgent.wav` at CFG 4. |
| [`performance_transfer`](examples/performance_transfer.rs) | Compare `audio-only.wav`, `directed.wav` and `contrast.wav` using a different speaker's delivery. |
| [`continuation`](examples/continuation.rs) | Compare `opening.wav` with `full.wav`. A second take drops the final reference frame and saves only the new speech in `trimmed-ending.wav`. |
| [`dialogue`](examples/dialogue.rs) | Render [four scripted turns](examples/dialogue.json) into `conversation.wav` and print their end times. |
| [`regeneration`](examples/regeneration.rs) | Reopen a saved session and replace turn two. Compare `original.wav`, `revised.wav` and `replacement.wav`. The example checks that all other turns retain identical samples. |
| [`streaming`](examples/streaming.rs) | Measure time to first audio, consume 80 ms PCM frames in a callback and save `stream.wav`. |
| [`batch`](examples/batch.rs) | Synthesize independent English and Chinese lines together and save `1.wav`, `2.wav` and `3.wav` in input order. |

In `performance_transfer`, compare `contrast.wav` with `reversed.wav` to hear
what happens when the excited and calm guides swap roles at the same seed
and CFG 2. The example uses the same transcript for both guides and adds
trailing silence to the shorter synthetic reading if needed. That gives the
two guides equal encoded lengths for contrast. When using the CLI, prepare
the guides yourself.

To use only cached weights, pass `--local-files-only` after Cargo's `--`.
All nine examples also accept `--backend auto|cpu|metal` and `--help`.

```sh
cargo run --release --offline --locked -p breeze_tts --example regeneration -- --local-files-only --backend metal
cargo build --offline --locked -p breeze_tts --examples
```

Building the examples and running the standard tests require no model files.
The [shared setup](examples/common/mod.rs) handles loading, output directories
and synthetic reference recordings.

## Voice design, cloning and direction

An instruction alone designs a voice. Reference audio and its complete
transcript clone a speaker. Add an instruction to direct delivery. These
examples use the generated English sample above as a reference.

```sh
target/release/breeze_tts generate --text '[笑] 欢迎来到今晚的故事时间。' \
  --instruction '一位温柔自信的年轻女性，声音清晰，语气亲切，表达轻快而富有感染力。' \
  --cfg-scale 4 --output outputs/design.wav

target/release/breeze_tts generate --text 'Good evening.' \
  --ref-audio outputs/hello.wav --ref-text 'Good morning. Welcome to the show.' \
  --output outputs/clone.wav

target/release/breeze_tts generate --text '(sigh) Please have a seat.' \
  --ref-audio outputs/hello.wav --ref-text 'Good morning. Welcome to the show.' \
  --instruction 'Speak very softly.' --cfg-scale 4 --output outputs/direction.wav

target/release/breeze_tts codes --text 'Hello world!' --greedy \
  --max-new-tokens 3 --output outputs/codes.json
```

Use parentheses for English vocal events such as `(laugh)` and `(clears throat)`,
and brackets for Chinese events such as `[笑]` and `[叹气]`. These are model
prompts. The model decides how to perform them. The default speaker is S0.
Use `--speaker S1` through `S9` or an empty string for no prefix.

The CLI writes mono 24 kHz PCM16 WAV. Each codec frame has 16 IDs and
represents 1,920 samples. The generation limit defaults to 1,500 frames
(120 seconds), subject to a 2,048-position context including the prompt.
Generation stops on the backbone EOS token or a length limit.

- Default sampling uses seed 42, temperature 0.9, top-k 50, top-p 1 and a
  repetition penalty of 1.1 on generated first-codebook IDs. Use `--greedy`
  for deterministic comparisons. The Rust random stream differs from PyTorch.
- `--cfg-scale` defaults to 1. Other positive scales require an instruction or contrasting performances.
  For independent reference and instruction guidance, use both
  `--cfg-scale-ref` and `--cfg-scale-ins` with a directed voice and leave
  `--cfg-scale` at 1.
- Native execution uses cached projections and KV state. The five
  `--fast-*` flags prewarm the selected text encoder, backbone prefill,
  backbone decode, depth decoder and codec stages. `--fast-codec` switches
  from two frames to one per chunk. `--fast-all` and `--no-fast-all`
  override individual choices. The Mac runtime has no CUDA graph capture or
  compiled CUDA shape buckets. See [timings and scope](../BASELINE.md#breeze-tts-2).

## Multiple references and performance transfer

Use one or more examples of the target voice with `generate` or `codes`.
Pair each `--ref-audio` with a transcript using `--ref-text` or
`--ref-text-file`. The first audio file matches the first transcript, and
so on. The model sees each transcript, its audio and an end marker in order
under the same speaker ID. More examples consume more of the 2,048 positions.
They can change phrasing and do not guarantee a closer match.

An optional performance supplies the delivery in a separate voice. This
experimental technique uses the same model and codec. The guide can say
different words. Give its actual transcript. Only the target line is decoded.
Use voices and recordings you have permission to use.

### Make the examples

Start with the two synthetic voices from [Multi-speaker dialogue](#multi-speaker-dialogue).
Create a second voice clip and two readings of the same sentence.

```sh
b=target/release/breeze_tts
d=outputs/breeze-dialogue
deep='I have spent three hundred years studying the ancient arts of magic.'
high='I left my favorite yellow umbrella by the front door this morning.'
second='The castle has been empty for years.'
guide='The ice cream truck is outside.'

"$b" generate --ref-audio "$d/deep.wav" --ref-text "$deep" \
  --text "$second" --output "$d/second.wav"
"$b" generate --speaker S1 --ref-audio "$d/high.wav" --ref-text "$high" \
  --text "$guide" --cfg-scale 4 --seed 42 --output "$d/calm.wav" \
  --instruction 'Speak in a calm, matter-of-fact tone, as if reading a routine notice.'
"$b" generate --speaker S1 --ref-audio "$d/high.wav" --ref-text "$high" \
  --text "$guide" --cfg-scale 4 --seed 42 --output "$d/excited.wav" \
  --instruction 'You are bursting with excitement! Shout with pure joy and delight, your pitch jumping up with excitement.'
```

### Direct a single line

In the same shell, try two identity clips and one performance.

```sh
"$b" generate --ref-audio "$d/deep.wav" --ref-text "$deep" \
  --ref-audio "$d/second.wav" --ref-text "$second" \
  --performance-audio "$d/excited.wav" --performance-text "$guide" \
  --instruction "Match the previous speaker's emotion, energy and intonation closely, while keeping your own voice." \
  --cfg-scale 2.5 --text 'The parcel is on the doorstep.' --output outputs/match.wav
```

Omit the performance flags for ordinary cloning. To try the demonstration
alone, keep the guide and omit both the instruction and CFG flags. For more
contrast, supply a second demonstration to steer away from.

```sh
"$b" generate --ref-audio "$d/deep.wav" --ref-text "$deep" \
  --performance-audio "$d/excited.wav" --performance-text "$guide" \
  --negative-performance-audio "$d/calm.wav" --negative-performance-text "$guide" \
  --cfg-scale 2 --text "$guide" --seed 7 --output outputs/contrast.wav
```

- Both guides accept `--performance-text-file` or `--negative-performance-text-file`
  in place of the corresponding inline transcript.
- Performance guidance requires a labelled target reference and ordinary CFG.
  At scale 1 only the positive example steers sampling. With a single guide
  and an instruction, both branches see the guide. The negative branch omits
  the instruction. With contrasting guides, the negative branch sees the
  negative performance instead. At scale 2 the sampler uses twice the
  positive logits minus the negative logits. Higher values can distort speech
  or change the perceived voice.
- For contrast, both demonstrations must occupy the same number of positions
  after text and audio encoding. Try identical transcripts and equal-length
  recordings. The sample guide pair produced 37 frames each on Metal.
  If durations differ on your backend, use a single guide or adjust the
  recordings at silent boundaries. The CLI never silently trims a guide.
- `continue` accepts one identity clip and either form of transcript.
  It cannot take extra references or performance guides.

## Continue a recording

Give `continue` the exact words already spoken in `--ref-text` and only
the new words in `--text`. Breeze reads the full sentence once, followed
by the reference audio frames without an end-of-audio marker. It infers
where to resume. Choose a clear word boundary and keep the punctuation
consistent with the full sentence.

For example, if `opening.wav` ends after “river”, run

```sh
target/release/breeze_tts continue \
  --ref-audio opening.wav \
  --ref-text 'We would charter a float plane that would land on the river' \
  --text 'alongside his station and join him.' \
  --output outputs/continued.wav
```

By default, the output includes the reference and the new speech decoded
together. The reference portion is reconstructed by the codec. Without
`--output`, the command writes `outputs/breeze-continuation.wav`.

- `--drop-last-frame` removes one 80 ms codec frame from the reference
  before generation and decoding. Try it if the transition sounds awkward.
  It requires at least two reference frames and can remove part of a word.
- `--omit-reference` writes only the new speech. The decoder still sees
  the reference, so the ending matches the same run with the reference
  included. You can combine both flags.

Only new frames count toward `--max-new-tokens`. The full transcript and
retained reference share the 2,048-position context with the continuation.
An optional `--instruction` applies to the full transcript. Use ordinary
`--cfg-scale` for instruction guidance. Dual guidance is unavailable here.

The library uses the same `Request` and `Generation` settings as synthesis.

```rust
use breeze_tts::{Audio, Breeze, Continuation, Generation, Request, Result};

fn extend(model: &Breeze, opening: &Audio) -> Result<Audio> {
    let mut request = Request::new("alongside his station and join him.");
    request.reference = Some(model.reference(
        opening, "We would charter a float plane that would land on the river",
    )?);
    model.continue_speech(&request, &Generation::default(), Continuation::default())
}
```

Use `Continuation { drop_last_frame: true, omit_reference: true }` to trim
the final input frame and return just the continuation.

## Multi-speaker dialogue

The [example script](examples/dialogue.json) alternates two voices over four
turns. To try it from the workspace root, first create the two references
if you don't already have them.

```sh
target/release/breeze_tts generate --output outputs/breeze-dialogue/deep.wav \
  --instruction 'A British man with a deep, resonant, elderly voice.' --cfg-scale 4 \
  --text 'I have spent three hundred years studying the ancient arts of magic.'
target/release/breeze_tts generate --output outputs/breeze-dialogue/high.wav \
  --instruction 'An American woman with a bright, high, energetic voice.' --cfg-scale 4 \
  --text 'I left my favorite yellow umbrella by the front door this morning.'
```

Run the whole conversation with one command.

```sh
target/release/breeze_tts dialogue --script breeze_tts/examples/dialogue.json \
  --seed 42 --output outputs/conversation.wav
```

For your own script, put the following JSON next to the reference files.
Paths are relative to the JSON file. Each reference needs one audio file and
the matching transcript, supplied as either `ref_text` or `ref_text_file`.

```json
{
  "speakers": {
    "S0": { "ref_audio": "alex.wav", "ref_text_file": "alex.txt" },
    "S1": { "ref_audio": "sam.wav", "ref_text": "Good morning, everyone." }
  },
  "turns": [
    { "speaker": "S0", "text": "Did you hear that noise?",
      "instruction": "Speak very slowly and quietly in a whisper.", "cfg_scale": 4 },
    { "speaker": "S1", "text": "It came from the kitchen.",
      "instruction": "Speak quickly, with excitement.", "cfg_scale": 2.5 },
    { "speaker": "S0", "text": "Should we open the door?" }
  ]
}
```

- Use IDs `S0` through `S9`. Each reference enters the prompt once in ID order.
  Two voices have been tested. Voice identity and delivery can drift.
- Each turn has its own optional instruction. The positive `cfg_scale` defaults
  to `--cfg-scale` (1). A scale of 1 uses the directed prompt directly. Other
  scales require an instruction or contrast and guide both decoders against a second
  context with the same target voices and speech but no instructions. The two
  dual guidance flags apply only to single-speaker synthesis.
- At each natural end of speech, the library feeds an audio separator and
  the next speaker's text. It keeps the backbone caches, repetition history
  and random stream. The CLI decodes one continuous sequence with no inserted
  silence. It reports cumulative turn ends in frames (80 ms each).
- The **whole conversation** shares `--max-new-tokens` and a 2,048-position
  context per branch, including references, text, separators and speech.
  If a turn cannot finish, the command fails before writing the WAV. Shorten
  the references or script, or increase the frame budget up to 1,500.

### Guides in a dialogue

The [performance script](examples/performance.json) uses the five files from
[the examples](#make-the-examples). Run it from the workspace root.

```sh
target/release/breeze_tts dialogue --script breeze_tts/examples/performance.json \
  --output outputs/show.wav --save-session outputs/show.session.json
```

A speaker can keep its original single reference or supply an ordered
`references` array of objects with the same fields. Define reusable demonstrations
in the top-level `performances` map. A turn can select `performance` and
optionally `negative_performance` by name. Both can be combined with a turn's
instruction and CFG override. Use a scale above 1 to apply contrast.

Guided dialogue reserves the first unused speaker ID for demonstrations,
leaving up to nine speaking roles. Without guides all ten remain available.
Each selected example enters the context immediately before that turn.
The demonstration itself contributes no output frames. Its context and
the generated delivery can influence later turns. Keep guides short.
Unused named guides are encoded for future edits and take no prompt space.

### Edit one turn

Save a session during generation to retain the prepared voices, guides, script,
sampling settings, seeds, turn boundaries and codec tokens. Keep the JSON
and the full WAV together. The JSON records the WAV path relative to its
directory when possible, otherwise as an absolute path. Loading checks
the model revision and SHA-256 digests of the metadata and WAV.
Without an explicit WAV output, `--save-session take.json` writes `take.wav`.
For an edit without a new session, the default is `take.edited.wav`.
A standalone line defaults to `take.line.wav`.

```sh
target/release/breeze_tts regenerate --session outputs/show.session.json \
  --turn 2 --text 'My parcel has finally arrived!' --seed 91 \
  --output outputs/revised.wav --save-session outputs/revised.session.json

target/release/breeze_tts regenerate --session outputs/revised.session.json \
  --turn 4 --performance calm --negative-performance excited --cfg-scale 2 \
  --line-only --output outputs/alternate-line.wav
```

- Turn numbers start at 1. Omitted fields inherit the selected turn's values.
  Change just `--seed` to try another take with sampling enabled.
  Use `--instruction ''` to clear direction, `--negative-performance ''` to
  remove contrast, or `--performance ''` to clear both guides. Set
  `--cfg-scale 1` when removing the last guidance source.
- The editor replays earlier tokens into the model and samples just the selected
  turn. It decodes with left context, then splices the replacement into the
  original PCM. Later turns move by the duration difference. No time stretching,
  fades or model lookahead are applied. Listen at the joins.
- By default the command writes the whole take. With `--line-only` it writes
  only the replacement. Adding `--save-session` still saves a full editable
  take with a sibling WAV using the session filename with its final extension
  replaced by `.wav`. Use fresh output paths for each version.
- The updated recording, including the untouched suffix, must fit the
  original frame budget and both prompt contexts. A failure to reach EOS
  within that budget returns an error before rendering the edit.

To import an existing Breeze WAV, give the original script and generation
settings, plus the cumulative exclusive turn ends reported by `dialogue`.
For a three-turn recording ending at frames 40, 100 and 130, run

```sh
target/release/breeze_tts dialogue --script three-turns.json --seed 42 \
  --import-wav original.wav --turn-ends 40,100,130 \
  --output outputs/imported.wav --save-session outputs/imported.session.json
```

Use a mono 24 kHz PCM16 WAV with exactly 1,920 samples per frame. The final
end must match its length. Import re-encodes the audio and can produce different
conditioning tokens. Saving a session at generation time avoids that loss.

## HTTP API

```sh
target/release/breeze_tts serve --local-files-only --fast-all --host 127.0.0.1 --port 7860
```

From a second terminal in the workspace root, try

```sh
curl -fsS http://127.0.0.1:7860/health
curl -fsS http://127.0.0.1:7860/v1/model
curl -fsS http://127.0.0.1:7860/v1/audio/speech \
  -F 'text=Please have a seat.' -F 'instruction=Speak very softly.' \
  -F 'ref_audio=@outputs/hello.wav' -F 'ref_text=Good morning. Welcome to the show.' \
  -F cfg_scale=4 -F seed=42 -o outputs/direction.pcm
curl -fsS http://127.0.0.1:7860/v1/audio/speech/batch \
  -F 'texts=["First sentence.","Second sentence."]' -F max_new_tokens=600 \
  -D outputs/headers.txt -o outputs/batch.pcm
```

The streaming route returns signed little-endian 16-bit mono PCM at 24 kHz.
The batch route accepts 1–128 nonempty texts with shared controls. It clamps
the token limit to 1–1,500 and concatenates PCM in input order. Split at
the byte lengths in `X-Segment-Bytes`. Generation groups at most 16 guidance
branches at a time to bound live KV memory. Each text gets a separate seed
stream starting at the request seed plus the zero-based text index.

Both endpoints share one inference slot. Overlapping requests receive HTTP
409. This is a local, unauthenticated HTTP/1.1 service. Use fixed-length
multipart or URL-encoded forms up to 32 MiB. Set `BREEZE_DEBUG_TOKEN_HASH=1`
to log a SHA-256 digest of the generated streaming frames.

## Library

```rust
use breeze_tts::{Breeze, Generation, Options, Request, Result};

fn main() -> Result<()> {
    let model = Breeze::load(&Options::default())?;
    let request = Request::new("Hello world!");
    let generation = Generation::default();
    model.stream(&request, &generation, |frame, pcm| {
        assert_eq!(frame.len(), 16);
        assert_eq!(pcm.len(), 1920);
        Ok(())
    })
}
```

Load once and reuse the model. Set `request.reference` with
`model.reference(&audio, transcript)?` to reuse encoded reference audio.
`stream_chunks` accepts a frame count. Returning an error cancels the
stream. `generate` reports frames with their input indices. `codes` returns
code matrices, `synthesize` returns one waveform and `batch` returns ordered
waveforms. Use `codec()` for direct encoding and decoding. The two sampling
settings in `Generation` allow independent depth and backbone controls.
Single-speaker library calls also accept `cfg_scale = 0` to use the negative prompt
alone. Use `with_penalty_processor` to reconcile an explicit first-codebook
penalty with the configured value. Conflicting penalties are rejected.
As in Breeze, n-gram blocking is unsupported.

For dialogue, load the script once and reuse its encoded voices.

```rust
use breeze_tts::{Breeze, DialogueScript, Generation, Options, Result};

fn main() -> Result<()> {
    let script = DialogueScript::read("breeze_tts/examples/dialogue.json")?;
    let settings = Generation::default();
    script.validate(&settings)?;
    let model = Breeze::load(&Options::default())?;
    let dialogue = script.prepare(&model)?;
    let (audio, ends) = model.synthesize_dialogue(&dialogue, &settings)?;
    eprintln!("Turn ends in frames {ends:?}");
    audio.write_wav("outputs/conversation.wav")
}
```

You can also construct a `Dialogue` from a `BTreeMap<String, Reference>`
and a `Vec<Turn>`. Use `generate_dialogue` for a callback receiving the
zero-based turn index and each codec frame. Returning an error cancels
generation. Both methods report exclusive end offsets in frames.

### Reuse encoded clips and edit a session

```rust
use breeze_tts::{
    Audio, Breeze, DialogueScript, DialogueSession, Generation, Performance,
    Reference, Request, Result, TurnEdit,
};

fn perform(model: &Breeze, first: Reference, second: Reference,
           excited: Reference, calm: Reference) -> Result<Audio> {
    let voice = Request::new("The parcel is on the doorstep.")
        .with_reference(first)
        .with_reference(second);
    let directed = voice.clone()
        .with_performance(Performance::new(excited.clone()))
        .with_instruction("Match the previous speaker's delivery.");
    let settings = Generation { cfg_scale: 2.5, ..Default::default() };
    model.synthesize(&directed, &settings)?.write_wav("outputs/directed.wav")?;

    let contrast = voice.with_performance(Performance::new(excited).with_negative(calm));
    model.synthesize(&contrast, &Generation { cfg_scale: 2., ..settings })
}

fn edit(model: &Breeze) -> Result<()> {
    let script = DialogueScript::read("breeze_tts/examples/performance.json")?;
    let dialogue = script.prepare(model)?;
    let session = model.generate_dialogue_session(&dialogue, &Generation::default())?;
    session.save_with_wav("outputs/show.session.json", "outputs/show.wav")?;

    let saved = DialogueSession::load("outputs/show.session.json")?;
    let edit = TurnEdit::new(2)
        .with_text("My parcel has finally arrived!")
        .with_performance("excited")
        .with_instruction("Match the excitement.")
        .with_cfg_scale(2.5)
        .with_seed(91);
    let edited = model.regenerate_turn(&saved, &edit)?;
    edited.turn_audio(2)?.write_wav("outputs/line.wav")?;
    edited.save("outputs/revised.session.json")
}
```

`save` writes a JSON file and its sibling WAV. `save_with_wav` lets you choose
both names. Use `audio()`, `codes()`, `turn_ends()`, `turn_seed(n)`,
`generation()` and `dialogue()` to inspect a session.
`model.import_dialogue_session(&dialogue, &settings, audio, &ends)` imports
a recording with known boundaries.

`Request::new` and assignment to `request.reference` still work. When using
explicit Rust struct literals for `Request`, `Turn` or `Dialogue`, add
`..Default::default()` for the new optional fields. For programmatic dialogue,
put the first clip for each ID in `speakers`, any further clips for that ID in
`additional_references`, and named guide clips in `performances`.

## Tests

```sh
cargo test --offline --locked -p breeze_tts --all-targets
cargo test --offline --locked -p breeze_tts --all-targets --no-default-features
BREEZE_BACKEND=metal cargo test --release --offline --locked -p breeze_tts \
  --test inference -- --ignored --nocapture --test-threads=1
```

Only the last command needs the cached release. Set `BREEZE_BACKEND=cpu`
for Accelerate. The [inference tests](tests/inference.rs) compare reference
tokens, streamed and full waveforms, continuation endings, mixed-length batches, partial chunks,
dialogue boundaries, performance guidance, turn replay, untouched PCM,
cancellation and repeatability.
See [third-party notices](../THIRD_PARTY_NOTICES.md#breeze-tts-2)
for attribution and model terms.

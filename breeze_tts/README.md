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
- `--cfg-scale` defaults to 1. Other positive scales require an instruction.
  For independent reference and instruction guidance, use both
  `--cfg-scale-ref` and `--cfg-scale-ins` with a directed voice and leave
  `--cfg-scale` at 1.
- Native execution uses cached projections and KV state. The five
  `--fast-*` flags prewarm the selected text encoder, backbone prefill,
  backbone decode, depth decoder and codec stages. `--fast-codec` switches
  from two frames to one per chunk. `--fast-all` and `--no-fast-all`
  override individual choices. The Mac runtime has no CUDA graph capture or
  compiled CUDA shape buckets. See [timings and scope](../BASELINE.md#breeze-tts-2).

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
Paths are relative to the JSON file. Each speaker needs one audio file and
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
  scales require an instruction and guide both decoders against a second
  context with the same references and speech but no instructions. The two
  dual guidance flags apply only to single-speaker synthesis.
- At each natural end of speech, the library feeds an audio separator and
  the next speaker's text. It keeps the backbone caches, repetition history
  and random stream. The CLI decodes one continuous sequence with no inserted
  silence. It reports cumulative turn ends in frames (80 ms each).
- The **whole conversation** shares `--max-new-tokens` and a 2,048-position
  context per branch, including references, text, separators and speech.
  If a turn cannot finish, the command fails before writing the WAV. Shorten
  the references or script, or increase the frame budget up to 1,500.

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
dialogue boundaries and guidance changes, cancellation and repeatability.
See [third-party notices](../THIRD_PARTY_NOTICES.md#breeze-tts-2)
for attribution and model terms.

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
The direct library also accepts `cfg_scale = 0` to use the negative prompt
alone. Use `with_penalty_processor` to reconcile an explicit first-codebook
penalty with the configured value. Conflicting penalties are rejected.
As in Breeze, n-gram blocking is unsupported.

## Tests

```sh
cargo test --offline --locked -p breeze_tts --all-targets
cargo test --offline --locked -p breeze_tts --all-targets --no-default-features
BREEZE_BACKEND=metal cargo test --release --offline --locked -p breeze_tts \
  --test inference -- --ignored --nocapture --test-threads=1
```

Only the last command needs the cached release. Set `BREEZE_BACKEND=cpu`
for Accelerate. The [inference tests](tests/inference.rs) compare reference
tokens, streamed and full waveforms, mixed-length batches, partial chunks,
cancellation, and repeatability. See [third-party notices](../THIRD_PARTY_NOTICES.md#breeze-tts-2)
for attribution and model terms.

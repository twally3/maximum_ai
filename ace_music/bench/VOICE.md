# Reproduce a voice reference

For repeated Rust runs, prepare the [voice reference](../README.md#importing-recordings) once.
Use the same saved directory with `--voice` for each run.
In the library, reuse the same `Voice` in `Request::voice`.

To compare Rust with MLX, give both programs the same tokens, latent rows and words.
Encoding the same waveform twice can give different tokens.
Even with identical reference data, differences in sampling and model arithmetic can change the song.

## Reuse a voice reference from the original ACE application

Find `reference-voice.npz` in the original song directory.
Use the Python environment of the original ACE application for this one-time export.
Replace the source path below and use a new destination directory.
Keep the directory private because it contains the transcript and encoded voice.

```sh
python3 - /path/to/song/reference-voice.npz outputs/shared-voice <<'PY'
import json, sys
from pathlib import Path
import numpy as np

source, dest = map(Path, sys.argv[1:])
with np.load(source, allow_pickle=False) as clip:
    meta = json.loads(clip["details"].item())
    tokens, latent = clip["tokens"], clip["latent"]
if meta["kind"] != "voice" or not meta["lyrics"].strip():
    raise ValueError("Select a saved voice reference with lyrics")
if tokens.ndim != 1 or latent.shape != (len(tokens), 128):
    raise ValueError("The tokens and latent rows must match")
dest.mkdir(parents=True, exist_ok=False)
(dest / "tokens.json").write_text(json.dumps(tokens.tolist()), encoding="utf-8")
latent.astype("<f4").tofile(dest / "latent.f32")
(dest / "voice.txt").write_text(meta["lyrics"], encoding="utf-8")
PY
```

Pass `--voice outputs/shared-voice` with the new song's lyrics to `ace_music tokens` or `ace_music generate`.
Keep the audio recording outside the directory so the CLI selects the prepared data.
Rust reads the three files directly. It does not need Python or a second audio encoding pass.

## Verification on an M3 Max

At `67fe8b8`, the export preserved all 292 token IDs, all 37,376 float32 latent values and the transcript of one spoken reference.
With seed 42, the CLI reproduced the plan, ABC score and 250 music tokens from a Rust library run with the same MLX token IDs.
This check covers composition in Rust. It does not establish identical songs across runtimes.

### Independent encoding

Five experimental variants were tested outside the workspace.
The table gives the number of token IDs that differed from MLX. A lower count means closer agreement.

| Rust tokenizer | Original clip, 292 IDs | All 10 cases, 2,423 IDs |
| --- | ---: | ---: |
| Current | 8 | 85 |
| MLX loop initialization | 7 | 76 |
| Single forward pass | 11 | 97 |
| MLX initialization and single pass | 8 | 76 |
| MLX initialization and extra BF16 rounding | 10 | 83 |
| All three changes | 8 | 81 |

The first case used the same 48 kHz samples with each runtime's own encoder.
The next five used matching latent inputs from the same recording with different lengths or captions.
Four additional cases used synthetic latent inputs. These cases do not represent ten different speakers.

Matching all 50,331,648 loop initialization values still left seven differences on the original clip.
The extra rounding changed intermediate precision in normalization, attention and activation operations.
No variant achieved exact agreement. The production tokenizer remains unchanged.

### Effect on generation

Two prompts and four seeds per prompt gave eight pairs of ten-second compositions.
Within each pair, the Rust BF16 model used the same plan, score, lyrics, reference latent and seed.
Only the eight reference IDs changed. Rendering used 32 midpoint steps and full context.

| Comparison | Pairs | Mean absolute log-mel difference |
| --- | ---: | ---: |
| Repeat the same run | 1 | 0.00 dB |
| Change the reference IDs only during rendering | 8 | 0.06 dB |
| Change the reference IDs during composition and rendering | 8 | 9.69 dB |
| Change the seed with the same Rust reference | 12 | 10.12 dB |

The measurement used time-aligned, energy-normalized mono audio with 64 mel bands from 60 Hz to 8 kHz, 40 ms windows and a 10 ms hop.
It measures audio differences. It cannot determine which result sounds better or how closely the voice resembles the speaker.

# Synthetic speech for diarization

These recordings are illustrative samples generated with **Breeze TTS 2 by
BreezeBlue** for research and non-commercial use only. All four voices were
designed from text. No recordings of real people were supplied.

| Recording | Script and estimated timing | Duration | What to listen for |
| --- | --- | ---: | --- |
| [dialogue.wav](dialogue.wav) | [dialogue.json](dialogue.json) | 14.43 s | Two travelers alternate over six turns. |
| [overlap.wav](overlap.wav) | [overlap.json](overlap.json) | 22.10 s | Two observers interrupt each other three times during a meteor shower. |
| [group.wav](group.wav) | [group.json](group.json) | 23.59 s | Four museum staff speak twice each, returning in a different order. |

Each file is 16 kHz mono PCM16. The [Rust examples](../../README.md#cargo-examples)
read the WAV alone. The JSON records the original prompts, generation seeds and
estimated line boundaries in milliseconds, with inclusive starts and exclusive
ends. Speaker numbers follow first appearance within the file. A line may include
internal pauses. These estimates come from the isolated voices, independently of
diarization and ASR. They are unsuitable for precise word alignment.

The overlap reference intervals are 12.59–13.27, 17.10–17.50 and 19.93–20.99
seconds, totaling 2.14 seconds. The first and third interruptions fall entirely
inside the other speaker's turn.

## Source and preparation

The [workspace Breeze port](../../../breeze_tts/README.md) used the
[pinned self-hosted release](https://huggingface.co/BreezeBlue/Breeze-TTS-2/tree/3e28c5151381a722f1d8661b4118c298caa77aa4)
on Metal. The first two synthetic references came from the
[Breeze dialogue example](../../../breeze_tts/examples/dialogue.rs).
All references used a guidance scale of 4.

| Speaker | Seed | Voice instruction | Reference text |
| --- | ---: | --- | --- |
| 0 | 42 | A British man with a deep, resonant, elderly voice. | I have spent three hundred years studying the ancient arts of magic. |
| 1 | 42 | An American woman with a bright, high, energetic voice. | I left my favorite yellow umbrella by the front door this morning. |
| 2 | 87 | A young American man with a clear, casual, lively tenor voice. | I usually take the train to the beach on Saturday mornings. |
| 3 | 95 | An older British woman with a low, warm, slightly husky voice, speaking slowly and calmly. | The garden is full of lavender and the bees are busy today. |

Each turn was synthesized separately with `breeze_tts generate`, the matching
`--speaker S0` through `S3`, synthetic reference audio and text, the seed in
the JSON and default sampling. The token cap was 160 for the observatory
lines and 140 for the other scenes. For each 24 kHz line we measured RMS in
10 ms windows and matched levels using the 95th percentile. To estimate the
first and last speech frames we used a threshold 30 dB below that level,
discarded isolated single frames and padded each end by up to 20 ms.

We aligned those starts to the JSON times, summed the lines into mono, scaled
each mix to 88% of full scale, then resampled with macOS `afconvert` at maximum
sample rate conversion quality. Regeneration may differ across hardware. The
checked-in recordings keep example and test inputs fixed.

## License

The three WAV files are excluded from the workspace Apache 2.0 license.
The [BreezeBlue Research and Non-Commercial License Agreement v1.1](LICENSE)
applies to self-hosted outputs. Section 4 permits illustrative samples in
repositories with attribution and compliance with the agreement. Commercial
use requires separate written permission from BreezeBlue. See section 5 for
further restrictions, including use in model development. Keep this notice
and the terms with copies of these samples.

Breeze TTS 2 is licensed under the BreezeBlue Research and Non-Commercial
License Agreement. Copyright (c) 2026 RESONIA, INC. All Rights Reserved.

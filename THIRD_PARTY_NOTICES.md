# Third-party notices

The workspace [license](LICENSE) covers the original code. The source
components, model weights and speech fixtures listed below have separate licenses.

## ACE Music v1 Flash

The [Rust and Metal implementation](ace_music/README.md) follows the
[ACE Music v1 Flash reference](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/bfce8631e4bb70566bf9a6b9f28dfa998af9cfde)
under the [Apache License 2.0](LICENSE). The [ACE Music](https://acemusic.ai)
weights are downloaded separately with their [Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/24af681c6be59f85cca8213a898de2e0b854ea04/LICENSE).

ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved.

The [Flash text examples](ace_music/data/examples.json) are the reference's 200 numbered SongBench prompts, copied unchanged. See the [upstream acknowledgements](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/bfce8631e4bb70566bf9a6b9f28dfa998af9cfde/docs/ACKNOWLEDGEMENTS.md#composer-examples) and [license](ace_music/data/LICENSE).

Optional recording tools download the [MS2 encoder](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/tree/5e03a95288047135273a99d13d5a33166d8d32f8)
and [Hissyfilter](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter/tree/514702c059ac71b1518a768dda3e0cf0bf7fe771)
from mcnameface, each with Apache 2.0 and ACE Music license files. The
[HoppouAI audio tokenizer](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/blob/4bf3f89aedf20ee4bda487e56814e7dfa730dc02/NOTICE)
includes a language model adapter and projector under the ACE Music agreement.
The resolver verifies the license and notice files with the weights.

## HTDemucs

The [standalone crate](htdemucs/README.md) follows the [audio.cpp Demucs implementation](https://github.com/0xShug0/audio.cpp/tree/b677fc9b75177cc4cafb23a0912c0668f74039ee/src/models/demucs)
under the [Apache License 2.0](LICENSE). Copyright 2026 ShugoAI LLC.
The [Meta Demucs project](https://github.com/facebookresearch/demucs) uses the
[MIT license](licenses/Demucs-MIT.txt). The optional four- and six-stem
[GGUF conversions](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/6cfb9fb92f11caa4c99665eff95f9ed44daad818)
are downloaded separately. The ACE catalog identifies both as MIT.

## MOSS-SoundEffect v2

The [Rust implementation](moss_sfx/README.md) follows the
[OpenMOSS inference pipeline](https://github.com/OpenMOSS/MOSS-TTS/tree/4cf2dab88fc8711aef93089b3b75c0ae07373e47/moss_soundeffect_v2)
and the [audio.cpp GGUF loader and model](https://github.com/0xShug0/audio.cpp/tree/b677fc9b75177cc4cafb23a0912c0668f74039ee/src/models/moss_soundeffect).
Both projects use the [Apache License 2.0](LICENSE). Copyright 2026 ShugoAI LLC
for audio.cpp. The [OpenMOSS model card](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0/tree/e35df4d82fbe87fcd5d14e5d100e349c0c3c076d)
specifies Apache 2.0. The [GGUF conversions](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/6cfb9fb92f11caa4c99665eff95f9ed44daad818/MOSS-SoundEffect-v2-GGUF)
are downloaded separately.

## YuE2

The [YuE2](yue2/README.md) [Rust VAE](yue2/src/vae.rs) and
[Metal graph](yue2/src/apple/vae_graph.m) follow the upstream Oobleck VAE
and SnakeBeta implementation in `modeling_vae.py`, which is derived
from stable-audio-tools commit `a6ae0cdf8b2eb1567a4b42ceadddec3712d99d45`.
The module hierarchy, weight normalization and activation equations preserve
the checkpoint's original inference implementation.

- Oobleck / stable-audio-tools, Copyright (c) 2023 Stability AI,
  [MIT license](licenses/stable-audio-tools-MIT.txt).
- SnakeBeta / BigVGAN, Copyright (c) 2022 NVIDIA CORPORATION,
  [MIT license](licenses/SnakeBeta-NVIDIA-MIT.txt).

These notices cover the identified source code and retain its original licenses.

The native music skill and ABC/listening helpers adapt the upstream YuE2
`skills/yue2-music` workflow and scripts (Copyright (c) 2026 the YuE2 authors,
Apache 2.0). The instrumental transfer and score compilation adapt that skill's
instrumental helpers (Copyright (c) 2026 yue2-music contributors, MIT).
Full license texts are retained in `.agents/skills/yue2-music-rs/LICENSE` and
`.agents/skills/yue2-music-rs/licenses/instrumental-MIT.txt`.

For the terms that apply to the [pinned checkpoints](yue2/src/releases.rs),
see the [YuE2-3B license](https://huggingface.co/m-a-p/YuE2-3B/blob/8f24312f187763b9854adeec87e437e2b03bbff1/LICENSE)
and [YuE2-Vae license](https://huggingface.co/m-a-p/YuE2-Vae/blob/152733a19ad43aa67e367f9b5503ef8075bb5126/LICENSE).

## SheetSage2

The [SheetSage2 Rust implementation](sheetsage2/README.md) follows the model architecture, v1 token
schema, decoding, windowing and notation algorithms published by the
Multimodal Art Projection authors in [SheetSage2](https://huggingface.co/m-a-p/SheetSage2/tree/fc5537d158e6045d5f45b3410c831fce638ca4c1)
and [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong/tree/ef3b0e441d17b9f6ecd3b031d8d6d2d8f25fc683).
The native port uses Apple frameworks and Rust in place of the reference
Python packages. No weights are bundled. For the terms that apply to the
[pinned checkpoints](sheetsage2/src/releases.rs), see the
[SheetSage2 license](https://huggingface.co/m-a-p/SheetSage2/blob/fc5537d158e6045d5f45b3410c831fce638ca4c1/LICENSE)
and [MERT-v2-FullSong license](https://huggingface.co/m-a-p/MERT-v2-FullSong/blob/ef3b0e441d17b9f6ecd3b031d8d6d2d8f25fc683/LICENSE).

## Breeze TTS 2

The [Rust port](breeze_tts/README.md) follows
[BreezeBlue's inference implementation](https://github.com/breezeblue-ai/breeze-tts/tree/a43d19e718b322e1cb3b2aa66f6d37d7945f4b21),
including the Transformers adaptation by Sesame and the Hugging Face team
(Copyright 2025), under the [Apache License 2.0](LICENSE). It uses the
workspace's Apache-2.0 Qwen3-TTS codec with the bundled tokenizer weights.

Breeze TTS 2 is licensed under the BreezeBlue Research and Non-Commercial
License Agreement. Copyright (c) 2026 RESONIA, INC. All Rights Reserved.

The separately downloaded [model license](https://huggingface.co/BreezeBlue/Breeze-TTS-2/blob/3e28c5151381a722f1d8661b4118c298caa77aa4/LICENSE)
covers the checkpoint, derived models and self-hosted outputs. This repository
includes no model weights. The short numerical inference fixtures are
benchmark results from Breeze TTS 2.

The [diarization WAV fixtures](nemotron_diarization/examples/fixtures/README.md)
are synthetic illustrative samples generated with Breeze TTS 2 by BreezeBlue.
They are excluded from the workspace Apache 2.0 license. Use them only for
research and non-commercial purposes under the
[included BreezeBlue agreement](nemotron_diarization/examples/fixtures/LICENSE).
Section 4 covers publication of illustrative examples. Sections 3, 5 and 7.3
restrict how the outputs can be used.

## Qwen3-TTS

The [Qwen3-TTS crate](qwen3_tts/README.md) incorporates the Apache-2.0
Rust port from `qwen3_tts_rs` revision `266a31a`. Its source credits the
[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) authors at Alibaba Qwen,
[Hugging Face Transformers](https://github.com/huggingface/transformers)
and [Kyutai](https://github.com/kyutai-labs/moshi). The port includes
the speech tokenizer, speaker encoder, talker, code predictor and
model-specific Metal kernels. See the [Apache 2.0 license](LICENSE).

The model cards for these [pinned releases](qwen3_tts/src/releases.rs)
identify Apache 2.0 as the license. Weights are downloaded separately.

- [Qwen3-TTS-Tokenizer-12Hz](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz/tree/7dd38ad4e9bad454aae9cd937d0cd577604fe229)
- [Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/tree/fd4b254389122332181a7c3db7f27e918eec64e3)
- [Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice/tree/0c0e3051f131929182e2c023b9537f8b1c68adfe)
- [Qwen3-TTS-12Hz-1.7B-VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign/tree/5ecdb67327fd37bb2e042aab12ff7391903235d3)

## Parakeet

The [Parakeet crate](parakeet/README.md) incorporates `parakeet_rs` at
`8a80f56bbe6a814595e974e230a933df98cf95c0`. The GGUF schema and inference
algorithms follow [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp)
(Copyright 2026 NVIDIA CORPORATION & AFFILIATES, Apache 2.0). Portions of
FastConformer derive from [parakeet.cpp](https://github.com/jason-ni/parakeet.cpp)
(Copyright 2025 Jason Ni, MIT). See the retained [license](parakeet/LICENSE)
and [notice including the MIT terms](parakeet/NOTICE).

NVIDIA's [Parakeet TDT 0.6B v3 weights](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/tree/541d1f99c6b0c3cd0b11a95167540bb8edefd82b)
are downloaded separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Nemotron 3 Diarization

The [Rust port](nemotron_diarization/README.md) adapts the
[Transformers implementation](https://github.com/huggingface/transformers/tree/bca8e2bce57fcb10b418a54c37b8585d35449c16/src/transformers/models/nemotron3_diarization)
and the Nemotron ASR streaming feature extractor at the same revision.
Copyright 2026 The HuggingFace Inc. team. All rights reserved.
Licensed under [Apache 2.0](LICENSE). The shared log-mel implementation
in `native` comes from the Parakeet port described above.

NVIDIA distributes the [Nemotron 3 Diarization weights](https://huggingface.co/nvidia/Nemotron-3-Diarization/tree/52a432672732425e4c19765b9fec9b5810e6f4ba)
separately under [OpenMDW 1.1](https://openmdw.ai/license/1-1/).

## Nemotron 3.5 ASR

The [Nemotron crate](nemotron/README.md) incorporates `nemotron_3_5_asr`
revision `acea43ac62d5c608d197509bfcade701f9f647a0`, adapted from NVIDIA
[NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) under Apache 2.0.
See the retained [license](nemotron/LICENSE) and [notices](nemotron/NOTICE)
for the NVIDIA attribution and MIT terms for parakeet.cpp and ggml.
The shared WAV and GGUF readers and Accelerate normalization in `native`
come from the Parakeet port described above.

NVIDIA distributes the [Nemotron 3.5 ASR Streaming 0.6B weights](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/tree/ea30d66debe3740a08b573244286791d423d6b3e)
separately under the NVIDIA Open Model License (OpenMDW 1.1).

## Qwen Image 2.1

The [Qwen Image crate](qwen_image/README.md) incorporates the Rust implementation
from `qwen_image_2_1_rs` revision `3e2b36aedf0ccdb24559b6e2abe80a3b5c227424`.
See the retained [Apache 2.0 license](qwen_image/LICENSE-APACHE) and
[notice](qwen_image/NOTICE) for Diffusers, Transformers, the Qwen teams and
the SigmaTaylorSeer reference.

The weights are distributed separately under the Qwen Research License Agreement.
See the pinned [base license](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/LICENSE)
and [Turbo license](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/LICENSE).

## MiniMax H3

The [MiniMax H3 crate](minimax_h3/README.md) incorporates the Rust implementation
from `minimax_h3_rs` revision `436db554b2fb7c25b491648916aaae1e8ba64054`.
See the [Apache 2.0 license](minimax_h3/LICENSE-APACHE) and retained
[notice](minimax_h3/NOTICE) for Diffusers, Transformers, MiniMax and Qwen credits.
The workspace version integrates checkpoint verification, JSON, ICU, Accelerate
and backend selection, and namespaces the native bridge.

Weights and tokenizer data are distributed separately. See the MiniMax H3
Community License Agreement for [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)
and [LightX2V Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo/blob/ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e/LICENSE).
The [Alibaba PAI PDD release](https://huggingface.co/alibaba-pai/MiniMax-H3-Acc-LoRAs/tree/335001fb9e5455d68a0caa18ec2e319072150328)
lists its license as `other` and has no separate LICENSE file at this revision.

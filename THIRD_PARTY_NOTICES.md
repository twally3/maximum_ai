# Third-party notices

The workspace [license](LICENSE) covers the original code. The source
components and model weights listed below have separate licenses.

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

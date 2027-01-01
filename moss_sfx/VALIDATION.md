# MOSS-SoundEffect validation

Use the original [OpenMOSS implementation](https://github.com/OpenMOSS/MOSS-TTS/tree/4cf2dab88fc8711aef93089b3b75c0ae07373e47/moss_soundeffect_v2)
with its [original weights](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0/tree/e35df4d82fbe87fcd5d14e5d100e349c0c3c076d)
as the quality reference. Use [audio.cpp](https://github.com/0xShug0/audio.cpp/tree/b677fc9b75177cc4cafb23a0912c0668f74039ee)
with the [same GGUF files](src/releases.rs) as the speed reference. Its
default random number generator produces different initial noise from PyTorch.
A common seed is insufficient for direct waveform comparison with that CLI.

## Replay the CPU fixture

This small regression fixture checks the first and second steps separately.
It tests the tokenizer, encoder, positive and negative velocities, seeded
noise, Euler update, DAC, and public end-to-end API. The decoder check feeds
the final reference latent directly into the Rust decoder.

In an existing OpenMOSS reference environment, set `MOSS_ORIGINAL` to
the local original model directory and `MOSS_REF` to an empty output
directory. The reference run used PyTorch 2.9.0 and Transformers 4.57.1
on macOS. The upstream pipeline normally uses CUDA. The fixture uses the
upstream modules with CPU BF16 autocast, PyTorch SDPA, eager execution
and FP32 DAC decoding. Run the following only in that reference environment.
The Rust project has no Python dependency.

```python
import os
from functools import partial
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"
import torch
from moss_soundeffect_v2.pipeline_moss_soundeffect import MossSoundEffectPipeline
from moss_soundeffect_v2.diffsynth.models import wan_video_dit as wan

torch.set_grad_enabled(False)
torch.set_num_threads(8)
wan.flash_attention = partial(wan.flash_attention, compatibility_mode=True)
pipeline = MossSoundEffectPipeline.from_pretrained(
    os.environ["MOSS_ORIGINAL"], torch_dtype=torch.bfloat16, device="cpu"
)
engine = pipeline.engine.eval()
predict = getattr(engine.model_fn, "_torchdynamo_orig_callable", engine.model_fn)
root = Path(os.environ["MOSS_REF"])
root.mkdir(parents=True, exist_ok=True)

def save(name, tensor):
    assert torch.isfinite(tensor).all()
    tensor.float().cpu().contiguous().numpy().tofile(root / (name + ".bin"))

prompt = "Steady rain pattering on a metal roof with distant rolling thunder. duration: 1.0s"
ctx = engine.prompter.encode_prompt(prompt, positive=True, device="cpu")
save("context", ctx)
latent = engine.generate_noise((1, 128, 1500), seed=42, rand_device="cpu").float()
save("noise", latent)
engine.scheduler.set_timesteps(2, denoising_strength=1.0, shift=5.0)
for i, t in enumerate(engine.scheduler.timesteps):
    args = dict(dit=engine.dit, latents=latent, timestep=t[None])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        positive = predict(**args, context=ctx)
        negative = predict(**args, context=torch.zeros_like(ctx))
    save(f"v{i}", positive)
    save(f"n{i}", negative)
    velocity = negative.float() + 4 * (positive.float() - negative.float())
    latent = engine.scheduler.step(velocity, t, latent)
    save(f"z{i}", latent)
save("audio", engine.vae.decode(latent[:, :, :64].float())[:, :, :48000])
```

Set `MOSS_REF` to the absolute path of that fixture. From the workspace root,
run

```sh
for bits in 8 16; do
  BITS="$bits" cargo test --release --locked --offline -p moss_sfx --lib replay \
    -- --ignored --nocapture
done
```

Add `--no-default-features` before the test filter to replay on Accelerate.
The [test](src/network.rs) checks the exact token IDs and initial noise. It
requires matching shapes, finite comparisons, an RMS ratio within 25% of
one, and cosine above 0.999 for context and velocity, 0.99 for latents,
0.99999 for isolated DAC and 0.97 for the waveform. These thresholds detect
regressions on this fixture. They do not establish perceptual equivalence.

## Longer renders

The [baseline](../BASELINE.md#moss-soundeffect-v2) also compares seeded
renders with the original model on Apple hardware. Keep the original
CPU text encoder, noise and DAC. For the diffusion passes, use the
original eager model function with MPS BF16 autocast and SDPA. Use
complex64 rotary buffers on MPS. Compute the FP64 sinusoidal embedding
on CPU and move the result back to MPS for the FP32 time projections.
Disable MPS autocast around those projections as upstream does on CUDA.
Set the schedule, duration suffix, guidance, negative prompt and seed
to each test case. Decode the requested prefix with 16 extra frames of
right context, then crop to the requested sample count.

Compare each pair at the original sample rate and gain with no alignment
or silence removal. Compute cosine on the samples and separately on the
flattened magnitudes of a Hann-window STFT with 1,024 samples per window,
a 256-sample hop and zero boundary padding. A small timing or phase change
can have a larger effect on waveform cosine than on spectral similarity.

## Time the two CLIs

Use release builds and cached checkpoints. For the audio.cpp build on macOS
use the following CMake options in its checkout.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=moss_soundeffect \
  -DENGINE_ENABLE_METAL=ON -DENGINE_ENABLE_OPENMP=OFF -DGGML_OPENMP=OFF
cmake --build build --target audiocpp_cli -j 12
```

From the maximum_ai root, set `AUDIOCPP` to the absolute path of the release
`build/bin/audiocpp_cli`. Build `moss_sfx` and cache both files as described
in the [README](README.md). Run the commands sequentially on an idle GPU.
Use a fresh output directory. The outer wall clock includes process startup,
model loading and writing the 32-bit float WAV. Both CLIs also report
`session.wall_ms` from text encoding through decoded samples.

```bash
set -eu
dest=outputs/moss-benchmark
mkdir -p "$dest"
function compare_effect {
  local name="$1" sec="$2" steps="$3" cfg="$4" shift="$5" seed="$6" prompt="$7" neg="$8"
  local bits path
  local -a extra=()
  if [[ -n "$neg" ]]; then extra=(--request-option negative_prompt="$neg"); fi
  for bits in 8 16; do
    path=$(target/release/moss_sfx download --bits "$bits" --local-files-only)
    /usr/bin/time -p "$AUDIOCPP" --model "$path" --family moss_soundeffect \
      --task gen --backend metal --text "$prompt" --out-format float32 \
      --out "$dest/cpp-$bits-$name.wav" --metrics --log \
      --request-option duration_sec="$sec" --request-option num_steps="$steps" \
      --request-option guidance_scale="$cfg" --request-option sigma_shift="$shift" \
      --request-option seed="$seed" "${extra[@]}"
    /usr/bin/time -p target/release/moss_sfx generate "$prompt" \
      --backend metal --bits "$bits" --local-files-only --duration "$sec" \
      --steps "$steps" --guidance "$cfg" --sigma-shift "$shift" --seed "$seed" \
      --negative-prompt "$neg" -o "$dest/rust-$bits-$name.wav"
  done
}
compare_effect click 0.1 1 1 5 0 'A single sharp dry click.' ''
compare_effect rain 1 2 4 5 42 'Steady rain pattering on a metal roof with distant rolling thunder.' ''
compare_effect wind 3 4 1 2.5 17 'Wind rustling through dry leaves.' ''
compare_effect glass 5 8 4 5 993 'Glass shattering on a concrete floor.' 'voices, music'
compare_effect surf 10 12 3 4 35 'Ocean waves rolling on a sandy beach, distant seagulls.' ''
compare_effect train 15 6 1 5 10 '火车驶过铁轨，车轮发出有节奏的咔哒声。' ''
compare_effect storm 30 4 6 7 123 'Rain hitting a wooden roof, distant thunder.' voices
compare_effect birds 2.5 32 4 5 23 'Chirping birds in a quiet forest at dawn.' ''
compare_effect default 10 100 4 5 0 'A small creek bubbling over pebbles.' ''
```

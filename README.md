# H3X

Single-GPU **JAX LoRA trainer** for **MiniMax H3 (FL2VA)**, with standard Safetensors adapter export and native audio-video generation.

- **Native JAX/XLA LoRA training** for MiniMax H3 FL2VA (text-to-video-and-audio), adapting every main transformer block (`attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2`).
- **Single-GPU memory control:** layer-by-layer block swapping (`resident_blocks`), host activation checkpointing (`checkpoint_to_host`), `layerwise_accumulation`, async weight prefetch, pinned host staging, and cuDNN fused attention.
- **Quantized base & 8-bit optimizer:** train directly on prequantized INT8 ConvRot checkpoints or quantize dense BF16 blocks on the fly (`online_convrot = true`), with blockwise `adamw8bit` or FP32 `adamw`.
- **Complete single-CLI workflow:** `doctor` preflight, atomic `train`/`resume` snapshots, `.safetensors` LoRA `export`, native `generate` for side-by-side adapter previews, and `cache` for dataset preparation.

> This release supports single-file Safetensors checkpoints and prompt-only text-to-video-and-audio (T2VA). Sharded Diffusers layouts are not supported.

## Install

Requires Python 3.11+. The `cuda` extra targets Linux x86-64 with a compatible NVIDIA driver.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[cuda,media]"
python -c 'import jax; print(jax.devices("gpu"))'
h3x --help
```

## Model weights

Place the single-file checkpoints under `weights/` (or pass custom paths in your config):

| Component | Filename | Source |
| --- | --- | --- |
| Transformer (BF16) | `minimax_h3_fl2va_bf16.safetensors` | [BF16 transformer](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_fl2va_bf16.safetensors) |
| Transformer (INT8 ConvRot, optional) | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | [Pruned INT8 ConvRot](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) |
| Text encoder | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | [NVFP4 AWQ encoder](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) |
| Tokenizer | `tokenizer.json` | [MiniMax processor](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main/processor) |
| Video & audio VAEs | `minimax_h3_video_vae_fp16.safetensors`, `minimax_h3_audio_vae_fp32.safetensors` | [Video VAE](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_video_vae_fp16.safetensors) · [Audio VAE](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_audio_vae_fp32.safetensors) |

## Train a LoRA

### 1. Configure training

Create `train.toml` in the repository root (or start from [manifests/train-min-24g.example.toml](manifests/train-min-24g.example.toml) / [manifests/train-representative-24g.example.toml](manifests/train-representative-24g.example.toml)). All relative paths resolve from the config file.

```toml
checkpoint_path = "weights/minimax_h3_fl2va_bf16.safetensors"
manifest_path = "cache/dataset.json"
output_dir = "runs/my-lora"

# LoRA & optimization
rank = 16
alpha = 16.0
epochs = 20
max_steps = 1000
accumulation_steps = 4
learning_rate = 1e-4
optimizer = "adamw8bit"
seed = 0
shuffle = true

# Quantization & single-GPU memory
device = "gpu:0"
online_convrot = true          # quantize dense BF16 blocks on the fly (omit for prequantized INT8)
resident_blocks = 0            # 0 = stream all transformer blocks from host
checkpoint_to_host = true
layerwise_accumulation = true

# Checkpointing
save_every = 50
export_every = 50
```

### 2. Preflight and train

```sh
h3x doctor train.toml
h3x train train.toml
```

- `h3x doctor` validates the config, device, base checkpoint, dataset manifest, and output directory, and estimates per-step block transfers.
- `h3x inspect weights/minimax_h3_fl2va_bf16.safetensors --tensors --online-convrot` prints the checkpoint tensor inventory and effective quantized layout.
- Completed runs automatically write `adapter-final.safetensors` alongside `resume.npz`.

### 3. Resume and export

Snapshots commit atomically at optimizer update boundaries (holding a cooperative lock in `output_dir` and deferring `SIGINT`/`SIGTERM` until the active update finishes). To continue a run, raise `epochs` or `max_steps` while keeping the base model, dataset, optimizer, quantization, and runtime settings fixed:

```sh
h3x resume train.toml --state runs/my-lora/resume.npz
h3x export train.toml adapter.safetensors --state runs/my-lora/resume.npz
```

## Memory & speed tuning

All runtime options live in `train.toml`:

| Option | Default | Effect |
| --- | --- | --- |
| `resident_blocks` | `0` | Number of transformer blocks kept permanently in VRAM; remaining blocks stream layer-by-layer from host. |
| `checkpoint_to_host` | `true` | Offloads saved activations to host RAM during backward recomputation. |
| `online_convrot` | `false` | Quantizes eligible dense BF16 main-block weights to INT8 ConvRot in memory without modifying the source file. |
| `online_convrot_group_size` | `256` | Group size for online ConvRot (power of 4, `>= 4`). |
| `optimizer` | `"adamw"` | `"adamw8bit"` stores moments for tensors with `>= 4096` elements in 8-bit blocks of 256 (FP32 for smaller tensors). |
| `layerwise_accumulation` | `false` | Reuses each staged block across all microbatches in an accumulation step while preserving exact gradient summation order. |
| `prefetch_weights` | `false` | Overlaps next-block H2D staging with compute (accounts for one extra block in VRAM). |
| `pinned_host_blocks` | `0` | Keeps the first `N` streamed blocks in pinned host memory on CUDA. |
| `cudnn_attention` | `false` | Uses fused cuDNN attention for unmasked BF16 inputs with head dim 128 (masked inputs fall back to tiled attention). |
| `convrot_large_backward_tiles` | `false` | Larger ConvRot input-gradient tiles (changes accumulation order; keep fixed across `resume`). |
| `profile` | `false` | Records host step timings and logical memory counters. |

## Preview a LoRA (`h3x generate`)

Use `h3x generate` to render 24 fps MP4 video with 32 kHz stereo audio from the base model or with an exported LoRA:

```sh
h3x generate weights/minimax_h3_fl2va_bf16.safetensors preview.mp4 \
  --prompt "A close-up of a bicycle wheel turning in a quiet workshop." \
  --text-encoder weights/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --tokenizer weights/tokenizer.json \
  --video-vae weights/minimax_h3_video_vae_fp16.safetensors \
  --audio-vae weights/minimax_h3_audio_vae_fp32.safetensors \
  --width 608 --height 352 --frames 22 --steps 51 --seed 42 \
  --online-convrot --adapter adapter.safetensors --multiplier 1.0
```

- **Compare base vs. LoRA:** keep `--prompt`, `--seed`, resolution, and `--steps` identical and omit `--adapter` for the baseline render.
- **Dimensions & sampling:** width and height must be multiples of 32; `--frames` follows `17n + 5` (`5, 22, 39, ...`). `--steps` counts sigma points including terminal zero (`--steps 51` = 50 Euler updates).
- **Quantized inference:** pass `--online-convrot` (and `--online-convrot-group-size N` if customized during training) for dense BF16 weights, or load a prequantized INT8 ConvRot file directly. `--native-int8` enables the optional CUDA native INT8 inference profile.
- **Video VAE seams:** pass `--raw-video-vae` to disable the default 16-pixel patch-seam filter.

## Preparing training data (`h3x cache`)

`h3x train` reads a dataset manifest (`cache/dataset.json` or a TOML manifest like [manifests/dataset.example.toml](manifests/dataset.example.toml)). To build one from video clips and plain-text captions, save `cache.toml` and run `h3x cache cache.toml`:

```toml
output_dir = "cache"
video_vae = "weights/minimax_h3_video_vae_fp16.safetensors"
audio_vae = "weights/minimax_h3_audio_vae_fp32.safetensors"
text_encoder = "weights/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
tokenizer = "weights/tokenizer.json"
device = "gpu:0"

[[samples]]
id = "clip-0001"
video = "clips/clip.mp4"
caption = "clips/clip.txt"
width = 320
height = 192
frame_count = 5
```

Add one `[[samples]]` table per clip (optional `start_frame`, `audio`, and fallback `source_fps`). Embedded audio is timestamp-aligned automatically, clips without audio contribute zero audio loss, and repeated runs reuse unchanged cache entries.

## Compatibility & notes

- **Adapter format:** exports standard `lora_unet_*` `.safetensors` keys (`lora_down.weight`, `lora_up.weight`, `alpha`) compatible with third-party MiniMax H3 LoRA loaders. Numerical trajectories in external engines (such as ComfyUI) can differ slightly from `h3x generate`.
- **Shared audio-video projections:** setting `audio_loss_weight = 0` disables audio loss during training, but H3 processes video and audio tokens through shared transformer layers, so a video-only LoRA can still influence generated audio.
- **INT8 ConvRot backward pass:** uses a surrogate backward pass; learning rates and step counts may need minor retuning when migrating configs from `h3-tuner`.
- **XLA autotuning on RTX 5090:** with JAX 0.12.1 and CUDA 12, `--xla_gpu_autotune_level=0` alone can miscompute signed INT8 GEMMs; keep default autotuning (optionally with `XLA_FLAGS=--xla_gpu_deterministic_ops=true`).

## Verify on CPU

```sh
python -m pip install -e ".[media,test]" build "setuptools>=77"
python tools/ci_cpu.py standalone --workdir ../h3x-cpu-tests
python tools/ci_cpu.py dist --workdir ../h3x-cpu-dist
```

The standalone suite uses synthetic fixtures and requires no model weights or GPU.

## License

H3X is licensed under [Apache-2.0](LICENSE). Model weights are distributed separately under their own terms. See [THIRD_PARTY.md](THIRD_PARTY.md) for third-party notices and provenance.

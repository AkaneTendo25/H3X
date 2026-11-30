# Changelog

## 0.1.0 Preview

### Training
- Single-GPU JAX/XLA LoRA trainer for MiniMax H3 FL2VA (prompt-only text-to-video-and-audio), adapting `attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, and `mlp.fc2` across all main transformer blocks.
- Layer-by-layer block swapping (`resident_blocks`), host activation checkpointing (`checkpoint_to_host`), `layerwise_accumulation`, async weight prefetch (`prefetch_weights`), pinned host staging (`pinned_host_blocks`), and fused `cudnn_attention`.
- Support for prequantized INT8 ConvRot checkpoints and on-the-fly quantization of dense BF16 checkpoints (`online_convrot`, configurable `online_convrot_group_size`).
- `adamw` (FP32) and blockwise `adamw8bit` optimizers with atomic update-boundary snapshots (`resume.npz`), signal-safe checkpointing, and `h3x resume` / `h3x export` CLI workflows.
- Preflight validation via `h3x doctor` and checkpoint inventory inspection via `h3x inspect`.

### Inference & Data
- Native JAX audio-video generation (`h3x generate`) producing 24 fps MP4 with 32 kHz stereo audio, LoRA loading (`--adapter`, `--multiplier`, preserving BF16 adapter dtype), 50-update Euler default (`--steps 51`), optional `--native-int8` CUDA profile, and 16-pixel video VAE seam filtering (`--raw-video-vae` to disable).
- Built-in dataset preparation (`h3x cache`) producing timestamp-aligned video, stereo audio, and text caches with incremental reuse.

### Known notes
- Exported `.safetensors` adapters use standard `lora_unet_*` keys; numerical trajectories can differ slightly in external inference engines (e.g. ComfyUI) and between H3X's INT8 ConvRot surrogate backward pass and `h3-tuner`.
- Because H3 processes video and audio tokens through shared transformer projections, training with `audio_loss_weight = 0` can still affect generated audio.

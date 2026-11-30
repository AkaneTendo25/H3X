"""Deterministic MiniMax H3 video VAE for released reference weights."""

from __future__ import annotations

import json
from pathlib import Path

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open

from ..ops.attention import attention


def _conv(x, w, path, *, stride=(1, 1, 1), spatial=0):
    kernel = w[path + ".weight"]
    if spatial:
        x = jnp.pad(x, ((0, 0), (0, 0), (0, 0), (spatial, spatial), (spatial, spatial)), mode="reflect")
    output = lax.conv_general_dilated(
        x, kernel, stride, ((kernel.shape[2] - 1, 0), (0, 0), (0, 0)),
        dimension_numbers=("NCDHW", "OIDHW", "NCDHW"), precision=lax.Precision.HIGHEST,
    )
    return output + w[path + ".bias"][None, :, None, None, None]


def _norm_silu(x, w, path):
    b, c, t, h, width = x.shape
    axes = (2, 4, 5)
    data = x.astype(jnp.float32).reshape(b, 32, c // 32, t, h, width)
    centered = data - data.mean(axis=axes, keepdims=True)
    unit = centered * lax.rsqrt(jnp.square(centered).mean(axis=axes, keepdims=True) + 1e-6)
    weight = w[path + ".weight"][None, :, None, None, None]
    bias = w[path + ".bias"][None, :, None, None, None]
    normalized = (unit.reshape(x.shape) * weight + bias).astype(x.dtype)
    return jax.nn.silu(normalized.astype(jnp.float32)).astype(x.dtype)


@jax.jit
def _encode_tile(pixels, weights):
    x = _conv(pixels, weights, "encoder.conv_in", spatial=1)
    for level in range(6):
        stage = f"encoder.down.{level}"
        for index in range(2):
            block = f"{stage}.block.{index}"
            y = _conv(_norm_silu(x, weights, block + ".norm1"), weights, block + ".conv1", spatial=1)
            y = _conv(_norm_silu(y, weights, block + ".norm2"), weights, block + ".conv2", spatial=1)
            if x.shape[1] != y.shape[1]:
                x = _conv(x, weights, block + ".nin_shortcut")
            x = x + y
        if level < 4:
            x = jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, 1), (0, 1)), mode="reflect")
            stride = (2 if level in (1, 2) else 1, 2, 2)
            x = _conv(x, weights, stage + ".downsample.conv", stride=stride)
    x = _conv(_norm_silu(x, weights, "encoder.norm_out"), weights, "encoder.conv_out", spatial=1)
    return _conv(x, weights, "quant_conv")[:, :24]


def _tile_starts(length):
    if length <= 256:
        return [0], []
    count = (length - 64 + 191) // 192
    overlap = [64] * (count - 1)
    extra = (count * 256 - sum(overlap) - length) // 16
    for index in range(extra):
        overlap[index % len(overlap)] += 16
    starts = [0]
    for extent in overlap:
        starts.append(starts[-1] + 256 - extent)
    return starts, [extent // 16 for extent in overlap]


def _blend(previous, tile, extent, axis):
    left, right = jnp.moveaxis(previous, axis, -1), jnp.moveaxis(tile, axis, -1)
    ramp = jnp.arange(extent, dtype=tile.dtype) / extent
    seam = left[..., -extent:] * (1 - ramp) + right[..., :extent] * ramp
    return jnp.moveaxis(jnp.concatenate((seam, right[..., extent:]), axis=-1), -1, axis)


class VideoVAEEncoder:
    """Encode RGB uint8 [frames,height,width,3] into normalized video latents."""

    def __init__(self, path: str | Path, device: jax.Device | None = None):
        with safe_open(str(path), framework="np") as source:
            metadata = json.loads((source.metadata() or {}).get("minimax_h3_video_vae", "{}"))
            if (metadata.get("vae_clip_length"), metadata.get("vae_token_drop")) != (17, 3):
                raise ValueError(f"{path}: unsupported MiniMax H3 video VAE frame geometry")
            weights = {name: source.get_tensor(name) for name in source.keys()
                       if name.startswith(("encoder.", "quant_conv."))}
        dtype = weights["encoder.conv_in.weight"].dtype
        if dtype not in (np.float16, np.float32) or any(weight.dtype != dtype for weight in weights.values()):
            raise ValueError(f"{path}: video encoder requires uniform FP16 or FP32 weights")
        mean = np.asarray(metadata.get("latents_mean"), dtype=np.float32)
        std = np.asarray(metadata.get("latents_std"), dtype=np.float32)
        if (mean.shape != (24,) or std.shape != (24,) or not np.isfinite(mean).all()
                or not np.isfinite(std).all() or not (std > 0).all()):
            raise ValueError(f"{path}: invalid video latent statistics")
        self._dtype, self._device = dtype, device
        self._weights, self._mean, self._std = jax.device_put((weights, mean, std), device)

    def _encode_chunk(self, pixels):
        ys, vertical = _tile_starts(pixels.shape[-2])
        xs, horizontal = _tile_starts(pixels.shape[-1])
        tiles = [[_encode_tile(pixels[..., y:y + 256, x:x + 256], self._weights).block_until_ready()
                  for x in xs] for y in ys]
        rows = []
        for i, row in enumerate(tiles):
            pieces = []
            for j, tile in enumerate(row):
                if i:
                    tile = _blend(tiles[i - 1][j], tile, vertical[i - 1], -2)
                if j:
                    tile = _blend(row[j - 1], tile, horizontal[j - 1], -1)
                if i < len(vertical):
                    tile = tile[..., :-vertical[i], :]
                if j < len(horizontal):
                    tile = tile[..., :-horizontal[j]]
                pieces.append(tile)
            rows.append(jnp.concatenate(pieces, axis=-1))
        return jnp.concatenate(rows, axis=-2)

    def encode(self, frames) -> jax.Array:
        frames = np.asarray(frames)
        if (frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8
                or frames.shape[0] < 5 or (frames.shape[0] - 5) % 17
                or any(size <= 0 or size % 32 for size in frames.shape[1:3])):
            raise ValueError("video input must be RGB uint8 on a 32-aligned canvas with 17n+5 frames")
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        pixels = ((frames.astype(np.float32) / 255 - mean) / std).astype(self._dtype)
        pixels = jax.device_put(pixels.transpose(3, 0, 1, 2)[None], self._device)
        # A causal tile cannot depend on the reference encoder's repeated future
        # frames. Encode just the five real frames in the last temporal window.
        latent = jnp.concatenate([self._encode_chunk(pixels[:, :, i:i + 17])
                                  for i in range(0, frames.shape[0], 17)], axis=2)[0]
        return (latent.astype(jnp.float32) - self._mean[:, None, None, None]) / self._std[:, None, None, None]


def _decoder_linear(x, weights, name):
    return jnp.matmul(x, weights[name + ".weight"].T, precision=lax.Precision.HIGHEST) + weights[name + ".bias"]


def _decoder_rms(x, weight=1):
    data = x.astype(jnp.float32)
    norm = lax.rsqrt(jnp.square(data).mean(axis=-1, keepdims=True) + 1e-5)
    return (data * norm * weight).astype(x.dtype)


def _decoder_rope(shape, registers, dtype):
    axes = [2 * (jnp.arange(size, dtype=jnp.float32) + .5) / size - 1 for size in shape]
    pos = jnp.stack(jnp.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    pos = jnp.pad(pos, ((0, registers + 1), (0, 0)))
    frequencies = 100 ** (-jnp.arange(8, dtype=jnp.float32) / 8)
    angles = (2 * jnp.pi * pos[..., None] * frequencies).reshape(pos.shape[0], 24)
    angles = jnp.tile(angles, (1, 2))[None, :, None, :]
    return jnp.cos(angles).astype(dtype), jnp.sin(angles).astype(dtype)


def _apply_decoder_rope(x, rotary):
    first, second, rest = jnp.split(x, (24, 48), axis=-1)
    cos, sin = rotary
    return jnp.concatenate((
        jnp.concatenate((first, second), axis=-1) * cos
        + jnp.concatenate((-second, first), axis=-1) * sin,
        rest,
    ), axis=-1)


@jax.jit
def _decode_video_block(x, weights, rotary):
    norm = _decoder_rms(x, weights["norm1.weight"])
    qkv = _decoder_linear(norm, weights, "attn.to_qkv").reshape(x.shape[:2] + (32, 3, 64))
    q, k, v = jnp.moveaxis(qkv, 3, 0)
    q, k = (_apply_decoder_rope(_decoder_rms(t), rotary) for t in (q, k))
    attended = attention(q, k, v).reshape(x.shape)
    x = x + _decoder_linear(attended, weights, "attn.to_out") * weights["scale1"]
    norm = _decoder_rms(x, weights["norm2.weight"])
    gate, value = jnp.split(_decoder_linear(norm, weights, "ff.w1"), 2, axis=-1)
    activated = jax.nn.silu(gate.astype(jnp.float32)).astype(gate.dtype)
    return x + _decoder_linear(activated * value, weights, "ff.w2") * weights["scale2"]


class VideoVAEDecoder:
    """Decode normalized [B,24,T,H,W] latents into [B,3,F,16H,16W] RGB."""

    def __init__(self, path: str | Path, device: jax.Device | None = None):
        with safe_open(str(path), framework="np") as source:
            metadata = json.loads((source.metadata() or {}).get("minimax_h3_video_vae", "{}"))
            if (metadata.get("vae_clip_length"), metadata.get("vae_token_drop")) != (17, 3):
                raise ValueError(f"{path}: unsupported MiniMax H3 video VAE frame geometry")
            weights = {name: source.get_tensor(name) for name in source.keys()
                       if name.startswith(("decoder.", "post_quant_conv."))}
        self._dtype = weights["decoder.x_embedder.weight"].dtype
        if self._dtype not in (np.float16, np.float32) or any(w.dtype != self._dtype for w in weights.values()):
            raise ValueError(f"{path}: video decoder requires uniform FP16 or FP32 weights")
        mean = np.asarray(metadata.get("latents_mean"), dtype=np.float32)
        std = np.asarray(metadata.get("latents_std"), dtype=np.float32)
        if (mean.shape != (24,) or std.shape != (24,) or not np.isfinite(mean).all()
                or not np.isfinite(std).all() or not (std > 0).all()):
            raise ValueError(f"{path}: invalid video latent statistics")
        self._device = device
        self._weights, self._mean, self._std = jax.device_put((weights, mean, std), device)
        blocks = [{} for _ in range(36)]
        for key, value in self._weights.items():
            if key.startswith("decoder.transformer_blocks."):
                _, _, index, field = key.split(".", 3)
                blocks[int(index)][field] = value
        self._blocks = tuple(blocks)

    def _tile(self, latents):
        weights = self._weights
        x = _conv(latents, weights, "post_quant_conv")
        batch, channels, frames, height, width = x.shape
        x = x.transpose(0, 2, 3, 4, 1).reshape(batch, -1, channels)
        x = _decoder_linear(x, weights, "decoder.x_embedder")
        patch_count = x.shape[1]
        registers = weights["decoder.register_tokens"]
        x = jnp.concatenate((x, jnp.broadcast_to(registers, (batch,) + registers.shape[1:]),
                             jnp.zeros_like(x[:, :1])), axis=1)
        rotary = _decoder_rope((frames, height, width), registers.shape[1], x.dtype)
        for block in self._blocks:
            x = _decode_video_block(x, block, rotary)
        x = x[:, :patch_count].astype(jnp.float32)
        x -= x.mean(axis=-1, keepdims=True)
        x *= lax.rsqrt(jnp.square(x).mean(axis=-1, keepdims=True) + 1e-5)
        x = (x * weights["decoder.norm_out.weight"] + weights["decoder.norm_out.bias"]).astype(self._dtype)
        x = _decoder_linear(x, weights, "decoder.proj_out")
        x = x.reshape(batch, frames, height, width, 3, 4, 16, 16)
        return x.transpose(0, 4, 1, 5, 2, 6, 3, 7).reshape(batch, 3, frames * 4, height * 16, width * 16)

    def _clip(self, x):
        ys, vertical = _tile_starts(16 * x.shape[-2])
        xs, horizontal = _tile_starts(16 * x.shape[-1])
        tiles = [[self._tile(x[..., y // 16:y // 16 + 16, z // 16:z // 16 + 16]).block_until_ready()
                  for z in xs] for y in ys]
        rows = []
        for i, row in enumerate(tiles):
            pieces = []
            for j, tile in enumerate(row):
                if i:
                    tile = _blend(tiles[i - 1][j], tile, vertical[i - 1] * 16, -2)
                if j:
                    tile = _blend(row[j - 1], tile, horizontal[j - 1] * 16, -1)
                if i < len(vertical):
                    tile = tile[..., :-vertical[i] * 16, :]
                if j < len(horizontal):
                    tile = tile[..., :-horizontal[j] * 16]
                pieces.append(tile)
            rows.append(jnp.concatenate(pieces, axis=-1))
        return jnp.concatenate(rows, axis=-2)

    def decode(self, latents) -> jax.Array:
        x = jax.device_put(jnp.asarray(latents, dtype=jnp.float32), self._device)
        if x.ndim != 5 or x.shape[1] != 24 or not all(x.shape):
            raise ValueError("video latents must be nonempty [B,24,T,H,W]")
        x = (x * self._std[None, :, None, None, None] + self._mean[None, :, None, None, None]).astype(self._dtype)
        tokens = x.shape[2]
        if tokens == 1:
            x = jnp.repeat(x, 2, axis=2)
        pad = (-(x.shape[2] + 3)) % 5
        chunks = (x.shape[2] + 3 + pad) // 5 - 1
        if not chunks:
            chunks, pad = 1, pad + 5
        if pad:
            x = jnp.pad(x, ((0, 0), (0, 0), (0, pad), (0, 0), (0, 0)), mode="edge")
        frames = []
        overlap = None
        for index in range(chunks):
            clip = self._clip(x[:, :, index * 5:index * 5 + 7])
            first, second = clip[:, :, 3:20], clip[:, :, 23:]
            frames.append(first if overlap is None else _blend(overlap, first, 5, -3))
            overlap = second
        video = jnp.concatenate(frames + [overlap], axis=2)
        count = 17 * (tokens // 5) + (4 * (tokens % 5) - 3 if tokens % 5 else 0)
        mean = jnp.asarray([.485, .456, .406])[None, :, None, None, None]
        std = jnp.asarray([.229, .224, .225])[None, :, None, None, None]
        return jnp.clip(video[:, :, :count].astype(jnp.float32) * std + mean, 0, 1)

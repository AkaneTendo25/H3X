"""Prompt-only Qwen3-VL text conditioning from the reference H3 NVFP4/AWQ checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from ..io.base import _Shard
from ..ops.attention import attention


_WIDTH = 5120
_LAYERS = 50
_HEAD_SIZE = 128
_HEADS = 64
_KV_HEADS = 8
_ROW_TILE = 1024


def _row_scales(values, rows, cols):
    rb, cb = (rows + 127) // 128, (cols + 3) // 4
    if values.size != rb * cb * 128 * 4:
        raise ValueError(f"NVFP4 blocked scales do not match {rows}x{cols} row groups")
    blocked = values.reshape(rb, cb, 32, 4, 4).transpose(0, 1, 3, 2, 4)
    return blocked.reshape(rb, cb, 128, 4).transpose(0, 2, 1, 3).reshape(rb * 128, cb * 4)[:rows, :cols]


@jax.jit
def _linear_tile(x, packed, scale, global_scale):
    half = jnp.stack((packed >> 4, packed & 15), axis=-1)
    values = jnp.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=jnp.float32)
    decoded = values[half & 7] * jnp.where(half & 8, -1.0, 1.0)
    decoded = decoded.reshape(packed.shape[0], -1, 16)
    weight = decoded * (scale.astype(jnp.float32) * global_scale)[..., None]
    return jnp.matmul(x, weight.reshape(packed.shape[0], x.shape[-1]).astype(x.dtype).T,
                      precision=lax.Precision.HIGHEST)


def _rms_norm(x, weight):
    fp32 = x.astype(jnp.float32)
    normalized = fp32 * lax.rsqrt(jnp.square(fp32).mean(axis=-1, keepdims=True) + 1e-6)
    return normalized.astype(x.dtype) * weight


def _rotate(x, cos, sin):
    first, second = jnp.split(x, 2, axis=-1)
    return x * cos + jnp.concatenate((-second, first), axis=-1) * sin


@jax.jit
def _causal_attention(q, k, v, q_norm, k_norm):
    tokens = q.shape[0]
    position = jnp.arange(tokens, dtype=jnp.float32)
    inv = 5_000_000.0 ** (-jnp.arange(0, _HEAD_SIZE, 2, dtype=jnp.float32) / _HEAD_SIZE)
    phase = position[:, None] * inv[None, :]
    phase = jnp.concatenate((phase, phase), axis=-1)[:, None, :]
    cos, sin = jnp.cos(phase).astype(q.dtype), jnp.sin(phase).astype(q.dtype)
    query = _rotate(_rms_norm(q.reshape(tokens, _HEADS, _HEAD_SIZE), q_norm), cos, sin)
    key = _rotate(_rms_norm(k.reshape(tokens, _KV_HEADS, _HEAD_SIZE), k_norm), cos, sin)
    value = v.reshape(tokens, _KV_HEADS, _HEAD_SIZE)
    key = jnp.repeat(key, _HEADS // _KV_HEADS, axis=1)
    value = jnp.repeat(value, _HEADS // _KV_HEADS, axis=1)
    mask = position[:, None] >= position[None, :]
    return attention(query[None], key[None], value[None], mask=mask).reshape(tokens, -1)


class QwenTextEncoder:
    """Read raw layer-50 hidden states for T2VA captions with bounded dequantization."""

    def __init__(self, checkpoint: str | Path, tokenizer: str | Path, device: jax.Device | None = None):
        from tokenizers import Tokenizer

        tokenizer = Path(tokenizer)
        if tokenizer.is_dir():
            tokenizer = tokenizer / "tokenizer.json"
        self._tokenizer = Tokenizer.from_file(str(tokenizer))
        self._source = _Shard(Path(checkpoint))
        self._quantization_markers = {}
        for key in self._source._entries:
            name, _, field = key.rpartition(".")
            if field.endswith("_quant"):
                if name in self._quantization_markers:
                    raise ValueError(f"{name}: multiple quantization markers")
                self._quantization_markers[name] = key
        self._device = device
        embedding = self._source._entries.get("model.embed_tokens.weight", {})
        if embedding.get("shape") != [151936, _WIDTH] or embedding.get("dtype") != "I8":
            raise ValueError("expected the H3 Qwen3-VL per-row INT8 embedding")
        if "model.layers.49.post_attention_layernorm.weight" not in self._source._entries:
            raise ValueError("expected the full 50-layer H3 Qwen3-VL conditioner")

    def tokenize(self, prompt: str, *, max_caption_tokens: int = 0) -> np.ndarray:
        """Tokenize the prompt itself, preserving the T2VA text-row positions."""
        if max_caption_tokens < 0:
            raise ValueError("max_caption_tokens must be nonnegative")
        tokens = self._tokenizer.encode(prompt, add_special_tokens=False).ids
        if max_caption_tokens:
            tokens = tokens[:max_caption_tokens]
        if not 0 < len(tokens) <= 32_768:
            raise ValueError("T2VA captions must contain between 1 and 32768 tokens")
        return np.asarray(tokens, dtype=np.int64)

    def _put(self, x):
        return jax.device_put(x, self._device)

    def _read(self, name):
        return self._put(self._source.read(name))

    def _linear(self, x, name):
        source = self._source
        marker = json.loads(source.read(self._quantization_markers[name]).tobytes())
        if marker.get("format") != "nvfp4":
            raise ValueError(f"{name}: expected a reference NVFP4 projection")
        weight = source.read(name + ".weight")
        rows, packed_cols = weight.shape
        if weight.dtype != np.uint8 or packed_cols * 2 != x.shape[-1] or packed_cols % 8:
            raise ValueError(f"{name}: invalid packed NVFP4 weight shape or dtype")
        scales = _row_scales(source.read(name + ".weight_scale"), rows, packed_cols // 8)
        global_scale = self._read(name + ".weight_scale_2").reshape(())
        awq = name + ".pre_quant_scale"
        if awq in source._entries:
            x = x * self._read(awq).astype(x.dtype)
        outputs = []
        for start in range(0, rows, _ROW_TILE):
            end = min(start + _ROW_TILE, rows)
            output = _linear_tile(x, self._put(weight[start:end]), self._put(scales[start:end]), global_scale)
            outputs.append(output.block_until_ready())
        source.release_source_pages(name + ".weight")
        source.release_source_pages(name + ".weight_scale")
        return jnp.concatenate(outputs, axis=-1)

    def encode(self, prompt: str, *, max_caption_tokens: int = 0) -> tuple[jax.Array, np.ndarray]:
        ids = self.tokenize(prompt, max_caption_tokens=max_caption_tokens)
        embed = "model.embed_tokens"
        rows = self._source.read(embed + ".weight")[ids].astype(np.float32)
        scale = self._source.read(embed + ".weight_scale")[ids].reshape(-1, 1)
        x = self._put((rows * scale).astype(jnp.bfloat16))
        for index in range(_LAYERS):
            layer = f"model.layers.{index}"
            attn, mlp = layer + ".self_attn.", layer + ".mlp."
            h = _rms_norm(x, self._read(layer + ".input_layernorm.weight"))
            q, k, v = (self._linear(h, attn + suffix) for suffix in ("q_proj", "k_proj", "v_proj"))
            h = _causal_attention(q, k, v, self._read(attn + "q_norm.weight"), self._read(attn + "k_norm.weight"))
            x = x + self._linear(h, attn + "o_proj")
            h = _rms_norm(x, self._read(layer + ".post_attention_layernorm.weight"))
            gate = jax.nn.silu(self._linear(h, mlp + "gate_proj").astype(jnp.float32)).astype(x.dtype)
            up = self._linear(h, mlp + "up_proj")
            x = x + self._linear(gate * up, mlp + "down_proj")
        return x, np.ones(ids.shape, dtype=np.int64)

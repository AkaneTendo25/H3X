"""Deterministic MiniMax H3 audio VAE for released reference weights."""

from __future__ import annotations

import json
from pathlib import Path

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open

from ..data.media import AUDIO_HOP_LENGTH


_STRIDES = (2, 4, 4, 5, 5)
_CHECKPOINT_CONFIG = {
    "encoder_dim": 64, "encoder_rates": list(_STRIDES), "latent_dim": 2048,
    "vae_latent_channels": 32, "sample_rate": 32000, "attn_proj": True,
}


def _convolve(x, weights, name, *, pad=0, stride=1, dilation=1, has_bias=True):
    result = lax.conv_general_dilated(
        x, weights[name + ".weight"], (stride,), ((pad, pad),),
        rhs_dilation=(dilation,), dimension_numbers=("NCH", "OIH", "NCH"),
        precision=lax.Precision.HIGHEST,
    )
    return result + weights[name + ".bias"][None, :, None] if has_bias else result


def _snake(x, alpha):
    return x + jnp.square(jnp.sin(x * alpha)) / (alpha + 1e-9)


def _normalize(x, weights, name):
    centered = x - x.mean(axis=-1, keepdims=True)
    unit = centered * lax.rsqrt(jnp.square(centered).mean(axis=-1, keepdims=True) + 1e-5)
    return unit * weights[name + ".weight"] + weights[name + ".bias"]


def _linear(x, weights, name):
    return jnp.matmul(x, weights[name + ".weight"].T, precision=lax.Precision.HIGHEST) + weights[name + ".bias"]


def _project(x, weights):
    prefix = "pre_block"
    attn = prefix + ".attn"
    norm = _normalize(x, weights, prefix + ".norm1")
    bias = jnp.concatenate([weights[attn + "." + name] for name in ("q_bias", "zero_k_bias", "v_bias")])
    qkv = jnp.matmul(norm, weights[attn + ".qkv.weight"].T, precision=lax.Precision.HIGHEST) + bias
    q, k, v = jnp.moveaxis(qkv.reshape(x.shape[0], x.shape[1], 3, 8, 256), 2, 0)
    scores = jnp.einsum("bthd,bshd->bhts", q, k, precision=lax.Precision.HIGHEST) * (1.0 / 16)
    positions = jnp.arange(x.shape[1])
    probabilities = jax.nn.softmax(jnp.where(positions[:, None] >= positions[None, :], scores, -jnp.inf), axis=-1)
    mixed = jnp.einsum("bhts,bshd->bthd", probabilities, v, precision=lax.Precision.HIGHEST)
    narrowed = mixed.mean(axis=2).reshape(x.shape[0], x.shape[1], 32, 8).mean(axis=-1)
    hidden = _linear(narrowed, weights, attn + ".proj") + _linear(
        _normalize(x, weights, prefix + ".norm3"), weights, prefix + ".proj"
    )
    mlp = prefix + ".mlp"
    norm = _normalize(_normalize(hidden, weights, prefix + ".norm2"), weights, mlp + ".norm")
    gate = jax.nn.gelu(_linear(norm, weights, mlp + ".w0"), approximate=True)
    return hidden + _linear(gate * _linear(norm, weights, mlp + ".w1"), weights, mlp + ".w2")


@jax.jit
def _encode(waveform, weights, mean, std):
    x = jnp.pad(waveform[:, None, :], ((0, 0), (0, 0), (0, -waveform.shape[-1] % AUDIO_HOP_LENGTH)))
    x = _convolve(x, weights, "encoder.block.0", pad=3)
    for stage, stride in enumerate(_STRIDES, start=1):
        block = f"encoder.block.{stage}.block"
        for index, dilation in enumerate((1, 3, 9)):
            unit = f"{block}.{index}.block"
            hidden = _snake(x, weights[unit + ".0.alpha"])
            hidden = _convolve(hidden, weights, unit + ".1", pad=3 * dilation, dilation=dilation)
            hidden = _snake(hidden, weights[unit + ".2.alpha"])
            x = x + _convolve(hidden, weights, unit + ".3")
        x = _snake(x, weights[block + ".3.alpha"])
        x = _convolve(x, weights, block + ".4", pad=(stride + 1) // 2, stride=stride)
    x = _snake(x, weights["encoder.block.6.alpha"])
    x = _convolve(x, weights, "encoder.block.7", pad=1)
    x = _project(x.swapaxes(1, 2), weights).swapaxes(1, 2)
    return (_convolve(x, weights, "mean_proj") - mean[None, :, None]) / std[None, :, None]


class AudioVAEEncoder:
    """Encode stereo [2,samples] into normalized [2,32,steps] FP32 latents."""

    def __init__(self, path: str | Path, device: jax.Device | None = None):
        with safe_open(str(path), framework="np") as source:
            metadata = json.loads((source.metadata() or {}).get("minimax_h3_audio_vae", "{}"))
            config = metadata.get("kwargs", {})
            if any(config.get(name) != expected for name, expected in _CHECKPOINT_CONFIG.items()):
                raise ValueError(f"{path}: unsupported MiniMax H3 audio VAE configuration")
            weights = {name: source.get_tensor(name) for name in source.keys()
                       if name.startswith(("encoder.", "pre_block.", "mean_proj."))}
        if any(value.dtype != np.float32 for value in weights.values()):
            raise ValueError(f"{path}: the audio encoder weights must be FP32")
        mean = np.asarray(metadata.get("latents_mean"), dtype=np.float32)
        std = np.asarray(metadata.get("latents_std"), dtype=np.float32)
        if (mean.shape != (32,) or std.shape != (32,) or not np.isfinite(mean).all()
                or not np.isfinite(std).all() or not (std > 0).all()):
            raise ValueError(f"{path}: invalid audio latent statistics")
        self._device = device
        self._weights, self._mean, self._std = jax.device_put((weights, mean, std), device)

    def encode(self, waveform) -> jax.Array:
        waveform = np.asarray(waveform)
        if waveform.ndim != 2 or waveform.shape[0] != 2 or waveform.shape[1] == 0 or waveform.dtype != np.float32:
            raise ValueError("audio input must be nonempty stereo FP32 [2,samples]")
        return _encode(jax.device_put(waveform, self._device), self._weights, self._mean, self._std)


def _transpose_audio(x, weight, stride, padding, groups=1):
    # Safetensors stores transposed-convolution kernels as [I,O/group,K].
    if groups == 1:
        weight = weight.swapaxes(0, 1)
    edge = weight.shape[-1] - 1 - padding
    return lax.conv_general_dilated(
        x, weight[..., ::-1], (1,), ((edge, edge),), lhs_dilation=(stride,),
        feature_group_count=groups, dimension_numbers=("NCH", "OIH", "NCH"),
        precision=lax.Precision.HIGHEST,
    )


def _decoder_activation(x, weights, name):
    channels = x.shape[1]
    up = jnp.broadcast_to(weights[name + ".upsample.filter"], (channels, 1, 12))
    down = jnp.broadcast_to(weights[name + ".downsample.lowpass.filter"], (channels, 1, 12))
    x = jnp.pad(x, ((0, 0), (0, 0), (5, 5)), mode="edge")
    x = 2 * _transpose_audio(x, up, stride=2, padding=0, groups=channels)[..., 15:-15]
    alpha = jnp.exp(weights[name + ".act.alpha"])[None, :, None]
    beta = jnp.exp(weights[name + ".act.beta"])[None, :, None]
    x = x + jnp.square(jnp.sin(alpha * x)) / (beta + 1e-9)
    x = jnp.pad(x, ((0, 0), (0, 0), (5, 6)), mode="edge")
    return lax.conv_general_dilated(
        x, down, (2,), "VALID", feature_group_count=channels,
        dimension_numbers=("NCH", "OIH", "NCH"), precision=lax.Precision.HIGHEST,
    )


def _decode_stage(x, weights, index, rate):
    name = f"decoder.ups.{index}.0"
    kernel = weights[name + ".weight"]
    x = _transpose_audio(x, kernel, rate, (kernel.shape[-1] - rate) // 2)
    x = x + weights[name + ".bias"][None, :, None]
    total = jnp.zeros_like(x)
    for offset, width in enumerate((3, 7, 11)):
        base = f"decoder.resblocks.{index * 3 + offset}"
        branch = x
        for i, dilation in enumerate((1, 3, 5)):
            hidden = _decoder_activation(branch, weights, f"{base}.activations.{2 * i}")
            hidden = _convolve(hidden, weights, f"{base}.convs1.{i}", pad=(width // 2) * dilation, dilation=dilation)
            hidden = _decoder_activation(hidden, weights, f"{base}.activations.{2 * i + 1}")
            branch = branch + _convolve(hidden, weights, f"{base}.convs2.{i}", pad=width // 2)
        total = total + branch
    return total / 3


class AudioVAEDecoder:
    """Decode normalized stereo [B,2,32,T] into 32 kHz [B,2,S] audio."""

    def __init__(self, path: str | Path, device: jax.Device | None = None):
        with safe_open(str(path), framework="np") as source:
            metadata = json.loads((source.metadata() or {}).get("minimax_h3_audio_vae", "{}"))
            config = metadata.get("kwargs", {})
            if config.get("sample_rate") != 32000 or config.get("decoder_type") not in (None, "bigvgan"):
                raise ValueError(f"{path}: unsupported MiniMax H3 audio decoder configuration")
            weights = {name: source.get_tensor(name) for name in source.keys()
                       if name.startswith(("decoder.", "dec_in_proj."))}
        mean = np.asarray(metadata.get("latents_mean"), dtype=np.float32)
        std = np.asarray(metadata.get("latents_std"), dtype=np.float32)
        if (mean.shape != (32,) or std.shape != (32,) or not np.isfinite(mean).all()
                or not np.isfinite(std).all() or not (std > 0).all()):
            raise ValueError(f"{path}: invalid audio latent statistics")
        if not weights or any(value.dtype != np.float32 for value in weights.values()):
            raise ValueError(f"{path}: expected FP32 audio decoder weights")
        self._device = device
        self._weights, self._mean, self._std = jax.device_put((weights, mean, std), device)

    def decode(self, latents) -> jax.Array:
        x = jax.device_put(jnp.asarray(latents, dtype=jnp.float32), self._device)
        if x.ndim != 4 or x.shape[1:3] != (2, 32) or not x.shape[0] or not x.shape[3]:
            raise ValueError("audio latents must be nonempty [B,2,32,T]")
        batch, _, _, frames = x.shape
        x = x.reshape(batch * 2, 32, frames) * self._std[None, :, None] + self._mean[None, :, None]
        x = _convolve(x, self._weights, "dec_in_proj")
        x = _convolve(x, self._weights, "decoder.conv_pre", pad=3)
        for index, rate in enumerate((5, 5, 2, 2, 2, 2, 2)):
            x = _decode_stage(x, self._weights, index, rate)
        x = _decoder_activation(x, self._weights, "decoder.activation_post")
        x = _convolve(x, self._weights, "decoder.conv_post", pad=3, has_bias=False)
        return jnp.clip(x.reshape(batch, 2, frames * AUDIO_HOP_LENGTH), -1, 1)

"""Prompt-only joint flow inputs and separately reduced modality losses."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


_REQUIRED_FIELDS = ("video", "audio", "text", "text_mask")
_MASK_KEYS = {
    "video": ("video_loss_mask", "loss_mask_video"),
    "audio": ("audio_loss_mask", "loss_mask_audio"),
}
_RESERVED_MODEL_KEYS = set(_REQUIRED_FIELDS) | {
    "video_timestep",
    "audio_timestep",
    *(key for keys in _MASK_KEYS.values() for key in keys),
}


@dataclass(frozen=True)
class FlowConfig:
    """Numerical choices for one prompt-only joint-flow objective.

    ``mask_normalization='valid'`` divides each example and modality by the
    sum of its broadcast mask; ``'all'`` divides by the number of elements,
    as in a mean over a masked tensor.  Empty valid masks contribute zero.
    In both cases modality means are added, never concatenated, and an
    accumulation group is the arithmetic mean of its example losses.
    """

    video_shift: float = 1.0
    audio_shift: float = 1.0
    sigma_sampling: str = "uniform"
    logit_mean: float = 0.0
    logit_std: float = 1.0
    time_weighting: str = "none"
    mask_normalization: str = "valid"
    video_loss_weight: float = 1.0
    audio_loss_weight: float = 1.0
    model_extra_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("video_shift", "audio_shift", "logit_std"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.logit_mean):
            raise ValueError("logit_mean must be finite")
        if self.sigma_sampling not in {"uniform", "logit_normal"}:
            raise ValueError("sigma_sampling must be 'uniform' or 'logit_normal'")
        if self.time_weighting not in {"none", "sigma_sqrt", "cosmap"}:
            raise ValueError("time_weighting must be 'none', 'sigma_sqrt', or 'cosmap'")
        if self.mask_normalization not in {"valid", "all"}:
            raise ValueError("mask_normalization must be 'valid' or 'all'")
        for name in ("video_loss_weight", "audio_loss_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.video_loss_weight == 0 and self.audio_loss_weight == 0:
            raise ValueError("at least one modality loss weight must be positive")
        if any(not isinstance(k, str) or not k for k in self.model_extra_keys):
            raise ValueError("model_extra_keys must contain nonempty strings")
        if len(set(self.model_extra_keys)) != len(self.model_extra_keys):
            raise ValueError("model_extra_keys must be unique")
        conflicts = set(self.model_extra_keys) & _RESERVED_MODEL_KEYS
        if conflicts:
            raise ValueError(f"model_extra_keys contains reserved keys: {sorted(conflicts)}")


def sample_base_sigma(key: Any, batch_size: int, config: FlowConfig) -> jax.Array:
    """Draw an *unshifted* FP32 schedule coordinate, one per example."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if config.sigma_sampling == "uniform":
        return jax.random.uniform(key, (batch_size,), dtype=jnp.float32)
    normal = jax.random.normal(key, (batch_size,), dtype=jnp.float32)
    return jax.nn.sigmoid(jnp.float32(config.logit_mean) + jnp.float32(config.logit_std) * normal)


def shift_sigma(base_sigma: Any, shift: float) -> jax.Array:
    """Apply the rational flow shift independently to an unshifted sigma."""
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("shift must be finite and positive")
    sigma = jnp.asarray(base_sigma, dtype=jnp.float32)
    factor = jnp.float32(shift)
    return factor * sigma / (jnp.float32(1.0) + (factor - jnp.float32(1.0)) * sigma)


def timestep_weights(sigma: Any, scheme: str) -> jax.Array:
    """Return per-example FP32 weights for the given *shifted* sigma.

    ``sigma_sqrt`` is the conventional inverse-square SD3 weighting, singular
    at zero.  Such a draw is reported as nonfinite by the training step rather
    than being silently clipped.  ``cosmap`` is 2/(pi*(1-2*s+2*s*s)).
    """
    sigma = jnp.asarray(sigma, dtype=jnp.float32)
    if scheme == "none":
        return jnp.ones_like(sigma)
    if scheme == "sigma_sqrt":
        return jnp.where(sigma > 0, jnp.reciprocal(sigma * sigma), jnp.inf)
    if scheme == "cosmap":
        return jnp.float32(2.0 / math.pi) / (1.0 - 2.0 * sigma + 2.0 * sigma * sigma)
    raise ValueError(f"unknown timestep weighting: {scheme!r}")


def _as_batched_array(sample: Mapping[str, Any], name: str) -> jax.Array:
    if name not in sample:
        raise KeyError(f"cache sample is missing {name!r}")
    value = jnp.asarray(sample[name])
    if value.ndim == 0 or value.shape[0] != 1:
        raise ValueError(f"{name} must have a singleton batch dimension, got {value.shape}")
    return value


def _can_broadcast(shape: tuple[int, ...], target: tuple[int, ...]) -> bool:
    try:
        return tuple(np.broadcast_shapes(shape, target)) == target
    except ValueError:
        return False


def _prepare_mask(value: Any, target_shape: tuple[int, ...], name: str) -> jax.Array:
    """Validate a mask and make an unambiguous broadcast shape.

    Full-rank broadcast masks are preferred.  A [B,T] mask is also accepted
    if T identifies exactly one non-batch axis; a mask missing one axis is
    accepted if there is exactly one possible singleton insertion.  Requiring
    explicit singleton axes for ambiguous layouts prevents masking channels by
    accident when two dimensions have the same length.
    """
    host = np.asarray(jax.device_get(value), dtype=np.float32)
    if not np.isfinite(host).all() or (host < 0).any() or (host > 1).any():
        raise ValueError(f"{name} must be a finite mask with values in [0, 1]")
    shape = tuple(host.shape)
    rank = len(target_shape)
    batch = target_shape[0]
    if host.ndim == 0:
        return jnp.asarray(host, dtype=jnp.float32)
    if host.ndim == 1 and shape[0] == batch:
        shape = (batch,) + (1,) * (rank - 1)
    elif host.ndim == 2 and shape[0] == batch and rank > 2:
        length = shape[1]
        if length == 1:
            shape = (batch,) + (1,) * (rank - 1)
        else:
            axes = [axis for axis in range(1, rank) if target_shape[axis] == length]
            if len(axes) != 1:
                raise ValueError(
                    f"{name} shape {host.shape} is ambiguous for {target_shape}; "
                    "supply a full-rank broadcast mask"
                )
            shape_list = [batch] + [1] * (rank - 1)
            shape_list[axes[0]] = length
            shape = tuple(shape_list)
    elif host.ndim == rank - 1 and host.ndim > 1 and shape[0] == batch:
        candidates = {
            shape[:axis] + (1,) + shape[axis:]
            for axis in range(1, rank)
            if _can_broadcast(shape[:axis] + (1,) + shape[axis:], target_shape)
        }
        if len(candidates) > 1:
            raise ValueError(
                f"{name} shape {host.shape} is ambiguous for {target_shape}; "
                "supply a full-rank broadcast mask"
            )
        if candidates:
            shape = candidates.pop()
    if not _can_broadcast(shape, target_shape):
        raise ValueError(f"{name} shape {host.shape} cannot broadcast to {target_shape}")
    return jnp.asarray(host.reshape(shape), dtype=jnp.float32)


def _mask_for(sample: Mapping[str, Any], modality: str, target_shape: tuple[int, ...]) -> jax.Array:
    names = _MASK_KEYS[modality]
    present = [name for name in names if name in sample and sample[name] is not None]
    if len(present) > 1:
        raise ValueError(f"supply only one of {names}")
    if not present:
        return jnp.asarray(1.0, dtype=jnp.float32)
    return _prepare_mask(sample[present[0]], target_shape, present[0])


def _check_noise(noise: Any, latent: jax.Array, name: str) -> jax.Array:
    result = jnp.asarray(noise)
    if result.shape != latent.shape:
        raise ValueError(f"{name} shape {result.shape} does not match latent shape {latent.shape}")
    if not jnp.issubdtype(result.dtype, jnp.floating):
        raise TypeError(f"{name} must be floating point")
    return result


def prepare_joint_batch(
    sample: Mapping[str, Any],
    *,
    base_sigma: Any,
    video_noise: Any,
    audio_noise: Any,
    config: FlowConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a model batch and loss inputs from explicit draws.

    Input samples already have a singleton batch dimension.  Both shifted
    sigmas are computed from the same unshifted base, not from each other.
    A supplied noise may have a different floating dtype from its latent;
    targets retain its FP32 value and the final noisy tensor is cast to the
    latent dtype.  The loss masks are consumed by the loss, not sent to the
    model.  Additional model inputs must be named in ``model_extra_keys``.
    """
    if not isinstance(sample, Mapping):
        raise TypeError("cache sample must be a mapping")
    arrays = {name: _as_batched_array(sample, name) for name in _REQUIRED_FIELDS}
    video, audio = arrays["video"], arrays["audio"]
    for name, latent in (("video", video), ("audio", audio)):
        if latent.ndim < 2 or any(d <= 0 for d in latent.shape):
            raise ValueError(f"{name} must contain a nonempty batched latent")
        if not jnp.issubdtype(latent.dtype, jnp.floating):
            raise TypeError(f"{name} latent must be floating point")
    v_noise = _check_noise(video_noise, video, "video_noise")
    a_noise = _check_noise(audio_noise, audio, "audio_noise")
    base = jnp.asarray(base_sigma, dtype=jnp.float32)
    if base.shape != (video.shape[0],):
        raise ValueError(f"base_sigma must have shape ({video.shape[0]},), got {base.shape}")
    base_host = np.asarray(jax.device_get(base))
    if not np.isfinite(base_host).all() or (base_host < 0).any() or (base_host > 1).any():
        raise ValueError("base_sigma must be finite and in [0, 1]")
    sigma_v = shift_sigma(base, config.video_shift)
    sigma_a = shift_sigma(base, config.audio_shift)

    def noisy(latent: jax.Array, noise: jax.Array, sigma: jax.Array) -> jax.Array:
        expanded = sigma.reshape((sigma.shape[0],) + (1,) * (latent.ndim - 1))
        mixed = (1.0 - expanded) * latent.astype(jnp.float32) + expanded * noise.astype(jnp.float32)
        return mixed.astype(latent.dtype)

    model_batch = {
        "video": noisy(video, v_noise, sigma_v),
        "audio": noisy(audio, a_noise, sigma_a),
        "video_timestep": 1.0 - sigma_v,
        "audio_timestep": 1.0 - sigma_a,
        "text": arrays["text"],
        "text_mask": arrays["text_mask"],
    }
    for key in config.model_extra_keys:
        if key not in sample:
            raise KeyError(f"cache sample is missing model extra {key!r}")
        model_batch[key] = jnp.asarray(sample[key])

    loss_inputs = {
        "video_target": video.astype(jnp.float32) - v_noise.astype(jnp.float32),
        "audio_target": audio.astype(jnp.float32) - a_noise.astype(jnp.float32),
        "video_mask": _mask_for(sample, "video", tuple(video.shape)),
        "audio_mask": _mask_for(sample, "audio", tuple(audio.shape)),
        "video_sigma": sigma_v,
        "audio_sigma": sigma_a,
        "video_timestep_weight": timestep_weights(sigma_v, config.time_weighting),
        "audio_timestep_weight": timestep_weights(sigma_a, config.time_weighting),
        "video_loss_weight": jnp.asarray(config.video_loss_weight, dtype=jnp.float32),
        "audio_loss_weight": jnp.asarray(config.audio_loss_weight, dtype=jnp.float32),
        "normalize_by_valid": jnp.asarray(config.mask_normalization == "valid"),
    }
    return model_batch, loss_inputs


def draw_joint_batch(
    sample: Mapping[str, Any],
    *,
    sigma_key: Any,
    video_key: Any,
    audio_key: Any,
    config: FlowConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample one sigma and independent noises, then build the joint batch."""
    video = _as_batched_array(sample, "video")
    audio = _as_batched_array(sample, "audio")
    if not jnp.issubdtype(video.dtype, jnp.floating) or not jnp.issubdtype(audio.dtype, jnp.floating):
        raise TypeError("both latent modalities must be floating point")
    sigma = sample_base_sigma(sigma_key, video.shape[0], config)
    video_noise = jax.random.normal(video_key, video.shape, dtype=video.dtype)
    audio_noise = jax.random.normal(audio_key, audio.shape, dtype=audio.dtype)
    return prepare_joint_batch(
        sample, base_sigma=sigma, video_noise=video_noise, audio_noise=audio_noise, config=config
    )


def _prediction_pair(predictions: Any) -> tuple[Any, Any]:
    if isinstance(predictions, Mapping):
        if "video" not in predictions or "audio" not in predictions:
            raise KeyError("predictions must contain 'video' and 'audio'")
        return predictions["video"], predictions["audio"]
    if isinstance(predictions, (tuple, list)) and len(predictions) == 2:
        return predictions[0], predictions[1]
    raise TypeError("predictions must be a video/audio mapping or a two-element pair")


def _modality_loss(prediction: Any, inputs: Mapping[str, Any], name: str) -> tuple[Any, Any, Any]:
    target = jnp.asarray(inputs[f"{name}_target"], dtype=jnp.float32)
    prediction = jnp.asarray(prediction, dtype=jnp.float32)
    if prediction.shape != target.shape:
        raise ValueError(f"{name} prediction shape {prediction.shape} != target shape {target.shape}")
    mask = jnp.broadcast_to(jnp.asarray(inputs[f"{name}_mask"], dtype=jnp.float32), target.shape)
    axes = tuple(range(1, target.ndim))
    numerator = jnp.sum(jnp.square(prediction - target) * mask, axis=axes, dtype=jnp.float32)
    valid_count = jnp.sum(mask, axis=axes, dtype=jnp.float32)
    all_count = jnp.full_like(valid_count, math.prod(target.shape[1:]), dtype=jnp.float32)
    denominator = jnp.where(inputs["normalize_by_valid"], valid_count, all_count)
    safe_denominator = jnp.where(denominator > 0, denominator, jnp.ones_like(denominator))
    weighted = numerator / safe_denominator * inputs[f"{name}_timestep_weight"]
    return jnp.mean(weighted, dtype=jnp.float32), jnp.sum(numerator), jnp.sum(denominator)


def joint_loss(predictions: Any, loss_inputs: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Pure JAX loss callback for ``SwappedModel.value_and_grad``.

    The scalar is the sum of separately normalized video and audio losses.
    Auxiliary numerators and denominators are unweighted by timestep or
    modality, so they can be compared with a reference reduction independently.
    """
    video, audio = _prediction_pair(predictions)
    v_loss, v_num, v_den = _modality_loss(video, loss_inputs, "video")
    a_loss, a_num, a_den = _modality_loss(audio, loss_inputs, "audio")
    total = loss_inputs["video_loss_weight"] * v_loss + loss_inputs["audio_loss_weight"] * a_loss
    return total, {
        "video_loss": v_loss,
        "audio_loss": a_loss,
        "video_numerator": v_num,
        "audio_numerator": a_num,
        "video_denominator": v_den,
        "audio_denominator": a_den,
    }

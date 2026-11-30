"""Joint text-to-video-and-audio flow sampling."""

from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .train.flow import shift_sigma


def _reference_sigma_grids(points: int, video_shift: float, audio_shift: float):
    """Return the Euler grids and model sigmas of the Linux CUDA reference."""
    indices = np.arange(points, dtype=np.float64)
    step = float(np.float32(-1 / (points - 1)))
    # The reference forms each half from its nearest endpoint, using one
    # rounded multiply-add per point outside the final shift arithmetic.
    base = np.where(indices < points // 2, 1 + step * indices, -step * (points - 1 - indices))
    base = base.astype(np.float32)
    v_shift, a_shift = np.float32(video_shift), np.float32(audio_shift)
    one = np.float32(1)
    thousand = np.float32(1000)

    def audio_grid(video):
        unshifted = video / (v_shift + video * (one - v_shift))
        return a_shift * unshifted / (one + (a_shift - one) * unshifted)

    video = v_shift * base / (one + (v_shift - one) * base)
    # The reference multiplies the CPU sampler sigma by 1000, then CUDA's
    # scalar division multiplies by the rounded FP32 reciprocal.
    model_video = np.maximum((video * thousand) * np.float32(1 / 1000), np.float32(1e-6))
    return tuple(jnp.asarray(grid) for grid in (video, audio_grid(video), model_video, audio_grid(model_video)))


def sample_euler(
    predict: Callable[[Mapping[str, Any]], tuple[jax.Array, jax.Array]],
    condition: Mapping[str, Any],
    video_noise: jax.Array,
    audio_noise: jax.Array,
    *,
    sigma_points: int,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
    reference_schedule: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Integrate the model's data-ward velocities on two shifted sigma grids.

    The caller supplies the initial noise so that base and adapted runs can
    start from the same tensors. The final sigma point requires no model call.
    """
    if isinstance(sigma_points, bool) or not isinstance(sigma_points, int) or sigma_points < 2:
        raise ValueError("sigma_points must be an integer of at least 2")
    video = jnp.asarray(video_noise)
    audio = jnp.asarray(audio_noise)
    if video.ndim != 5 or audio.ndim != 4 or video.shape[0] != audio.shape[0] or not video.shape[0]:
        raise ValueError("expected video [B,C,T,H,W] and audio [B,2,C,T] with the same batch size")
    if audio.shape[1] != 2:
        raise ValueError("expected two audio channels")
    if not all(jnp.issubdtype(x.dtype, jnp.floating) for x in (video, audio)):
        raise TypeError("video and audio noise must have floating dtypes")

    if reference_schedule:
        video_sigmas, audio_sigmas, model_video, model_audio = _reference_sigma_grids(
            sigma_points, video_shift, audio_shift,
        )
    else:
        base = jnp.linspace(1, 0, sigma_points, dtype=jnp.float32)
        model_video = video_sigmas = shift_sigma(base, video_shift).at[0].set(1)
        model_audio = audio_sigmas = shift_sigma(base, audio_shift).at[0].set(1)
    for index in range(sigma_points - 1):
        v, a = video_sigmas[index], audio_sigmas[index]
        video_velocity, audio_velocity = predict({
            **condition,
            "video": video,
            "audio": audio,
            "video_timestep": jnp.broadcast_to(1 - model_video[index], (video.shape[0],)),
            "audio_timestep": jnp.broadcast_to(1 - model_audio[index], (audio.shape[0],)),
        })
        if video_velocity.shape != video.shape or audio_velocity.shape != audio.shape:
            raise ValueError("model velocity shapes must match the corresponding latent shapes")
        video = (video.astype(jnp.float32) + (v - video_sigmas[index + 1]) * video_velocity).astype(video.dtype)
        audio = (audio.astype(jnp.float32) + (a - audio_sigmas[index + 1]) * audio_velocity).astype(audio.dtype)
    return video, audio

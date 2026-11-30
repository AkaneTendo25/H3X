"""Released H3 prompt-only packing and latent layouts.

The packed order is text, channel-major stereo audio, then frame-major video.
Positions follow the FL2VA/T2VA packer, not an ordinary integer 3-D grid.
Only the joint, unconditioned-media path is implemented here.
"""

from __future__ import annotations

import math
from typing import Any

import jax.numpy as jnp


PATCH_SIZE = (1, 2, 2)
AUDIO_CHANNELS = 2


def patchify_video(latents: Any, patch_size: tuple[int, int, int] = PATCH_SIZE):
    """[B,C,T,H,W] -> [B,T*H/2*W/2,C*4], channel before patch axes."""
    if latents.ndim != 5:
        raise ValueError(f"video must have shape [B,C,T,H,W], got {latents.shape}")
    batch, channels, frames, height, width = latents.shape
    pt, ph, pw = patch_size
    if min(batch, channels, frames, height, width) <= 0:
        raise ValueError("joint H3 video dimensions must all be positive")
    if frames % pt or height % ph or width % pw:
        raise ValueError(f"video shape {latents.shape} is not divisible by patch {patch_size}")
    rows = latents.reshape(batch, channels, frames // pt, pt, height // ph, ph, width // pw, pw)
    return rows.transpose(0, 2, 4, 6, 1, 3, 5, 7).reshape(
        batch, (frames // pt) * (height // ph) * (width // pw), channels * pt * ph * pw
    )


def unpatchify_video(rows: Any, video_shape: tuple[int, int, int, int], patch_size: tuple[int, int, int] = PATCH_SIZE):
    """Invert :func:`patchify_video`; ``video_shape`` is (C,T,H,W)."""
    if rows.ndim != 3:
        raise ValueError(f"video rows must be rank 3, got {rows.shape}")
    channels, frames, height, width = video_shape
    pt, ph, pw = patch_size
    if frames % pt or height % ph or width % pw:
        raise ValueError(f"video shape {video_shape} is not divisible by patch {patch_size}")
    expected = ((frames // pt) * (height // ph) * (width // pw), channels * pt * ph * pw)
    if rows.shape[1:] != expected:
        raise ValueError(f"video rows have shape {rows.shape[1:]}, expected {expected}")
    batch = rows.shape[0]
    rows = rows.reshape(batch, frames // pt, height // ph, width // pw, channels, pt, ph, pw)
    return rows.transpose(0, 4, 1, 5, 2, 6, 3, 7).reshape(batch, channels, frames, height, width)


def pack_audio(latents: Any):
    """[B,2,C,T] -> [B,2*T,C], with all left rows before all right rows."""
    if latents.ndim != 4 or latents.shape[1] != AUDIO_CHANNELS:
        raise ValueError(f"audio must have shape [B,2,C,T], got {latents.shape}")
    batch, channels, width, frames = latents.shape
    if min(batch, channels, width, frames) <= 0:
        raise ValueError("joint H3 audio dimensions must all be positive")
    return latents.transpose(0, 1, 3, 2).reshape(batch, channels * frames, width)


def unpack_audio(rows: Any, audio_length: int):
    """Invert :func:`pack_audio` to [B,2,C,T]."""
    if rows.ndim != 3 or rows.shape[1] != AUDIO_CHANNELS * audio_length:
        raise ValueError(f"audio rows must have shape [B,{AUDIO_CHANNELS * audio_length},C], got {rows.shape}")
    return rows.reshape(rows.shape[0], AUDIO_CHANNELS, audio_length, rows.shape[-1]).transpose(0, 1, 3, 2)


def prompt_positions(
    text_length: int,
    video_shape: tuple[int, int, int, int],
    audio_length: int,
    patch_size: tuple[int, int, int] = PATCH_SIZE,
):
    """[text + stereo audio + video, 3] FL2VA coordinates as float32.

    The reference first constructs coordinates in float64 then casts to
    float32 in RoPE. Constants below are computed with Python double precision
    before that cast, even when JAX's optional x64 mode is disabled. The text
    *padded* length is the origin for both media streams.
    """
    _, frames, height, width = video_shape
    pt, ph, pw = patch_size
    if pt != 1 or height % ph or width % pw:
        raise ValueError("the released H3 layout requires temporal patch 1 and divisible spatial dimensions")
    if min(text_length, frames, height, width, audio_length) <= 0:
        raise ValueError("joint H3 positions require non-empty text, video and audio")

    # _spatial_position_grid uses np.linspace(..., endpoint=False), in float64.
    root_area = math.sqrt(height * width)
    h_count, w_count = height // ph, width // pw
    h_ratio, w_ratio = height / root_area, width / root_area
    h_left, w_left = (1.0 - h_ratio) / 2.0, (1.0 - w_ratio) / 2.0
    # Match linspace's double-precision stop-minus-start calculation as well
    # as its endpoint=False divisor before rounding the coordinates to float32.
    h_step = ((h_left + h_ratio) - h_left) / h_count
    w_step = ((w_left + w_ratio) - w_left) / w_count
    h_values = [(h_left + i * h_step) * 32.0 for i in range(h_count)]
    w_values = [(w_left + i * w_step) * 32.0 for i in range(w_count)]
    h_grid, w_grid = jnp.meshgrid(jnp.asarray(h_values, jnp.float32), jnp.asarray(w_values, jnp.float32), indexing="ij")
    spatial = jnp.stack((h_grid.reshape(-1), w_grid.reshape(-1)), axis=-1)
    rows_per_frame = h_count * w_count

    # The pattern is (1,4,4,4,4) pixel frames per latent, rescaled by 5/3.
    elapsed = 0.0
    video_times = []
    for i in range(frames):
        video_times.append(float(text_length) + elapsed)
        elapsed += (5.0 / 3.0) * (1 if i % 5 == 0 else 4)
    video_time = jnp.repeat(jnp.asarray(video_times, jnp.float32), rows_per_frame)
    video_spatial = jnp.tile(spatial, (frames, 1))
    video_positions = jnp.concatenate((video_time[:, None], video_spatial), axis=1)

    # Audio time runs at 40 latent steps/s: left and right share the time
    # coordinate and are assigned the first and last video width coordinates.
    audio_times = jnp.asarray([float(text_length + i) for i in range(audio_length)], jnp.float32)
    audio_time = jnp.tile(audio_times, (AUDIO_CHANNELS,))
    audio_width = jnp.concatenate(
        (jnp.full((audio_length,), w_values[0], jnp.float32), jnp.full((audio_length,), w_values[-1], jnp.float32))
    )
    audio_positions = jnp.stack((audio_time, jnp.zeros_like(audio_time), audio_width), axis=1)

    text_time = jnp.arange(text_length, dtype=jnp.float32)
    text_positions = jnp.stack((text_time, jnp.zeros_like(text_time), jnp.zeros_like(text_time)), axis=1)
    return jnp.concatenate((text_positions, audio_positions, video_positions), axis=0)


def rotary_tables(position_ids: Any, inv_freq: Any, dtype: Any):
    """H3's repeated (time,height,width) frequencies, computed in float32."""
    frequencies = position_ids.astype(jnp.float32)[..., None] * inv_freq.astype(jnp.float32)[None, None, :]
    frequencies = frequencies.reshape(position_ids.shape[0], 3 * inv_freq.shape[0])
    frequencies = jnp.concatenate((frequencies, frequencies), axis=-1)
    return jnp.cos(frequencies).astype(dtype), jnp.sin(frequencies).astype(dtype)

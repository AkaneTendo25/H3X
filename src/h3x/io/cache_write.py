"""Write unbatched T2VA encoder outputs in the MiniMax H3 cache format."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from safetensors.numpy import save_file

from .cache import ARCHITECTURE_MINIMAX_H3_FULL, H3_CONDITIONING_TASK_IDS, _coerce_mask


def _float_array(value, name: str, dimensions: int) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != dimensions or not all(array.shape):
        raise ValueError(f"{name} must be a nonempty rank-{dimensions} tensor")
    if array.dtype.name not in ("float16", "bfloat16", "float32") or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite FP16, BF16 or FP32 data")
    return np.ascontiguousarray(array)


def _write(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {**(metadata or {}), "architecture": ARCHITECTURE_MINIMAX_H3_FULL}
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        save_file(tensors, str(temporary), metadata=header)
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_joint_latents(
    path: Path,
    video,
    audio,
    *,
    video_loss_mask=None,
    audio_loss_mask=None,
    metadata: dict[str, str] | None = None,
) -> None:
    """Save normalized video [24,F,H,W] and stereo audio [2,32,T]."""
    path = Path(path)
    video = _float_array(video, "video", 4)
    audio = _float_array(audio, "audio", 3)
    if video.shape[0] != 24 or audio.shape[:2] != (2, 32):
        raise ValueError("joint latents require 24-channel video and stereo [2,32,T] audio")
    video_geometry = "x".join(map(str, video.shape[1:]))
    audio_geometry = "x".join(map(str, audio.shape))
    tensors = {
        f"latents_{video_geometry}_{video.dtype.name}": video,
        f"latents_audio_{audio_geometry}_{audio.dtype.name}": audio,
    }
    for role, mask, shape in (("video", video_loss_mask, video.shape[1:]),
                              ("audio", audio_loss_mask, audio.shape[2:])):
        if mask is not None:
            key = f"{role}_loss_mask"
            mask = np.asarray(mask)
            if mask.shape != shape:
                raise ValueError(f"{key} must have shape {shape}, got {mask.shape}")
            tensors[key] = np.ascontiguousarray(_coerce_mask(mask, role=role, path=path, key=key))
    _write(path, tensors, metadata)


def write_t2va_text(path: Path, hidden, tags, *, metadata: dict[str, str] | None = None) -> None:
    """Save one Qwen3-VL hidden-state sequence and its token tags."""
    hidden = _float_array(hidden, "text hidden states", 2)
    tags = np.asarray(tags)
    if hidden.shape[1] != 5120 or tags.shape != (hidden.shape[0],) or tags.dtype != np.int64:
        raise ValueError("T2VA text requires [tokens,5120] states and [tokens] int64 tags")
    _write(Path(path), {
        f"varlen_mmh3_hidden_states_{hidden.dtype.name}": hidden,
        "varlen_mmh3_token_tags_int64": np.ascontiguousarray(tags),
        "mmh3_conditioning_task": np.asarray(H3_CONDITIONING_TASK_IDS["t2va"], dtype=np.int64),
    }, metadata)

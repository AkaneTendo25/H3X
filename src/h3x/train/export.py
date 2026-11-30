"""Export adapter weights and per-module scale in Safetensors."""

from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path
import tempfile
from typing import Any

import jax
import numpy as np
from safetensors.numpy import save_file

from .state import TrainState


def _native_name(path: str) -> str:
    if not isinstance(path, str) or not path:
        raise ValueError("adapter path must be a nonempty string")
    # The model registry normally names modules, but also accept a checkpoint
    # tensor path ending in '.weight' without making it part of the LoRA name.
    if path.endswith(".weight"):
        path = path[:-len(".weight")]
    if not path or "/" in path or "\\" in path:
        raise ValueError(f"invalid adapter module path {path!r}")
    if path.startswith("lora_unet_"):
        return path.replace(".", "_")
    return "lora_unet_" + path.replace(".", "_")


def _sync_parent(path: Path) -> None:
    if os.name == "nt":
        return
    fd = os.open(str(path.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def export_adapters(
    path: str | os.PathLike[str],
    state: TrainState,
    *,
    metadata: Mapping[str, str] | None = None,
) -> None:
    """Atomically save FP32 down/up/alpha keys for every adapter module."""
    if state.accumulation_count != 0:
        raise ValueError("only update-boundary adapters can be exported")
    if not state.params or set(state.params) != set(state.scales):
        raise ValueError("adapter parameters and scales must have matching nonempty paths")
    tensors: dict[str, np.ndarray] = {}
    seen_names: set[str] = set()
    for module_path in sorted(state.params):
        name = _native_name(module_path)
        if name in seen_names:
            raise ValueError(f"adapter paths collide in native name {name!r}")
        seen_names.add(name)
        down, up = state.params[module_path]
        down = np.asarray(jax.device_get(down), dtype=np.float32)
        up = np.asarray(jax.device_get(up), dtype=np.float32)
        scale = np.asarray(jax.device_get(state.scales[module_path]), dtype=np.float32)
        if down.ndim != 2 or up.ndim != 2 or down.shape[0] != up.shape[1] or scale.shape != ():
            raise ValueError(f"invalid adapter shapes for {module_path!r}")
        if not (np.isfinite(down).all() and np.isfinite(up).all() and np.isfinite(scale).all()):
            raise ValueError(f"nonfinite adapter values for {module_path!r}")
        tensors[f"{name}.lora_down.weight"] = np.ascontiguousarray(down)
        tensors[f"{name}.lora_up.weight"] = np.ascontiguousarray(up)
        tensors[f"{name}.alpha"] = np.array(scale * np.float32(down.shape[0]), dtype=np.float32)
    info = {"format": "pt", "h3jax_format": "adapter-v1"}
    if metadata is not None:
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in metadata.items()):
            raise ValueError("safetensors metadata must contain only string keys and values")
        info.update(metadata)

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent))
    os.close(fd)
    try:
        save_file(tensors, temporary, metadata=info)
        with open(temporary, "rb+") as file:
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, destination)
        _sync_parent(destination)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass

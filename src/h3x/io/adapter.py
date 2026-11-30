"""Training-native LoRA initialisation and export for MiniMax H3.

The reference implementation creates one ``LoRAModule`` for every ``nn.Linear`` inside
each ``MiniMaxH3TransformerBlock`` except ``adaln_proj``/``modulation`` and
anything matching ``norm``.  With the stock H3 topology that is exactly
``attn.qkv_proj``, ``attn.out_proj``, ``mlp.fc1`` and ``mlp.fc2`` in every main
block; token-refiner and input/output projections are intentionally not in the
default scope.

An adapter is stored here as ``path -> (down, up, scale)`` where
``down`` is ``[rank, in]``, ``up`` is ``[out, rank]`` and ``scale`` is the
float ``alpha / rank`` used by the reference forward.  Export writes the keys the
stock compatible LoRA loader reads:
``lora_unet_<path with dots replaced by underscores>.lora_down.weight``,
``.lora_up.weight`` and scalar ``.alpha``.
"""

from __future__ import annotations

import json
import math
import operator
import re
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from h3x.ops.convrot import preserve_rounding

if TYPE_CHECKING:
    from h3x.io.base import Checkpoint


__all__ = ["init_adapters", "export_adapters", "load_adapters"]


_BLOCK_PATH = re.compile(r"^blocks\.(\d+)\.")


class MergedAdapterCheckpoint:
    """Read one dense block at a time and apply a reference merge policy."""

    def __init__(self, checkpoint: Checkpoint, adapters: Mapping, mode_file: Path, device):
        self._checkpoint = checkpoint
        self._adapters = dict(adapters)
        self._device = device
        with mode_file.open(encoding="utf-8") as stream:
            modes = json.load(stream)
        if not isinstance(modes, dict):
            raise ValueError("LoRA merge policies must be a JSON object")
        dtype = {"float32": jnp.float32, "float16": jnp.float16, "bfloat16": jnp.bfloat16}
        self._modes = {}
        for name in self._adapters:
            if name in checkpoint.groups or not _BLOCK_PATH.match(name):
                raise ValueError(f"LoRA merge requires a dense block target: {name}")
            entries = modes.get(f"diffusion_model.{name}.weight")
            if (
                not isinstance(entries, list) or len(entries) != 1
                or not isinstance(entries[0], list) or len(entries[0]) != 3
                or not all(isinstance(value, str) for value in entries[0])
                or entries[0][0].rsplit(".", 1)[-1] not in dtype or entries[0][1].rsplit(".", 1)[-1] not in dtype or entries[0][2] != "cuda"
            ):
                raise ValueError(f"missing or ambiguous CUDA LoRA merge policy for {name}")
            accumulation, operands, _ = entries[0]
            self._modes[name] = dtype[accumulation.rsplit(".", 1)[-1]], dtype[operands.rsplit(".", 1)[-1]]

    def __getattr__(self, name):
        return getattr(self._checkpoint, name)

    def block(self, index: int):
        weights = self._checkpoint.block(index)
        for key, weight in weights.items():
            name = key.removesuffix(".weight")
            if not key.endswith(".weight") or name not in self._adapters:
                continue
            down, up, scale = self._adapters[name]
            args = jax.device_put((weight, down, up, scale), self._device)
            weights[key] = np.asarray(jax.device_get(_merge_dense_weight(*args, *self._modes[name])))
        return weights


@partial(jax.jit, static_argnums=(4, 5))
def _merge_dense_weight(weight, down, up, scale, accumulation, operands):
    if scale.ndim:
        scale = jnp.prod(scale)
    update = jnp.matmul(up.astype(operands), down.astype(operands), precision=jax.lax.Precision.HIGHEST)
    update = preserve_rounding(update)
    delta = preserve_rounding((update.astype(jnp.float32) * scale.astype(jnp.float32)).astype(operands))
    return (weight.astype(accumulation) + delta.astype(accumulation)).astype(weight.dtype)




def _path_sort_key(path: str) -> tuple[int, str]:
    match = _BLOCK_PATH.match(path)
    return (int(match.group(1)) if match is not None else -1, path)


def _module_alpha(alpha: float | None, rank: int) -> float:
    """the checkpoint format's ``alpha`` rule: ``None`` and zero mean "no scaling" (alpha=rank)."""
    if alpha is None:
        return float(rank)
    value = float(alpha)
    if not math.isfinite(value):
        raise ValueError(f"LoRA alpha must be finite, got {alpha!r}")
    return float(rank) if value == 0.0 else value


def _default_targets(checkpoint: "Checkpoint") -> list[tuple[str, int, int]]:
    """Default H3 adapter sites in deterministic block order.

    The filter mirrors ``networks/lora.create_modules``: only rank-2 Linears
    under ``blocks.<i>`` are eligible, and the H3 architecture excludes
    AdaLN/modulation and norm modules.
    """
    targets: dict[str, tuple[int, int]] = {}
    shapes = checkpoint.shapes
    for block_index in checkpoint.block_indices:
        prefix = f"blocks.{block_index}."
        for name, shape in shapes.items():
            if not name.startswith(prefix) or not name.endswith(".weight"):
                continue
            if len(shape) != 2:
                continue
            path = name[: -len(".weight")]
            if "adaln_proj" in path or "modulation" in path or "norm" in path:
                continue
            targets[path] = (int(shape[0]), int(shape[1]))

    if not targets:
        raise ValueError(
            f"{checkpoint.path}: no default H3 main-block Linears were found"
        )
    return [
        (path, out_features, in_features)
        for path, (out_features, in_features) in sorted(
            targets.items(), key=lambda item: _path_sort_key(item[0])
        )
    ]


def load_adapters(
    path: str | Path,
    checkpoint: "Checkpoint",
    *,
    multiplier: float = 1.0,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Read LoRA triplets with scalar or ordered inference scale factors."""
    from safetensors import safe_open

    if not math.isfinite(multiplier):
        raise ValueError("LoRA multiplier must be finite")
    with safe_open(str(path), framework="numpy") as source:
        tensors = {key: source.get_tensor(key) for key in source.keys()}
    adapters = {}
    for module, out_features, in_features in _default_targets(checkpoint):
        name = "lora_unet_" + module.replace(".", "_")
        down_key, up_key, alpha_key = (f"{name}.{suffix}" for suffix in (
            "lora_down.weight", "lora_up.weight", "alpha",
        ))
        if not any(key in tensors for key in (down_key, up_key, alpha_key)):
            continue
        if not all(key in tensors for key in (down_key, up_key, alpha_key)):
            raise ValueError(f"{module}: incomplete LoRA triplet")
        down, up, alpha = (tensors.pop(key) for key in (down_key, up_key, alpha_key))
        if down.ndim != 2 or not down.shape[0] or down.shape[1] != in_features:
            raise ValueError(f"{module}: incompatible LoRA down shape {down.shape}")
        rank = down.shape[0]
        if up.shape != (out_features, rank) or alpha.size != 1:
            raise ValueError(f"{module}: incompatible LoRA up or alpha shape")
        if not all((x.dtype.kind == "f" or x.dtype == jnp.bfloat16) and np.isfinite(x).all()
                   for x in (down, up, alpha)):
            raise ValueError(f"{module}: LoRA tensors must contain finite floating values")
        alpha_scale = _module_alpha(float(alpha.item()), rank) / rank
        scale = multiplier * alpha_scale
        if not math.isfinite(scale) or abs(scale) > np.finfo(np.float32).max:
            raise ValueError(f"{module}: effective LoRA scale is outside the FP32 range")
        factors = scale
        if multiplier != 1.0 and alpha_scale != 1.0:
            if max(abs(multiplier), abs(alpha_scale)) > np.finfo(np.float32).max:
                raise ValueError(f"{module}: LoRA scale factor is outside the FP32 range")
            # The unfused inference reference rounds after each multiply.
            factors = (multiplier, alpha_scale)
        adapters[module] = (down, up, np.asarray(factors, dtype=np.float32))
    if tensors:
        raise ValueError(f"{path}: unsupported LoRA tensor {min(tensors)!r}")
    if not adapters:
        raise ValueError(f"{path}: no supported LoRA tensors")
    return adapters


def init_adapters(
    checkpoint: "Checkpoint",
    rng_key: jax.Array,
    rank: int,
    alpha: float | None,
) -> dict[str, tuple[jax.Array, jax.Array, float]]:
    """Create the default H3 main-block adapters.

    Initialisation matches the reference implementation's
    ``kaiming_uniform_(down, a=sqrt(5)); zeros_(up)``.  For a ``[rank, in]``
    Linear weight that is exactly ``uniform(-1/sqrt(in), 1/sqrt(in))``.
    Parameters are FP32, matching the FP32 master copy used by training.
    """
    try:
        rank = operator.index(rank)
    except TypeError as error:
        raise TypeError("rank must be an integer") from error
    if rank <= 0:
        raise ValueError(f"rank must be positive, got {rank}")

    effective_alpha = _module_alpha(alpha, rank)
    scale = effective_alpha / float(rank)

    targets = _default_targets(checkpoint)
    keys = jax.random.split(rng_key, len(targets))

    adapters: dict[str, tuple[jax.Array, jax.Array, float]] = {}
    for key, (path, out_features, in_features) in zip(keys, targets):
        if in_features <= 0 or out_features <= 0:
            raise ValueError(f"{path}: invalid Linear shape ({out_features}, {in_features})")
        bound = 1.0 / math.sqrt(in_features)
        down = jax.random.uniform(
            key,
            (rank, in_features),
            minval=-bound,
            maxval=bound,
            dtype=jnp.float32,
        )
        up = jnp.zeros((out_features, rank), dtype=jnp.float32)
        adapters[path] = (down, up, scale)
    return adapters


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    return np.asarray(jax.device_get(value))


def _metadata(metadata: Mapping[str, Any] | None) -> dict[str, str] | None:
    if metadata is None:
        return None
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping of strings, or None")
    return {str(key): str(value) for key, value in metadata.items()}


def export_adapters(
    path: str | Path,
    adapters: Mapping[str, tuple[Any, Any, Any]],
    *,
    alpha: float | None,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Write adapters as a stock portable LoRA safetensors file.

    Matrices are written in the orientation the reference loader expects:
    ``lora_down.weight`` is ``[rank, in]`` and ``lora_up.weight`` is
    ``[out, rank]``.  ``alpha`` is stored once per module as a scalar; the
    loader derives the effective scale as ``alpha / down.shape[0]``.
    """
    from safetensors.numpy import save_file

    module_paths = list(adapters)
    if any(not isinstance(item, str) or not item for item in module_paths):
        raise TypeError("adapter paths must be non-empty strings")

    tensors: dict[str, np.ndarray] = {}
    for module_path in sorted(module_paths, key=_path_sort_key):
        down, up, _scale = adapters[module_path]
        down_array = np.ascontiguousarray(_to_numpy(down))
        up_array = np.ascontiguousarray(_to_numpy(up))

        if down_array.ndim != 2:
            raise ValueError(
                f"{module_path}: lora_down must be rank 2, got {down_array.shape}"
            )
        if up_array.ndim != 2:
            raise ValueError(
                f"{module_path}: lora_up must be rank 2, got {up_array.shape}"
            )
        rank = int(down_array.shape[0])
        if rank <= 0:
            raise ValueError(f"{module_path}: lora_down has non-positive rank")
        if int(up_array.shape[1]) != rank:
            raise ValueError(
                f"{module_path}: lora_up rank {up_array.shape[1]} does not match "
                f"lora_down rank {rank}"
            )

        name = "lora_unet_" + module_path.replace(".", "_")
        alpha_value = _module_alpha(alpha, rank)
        tensors[f"{name}.lora_down.weight"] = down_array
        tensors[f"{name}.lora_up.weight"] = up_array
        tensors[f"{name}.alpha"] = np.asarray(alpha_value, dtype=np.float32)

    save_file(tensors, str(path), metadata=_metadata(metadata))

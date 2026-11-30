"""FP32 adapter-only master parameters and AdamW optimizer state.

No frozen base tensor belongs to this state.  Adapter scales are immutable;
only the two matrix leaves for each path are included in optimizer trees.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import adamw8bit


@dataclass(frozen=True)
class TrainState:
    # Each tree is path -> (down [r,in], up [out,r]).
    params: dict[str, tuple[Any, Any]]
    exp_avg: dict[str, tuple[Any, Any]]
    exp_avg_sq: dict[str, tuple[Any, Any]]
    scales: dict[str, Any]
    update_step: int = 0
    epoch: int = 0
    position: int = 0  # next consumed sample in the current epoch's order
    micro_step: int = 0  # next random-draw counter, not a prefetched position
    accumulation_count: int = 0  # snapshots are legal only when zero
    optimizer: str = "adamw"


def tree_all_finite(tree: Any) -> bool:
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return True
    flags = [jnp.all(jnp.isfinite(jnp.asarray(leaf))) for leaf in leaves]
    return bool(np.asarray(jax.device_get(jnp.all(jnp.stack(flags)))))


def initialize_state(adapters: Mapping[str, Any], *, device: Any = None, optimizer: str = "adamw") -> TrainState:
    """Split ``path -> (down, up, scale)`` into FP32 trainable and fixed trees."""
    if not isinstance(adapters, Mapping) or not adapters:
        raise ValueError("adapter initialization must return a nonempty mapping")
    if any(not isinstance(path, str) or not path for path in adapters):
        raise ValueError("adapter paths must be nonempty strings")
    params: dict[str, tuple[Any, Any]] = {}
    scales: dict[str, Any] = {}
    for path in sorted(adapters):
        entry = adapters[path]
        if not isinstance(entry, (tuple, list)) or len(entry) != 3:
            raise ValueError(f"adapter {path!r} must be (down, up, scale)")
        down, up, scale = (jnp.asarray(x, dtype=jnp.float32) for x in entry)
        if down.ndim != 2 or up.ndim != 2:
            raise ValueError(f"adapter {path!r} down/up must be matrices")
        if min(*down.shape, *up.shape) <= 0 or down.shape[0] != up.shape[1]:
            raise ValueError(f"adapter {path!r} has incompatible down/up shapes")
        if scale.shape != () or not math.isfinite(float(np.asarray(jax.device_get(scale)))):
            raise ValueError(f"adapter {path!r} scale must be a finite scalar")
        params[path] = (jax.device_put(down, device), jax.device_put(up, device))
        scales[path] = jax.device_put(scale, device)
    if not tree_all_finite(params):
        raise ValueError("initial adapter parameters contain nonfinite values")
    if optimizer == "adamw":
        initialize_moment = jnp.zeros_like
    elif optimizer == "adamw8bit":
        initialize_moment = adamw8bit.initialize_moment
    else:
        raise ValueError(f"unsupported optimizer {optimizer!r}")
    exp_avg = jax.tree_util.tree_map(initialize_moment, params)
    exp_avg_sq = jax.tree_util.tree_map(initialize_moment, params)
    return TrainState(params=params, exp_avg=exp_avg, exp_avg_sq=exp_avg_sq, scales=scales, optimizer=optimizer)


def assemble_adapters(state: TrainState) -> dict[str, tuple[Any, Any, Any]]:
    """Reattach fixed scales in the interface expected by the model runtime."""
    if set(state.params) != set(state.scales):
        raise ValueError("adapter parameter and scale paths do not match")
    return {path: (pair[0], pair[1], state.scales[path]) for path, pair in state.params.items()}


def trainable_gradients(grad_tree: Mapping[str, Any], state: TrainState) -> dict[str, tuple[Any, Any]]:
    """Discard any scale cotangents returned for the full adapter tree."""
    if not isinstance(grad_tree, Mapping) or set(grad_tree) != set(state.params):
        raise ValueError("runtime gradient paths do not match the adapter parameters")
    result: dict[str, tuple[Any, Any]] = {}
    for path, params in state.params.items():
        grads = grad_tree[path]
        if not isinstance(grads, (tuple, list)) or len(grads) not in (2, 3):
            raise ValueError(f"runtime gradient for {path!r} must contain down and up")
        down, up = (jnp.asarray(grads[i], dtype=jnp.float32) for i in (0, 1))
        if down.shape != params[0].shape or up.shape != params[1].shape:
            raise ValueError(f"runtime gradient shapes do not match {path!r}")
        result[path] = (down, up)
    return result


def zero_gradients(state: TrainState) -> dict[str, tuple[Any, Any]]:
    return jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=jnp.float32), state.params)


def add_gradients(left: Any, right: Any) -> Any:
    return jax.tree_util.tree_map(lambda a, b: a + b.astype(jnp.float32), left, right)


def scale_gradients(gradients: Any, factor: Any) -> Any:
    return jax.tree_util.tree_map(lambda g: g * jnp.asarray(factor, dtype=jnp.float32), gradients)


def global_norm(gradients: Any) -> Any:
    leaves = jax.tree_util.tree_leaves(gradients)
    total = jnp.asarray(0.0, dtype=jnp.float32)
    for leaf in leaves:
        total = total + jnp.sum(jnp.square(jnp.asarray(leaf, dtype=jnp.float32)), dtype=jnp.float32)
    return jnp.sqrt(total)


def adamw_update(
    state: TrainState,
    gradients: Mapping[str, Any],
    *,
    learning_rate: float,
    beta1: float,
    beta2: float,
    epsilon: float,
    weight_decay: float,
) -> TrainState:
    """Apply one decoupled, bias-corrected AdamW update to down/up only.

    Gradients must already represent the requested effective-batch reduction;
    clipping, when enabled, happens before this call. Master parameters stay
    FP32. The selected optimizer controls how moments are stored.
    """
    if state.accumulation_count != 0:
        raise ValueError("cannot apply an optimizer update to a partial persisted state")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not (0 <= beta1 < 1) or not (0 <= beta2 < 1):
        raise ValueError("AdamW beta values must be in [0, 1)")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if jax.tree_util.tree_structure(gradients) != jax.tree_util.tree_structure(state.params):
        raise ValueError("AdamW gradients do not have the trainable parameter structure")
    if not tree_all_finite(gradients):
        raise FloatingPointError("nonfinite accumulated adapter gradient")

    step = state.update_step + 1
    if state.optimizer == "adamw8bit":
        if np.float32(beta1) >= 1 or np.float32(beta2) >= 1:
            raise ValueError("AdamW8bit beta values must be below one in FP32")
        args = (jnp.int32(step), *map(jnp.float32, (learning_rate, beta1, beta2, epsilon, weight_decay)))
        params, first, second = {}, {}, {}
        for path, parameter_pair in state.params.items():
            updates = [
                adamw8bit.update_leaf(parameter, gradient.astype(jnp.float32), m, v, *args)
                for parameter, gradient, m, v in zip(
                    parameter_pair, gradients[path], state.exp_avg[path], state.exp_avg_sq[path], strict=True,
                )
            ]
            params[path], first[path], second[path] = tuple(zip(*updates, strict=True))
        if not tree_all_finite((params, first, second)):
            raise FloatingPointError("AdamW8bit update produced nonfinite parameters or moments")
        return replace(state, params=params, exp_avg=first, exp_avg_sq=second, update_step=step)
    if state.optimizer != "adamw":
        raise ValueError(f"unsupported optimizer {state.optimizer!r}")
    b1, b2 = jnp.float32(beta1), jnp.float32(beta2)
    # Form the complements before converting to FP32. A legal beta close
    # to one can itself round to 1, even when its complement is representable.
    one_minus_b1 = jnp.float32(1.0 - beta1)
    one_minus_b2 = jnp.float32(1.0 - beta2)
    first = jax.tree_util.tree_map(
        lambda m, g: b1 * m + one_minus_b1 * g.astype(jnp.float32),
        state.exp_avg,
        gradients,
    )
    second = jax.tree_util.tree_map(
        lambda v, g: b2 * v + one_minus_b2 * jnp.square(g.astype(jnp.float32)),
        state.exp_avg_sq,
        gradients,
    )
    bias1 = jnp.float32(1.0 - beta1**step)
    bias2 = jnp.float32(1.0 - beta2**step)
    lr, eps, decay = jnp.float32(learning_rate), jnp.float32(epsilon), jnp.float32(weight_decay)
    params = jax.tree_util.tree_map(
        lambda p, m, v: p * (jnp.float32(1.0) - lr * decay)
        - lr * (m / bias1) / (jnp.sqrt(v / bias2) + eps),
        state.params,
        first,
        second,
    )
    if not tree_all_finite((params, first, second)):
        raise FloatingPointError("AdamW update produced nonfinite parameters or moments")
    return replace(state, params=params, exp_avg=first, exp_avg_sq=second, update_step=step)

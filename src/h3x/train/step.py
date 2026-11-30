"""Deterministic microsteps and an update-boundary accumulation group."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
import math
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .flow import FlowConfig, draw_joint_batch, joint_loss
from .state import (
    TrainState,
    adamw_update,
    add_gradients,
    assemble_adapters,
    global_norm,
    scale_gradients,
    trainable_gradients,
    tree_all_finite,
    zero_gradients,
)


PRNG_ALGORITHM = "jax-threefry2x32-fold-in-v1"
# Domain separation means adding another draw in one stream does not perturb
# the other streams or adapter initialization.
_INIT_DOMAIN, _SIGMA_DOMAIN, _VIDEO_DOMAIN, _AUDIO_DOMAIN = range(4)


def counter_key(seed: int, domain: int, counter: int) -> Any:
    """Derive a key from a 32-bit seed, stream id and 64-bit draw counter."""
    if not 0 <= seed < 2**32 or not 0 <= domain < 2**32 or not 0 <= counter < 2**64:
        raise ValueError("seed/domain must fit uint32 and counter must fit uint64")
    key = jax.random.PRNGKey(seed, impl="threefry2x32")
    key = jax.random.fold_in(key, np.uint32(domain))
    key = jax.random.fold_in(key, np.uint32(counter >> 32))
    return jax.random.fold_in(key, np.uint32(counter & 0xFFFFFFFF))


def adapter_init_key(seed: int) -> Any:
    return counter_key(seed, _INIT_DOMAIN, 0)


def microstep_keys(seed: int, counter: int) -> tuple[Any, Any, Any]:
    return (
        counter_key(seed, _SIGMA_DOMAIN, counter),
        counter_key(seed, _VIDEO_DOMAIN, counter),
        counter_key(seed, _AUDIO_DOMAIN, counter),
    )


def _host_scalar(value: Any, name: str) -> float:
    host = np.asarray(jax.device_get(value))
    if host.shape != ():
        raise ValueError(f"{name} must be scalar, got shape {host.shape}")
    result = float(host)
    if not math.isfinite(result):
        raise FloatingPointError(f"nonfinite {name}")
    return result


@dataclass(frozen=True)
class UpdateResult:
    state: TrainState
    metrics: dict[str, Any]


def update_group(
    runtime: Any,
    dataset: Any,
    state: TrainState,
    indices: Sequence[int],
    *,
    next_epoch: int,
    next_position: int,
    seed: int,
    flow: FlowConfig,
    learning_rate: float,
    beta1: float,
    beta2: float,
    epsilon: float,
    weight_decay: float,
    max_grad_norm: float | None = None,
    device: Any = None,
    cudnn_attention: bool = False,
    layerwise_accumulation: bool = False,
) -> UpdateResult:
    """Accumulate singleton-example gradients and commit exactly one update.

    A group's objective is the mean of the separately normalized per-example
    joint losses.  Thus even a short final group, and examples with different
    shapes or masks, are divided by the actual number of examples, not by the
    configured accumulation limit or a concatenated modality token count.

    The cursor and random counter are committed only after all microsteps and
    the optimizer update succeed.  A failure leaves ``state`` at its previous
    boundary; no in-progress accumulator is included in a snapshot.
    """
    if state.accumulation_count != 0:
        raise ValueError("update_group requires an update-boundary state")
    indices = tuple(indices)
    if not indices:
        raise ValueError("an accumulation group cannot be empty")
    if next_epoch < 0 or next_position < 0:
        raise ValueError("next cursor must be nonnegative")
    if state.micro_step + len(indices) >= 2**64:
        raise OverflowError("random-draw counter exhausted")
    if max_grad_norm is not None and (not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError("max_grad_norm must be finite and positive")

    accumulated = zero_gradients(state)
    # Scales are supplied to the model but never added to the optimizer tree.
    adapters = assemble_adapters(state)
    sums = {key: 0.0 for key in ("loss", "video_loss", "audio_loss")}
    def prepare_microbatch(offset, index):
        sample = dataset.sample(int(index))
        # Construct RNG draws and tensors on the selected device, not the
        # process default (which may be a different accelerator).
        context = jax.default_device(device) if device is not None else nullcontext()
        with context:
            sigma_key, video_key, audio_key = microstep_keys(seed, state.micro_step + offset)
            batch, loss_inputs = draw_joint_batch(
                sample, sigma_key=sigma_key, video_key=video_key, audio_key=audio_key, config=flow
            )
            if cudnn_attention:
                tags = sample.get("text_tags")
                if np.all(sample["text_mask"]) and (tags is None or np.all(tags >= 0)):
                    batch["_all_text_valid"] = True
            if device is not None:
                batch, loss_inputs = jax.device_put((batch, loss_inputs), device)
            return batch, loss_inputs

    def sequential():
        for offset, index in enumerate(indices):
            batch, loss_inputs = prepare_microbatch(offset, index)
            with (jax.default_device(device) if device is not None else nullcontext()):
                result = runtime.value_and_grad(batch, adapters, joint_loss, loss_inputs)
            yield result

    if layerwise_accumulation and len(indices) > 1:
        with (jax.default_device(device) if device is not None else nullcontext()):
            results = runtime.value_and_grad_group(
                [prepare_microbatch(offset, index) for offset, index in enumerate(indices)], adapters, joint_loss,
            )
    else:
        results = sequential()
    for loss, aux, full_grads in results:
        sums["loss"] += _host_scalar(loss, "loss")
        if not isinstance(aux, dict) or "video_loss" not in aux or "audio_loss" not in aux:
            raise ValueError("runtime must return the joint loss auxiliary statistics")
        sums["video_loss"] += _host_scalar(aux["video_loss"], "video_loss")
        sums["audio_loss"] += _host_scalar(aux["audio_loss"], "audio_loss")
        grads = trainable_gradients(full_grads, state)
        accumulated = add_gradients(accumulated, grads)

    count = len(indices)
    averaged = scale_gradients(accumulated, 1.0 / count)
    if not tree_all_finite(averaged):
        raise FloatingPointError("nonfinite accumulated gradient")
    norm = global_norm(averaged)
    norm_host = _host_scalar(norm, "gradient norm")
    if max_grad_norm is not None:
        # Match the usual global-norm clipping convention; clipping is applied
        # once, after averaging, not independently to each microstep.
        factor = jnp.minimum(1.0, jnp.float32(max_grad_norm) / (norm + jnp.float32(1e-6)))
        averaged = scale_gradients(averaged, factor)
    updated = adamw_update(
        state,
        averaged,
        learning_rate=learning_rate,
        beta1=beta1,
        beta2=beta2,
        epsilon=epsilon,
        weight_decay=weight_decay,
    )
    updated = replace(
        updated,
        epoch=next_epoch,
        position=next_position,
        micro_step=state.micro_step + count,
        accumulation_count=0,
    )
    metrics = {name: value / count for name, value in sums.items()}
    metrics.update(
        gradient_norm=norm_host,
        microbatches=count,
        sample_indices=indices,
        update_step=updated.update_step,
    )
    return UpdateResult(state=updated, metrics=metrics)

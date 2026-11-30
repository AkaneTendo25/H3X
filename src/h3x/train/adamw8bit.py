"""JAX replay of the bitsandbytes blockwise AdamW8bit numerical contract."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


BLOCK_SIZE = 256
MIN_QUANTIZED_SIZE = 4096


class QuantizedMoment(NamedTuple):
    codes: jax.Array
    scales: jax.Array


def _dynamic_codebook(signed: bool) -> np.ndarray:
    levels = [0.0, 1.0]
    start, end = np.float32(0.1), np.float32(1.0)
    for exponent in range(7):
        segments = 2 ** (exponent + (not signed))
        step = np.float32((end - start) / segments)
        indices = np.arange(segments + 1, dtype=np.float64)
        # The reference grid uses each endpoint for its half and rounds once.
        boundaries = np.where(
            indices < (segments + 1) // 2,
            float(start) + indices * float(step),
            float(end) - (segments - indices) * float(step),
        ).astype(np.float32)
        values = (boundaries[:-1] + boundaries[1:]) * np.float32(0.5 * 10.0 ** (exponent - 6))
        levels.extend(values)
        if signed:
            levels.extend(-values)
    return np.sort(np.asarray(levels, dtype=np.float32))


SIGNED_CODEBOOK = _dynamic_codebook(True)
UNSIGNED_CODEBOOK = _dynamic_codebook(False)


def initialize_moment(parameter: jax.Array) -> jax.Array | QuantizedMoment:
    if parameter.size < MIN_QUANTIZED_SIZE:
        return jnp.zeros_like(parameter, dtype=jnp.float32)
    blocks = (parameter.size + BLOCK_SIZE - 1) // BLOCK_SIZE
    codes = jnp.zeros_like(parameter, dtype=jnp.uint8)
    scales = jnp.zeros((blocks,), dtype=jnp.float32, device=parameter.device)
    return QuantizedMoment(codes, scales)


def _unpack(moment: QuantizedMoment, table: jax.Array) -> jax.Array:
    scales = jnp.repeat(moment.scales, BLOCK_SIZE)[:moment.codes.size].reshape(moment.codes.shape)
    return table[moment.codes] * scales


def _pack(values: jax.Array, table: jax.Array, *, signed: bool) -> QuantizedMoment:
    flat = values.reshape(-1)
    rows = jnp.pad(flat, (0, (-flat.size) % BLOCK_SIZE)).reshape(-1, BLOCK_SIZE)
    scales = jnp.max(jnp.abs(rows), axis=1)
    normalized = rows / jnp.where(scales == 0, 1.0, scales)[:, None]
    upper = jnp.clip(jnp.searchsorted(table, normalized), 1, table.size - 1)
    lower = upper - 1
    midpoint = (table[lower] + table[upper]) * jnp.float32(0.5)
    ties_up = (normalized == midpoint) & (upper % 2 == 0)
    codes = jnp.where((normalized > midpoint) | ties_up, upper, lower)
    if signed:
        opposite_sign = jnp.signbit(table[codes]) != jnp.signbit(rows)
        codes = jnp.where(opposite_sign, codes + jnp.where(rows > 0, 1, -1), codes)
    codes = jnp.where(scales[:, None] == 0, 255 if signed else 0, codes)
    return QuantizedMoment(codes.astype(jnp.uint8).reshape(-1)[:flat.size].reshape(values.shape), scales)


@jax.jit
def update_leaf(parameter, gradient, first, second, step, learning_rate, beta1, beta2, epsilon, weight_decay):
    quantized = isinstance(first, QuantizedMoment)
    if quantized:
        signed, unsigned = jnp.asarray(SIGNED_CODEBOOK), jnp.asarray(UNSIGNED_CODEBOOK)
        first, second = _unpack(first, signed), _unpack(second, unsigned)

    keep_rounding = jax.lax.optimization_barrier
    first = keep_rounding(first * beta1) + (1.0 - beta1) * gradient
    if quantized:
        variance_increment = keep_rounding((1.0 - beta2) * gradient) * gradient
    else:
        variance_increment = (1.0 - beta2) * keep_rounding(gradient * gradient)
    second = keep_rounding(second * beta2) + variance_increment
    correction1 = 1.0 - beta1 ** step
    correction2 = jnp.sqrt(1.0 - beta2 ** step)
    rate = -learning_rate * correction2 / correction1
    ratio = first / (jnp.sqrt(second) + correction2 * epsilon)
    parameter = keep_rounding(parameter + rate * ratio) * (1.0 - learning_rate * weight_decay)
    if quantized:
        first = _pack(first, signed, signed=True)
        second = _pack(second, unsigned, signed=False)
    return parameter, first, second

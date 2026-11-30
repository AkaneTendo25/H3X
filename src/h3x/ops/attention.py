"""Memory-bounded, noncausal scaled dot-product attention.

The implementation uses exact online softmax over fixed query/key tiles and a
custom reverse rule that recomputes score tiles.  It saves Q, K, V, the output
and per-query softmax statistics, never an attention-probability or score
matrix.  Its arithmetic is FP32 (FP64 if any Q/K/V is FP64), with the result
cast to the common Q/K/V dtype.  Floating point reduction order can differ
from a fused or dense implementation.  Finite Q/K/V and finite logits are
assumed.  This is a first-order reverse-mode implementation, not a fused
kernel or a guarantee about a particular compiler's workspace allocation.

A bool mask uses ``True`` for an allowed pair and is broadcast against
``[batch, heads, query_length, key_length]`` with normal right-aligned
broadcasting.  Scalars, ``[K]``, ``[Q,K]``, ``[H,Q,K]`` and explicit
``[B,H,Q,K]`` forms (including singleton dimensions) are supported.  As a
convenience, ``[B,Q,K]``, ``[B,1,K]`` and ``[B,K]`` are also treated as
batch masks when they are not already right-broadcastable.  Ambiguous shapes
use standard right-aligned semantics; write ``[B,1,Q,K]`` or ``[B,1,1,K]``
to unambiguously specify a batch mask.  Mask slices, not a globally broadcast
mask, are built per tile.  A caller-supplied full pairwise mask is itself
quadratic in size; use a compact padding mask for long joint sequences.
Fully masked query rows produce zero output and zero gradients.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import lax


_FLOAT_DTYPES = (jnp.float16, jnp.bfloat16, jnp.float32, jnp.float64)
_QUERY_TILE = 64
_KEY_TILE = 128


def _accumulator_dtype(q, k, v):
    return jnp.float64 if any(t.dtype == jnp.float64 for t in (q, k, v)) else jnp.float32


def _output_dtype(q, k, v):
    return jnp.result_type(q.dtype, k.dtype, v.dtype)


def _compatible(shape, target):
    return all(dim == 1 or dim == expected for dim, expected in zip(shape, target))


def _canonical_mask(mask, batch, heads, queries, keys):
    if mask is None:
        return None
    mask = jnp.asarray(mask)
    if mask.dtype != jnp.bool_:
        raise TypeError("attention mask must be boolean, with True meaning allowed")
    if mask.ndim > 4:
        raise ValueError("attention mask must have at most four dimensions")
    target = (batch, heads, queries, keys)
    shape = (1,) * (4 - mask.ndim) + mask.shape
    if not _compatible(shape, target):
        if mask.ndim == 3:
            shape = (mask.shape[0], 1, mask.shape[1], mask.shape[2])
        elif mask.ndim == 2:
            shape = (mask.shape[0], 1, 1, mask.shape[1])
        if not _compatible(shape, target):
            raise ValueError(f"attention mask shape {mask.shape} cannot broadcast to {target}")
    return mask.reshape(shape)


def _mask_tile(mask, query_start, key_start, query_tile, key_tile):
    if mask is None:
        return None
    mb, mh, mq, mk = mask.shape
    q_start = 0 if mq == 1 else query_start
    k_start = 0 if mk == 1 else key_start
    q_size = 1 if mq == 1 else query_tile
    k_size = 1 if mk == 1 else key_tile
    return lax.dynamic_slice(mask, (0, 0, q_start, k_start), (mb, mh, q_size, k_size))


def _qk_dot(q, k, acc_dtype):
    """[B,H,Q,D] @ [B,H,K,D]^T -> [B,H,Q,K]."""
    # lax.dot_general requires identical operand dtypes.  Preserve native
    # BF16/FP16 operands for matching inputs, with FP32 accumulation.
    if q.dtype != k.dtype or (acc_dtype == jnp.float64 and q.dtype != jnp.float64):
        q = q.astype(acc_dtype)
        k = k.astype(acc_dtype)
    return lax.dot_general(
        q,
        k,
        (((3,), (3,)), ((0, 1), (0, 1))),
        precision=lax.Precision.HIGHEST,
        preferred_element_type=acc_dtype,
    )


def _weighted_dot(weights, values, acc_dtype):
    """[B,H,Q,K] @ [B,H,K,D] -> [B,H,Q,D]."""
    return lax.dot_general(
        weights,
        values,
        (((3,), (2,)), ((0, 1), (0, 1))),
        precision=lax.Precision.HIGHEST,
        preferred_element_type=acc_dtype,
    )


def _forward(q, k, v, mask, scale):
    batch, queries, heads, qk_dim = q.shape
    keys = k.shape[1]
    value_dim = v.shape[-1]
    query_tile = min(queries, _QUERY_TILE)
    key_tile = min(keys, _KEY_TILE)
    acc_dtype = _accumulator_dtype(q, k, v)

    output = jnp.zeros((batch, queries, heads, value_dim), dtype=acc_dtype)
    maxima = jnp.full((batch, heads, queries), -jnp.inf, dtype=acc_dtype)
    normalizers = jnp.zeros((batch, heads, queries), dtype=acc_dtype)

    def query_body(query_index, state):
        output, maxima, normalizers = state
        query_start = jnp.minimum(query_index * query_tile, queries - query_tile)
        q_block = lax.dynamic_slice(q, (0, query_start, 0, 0), (batch, query_tile, heads, qk_dim))
        q_heads = jnp.transpose(q_block, (0, 2, 1, 3))
        row_max = jnp.full((batch, heads, query_tile), -jnp.inf, dtype=acc_dtype)
        row_sum = jnp.zeros((batch, heads, query_tile), dtype=acc_dtype)
        numerator = jnp.zeros((batch, heads, query_tile, value_dim), dtype=acc_dtype)

        def key_body(key_index, carry):
            row_max, row_sum, numerator = carry
            true_key_start = key_index * key_tile
            key_start = jnp.minimum(true_key_start, keys - key_tile)
            k_block = lax.dynamic_slice(k, (0, key_start, 0, 0), (batch, key_tile, heads, qk_dim))
            v_block = lax.dynamic_slice(v, (0, key_start, 0, 0), (batch, key_tile, heads, value_dim))
            k_heads = jnp.transpose(k_block, (0, 2, 1, 3))
            v_heads = jnp.transpose(v_block, (0, 2, 1, 3)).astype(acc_dtype)

            scores = _qk_dot(q_heads, k_heads, acc_dtype) * scale
            # Clamping the final key slice can overlap the preceding one.
            # Mask the overlap so that every key is included exactly once.
            valid = (key_start + jnp.arange(key_tile) >= true_key_start)[None, None, None, :]
            local_mask = _mask_tile(mask, query_start, key_start, query_tile, key_tile)
            if local_mask is not None:
                valid = valid & local_mask
            scores = jnp.where(valid, scores, -jnp.inf)

            next_max = jnp.maximum(row_max, jnp.max(scores, axis=-1))
            # A fully masked row has max=-inf and normalizer=0.  Subtracting
            # zero in this case avoids the indeterminate -inf - -inf.
            safe_max = jnp.where(jnp.isfinite(next_max), next_max, jnp.zeros((), dtype=acc_dtype))
            old_factor = jnp.exp(row_max - safe_max)
            probabilities = jnp.exp(scores - safe_max[..., None])
            next_sum = row_sum * old_factor + jnp.sum(probabilities, axis=-1)
            next_numerator = numerator * old_factor[..., None] + _weighted_dot(probabilities, v_heads, acc_dtype)
            return next_max, next_sum, next_numerator

        row_max, row_sum, numerator = lax.fori_loop(
            0, (keys + key_tile - 1) // key_tile, key_body, (row_max, row_sum, numerator)
        )
        safe_sum = jnp.where(row_sum > 0, row_sum, jnp.ones((), dtype=acc_dtype))
        block = jnp.transpose(numerator / safe_sum[..., None], (0, 2, 1, 3))
        # A clamped final query tile may overlap, but computes the same rows;
        # overwriting those rows does not count any key twice.
        output = lax.dynamic_update_slice(output, block, (0, query_start, 0, 0))
        maxima = lax.dynamic_update_slice(maxima, row_max, (0, 0, query_start))
        normalizers = lax.dynamic_update_slice(normalizers, row_sum, (0, 0, query_start))
        return output, maxima, normalizers

    return lax.fori_loop(
        0,
        (queries + query_tile - 1) // query_tile,
        query_body,
        (output, maxima, normalizers),
    )


@jax.custom_vjp
def _tiled_attention(q, k, v, mask, scale):
    output, _, _ = _forward(q, k, v, mask, scale)
    return output.astype(_output_dtype(q, k, v))


def _tiled_attention_fwd(q, k, v, mask, scale):
    output, maxima, normalizers = _forward(q, k, v, mask, scale)
    result = output.astype(_output_dtype(q, k, v))
    return result, (q, k, v, mask, scale, output, maxima, normalizers)


def _tiled_attention_bwd(residual, grad_output):
    q, k, v, mask, scale, output, maxima, normalizers = residual
    batch, queries, heads, qk_dim = q.shape
    keys = k.shape[1]
    value_dim = v.shape[-1]
    query_tile = min(queries, _QUERY_TILE)
    key_tile = min(keys, _KEY_TILE)
    acc_dtype = _accumulator_dtype(q, k, v)

    grad_q = jnp.zeros(q.shape, dtype=acc_dtype)
    grad_k = jnp.zeros(k.shape, dtype=acc_dtype)
    grad_v = jnp.zeros(v.shape, dtype=acc_dtype)
    grad_scale = jnp.zeros((), dtype=acc_dtype)

    def query_body(query_index, state):
        grad_q, grad_k, grad_v, grad_scale = state
        true_query_start = query_index * query_tile
        query_start = jnp.minimum(true_query_start, queries - query_tile)
        q_block = lax.dynamic_slice(q, (0, query_start, 0, 0), (batch, query_tile, heads, qk_dim))
        q_heads = jnp.transpose(q_block, (0, 2, 1, 3))
        output_block = lax.dynamic_slice(
            output, (0, query_start, 0, 0), (batch, query_tile, heads, value_dim)
        )
        grad_block = lax.dynamic_slice(
            grad_output, (0, query_start, 0, 0), (batch, query_tile, heads, value_dim)
        )
        output_heads = jnp.transpose(output_block, (0, 2, 1, 3))
        grad_heads = jnp.transpose(grad_block, (0, 2, 1, 3)).astype(acc_dtype)
        delta = jnp.sum(grad_heads * output_heads, axis=-1)
        row_max = lax.dynamic_slice(maxima, (0, 0, query_start), (batch, heads, query_tile))
        row_sum = lax.dynamic_slice(normalizers, (0, 0, query_start), (batch, heads, query_tile))
        safe_max = jnp.where(jnp.isfinite(row_max), row_max, jnp.zeros((), dtype=acc_dtype))
        safe_sum = jnp.where(row_sum > 0, row_sum, jnp.ones((), dtype=acc_dtype))
        valid_queries = (query_start + jnp.arange(query_tile) >= true_query_start)[None, None, :, None]
        partial_q = jnp.zeros((batch, heads, query_tile, qk_dim), dtype=acc_dtype)

        def key_body(key_index, carry):
            partial_q, grad_k, grad_v, grad_scale = carry
            true_key_start = key_index * key_tile
            key_start = jnp.minimum(true_key_start, keys - key_tile)
            k_block = lax.dynamic_slice(k, (0, key_start, 0, 0), (batch, key_tile, heads, qk_dim))
            v_block = lax.dynamic_slice(v, (0, key_start, 0, 0), (batch, key_tile, heads, value_dim))
            k_heads = jnp.transpose(k_block, (0, 2, 1, 3))
            v_heads = jnp.transpose(v_block, (0, 2, 1, 3)).astype(acc_dtype)
            raw_scores = _qk_dot(q_heads, k_heads, acc_dtype)
            valid_keys = (key_start + jnp.arange(key_tile) >= true_key_start)[None, None, None, :]
            valid = valid_queries & valid_keys
            local_mask = _mask_tile(mask, query_start, key_start, query_tile, key_tile)
            if local_mask is not None:
                valid = valid & local_mask
            scores = jnp.where(valid, raw_scores * scale, -jnp.inf)
            probabilities = jnp.exp(scores - safe_max[..., None]) / safe_sum[..., None]

            grad_probabilities = _qk_dot(grad_heads, v_heads, acc_dtype)
            grad_scores = probabilities * (grad_probabilities - delta[..., None])
            partial_q = partial_q + _weighted_dot(grad_scores, k_heads.astype(acc_dtype), acc_dtype) * scale
            grad_k_block = _weighted_dot(
                jnp.swapaxes(grad_scores, -1, -2), q_heads.astype(acc_dtype), acc_dtype
            ) * scale
            grad_v_block = _weighted_dot(jnp.swapaxes(probabilities, -1, -2), grad_heads, acc_dtype)

            prior_k = lax.dynamic_slice(grad_k, (0, key_start, 0, 0), (batch, key_tile, heads, qk_dim))
            prior_v = lax.dynamic_slice(grad_v, (0, key_start, 0, 0), (batch, key_tile, heads, value_dim))
            grad_k = lax.dynamic_update_slice(
                grad_k, prior_k + jnp.transpose(grad_k_block, (0, 2, 1, 3)), (0, key_start, 0, 0)
            )
            grad_v = lax.dynamic_update_slice(
                grad_v, prior_v + jnp.transpose(grad_v_block, (0, 2, 1, 3)), (0, key_start, 0, 0)
            )
            grad_scale = grad_scale + jnp.sum(grad_scores * raw_scores)
            return partial_q, grad_k, grad_v, grad_scale

        partial_q, grad_k, grad_v, grad_scale = lax.fori_loop(
            0, (keys + key_tile - 1) // key_tile, key_body, (partial_q, grad_k, grad_v, grad_scale)
        )
        # Queries overlapping the previous clamped tile have zero contribution;
        # add rather than overwrite, so their earlier gradients are preserved.
        prior_q = lax.dynamic_slice(grad_q, (0, query_start, 0, 0), (batch, query_tile, heads, qk_dim))
        grad_q = lax.dynamic_update_slice(
            grad_q, prior_q + jnp.transpose(partial_q, (0, 2, 1, 3)), (0, query_start, 0, 0)
        )
        return grad_q, grad_k, grad_v, grad_scale

    grad_q, grad_k, grad_v, grad_scale = lax.fori_loop(
        0,
        (queries + query_tile - 1) // query_tile,
        query_body,
        (grad_q, grad_k, grad_v, grad_scale),
    )
    return grad_q.astype(q.dtype), grad_k.astype(k.dtype), grad_v.astype(v.dtype), None, grad_scale.astype(scale.dtype)


_tiled_attention.defvjp(_tiled_attention_fwd, _tiled_attention_bwd)


def attention(q, k, v, mask=None, *, scale=None):
    """Return noncausal attention on ``[B, sequence, H, D]`` Q/K/V arrays.

    Query and key lengths may differ; K and V must have the same length, Q/K
    the same head width, and all three the same batch and head counts.  V may
    have a different last dimension.  The result is ``[B,Q,H,Dv]``.  FP16,
    BF16, FP32 and FP64 inputs are supported, including mixed input dtypes;
    the result dtype is their JAX common dtype.  ``scale`` is a real scalar,
    defaulting to ``1 / sqrt(D)``.  See the module docstring for mask rules.
    """
    q, k, v = jnp.asarray(q), jnp.asarray(k), jnp.asarray(v)
    if any(t.ndim != 4 for t in (q, k, v)):
        raise ValueError("Q, K and V must have shape [batch, sequence, heads, width]")
    if any(t.dtype not in _FLOAT_DTYPES for t in (q, k, v)):
        raise TypeError("Q, K and V must have FP16, BF16, FP32 or FP64 dtype")
    batch, queries, heads, qk_dim = q.shape
    if (
        k.shape[0] != batch
        or v.shape[0] != batch
        or k.shape[2] != heads
        or v.shape[2] != heads
        or k.shape[1] != v.shape[1]
        or k.shape[3] != qk_dim
    ):
        raise ValueError("incompatible Q/K/V batch, head, sequence or Q/K width dimensions")
    if heads <= 0 or qk_dim <= 0 or v.shape[3] <= 0:
        raise ValueError("attention head count and feature widths must be positive")
    keys = k.shape[1]
    mask = _canonical_mask(mask, batch, heads, queries, keys)
    acc_dtype = _accumulator_dtype(q, k, v)
    if scale is None:
        scale_array = jnp.asarray(1.0 / math.sqrt(qk_dim), dtype=acc_dtype)
    else:
        scale_array = jnp.asarray(scale)
        if scale_array.ndim != 0 or not (
            scale_array.dtype in _FLOAT_DTYPES or jnp.issubdtype(scale_array.dtype, jnp.integer)
        ):
            raise TypeError("attention scale must be a real scalar")
        scale_array = scale_array.astype(acc_dtype)

    if batch == 0 or queries == 0 or keys == 0:
        return jnp.zeros((batch, queries, heads, v.shape[-1]), dtype=_output_dtype(q, k, v))
    return _tiled_attention(q, k, v, mask, scale_array)


__all__ = ("attention",)

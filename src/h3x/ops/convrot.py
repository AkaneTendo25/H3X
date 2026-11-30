"""Frozen ConvRot and dense linear operations.

The checkpoint's INT8 weight is already rotated and has shape ``[out, in]``.
The forward below uses a real INT8 x INT8 -> INT32 JAX dot, not a floating
point approximation to that dot.  Its custom VJP is the reference BF16
surrogate when the input/cotangent is BF16; it does not differentiate the
frozen weight, scale, or bias.  Only compact INT8 weights and scales are saved
for that VJP.  Dequantization is performed after slicing bounded tiles.

For other supported input dtypes the surrogate uses the cotangent dtype, as in
the reference.  Floating point dot reductions, including the tiled backward
reduction, need not be bit-identical across devices or to a reference kernel.
Inputs, scales, and biases are expected to be finite.
"""

from __future__ import annotations

import math
import numbers
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax


_H4 = (
    (1, 1, 1, -1),
    (1, 1, -1, 1),
    (1, -1, 1, 1),
    (-1, 1, 1, 1),
)
_FLOAT_DTYPES = (jnp.float16, jnp.bfloat16, jnp.float32, jnp.float64)

# These bounds apply to temporary forward, dequantized-weight, and gradient
# tiles, not to the necessarily full-sized input/output or compact checkpoint.
_FWD_ROWS = 256
_DX_ROWS = 128
_DX_OUT = 256
_DX_IN = 256
_HADAMARD_COLUMNS = 256


@jax.custom_vjp
def preserve_rounding(value):
    """Keep a dtype boundary in both passes, including on older JAX releases."""
    return lax.optimization_barrier(value)


def _preserve_rounding_fwd(value):
    return lax.optimization_barrier(value), None


def _preserve_rounding_bwd(_, cotangent):
    return (lax.optimization_barrier(cotangent),)


preserve_rounding.defvjp(_preserve_rounding_fwd, _preserve_rounding_bwd)


def _check_float(array, what):
    if array.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"{what} must have a floating dtype, got {array.dtype}")


def _accumulator_dtype(dtype):
    return jnp.float64 if dtype == jnp.float64 else jnp.float32


def _check_group(group, features):
    # The group determines array shapes and must not be a traced/device scalar.
    if isinstance(group, bool) or not isinstance(group, numbers.Integral):
        raise TypeError("ConvRot group size must be a static Python integer")
    group = int(group)
    rest = group
    while rest > 1 and rest % 4 == 0:
        rest //= 4
    if group < 4 or rest != 1:
        raise ValueError(f"ConvRot group size must be a power of four >= 4, got {group}")
    if features <= 0 or features % group:
        raise ValueError(f"ConvRot group size {group} does not divide {features} input features")
    return group


def _hadamard(size, dtype):
    """Build the small reference matrix, including its non-Walsh ordering."""
    base = jnp.asarray(_H4, dtype=dtype)
    matrix = base
    width = 4
    while width < size:
        matrix = jnp.kron(matrix, base)
        width *= 4
    return matrix * jnp.asarray(1.0 / math.sqrt(size), dtype=dtype)


def _hadamard_column_tile(size, start, columns, dtype):
    """Columns of H4 tensor-powered to ``size``, without a size**2 matrix.

    An H4 entry is negative exactly when both bits of its row/column XOR are
    set.  The signs of the base-4 digits multiply in the Kronecker product.
    """
    rows = jnp.arange(size, dtype=jnp.uint32)[:, None]
    cols = (jnp.asarray(start, dtype=jnp.uint32) + jnp.arange(columns, dtype=jnp.uint32))[None, :]
    digits = jnp.bitwise_xor(rows, cols)
    negative = jnp.zeros((size, columns), dtype=jnp.bool_)
    width = size
    while width > 1:
        negative = jnp.logical_xor(negative, jnp.bitwise_and(digits, jnp.uint32(3)) == jnp.uint32(3))
        digits = jnp.right_shift(digits, jnp.uint32(2))
        width //= 4
    unit = jnp.asarray(1.0 / math.sqrt(size), dtype=dtype)
    return jnp.where(negative, -unit, unit)


def _rotate(value, group):
    grouped = value.reshape((-1, group))
    if grouped.shape[0] == 0:
        return value
    acc_dtype = _accumulator_dtype(value.dtype)

    def dot(matrix):
        return lax.dot_general(
            grouped,
            matrix,
            (((1,), (0,)), ((), ())),
            precision=lax.Precision.HIGHEST,
            preferred_element_type=acc_dtype,
        ).astype(value.dtype)

    if group <= _HADAMARD_COLUMNS:
        return dot(_hadamard(group, value.dtype)).reshape(value.shape)

    # All valid sizes above 256 are divisible by 256.  Each dot contracts the
    # complete group, so no intermediate BF16 rounding is introduced into the
    # reduction.  The H tile is O(group * 256), rather than O(group**2).
    columns = _HADAMARD_COLUMNS
    rotated = jnp.zeros_like(grouped)

    def column_body(index, result):
        start = index * columns
        matrix = _hadamard_column_tile(group, start, columns, value.dtype)
        tile = dot(matrix)
        return lax.dynamic_update_slice(result, tile, (0, start))

    rotated = lax.fori_loop(0, group // columns, column_body, rotated)
    return rotated.reshape(value.shape)


def rotate_activation(value, group_size):
    """Apply the normalized reference Hadamard independently to feature groups.

    ``group_size`` is a static power of four, at least four, and must divide
    the last dimension.  The result has the same shape and dtype as ``value``.
    """
    value = jnp.asarray(value)
    _check_float(value, "activation")
    if value.ndim < 1:
        raise ValueError("activation must have a feature dimension")
    group = _check_group(group_size, value.shape[-1])
    return _rotate(value, group)


def _quantize_rows(value):
    """Quantize rotated rows, returning INT8 values and FP32 epilogue scales.

    Call this on a bounded row tile: the broadcast barrier can materialize an
    FP32 denominator with the same shape as ``value``.
    """
    bf16 = value.dtype == jnp.bfloat16
    value = value.astype(jnp.float32)
    maximum = jnp.max(jnp.abs(value), axis=-1, keepdims=True)
    if bf16:
        # The Triton BF16 quantizer stores the FP32 scale but rounds both the
        # denominator and the quotient to BF16 before converting to INT8.
        input_scale = jnp.maximum(maximum * jnp.float32(1 / 127), jnp.float32(1e-30))
        # Keep BF16 rounding explicit in the FP32 divide. CUDA lowering can
        # simplify a BF16-to-FP32 cast pair and lose the intermediate rounding.
        denominator = lax.reduce_precision(input_scale, exponent_bits=8, mantissa_bits=7)
    else:
        denominator_127 = lax.optimization_barrier(jnp.full_like(maximum, 127))
        input_scale = jnp.maximum(maximum / denominator_127, jnp.float32(1e-30))
        denominator = input_scale
    # XLA may otherwise replace either division with multiplication by an
    # approximate reciprocal, moving scales by an ULP and changing INT8 bins.
    # A barrier on the scalar or row scale alone is not enough on JAX 0.10.2.
    denominator = lax.optimization_barrier(jnp.broadcast_to(denominator, value.shape))
    normalized = lax.div(value, denominator)
    if bf16:
        normalized = lax.optimization_barrier(normalized.astype(jnp.bfloat16)).astype(jnp.float32)
    quantized = jnp.clip(jnp.rint(normalized), -128 if bf16 else -127, 127).astype(jnp.int8)
    return quantized, input_scale


def _convrot_forward(x, weight, scale, bias, group):
    out_features, in_features = weight.shape
    rows = math.prod(x.shape[:-1])
    if rows == 0:
        return jnp.zeros(x.shape[:-1] + (out_features,), dtype=x.dtype)

    folded = x.reshape((rows, in_features))
    weight_scale = scale.reshape((1, out_features))
    bias = None if bias is None else bias.astype(jnp.float32)

    def forward_tile(tile):
        # Slice before rotating and promoting to FP32, bounding the barrier's
        # denominator and the INT32 dot/FP32 epilogue to _FWD_ROWS rows.
        quantized, input_scale = _quantize_rows(_rotate(tile, group))
        accumulated = lax.dot_general(
            quantized,
            weight,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.int32,
        )
        # Triton combines the two FP32 scales before applying them.
        if x.dtype == jnp.bfloat16:
            total_scale = lax.optimization_barrier(input_scale * weight_scale)
            result = accumulated.astype(jnp.float32) * total_scale
        else:
            result = lax.optimization_barrier(accumulated.astype(jnp.float32) * input_scale) * weight_scale
        if bias is not None:
            result = lax.optimization_barrier(result) + bias
        return result.astype(x.dtype)

    if rows <= _FWD_ROWS:
        result = forward_tile(folded)
    else:
        # Keep only the activation-dtype result full-sized.  Each clamped final
        # tile may overlap the previous one, but rows are independent and its
        # update overwrites that overlap with the same results.
        row_tile = _FWD_ROWS
        result = jnp.zeros((rows, out_features), dtype=x.dtype)

        def row_body(index, full_result):
            start = jnp.minimum(index * row_tile, rows - row_tile)
            tile = lax.dynamic_slice(folded, (start, 0), (row_tile, in_features))
            return lax.dynamic_update_slice(full_result, forward_tile(tile), (start, 0))

        result = lax.fori_loop(0, (rows + row_tile - 1) // row_tile, row_body, result)
    return result.reshape(x.shape[:-1] + (out_features,))


def _tiled_convrot_dx(grad, weight, scale, group, large_tiles=False):
    """Compute rotate(grad @ (weight.to(grad.dtype) * scale.to(grad.dtype)))."""
    out_features, in_features = weight.shape
    rows = math.prod(grad.shape[:-1])
    input_shape = grad.shape[:-1] + (in_features,)
    if rows == 0:
        return jnp.zeros(input_shape, dtype=grad.dtype)

    folded = grad.reshape((rows, out_features))
    max_rows, max_out, max_in = (512, 1024, 1024) if large_tiles else (_DX_ROWS, _DX_OUT, _DX_IN)
    row_tile = min(rows, max_rows)
    out_tile = min(out_features, max_out)
    in_tile = min(in_features, max_in)
    acc_dtype = _accumulator_dtype(grad.dtype)
    result = jnp.zeros((rows, in_features), dtype=grad.dtype)

    def row_body(row_index, full_result):
        row_start = jnp.minimum(row_index * row_tile, rows - row_tile)

        def in_body(in_index, full_result):
            in_start = jnp.minimum(in_index * in_tile, in_features - in_tile)
            initial = jnp.zeros((row_tile, in_tile), dtype=acc_dtype)

            def out_body(out_index, partial):
                true_start = out_index * out_tile
                out_start = jnp.minimum(true_start, out_features - out_tile)
                g_tile = lax.dynamic_slice(folded, (row_start, out_start), (row_tile, out_tile))
                # The final clamped slice can overlap the preceding tile.  It
                # contributes only channels not already reduced.
                active = out_start + jnp.arange(out_tile) >= true_start
                g_tile = jnp.where(active[None, :], g_tile, jnp.zeros((), dtype=grad.dtype))
                q_tile = lax.dynamic_slice(weight, (out_start, in_start), (out_tile, in_tile))
                q_tile = lax.optimization_barrier(q_tile)
                s_tile = lax.dynamic_slice(scale, (out_start,), (out_tile,))
                dense_tile = q_tile.astype(grad.dtype) * s_tile.astype(grad.dtype)[:, None]
                if grad.dtype != acc_dtype:
                    dense_tile = preserve_rounding(dense_tile)
                product = lax.dot_general(
                    g_tile,
                    dense_tile,
                    (((1,), (0,)), ((), ())),
                    precision=lax.Precision.HIGHEST,
                    preferred_element_type=acc_dtype,
                )
                return partial + product

            partial = lax.fori_loop(0, (out_features + out_tile - 1) // out_tile, out_body, initial)
            # As in the reference, cast the entire dot result to the input
            # dtype before the Hadamard rotation.  Clamped final row/column
            # tiles overwrite identical results for their overlapping region.
            return lax.dynamic_update_slice(full_result, partial.astype(grad.dtype), (row_start, in_start))

        return lax.fori_loop(0, (in_features + in_tile - 1) // in_tile, in_body, full_result)

    result = lax.fori_loop(0, (rows + row_tile - 1) // row_tile, row_body, result)
    return _rotate(result, group).reshape(input_shape)


@partial(jax.custom_vjp, nondiff_argnums=(4, 5))
def _frozen_convrot(x, weight, scale, bias, group, large_tiles):
    return _convrot_forward(x, weight, scale, bias, group)


def _frozen_convrot_fwd(x, weight, scale, bias, group, large_tiles):
    return _convrot_forward(x, weight, scale, bias, group), (weight, scale)


def _frozen_convrot_bwd(group, large_tiles, residual, grad):
    weight, scale = residual
    grad_x = _tiled_convrot_dx(grad, weight, scale, group, large_tiles)
    return grad_x, None, None, None


_frozen_convrot.defvjp(_frozen_convrot_fwd, _frozen_convrot_bwd)


def _dense_forward(x, weight, bias):
    if math.prod(x.shape[:-1]) == 0:
        return jnp.zeros(x.shape[:-1] + (weight.shape[0],), dtype=x.dtype)
    accumulator_dtype = jnp.promote_types(x.dtype, jnp.float32)
    result = jnp.matmul(
        x, weight.astype(x.dtype).T, precision=lax.Precision.HIGHEST, preferred_element_type=accumulator_dtype,
    )
    if bias is not None:
        bias = bias.astype(x.dtype)
        if x.dtype != accumulator_dtype:
            # Keep autocast's narrowing before widening into the accumulator.
            bias = preserve_rounding(bias)
        result = result + bias.astype(accumulator_dtype)
    return result.astype(x.dtype)


@jax.custom_vjp
def _frozen_dense(x, weight, bias):
    return _dense_forward(x, weight, bias)


def _frozen_dense_fwd(x, weight, bias):
    return _dense_forward(x, weight, bias), weight


def _frozen_dense_bwd(weight, grad):
    if math.prod(grad.shape[:-1]) == 0:
        grad_x = jnp.zeros(grad.shape[:-1] + (weight.shape[1],), dtype=grad.dtype)
    else:
        grad_x = jnp.matmul(grad, weight.astype(grad.dtype), precision=lax.Precision.HIGHEST)
    return grad_x, None, None


_frozen_dense.defvjp(_frozen_dense_fwd, _frozen_dense_bwd)


def _adapter_update(x, adapter, out_features, projection=None):
    if not isinstance(adapter, (tuple, list)) or len(adapter) != 3:
        raise ValueError("an adapter must be a (down, up, scale) tuple")
    down, up, adapter_scale = adapter
    down = jnp.asarray(down)
    up = jnp.asarray(up)
    adapter_scale = jnp.asarray(adapter_scale)
    _check_float(down, "adapter down")
    _check_float(up, "adapter up")
    if down.ndim != 2 or up.ndim != 2:
        raise ValueError("adapter down and up must be rank-two matrices")
    rank, in_features = down.shape
    if rank <= 0 or in_features != x.shape[-1] or up.shape != (out_features, rank):
        raise ValueError("adapter shapes must be [rank, in] and [out, rank]")
    if adapter_scale.shape not in ((), (2,)) or not (
        adapter_scale.dtype in _FLOAT_DTYPES or jnp.issubdtype(adapter_scale.dtype, jnp.integer)
    ):
        raise TypeError("adapter scale must be a real scalar or a pair of real factors")

    # Keep this path outside the frozen custom VJP: gradients flow into both
    # adapter matrices, the scale (if trainable), and the original input.
    def project(rows, weight):
        if projection is not None and weight.dtype == jnp.bfloat16:
            return projection(rows.astype(weight.dtype), weight)
        return jnp.matmul(rows.astype(weight.dtype), weight.T, precision=lax.Precision.HIGHEST)

    hidden = project(x, down)
    if hidden.dtype == jnp.bfloat16:
        hidden = preserve_rounding(hidden)
    update = project(hidden, up)
    if update.dtype == jnp.bfloat16:
        update = preserve_rounding(update)
    factors = (adapter_scale,) if adapter_scale.ndim == 0 else (adapter_scale[0], adapter_scale[1])
    for factor in factors:
        if update.dtype == jnp.bfloat16:
            scaled = update.astype(jnp.float32) * factor.astype(jnp.float32)
            update = preserve_rounding(scaled.astype(jnp.bfloat16))
        else:
            update = update * factor.astype(update.dtype)
    return update


def linear(
    x, weights, name, adapters=None, groups=None, *,
    large_backward_tiles=False, adapter_input=None, bf16_projection=None, adapter_projection=None,
):
    """Apply a frozen reference-named linear, optionally with a trainable LoRA.

    ``weights`` is a flat mapping containing ``name + '.weight'`` in
    ``[out, in]`` order and optionally ``name + '.bias'``.  INT8 weights also
    require exactly one of ``.weight_scale`` or ``.scale_weight`` (a scalar
    or one value per output) and a static integer ``groups[name]``.  Floating
    weights use the input dtype for operands and at least FP32 accumulation.

    ``adapters[name]``, when present, is ``(down[rank, in], up[out, rank],
    scale)``. Scale is a scalar or a pair applied in order. Each LoRA matmul uses
    its matrix's dtype. The sum of the scaled
    update and the frozen result is returned in the input dtype.  The base weight,
    scale and bias are always frozen.  Close over or mark ``name`` and
    ``groups`` static when using ``jax.jit``.

    Pass the original activation as ``adapter_input`` when the base branch
    already received a narrowed autocast operand.
    """
    if not isinstance(name, str):
        raise TypeError("linear name must be a module-prefix string")
    x = jnp.asarray(x)
    _check_float(x, "linear input")
    if x.ndim < 1:
        raise ValueError("linear input must have a feature dimension")

    weight_key = name + ".weight"
    if weight_key not in weights:
        raise KeyError(f"missing linear weight {weight_key}")
    weight = jnp.asarray(weights[weight_key])
    if weight.ndim != 2:
        raise ValueError(f"{weight_key} must have shape [out, in]")
    out_features, in_features = weight.shape
    if out_features <= 0 or in_features <= 0 or x.shape[-1] != in_features:
        raise ValueError(f"{weight_key} shape {weight.shape} is incompatible with input shape {x.shape}")

    bias_key = name + ".bias"
    bias = None if bias_key not in weights else jnp.asarray(weights[bias_key])
    if bias is not None:
        _check_float(bias, bias_key)
        if bias.shape != (out_features,):
            raise ValueError(f"{bias_key} must have shape ({out_features},)")

    scale_keys = [key for key in (name + ".weight_scale", name + ".scale_weight") if key in weights]
    if len(scale_keys) > 1:
        raise ValueError(f"{name} has both ConvRot scale names")
    if weight.dtype == jnp.int8:
        if not scale_keys:
            raise ValueError(f"INT8 linear {name} is missing its weight scale")
        if groups is None or name not in groups:
            raise ValueError(f"INT8 linear {name} is missing its static group size")
        group = _check_group(groups[name], in_features)
        scale = jnp.asarray(weights[scale_keys[0]])
        _check_float(scale, scale_keys[0])
        if scale.size not in (1, out_features):
            raise ValueError(f"{scale_keys[0]} must be scalar or contain {out_features} values")
        scale = scale.astype(jnp.float32).reshape((-1,))
        if scale.size == 1:
            scale = jnp.broadcast_to(scale, (out_features,))
        result = _frozen_convrot(x, weight, scale, bias, group, large_backward_tiles)
    else:
        _check_float(weight, weight_key)
        if scale_keys:
            raise TypeError(f"ConvRot scale on non-INT8 linear {name}")
        if bf16_projection is not None and x.dtype == weight.dtype == jnp.bfloat16:
            weight = jax.lax.stop_gradient(weight)
            if bias is None:
                result = bf16_projection(x, weight)
            else:
                result = bf16_projection(x, weight, jax.lax.stop_gradient(bias.astype(jnp.bfloat16)))
        else:
            result = _frozen_dense(x, weight, bias)

    if adapters is not None and name in adapters:
        # Autocast narrows each branch independently. Both input cotangents
        # must reach the original activation dtype before they accumulate.
        source = x if adapter_input is None else adapter_input
        result = (result + _adapter_update(source, adapters[name], out_features, adapter_projection)).astype(x.dtype)
    return result


__all__ = ("linear", "rotate_activation")

"""Lazy, bounded-memory conversion of mmap-backed dense ConvRot weights.

Only the compact INT8 weight and FP32 row scales are retained on the host.
The source is sliced before every device transfer; neither a full rotated
weight nor a full FP32 copy is constructed.  Inputs are assumed finite.
"""

from __future__ import annotations

import operator
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..ops import rotate_activation


# The broadcast denominator and all rotation intermediates are bounded by
# this many rows.  Width is necessarily the input feature size.
_ROW_TILE = 128
_SOURCE_DTYPES = frozenset(
    (np.dtype(np.float16), np.dtype(np.float32), np.dtype(jnp.bfloat16))
)


def _resolve_device(request):
    """Resolve a local device without initializing JAX during checkpoint indexing."""
    if isinstance(request, jax.Device):
        # Checking the requested backend, rather than the default backend, also
        # allows an explicit CPU device when the default backend is a GPU.
        try:
            local = jax.local_devices(backend=request.platform)
        except (RuntimeError, ValueError) as error:
            raise ValueError(f"cannot use quantization device {request!r}") from error
        if request not in local:
            raise ValueError(f"quantization device {request!r} is not local")
        return request

    if isinstance(request, (bool, np.bool_)):
        raise TypeError("quantization device must not be a boolean")

    if isinstance(request, str):
        backend, separator, ordinal = request.partition(":")
        if not backend or (separator and not ordinal.isdecimal()):
            raise ValueError(f"invalid quantization device {request!r}")
        index = int(ordinal) if separator else 0
        try:
            local = jax.local_devices(backend=backend)
        except (RuntimeError, ValueError) as error:
            raise ValueError(f"quantization backend {backend!r} is unavailable") from error
    else:
        if request is None:
            index = 0
        else:
            try:
                index = operator.index(request)
            except TypeError as error:
                raise TypeError(
                    "quantization device must be a local JAX device, ordinal, "
                    "backend string, or None"
                ) from error
        local = jax.local_devices()

    if index < 0 or index >= len(local):
        raise ValueError(f"quantization device {request!r} is not a local device")
    return local[index]


def _validate_source_and_group(source, group_size):
    if not isinstance(source, np.ndarray):
        raise TypeError("online ConvRot source must be a NumPy array or mmap view")
    if source.ndim != 2 or source.shape[0] <= 0 or source.shape[1] <= 0:
        raise ValueError("online ConvRot source must be a nonempty rank-2 weight")
    if source.dtype not in _SOURCE_DTYPES:
        raise TypeError(f"online ConvRot source must be BF16, F16, or F32, got {source.dtype}")
    if isinstance(group_size, (bool, np.bool_)):
        raise TypeError("ConvRot group size must be a static integer")
    try:
        group = operator.index(group_size)
    except TypeError as error:
        raise TypeError("ConvRot group size must be a static integer") from error
    rest = group
    while rest > 1 and rest % 4 == 0:
        rest //= 4
    if group < 4 or rest != 1:
        raise ValueError(f"ConvRot group size must be a power of four >= 4, got {group}")
    if source.shape[1] % group:
        raise ValueError(f"ConvRot group size {group} does not divide {source.shape[1]} input features")
    return group


def _quantize_rotated_rows(rotated):
    """Reference row quantization for an already rotated, bounded tile.

    The saved scale is FP32 ``max_abs / 127`` with a ``1e-30`` floor.  The
    reference performs the division in the rotated source dtype, so the saved
    scale is cast to that dtype for the denominator, and a cast-to-zero
    denominator is replaced by the dtype's smallest normal value.  The
    quotient is narrowed to the source dtype before round-to-nearest-even and
    is clipped to the full INT8 range.  Barriers on both denominators and the
    quotient prevent XLA's approximate-reciprocal rewrite or reassociation
    from changing scales or bins.
    """
    source_dtype = rotated.dtype
    value = rotated.astype(jnp.float32)
    maximum = jnp.max(jnp.abs(value), axis=-1, keepdims=True)
    denominator_127 = lax.optimization_barrier(jnp.full_like(maximum, 127))
    scale = jnp.maximum(lax.div(maximum, denominator_127), jnp.float32(1e-30))
    source_scale = scale.astype(source_dtype)
    tiny = jnp.asarray(jnp.finfo(source_dtype).tiny, dtype=source_dtype)
    source_scale = jnp.where(source_scale == 0, tiny, source_scale)
    denominator = lax.optimization_barrier(jnp.broadcast_to(source_scale, value.shape))
    quotient = lax.optimization_barrier(
        lax.div(rotated, denominator).astype(source_dtype)
    )
    # Widening an already narrowed quotient is exact, and permits rint to be
    # implemented in FP32 while retaining the reference's source-dtype bins.
    rounded = jnp.rint(quotient.astype(jnp.float32))
    weight = jnp.clip(rounded, -128, 127).astype(jnp.int8)
    return weight, scale


@partial(jax.jit, static_argnums=(1,))
def _quantize_tile(tile, group_size):
    # rotate_activation preserves the source floating dtype, including BF16.
    return _quantize_rotated_rows(rotate_activation(tile, group_size))


def quantize_mmap_weight(source, group_size, device):
    """Return frozen host ``(INT8[out,in], FP32[out,1])`` arrays.

    ``source`` is the read-only NumPy view supplied by ``Checkpoint``; only a
    row slice is put on the selected local JAX device at a time.  The committed
    input tile places the JIT on that device, including when it is not JAX's
    default device.  Device work is completed before advancing to the next tile.
    """
    group = _validate_source_and_group(source, group_size)
    selected = _resolve_device(device)
    rows, width = source.shape
    weight = np.empty((rows, width), dtype=np.int8)
    scale = np.empty((rows, 1), dtype=np.float32)

    for start in range(0, rows, _ROW_TILE):
        stop = min(start + _ROW_TILE, rows)
        tile = jax.device_put(source[start:stop], selected)
        quantized_tile, scale_tile = _quantize_tile(tile, group)
        host_weight, host_scale = jax.device_get((quantized_tile, scale_tile))
        weight[start:stop] = host_weight
        scale[start:stop] = host_scale

    weight.setflags(write=False)
    scale.setflags(write=False)
    return weight, scale

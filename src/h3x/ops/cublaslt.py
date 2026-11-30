"""Optional FP32 CUDA projection with the bias applied in cuBLASLt."""

from ctypes import CDLL
from pathlib import Path
from threading import Lock

import jax
import jax.numpy as jnp


_TARGET = "h3x_cublaslt_projection_f32"
_BF16_TARGET = "h3x_cublaslt_projection_bf16"
_SILU_TARGET = "h3x_time_silu_f32"
_WORKSPACE_BYTES = 1 << 20
_registration_lock = Lock()
_registered_library: tuple[Path, CDLL] | None = None


def register_projection(library: Path) -> bool:
    """Register the FP32 target and return whether the library also supports BF16."""
    global _registered_library
    if not hasattr(jax, "ffi"):
        raise RuntimeError("cuBLASLt projection requires JAX with the jax.ffi API")
    path = library.resolve(strict=True)
    with _registration_lock:
        if _registered_library is not None:
            if _registered_library[0] != path:
                raise ValueError("a different cuBLASLt projection library is already registered")
            return hasattr(_registered_library[1], "H3XProjectBF16")
        handle = CDLL(str(path))
        jax.ffi.register_ffi_target(_TARGET, jax.ffi.pycapsule(handle.H3XProjectF32), platform="CUDA")
        bf16_handler = getattr(handle, "H3XProjectBF16", None)
        if bf16_handler is not None:
            jax.ffi.register_ffi_target(_BF16_TARGET, jax.ffi.pycapsule(bf16_handler), platform="CUDA")
        silu_handler = getattr(handle, "H3XTimeSilu", None)
        if silu_handler is not None:
            jax.ffi.register_ffi_target(_SILU_TARGET, jax.ffi.pycapsule(silu_handler), platform="CUDA")
        # The registered handler is a native function pointer. Keep its library alive.
        _registered_library = path, handle
        return bf16_handler is not None


def has_time_silu() -> bool:
    return _registered_library is not None and hasattr(_registered_library[1], "H3XTimeSilu")


def time_silu(x):
    return jax.ffi.ffi_call(_SILU_TARGET, jax.ShapeDtypeStruct(x.shape, jnp.float32))(x)


def project(x, weight, bias):
    shape = (*x.shape[:-1], weight.shape[0])
    rows = x.reshape(-1, x.shape[-1]).astype(jnp.float32)
    result = jax.ShapeDtypeStruct((rows.shape[0], weight.shape[0]), jnp.float32)
    workspace = jax.ShapeDtypeStruct((_WORKSPACE_BYTES,), jnp.uint8)
    value, _ = jax.ffi.ffi_call(_TARGET, (result, workspace))(
        rows, weight.astype(jnp.float32), bias.astype(jnp.float32),
    )
    return value.reshape(shape)


def project_bf16(x, weight, bias=None):
    rows = x.reshape(-1, x.shape[-1])
    result = jax.ShapeDtypeStruct((rows.shape[0], weight.shape[0]), jnp.bfloat16)
    workspace_bytes = _WORKSPACE_BYTES if bias is not None else 32 << 20
    workspace = jax.ShapeDtypeStruct((workspace_bytes,), jnp.uint8)
    bias = jnp.empty((0,), dtype=jnp.bfloat16) if bias is None else bias
    value, _ = jax.ffi.ffi_call(_BF16_TARGET, (result, workspace))(
        rows, weight, bias,
    )
    return value.reshape(*x.shape[:-1], weight.shape[0])

"""Optional CUDA FFI for unmasked BF16 attention with 128-wide heads."""

from ctypes import CDLL
from pathlib import Path
from threading import Lock

import jax
import jax.numpy as jnp


_TARGET = "h3x_flash_attention_128"
_lock = Lock()
_library: tuple[Path, CDLL] | None = None


def register(library: Path) -> None:
    global _library
    if not hasattr(jax, "ffi"):
        raise RuntimeError("the FlashAttention library requires JAX with jax.ffi")
    path = library.resolve(strict=True)
    with _lock:
        if _library is not None:
            if path != _library[0]:
                raise ValueError("a different FlashAttention library is already registered")
            return
        handle = CDLL(str(path))
        jax.ffi.register_ffi_target(_TARGET, jax.ffi.pycapsule(handle.H3XFlash128), platform="CUDA")
        _library = path, handle


def attention(q, k, v):
    batch, sequence, heads, _ = q.shape
    result = jax.ShapeDtypeStruct(q.shape, jnp.bfloat16)
    logsumexp = jax.ShapeDtypeStruct((batch, heads, sequence), jnp.float32)
    return jax.ffi.ffi_call(_TARGET, (result, logsumexp))(q, k, v)[0]

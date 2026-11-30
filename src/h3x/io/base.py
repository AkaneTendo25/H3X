"""Lazy safetensors index for the released FL2VA H3 base checkpoint.

The released reference checkpoint stores the model under its native, undecorated
module paths (``blocks.0.attn.qkv_proj`` etc.).  This module only removes
transport wrappers (a leading ``model.``/``transformer.`` prefix), removes the
reference quantization marker tensors, and keeps ConvRot group sizes in a separate
static dictionary.  Scale tensors stay under their on-disk key (either
``.weight_scale`` or ``.scale_weight``) and are returned as FP32. They may
contain one value per output row or one baked scalar value, in any shape.

Indexing reads headers and, for native INT8, the small reference markers only.
Dense tensors are read-only mmap views.  Opt-in online ConvRot indexes the
*effective* INT8 weights/scales without reading them; the first block read
quantizes each eligible weight in bounded device tiles and caches only its
read-only INT8 weight and FP32 scale in host memory.  It never writes the
source or constructs a second dense checkpoint.
"""

from __future__ import annotations

import json
import mmap
import operator
import os
import re
import struct
import threading
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:  # JAX and safetensors both use ml_dtypes for BF16/FP8.
    import ml_dtypes as _ml_dtypes
except ImportError:  # pragma: no cover - BF16 falls back to exact FP32 values.
    _ml_dtypes = None


__all__ = ["Checkpoint", "CheckpointError"]


class CheckpointError(ValueError):
    """Raised when a checkpoint is not a supported FL2VA base layout."""


_QUANTIZATION_MARKER_SUFFIX = ".weight_quant"
_GROUPSIZE_SUFFIX = ".int8_convrot_groupsize"
_WEIGHT_SCALE_SUFFIX = ".weight_scale"
_SCALE_WEIGHT_SUFFIX = ".scale_weight"
_SCALE_SUFFIXES = (_WEIGHT_SCALE_SUFFIX, _SCALE_WEIGHT_SUFFIX)

# Longest first: model.diffusion_model. must win over model.
_KNOWN_KEY_PREFIXES = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
)

_ALLOWED_ROOTS = frozenset(
    {
        "adaln_t_table",
        "audio_patch_proj",
        "blocks",
        "condition_proj",
        "final_layer",
        "rope",
        "time_embedder",
        "token_refiner",
        "video_patch_proj",
    }
)

_BLOCK_KEY = re.compile(r"^blocks\.(\d+)\.")


_SIMPLE_DTYPES: dict[str, np.dtype] = {
    "BOOL": np.dtype("|b1"),
    "U8": np.dtype("<u1"),
    "I8": np.dtype("<i1"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "F16": np.dtype("<f2"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
}

_FLOAT8_NAMES = {
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
    "F8_E4M3FNUZ": "float8_e4m3fnuz",
    "F8_E5M2FNUZ": "float8_e5m2fnuz",
}

_FLOAT8_CODES = frozenset(_FLOAT8_NAMES)


@lru_cache(maxsize=None)
def _dtype_for_code(code: str) -> np.dtype | None:
    simple = _SIMPLE_DTYPES.get(code)
    if simple is not None:
        return simple
    if code == "BF16":
        if _ml_dtypes is None or not hasattr(_ml_dtypes, "bfloat16"):
            return None
        return np.dtype(_ml_dtypes.bfloat16)
    name = _FLOAT8_NAMES.get(code)
    if name is not None and _ml_dtypes is not None and hasattr(_ml_dtypes, name):
        return np.dtype(getattr(_ml_dtypes, name))
    return None


def _itemsize_for_code(code: str) -> int:
    simple = _SIMPLE_DTYPES.get(code)
    if simple is not None:
        return simple.itemsize
    if code == "BF16":
        return 2
    if code in _FLOAT8_CODES:
        return 1
    raise CheckpointError(f"unsupported safetensors dtype code {code!r}")


def _numel(shape: tuple[int, ...]) -> int:
    total = 1
    for dimension in shape:
        total *= dimension
    return total


def _canonicalize_key(key: str) -> str:
    for prefix in _KNOWN_KEY_PREFIXES:
        if key.startswith(prefix):
            key = key[len(prefix) :]
            break
    base, sep, field = key.rpartition(".")
    return base + _QUANTIZATION_MARKER_SUFFIX if sep and field.endswith("_quant") else key


def _scale_base(key: str) -> str | None:
    for suffix in _SCALE_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return None


def _is_scale_key(key: str) -> bool:
    return _scale_base(key) is not None


def _is_block_key(key: str) -> bool:
    return _BLOCK_KEY.match(key) is not None


def _is_final_key(key: str) -> bool:
    return key == "final_layer" or key.startswith("final_layer.")


def _is_power_of_four(value: int) -> bool:
    if value < 4:
        return False
    while value % 4 == 0:
        value //= 4
    return value == 1


def _parse_metadata(value: Any, path: Path) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise CheckpointError(f"{path}: safetensors metadata is not an object")
    return {str(key): str(item) for key, item in value.items()}


class _Shard:
    """One memory-mapped safetensors file; tensors are decoded on demand."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._file = self.path.open("rb")
        try:
            self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            self._file.close()
            raise
        self._entries, self.metadata, self._data_start = self._parse_header()
        self._validate_entries()

    def _parse_header(self) -> tuple[dict[str, dict[str, Any]], dict[str, str], int]:
        if len(self._mmap) < 8:
            raise CheckpointError(f"{self.path}: truncated safetensors header")
        header_length = struct.unpack("<Q", self._mmap[:8])[0]
        if header_length > 100 * 1024 * 1024:
            raise CheckpointError(f"{self.path}: unreasonably large safetensors header")
        header_end = 8 + header_length
        if header_end > len(self._mmap):
            raise CheckpointError(f"{self.path}: truncated safetensors header")
        try:
            document = json.loads(self._mmap[8:header_end])
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise CheckpointError(f"{self.path}: invalid safetensors header") from error
        if not isinstance(document, dict):
            raise CheckpointError(f"{self.path}: safetensors header is not an object")

        metadata = _parse_metadata(document.get("__metadata__"), self.path)
        entries = {key: value for key, value in document.items() if key != "__metadata__"}
        for key, value in entries.items():
            if not isinstance(value, dict):
                raise CheckpointError(f"{self.path}: invalid tensor entry {key!r}")
        return entries, metadata, header_end

    def _validate_entries(self) -> None:
        data_length = len(self._mmap) - self._data_start
        for key, entry in self._entries.items():
            code = entry.get("dtype")
            shape = entry.get("shape")
            offsets = entry.get("data_offsets")
            if not isinstance(code, str):
                raise CheckpointError(f"{self.path}: {key!r} has no dtype")
            if not isinstance(shape, list):
                raise CheckpointError(f"{self.path}: {key!r} has no shape")
            dimensions: list[int] = []
            for dimension in shape:
                if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 0:
                    raise CheckpointError(f"{self.path}: {key!r} has an invalid shape {shape!r}")
                dimensions.append(dimension)
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise CheckpointError(f"{self.path}: {key!r} has invalid data_offsets")
            start, end = offsets
            if (
                isinstance(start, bool)
                or isinstance(end, bool)
                or not isinstance(start, int)
                or not isinstance(end, int)
                or start < 0
                or end < start
                or end > data_length
            ):
                raise CheckpointError(f"{self.path}: {key!r} has out-of-range data_offsets")
            itemsize = _itemsize_for_code(code)
            expected = _numel(tuple(dimensions)) * itemsize
            if end - start != expected:
                raise CheckpointError(
                    f"{self.path}: {key!r} payload is {end - start} bytes, "
                    f"expected {expected} for {dimensions} {code}"
                )

    def read(self, raw_key: str, *, force_float32: bool = False) -> np.ndarray:
        entry = self._entries[raw_key]
        code = entry["dtype"]
        shape = tuple(int(value) for value in entry["shape"])
        start, _ = entry["data_offsets"]
        offset = self._data_start + start
        count = _numel(shape)

        if count == 0:
            dtype = _dtype_for_code(code)
            array = np.empty(shape, dtype=dtype if dtype is not None else np.float32)
        elif code == "BF16":
            bits = np.frombuffer(self._mmap, dtype=np.dtype("<u2"), count=count, offset=offset)
            dtype = _dtype_for_code(code)
            if dtype is None:
                # Exact BF16 values survive the widening; only the dtype changes.
                array = (bits.astype(np.uint32) << 16).view(np.float32).reshape(shape)
            else:
                array = bits.view(dtype).reshape(shape)
        elif code in _FLOAT8_CODES:
            dtype = _dtype_for_code(code)
            if dtype is None:
                raise CheckpointError(
                    f"{self.path}: dtype {code!r} for {raw_key!r} needs ml_dtypes support"
                )
            raw = np.frombuffer(self._mmap, dtype=np.dtype("<u1"), count=count, offset=offset)
            array = raw.view(dtype).reshape(shape)
        else:
            dtype = _dtype_for_code(code)
            if dtype is None:
                raise CheckpointError(
                    f"{self.path}: unsupported dtype {code!r} for {raw_key!r}"
                )
            try:
                array = np.frombuffer(
                    self._mmap, dtype=dtype, count=count, offset=offset
                ).reshape(shape)
            except (TypeError, ValueError) as error:
                raise CheckpointError(
                    f"{self.path}: cannot decode {raw_key!r} as {code}"
                ) from error

        if force_float32:
            array = np.asarray(array, dtype=np.float32)
        # Even the empty/BF16-widening fallback must be a frozen input.
        array.setflags(write=False)
        return array

    def release_source_pages(self, raw_key: str) -> None:
        """Let the OS reclaim a converted tensor's clean source pages."""
        if not hasattr(mmap, "MADV_DONTNEED"):
            return
        start, end = self._entries[raw_key]["data_offsets"]
        page = mmap.PAGESIZE
        # Keep boundary pages that can contain neighboring tensor data.
        start = ((self._data_start + start + page - 1) // page) * page
        end = ((self._data_start + end) // page) * page
        if start >= end:
            return
        with suppress(OSError):
            self._mmap.madvise(mmap.MADV_DONTNEED, start, end - start)
        if hasattr(os, "POSIX_FADV_DONTNEED"):
            with suppress(OSError):
                os.posix_fadvise(self._file.fileno(), start, end - start, os.POSIX_FADV_DONTNEED)


def _resolve_shards(source: Path) -> tuple[list[Path], Path | None]:
    source = Path(source)
    if source.is_file():
        if source.suffix == ".safetensors":
            return [source.resolve()], None
        if source.name.endswith(".safetensors.index.json"):
            index_path = source.resolve()
        else:
            raise CheckpointError(
                f"{source}: expected a .safetensors file or .safetensors.index.json"
            )
    elif source.is_dir():
        indexes = sorted(source.glob("*.safetensors.index.json"))
        if len(indexes) > 1:
            raise CheckpointError(
                f"{source}: multiple safetensors indexes found; pass one explicitly"
            )
        if indexes:
            index_path = indexes[0].resolve()
        else:
            shards = sorted(path.resolve() for path in source.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"{source}: no safetensors weights found")
            return shards, None
    else:
        raise FileNotFoundError(source)

    try:
        document = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = document["weight_map"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise CheckpointError(f"{index_path}: invalid safetensors index") from error
    if not isinstance(weight_map, dict):
        raise CheckpointError(f"{index_path}: weight_map is not an object")

    root = index_path.parent.resolve()
    shards: list[Path] = []
    for name in sorted(set(weight_map.values())):
        if not isinstance(name, str) or not name:
            raise CheckpointError(f"{index_path}: invalid shard name {name!r}")
        shard = (index_path.parent / name).resolve()
        if not shard.is_relative_to(root):
            raise CheckpointError(f"{index_path}: shard {name!r} escapes the checkpoint root")
        if not shard.is_file():
            raise FileNotFoundError(shard)
        shards.append(shard)
    if not shards:
        raise CheckpointError(f"{index_path}: index contains no shards")
    return shards, index_path


class Checkpoint:
    """Lazy, read-only index over FL2VA base safetensors.

    Parameters
    ----------
    path:
        A ``.safetensors`` file, a ``.safetensors.index.json`` file, or a
        directory containing one of them.
    online_convrot:
        Opt into rowwise ConvRot INT8 from a dense checkpoint.
        Only rank-2 ``blocks.<n>.*.weight`` tensors outside ``norm`` with input
        width divisible by ``group_size`` are converted.  Token-refiner,
        non-block and ineligible tensors are unchanged.  An already quantized
        checkpoint is rejected, rather than being quantized again.
    quantization_device:
        A local JAX device, local ordinal, or backend string (e.g. ``"cpu:0"``
        or ``"gpu:0"``). ``None`` selects JAX's first local default device.
        The device is resolved only when the first eligible payload is read.
    group_size:
        Static power of four >= 4, default 256.  The device and group size are
        ignored when ``online_convrot`` is false.

    Construction and the metadata/shape/group/size properties do not quantize
    or read dense payloads.  With online mode the first :meth:`block` read
    quantizes each requested eligible weight, one bounded row tile at a time,
    and retains only its host INT8 array and FP32 ``.scale_weight``.  Later
    reads reuse the same frozen arrays.  ``tensor_nbytes`` describes the
    effective tensors returned to the model, not the disk image or currently
    populated cache; see ``on_disk_tensor_nbytes`` and
    ``online_cached_nbytes`` for those separate inventories.

    All returned arrays are frozen inputs and must not be modified; normal
    writes to mmap views and online cache entries fail.  Source files must not
    be modified or truncated while this checkpoint is alive.  For finite
    inputs, the conversion is deterministic for a fixed device and software
    stack; floating-point rotation reductions can vary across devices/compiler
    versions.  No output checkpoint is written.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        online_convrot: bool = False,
        quantization_device: Any = None,
        group_size: int = 256,
    ) -> None:
        if not isinstance(online_convrot, bool):
            raise TypeError("online_convrot must be a bool")
        if online_convrot:
            if isinstance(group_size, bool):
                raise TypeError("ConvRot group_size must be a static integer")
            try:
                group_size = operator.index(group_size)
            except TypeError as error:
                raise TypeError("ConvRot group_size must be a static integer") from error
            if not _is_power_of_four(group_size):
                raise ValueError(f"ConvRot group_size must be a power of four >= 4, got {group_size}")

        self.path = Path(path)
        self._online_convrot = online_convrot
        self._online_group_size = int(group_size) if online_convrot else None
        self._quantization_device = quantization_device
        # The lock both prevents duplicate conversion and keeps concurrent block
        # readers from creating multiple device working sets at the same time.
        self._online_lock = threading.Lock()
        self._online_weight_to_scale: dict[str, str] = {}
        self._online_scale_to_weight: dict[str, str] = {}
        self._online_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        shard_paths, self.index_path = _resolve_shards(self.path)

        self._shards: dict[Path, _Shard] = {}
        # canonical name -> (owning shard, on-disk name)
        self._entries: dict[str, tuple[_Shard, str]] = {}
        self._metadata: dict[str, str] = {}

        try:
            for shard_path in shard_paths:
                shard = _Shard(shard_path)
                self._shards[shard_path] = shard
                for raw_key in shard._entries:
                    name = _canonicalize_key(raw_key)
                    previous = self._entries.get(name)
                    if previous is not None:
                        raise CheckpointError(
                            f"{self.path}: duplicate tensor {name!r} "
                            f"({previous[0].path.name}:{previous[1]!r} and "
                            f"{shard.path.name}:{raw_key!r})"
                        )
                    self._entries[name] = (shard, raw_key)
                for key, value in shard.metadata.items():
                    if key in self._metadata and self._metadata[key] != value:
                        raise CheckpointError(
                            f"{self.path}: conflicting safetensors metadata {key!r}"
                        )
                    self._metadata[key] = value

            self._validate_namespace()
            self._source_shapes = self._collect_shapes()
            self._shapes = dict(self._source_shapes)
            if online_convrot:
                self._reject_online_prequantized()
                self._groups = self._index_online_convrot()
            else:
                # Preserve the existing native INT8 marker/scale path.
                self._groups = self._index_quantization()
            self._block_indices = self._collect_block_indices()
        except Exception:
            for shard in self._shards.values():
                shard._file.close()
            raise

    # ------------------------------------------------------------------ index

    def _raw_entry(self, name: str) -> dict[str, Any]:
        shard, raw_key = self._entries[name]
        return shard._entries[raw_key]

    def _validate_namespace(self) -> None:
        for name in self._entries:
            root = name.split(".", 1)[0]
            if root not in _ALLOWED_ROOTS:
                raise CheckpointError(
                    f"{self.path}: tensor {name!r} is outside the FL2VA H3 namespace"
                )
            if root == "blocks" and not _is_block_key(name):
                raise CheckpointError(
                    f"{self.path}: tensor {name!r} does not name a main block"
                )

    def _collect_shapes(self) -> dict[str, tuple[int, ...]]:
        shapes: dict[str, tuple[int, ...]] = {}
        for name in sorted(self._entries):
            if name.endswith(_QUANTIZATION_MARKER_SUFFIX) or name.endswith(_GROUPSIZE_SUFFIX):
                continue
            raw = self._raw_entry(name)
            shapes[name] = tuple(int(value) for value in raw["shape"])
        return shapes

    def _reject_online_prequantized(self) -> None:
        # Check headers, not marker payloads, so even a malformed or partially
        # quantized checkpoint cannot silently be converted a second time.
        for name in sorted(self._entries):
            code = self._raw_entry(name)["dtype"]
            if (
                name.endswith((_QUANTIZATION_MARKER_SUFFIX, _GROUPSIZE_SUFFIX))
                or _is_scale_key(name)
                or (name.endswith(".weight") and (code in _FLOAT8_CODES or code in {"I8", "U8", "BOOL"}))
            ):
                raise CheckpointError(
                    f"{self.path}: online ConvRot does not accept an already "
                    f"prequantized checkpoint (found {name!r}, dtype {code})"
                )

    def _index_online_convrot(self) -> dict[str, int]:
        group = self._online_group_size
        assert group is not None
        groups: dict[str, int] = {}
        for name, shape in self._source_shapes.items():
            if not _is_block_key(name) or not name.endswith(".weight") or "norm" in name:
                continue
            # A width of zero is not a usable Linear even though 0 % group == 0.
            if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0 or shape[1] % group:
                continue
            code = self._raw_entry(name)["dtype"]
            if code not in {"BF16", "F16", "F32"}:
                raise CheckpointError(
                    f"{self.path}: online ConvRot weight {name!r} must be "
                    f"BF16, F16, or F32, got {code}"
                )
            if code == "BF16" and _dtype_for_code(code) is None:
                # _Shard.read's optional fallback widens a whole BF16 tensor;
                # online conversion must never do that for a large checkpoint.
                raise CheckpointError("online BF16 ConvRot requires ml_dtypes.bfloat16")
            base = name[: -len(".weight")]
            scale_name = base + _SCALE_WEIGHT_SUFFIX
            self._online_weight_to_scale[name] = scale_name
            self._online_scale_to_weight[scale_name] = name
            self._shapes[scale_name] = (shape[0], 1)
            groups[base] = group
        return groups

    def _read_marker(self, name: str) -> dict[str, Any]:
        shard, raw_key = self._entries[name]
        entry = shard._entries[raw_key]
        if entry["dtype"] != "U8":
            raise CheckpointError(f"{self.path}: marker {name!r} is not a U8 tensor")
        shape = tuple(entry["shape"])
        if len(shape) != 1 or shape[0] == 0:
            raise CheckpointError(
                f"{self.path}: marker {name!r} must be a non-empty U8 vector"
            )
        payload = shard.read(raw_key).tobytes()
        try:
            value = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise CheckpointError(f"{self.path}: invalid marker {name!r}") from error
        if not isinstance(value, dict):
            raise CheckpointError(
                f"{self.path}: marker {name!r} must contain a JSON object"
            )
        return value

    def _index_quantization(self) -> dict[str, int]:
        names = set(self._entries)
        marker_bases = {
            name[: -len(_QUANTIZATION_MARKER_SUFFIX)]
            for name in names
            if name.endswith(_QUANTIZATION_MARKER_SUFFIX)
        }

        scale_keys: dict[str, str] = {}
        for name in names:
            base = _scale_base(name)
            if base is None:
                continue
            previous = scale_keys.get(base)
            if previous is not None and previous != name:
                raise CheckpointError(
                    f"{self.path}: {base!r} has both {previous!r} and {name!r}"
                )
            scale_keys[base] = name

        int8_weight_bases = {
            name[: -len(".weight")]
            for name in names
            if name.endswith(".weight")
            and self._raw_entry(name)["dtype"] == "I8"
        }

        if not marker_bases and not scale_keys and not int8_weight_bases:
            return {}

        if (
            not marker_bases
            or set(scale_keys) != marker_bases
            or int8_weight_bases != marker_bases
        ):
            raise CheckpointError(
                "INT8 ConvRot checkpoint has inconsistent marker, scale, and "
                f"quantized-weight sets: markers={len(marker_bases)}, "
                f"scales={len(scale_keys)}, int8_weights={len(int8_weight_bases)}"
            )

        groups: dict[str, int] = {}
        for base in sorted(marker_bases):
            marker_name = f"{base}{_QUANTIZATION_MARKER_SUFFIX}"
            config = self._read_marker(marker_name)
            if config.get("format") != "int8_tensorwise":
                raise CheckpointError(
                    f"{self.path}: {marker_name!r} is not an int8_tensorwise marker"
                )
            if config.get("convrot") is not True:
                raise CheckpointError(
                    f"{self.path}: {marker_name!r} is not a ConvRot marker"
                )
            raw_group_size = config.get("convrot_groupsize")
            try:
                if isinstance(raw_group_size, bool):
                    raise TypeError
                group_size = int(raw_group_size)
            except (TypeError, ValueError) as error:
                raise CheckpointError(
                    f"{self.path}: {marker_name!r} has invalid ConvRot group size "
                    f"{raw_group_size!r}"
                ) from error
            if not _is_power_of_four(group_size):
                raise CheckpointError(
                    f"{self.path}: {marker_name!r} has invalid ConvRot group size "
                    f"{raw_group_size!r}"
                )

            weight_name = f"{base}.weight"
            scale_name = scale_keys[base]
            if weight_name not in self._entries:
                raise CheckpointError(
                    f"{self.path}: {marker_name!r} has no matching {weight_name!r}"
                )
            weight_entry = self._raw_entry(weight_name)
            scale_entry = self._raw_entry(scale_name)
            if weight_entry["dtype"] != "I8":
                raise CheckpointError(
                    f"{self.path}: {weight_name!r} is not INT8"
                )
            if scale_entry["dtype"] != "F32":
                raise CheckpointError(
                    f"{self.path}: {scale_name!r} must be F32, got "
                    f"{scale_entry['dtype']!r}"
                )

            weight_shape = tuple(int(value) for value in weight_entry["shape"])
            scale_shape = tuple(int(value) for value in scale_entry["shape"])
            if len(weight_shape) != 2:
                raise CheckpointError(
                    f"{self.path}: {weight_name!r} must be a rank-2 Linear weight"
                )
            out_features, in_features = weight_shape
            if _numel(scale_shape) not in (1, out_features):
                raise CheckpointError(
                    f"{self.path}: {scale_name!r} has shape {scale_shape}; "
                    f"expected a scalar or {out_features} scale values"
                )
            if in_features % group_size:
                raise CheckpointError(
                    f"{self.path}: group size {group_size} does not divide "
                    f"{weight_name!r} input width {in_features}"
                )

            bias_name = f"{base}.bias"
            if bias_name in self._entries:
                bias_shape = tuple(
                    int(value) for value in self._raw_entry(bias_name)["shape"]
                )
                if bias_shape != (out_features,):
                    raise CheckpointError(
                        f"{self.path}: {bias_name!r} has shape {bias_shape}, "
                        f"expected {(out_features,)}"
                    )
            groups[base] = group_size
        return groups

    def _collect_block_indices(self) -> tuple[int, ...]:
        indices: set[int] = set()
        for name in self._shapes:
            match = _BLOCK_KEY.match(name)
            if match is not None:
                indices.add(int(match.group(1)))
        return tuple(sorted(indices))

    # --------------------------------------------------------------- public

    @property
    def online_convrot(self) -> bool:
        """Whether the effective inventory uses online ConvRot conversion."""
        return self._online_convrot

    @property
    def metadata(self) -> dict[str, str]:
        """Merged metadata plus the effective online conversion, if enabled.

        The added ``h3x.online_convrot*`` strings are in-memory only; they
        never alter safetensors metadata.  Source strings remain available via
        :attr:`on_disk_metadata`.
        """
        metadata = dict(self._metadata)
        if self._online_convrot:
            metadata.update({
                "h3x.online_convrot": "true",
                "h3x.online_convrot_group_size": str(self._online_group_size),
                "h3x.online_convrot_algorithm": "rowwise-v1",
            })
        return metadata

    @property
    def on_disk_metadata(self) -> dict[str, str]:
        """Unmodified safetensors ``__metadata__`` merged across shards."""
        return dict(self._metadata)

    @property
    def shapes(self) -> dict[str, tuple[int, ...]]:
        """Effective model tensor shapes, including online scales, not markers."""
        return dict(self._shapes)

    @property
    def on_disk_tensor_nbytes(self) -> dict[str, int]:
        """Original payload sizes from headers, excluding markers/group sizes."""
        sizes: dict[str, int] = {}
        for name in self._source_shapes:
            start, end = self._raw_entry(name)["data_offsets"]
            sizes[name] = end - start
        return sizes

    @property
    def tensor_nbytes(self) -> dict[str, int]:
        """Effective bytes per model tensor, without materializing payloads.

        Online selected weights are INT8 and generated scales are FP32 [N,1].
        Other sizes are their on-disk sizes; native INT8 behavior is unchanged.
        These are logical returned-tensor/device-put sizes, not a measurement of
        current RSS, populated online cache, or JAX allocator/workspace usage.
        """
        sizes = self.on_disk_tensor_nbytes
        for weight_name, scale_name in self._online_weight_to_scale.items():
            rows, width = self._source_shapes[weight_name]
            sizes[weight_name] = rows * width
            sizes[scale_name] = rows * np.dtype(np.float32).itemsize
        return sizes

    @property
    def online_cached_nbytes(self) -> int:
        """Bytes of completed INT8 weights and scales currently cached on host."""
        with self._online_lock:
            return sum(weight.nbytes + scale.nbytes for weight, scale in self._online_cache.values())

    @property
    def groups(self) -> dict[str, int]:
        """Full module path to static ConvRot group size."""
        return dict(self._groups)

    @property
    def block_indices(self) -> tuple[int, ...]:
        """Sorted indices of the repeated main transformer blocks."""
        return self._block_indices

    def _online_pair(self, weight_name: str) -> tuple[np.ndarray, np.ndarray]:
        with self._online_lock:
            pair = self._online_cache.get(weight_name)
            if pair is None:
                # Import JAX only when a payload is actually requested.  This is
                # a read-only mmap view, not a dense host copy; the converter
                # slices it before every device transfer.
                from .online_convrot import quantize_mmap_weight

                shard, raw_key = self._entries[weight_name]
                source = shard.read(raw_key)
                assert self._online_group_size is not None
                pair = quantize_mmap_weight(source, self._online_group_size, self._quantization_device)
                shard.release_source_pages(raw_key)
                # Publish only a fully converted pair.  A failed conversion does
                # not leave partially initialized arrays in the cache.
                self._online_cache[weight_name] = pair
            return pair

    def _read_many(self, names: list[str]) -> dict[str, np.ndarray]:
        result: dict[str, np.ndarray] = {}
        for name in names:
            weight_name = name if name in self._online_weight_to_scale else self._online_scale_to_weight.get(name)
            if weight_name is not None:
                weight, scale = self._online_pair(weight_name)
                result[name] = weight if name == weight_name else scale
            else:
                shard, raw_key = self._entries[name]
                result[name] = shard.read(
                    raw_key,
                    force_float32=_is_scale_key(name),
                )
        return result

    def prefix(self) -> dict[str, np.ndarray]:
        """All non-block tensors except the terminal ``final_layer`` tensors."""
        names = [
            name
            for name in self._shapes
            if not _is_block_key(name) and not _is_final_key(name)
        ]
        return self._read_many(names)

    def tail(self) -> dict[str, np.ndarray]:
        """Terminal ``final_layer`` tensors."""
        names = [name for name in self._shapes if _is_final_key(name)]
        return self._read_many(names)

    def block(self, index: int) -> dict[str, np.ndarray]:
        """Tensors of one main block, keyed by their canonical reference names."""
        try:
            block_index = operator.index(index)
        except TypeError as error:
            raise TypeError("block index must be an integer") from error
        if block_index not in self._block_indices:
            raise KeyError(f"block {block_index} is not present in {self.path}")
        prefix = f"blocks.{block_index}."
        names = [name for name in self._shapes if name.startswith(prefix)]
        return self._read_many(names)

    def release_online_weights(self, names: Iterable[str]) -> None:
        """Drop cached online pairs after a caller has retained a separate copy."""
        with self._online_lock:
            for name in names:
                self._online_cache.pop(name, None)

    def __repr__(self) -> str:
        return (
            f"Checkpoint({str(self.path)!r}, tensors={len(self._shapes)}, "
            f"blocks={len(self._block_indices)}, convrot_groups={len(self._groups)})"
        )

"""Read compatible MiniMax-H3 caches through a small versioned manifest.

Manifest schema (version 1)
===========================

A manifest is a TOML or JSON object:

    format  = "h3jax-cache-manifest"   # optional; validated when present
    version = 1                        # required
    root    = "."                      # optional; relative to the manifest file
    samples = [ ... ]                  # required, non-empty

Each sample is a table/object:

    id    = "clip-0001"                # optional unique label
    latent = "latents/clip_0001_0768x0768_mmh3.safetensors"   # required
    text   = "text/clip_0001_mmh3_te.safetensors"             # required
    audio  = "audio/clip_0001_..._mmh3.safetensors"           # optional partner

The path field aliases are ``latent``/``latent_cache``/``latent_path``/
``video_latent``/``video_latent_cache``, ``text``/``text_cache``/
``text_path``/``conditioning``/``conditioning_cache``/
``text_encoder_output_cache``, and ``audio``/``audio_cache``/``audio_path``/
``audio_latent``/``audio_latent_cache``. A sample may also be the array
``[latent, text]`` or ``[latent, text, audio]``. The top-level list may be
spelled ``pairs``, ``items``, or ``entries``; a manifest containing
``latent``/``text`` fields directly is a one-sample manifest. ``version`` may
also be spelled ``manifest_version`` and ``format`` as ``manifest_format``.

Relative paths resolve against ``root``; ``root`` resolves against the
manifest directory. Unknown keys are ignored so a manifest can carry notes.

The following optional per-sample overrides select one exact safetensors key
when a cache contains more than one variant:

    video_key, audio_key, text_hidden_key, text_tags_key, text_task_key,
    video_loss_mask_key, audio_loss_mask_key

Source cache layout
===================

The reader understands the files written by ``minimax_h3_cache_latents.py``
and ``minimax_h3_cache_text_encoder_outputs.py`` (architecture metadata
``minimax_h3``, filenames ending in ``_mmh3.safetensors`` and
``_mmh3_te.safetensors``):

* video: ``latents_<F>x<H>x<W>_<dtype>`` with shape ``[C, F, H, W]``.
* audio: ``latents_audio_<channels>x<latent_channels>x<T>_<dtype>`` with
  shape ``[channels, latent_channels, T]``. The reference cache uses
  ``latents_audio_2x32x<T>_<dtype>``.
* audio mask: ``audio_loss_mask`` with shape ``[T]``.
* video mask: ``video_loss_mask`` with shape ``[F, H, W]`` (optional).
* text: ``mmh3_hidden_states_<dtype>`` with shape ``[tokens, text_dim]`` and
  ``mmh3_token_tags_<dtype>`` with shape ``[tokens]``. Both names also accept
  the ``varlen_`` prefix written by reference.
* text task: ``mmh3_conditioning_task_<dtype>`` scalar (optional here).

Audio normally lives in the same latent cache. When reference uses a separate
audio cache (``H3AudioDataset`` writes ``<stem>_audio<hash>..._mmh3.safetensors``),
set ``audio`` on the sample; audio keys are then read from that file. Both
video and audio target latents are always required.

Batch output
============

``CacheDataset.sample(index)`` returns a dict with leading singleton batch:

    video            float storage dtype  [1, C, F, H, W]
    audio            float storage dtype  [1, channels, latent_channels, T]
    text             float storage dtype  [1, tokens, text_dim]
    text_mask        bool                 [1, tokens]
    text_tags        integer              [1, tokens]
    video_loss_mask  bool/float           [1, F, H, W]   (when present)
    audio_loss_mask  bool/float           [1, T]         (when present)

compatible H3 text caches are varlen: only valid tokens are stored, so
``text_mask`` is all ones. Values keep their cached dtype; BF16 is returned as
``ml_dtypes.bfloat16`` when that package is available. No encoding or model
loading happens here.
"""

from __future__ import annotations

import json
import os
import re
import struct
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import tomllib
except ModuleNotFoundError:
    tomllib = None


MANIFEST_FORMAT = "h3jax-cache-manifest"
MANIFEST_VERSION = 1
ARCHITECTURE_MINIMAX_H3_FULL = "minimax_h3"
_ACCEPTED_ARCHITECTURES = frozenset({ARCHITECTURE_MINIMAX_H3_FULL, "mmh3"})

_MAX_HEADER_BYTES = 64 * 1024 * 1024
_MAX_KEYS_IN_ERROR = 16

H3_CONDITIONING_TASK_IDS = {
    "t2va": 0,
    "i2va": 1,
    "fl2va": 2,
    "ref2va": 3,
    "ref2va_omni": 4,
    "l2va": 5,
}

_VIDEO_RE = re.compile(r"\Alatents_(\d+)x(\d+)x(\d+)\Z")
_AUDIO_RE = re.compile(r"\Alatents_audio_(\d+)x(\d+)x(\d+)\Z")
_TEXT_HIDDEN_BASE = "mmh3_hidden_states"
_TEXT_TAGS_BASE = "mmh3_token_tags"
_TEXT_TASK_BASE = "mmh3_conditioning_task"
_VIDEO_LOSS_MASK = "video_loss_mask"
_AUDIO_LOSS_MASK = "audio_loss_mask"

_DTYPE_SUFFIX_NAMES = (
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
    "float8_e4m3fn",
    "float8_e5m2",
    "bfloat16",
    "float32",
    "float16",
    "float64",
    "uint64",
    "uint32",
    "uint16",
    "uint8",
    "int64",
    "int32",
    "int16",
    "int8",
    "bool",
)

_ST_ITEMSIZE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}

_ST_INTEGER = frozenset({"U8", "I8", "I16", "U16", "I32", "U32", "I64", "U64"})
_ST_FLOAT = frozenset({"F8_E5M2", "F8_E4M3", "F16", "BF16", "F32", "F64"})

_NUMPY_DTYPES = {
    "BOOL": np.bool_,
    "U8": np.uint8,
    "I8": np.int8,
    "I16": np.int16,
    "U16": np.uint16,
    "F16": np.float16,
    "I32": np.int32,
    "U32": np.uint32,
    "F32": np.float32,
    "F64": np.float64,
    "I64": np.int64,
    "U64": np.uint64,
}

_ML_DTYPE_NAMES = {
    "BF16": "bfloat16",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
}

_PATH_ALIASES = {
    "latent": (
        "latent",
        "latent_cache",
        "latent_path",
        "video_latent",
        "video_latent_cache",
    ),
    "text": (
        "text",
        "text_cache",
        "text_path",
        "conditioning",
        "conditioning_cache",
        "text_encoder_output_cache",
    ),
    "audio": (
        "audio",
        "audio_cache",
        "audio_path",
        "audio_latent",
        "audio_latent_cache",
    ),
}

class CacheError(ValueError):
    """Base class for cache manifest and safetensors layout failures."""


class ManifestError(CacheError):
    """The manifest itself is missing, unreadable, or structurally invalid."""


class CacheFormatError(CacheError):
    """A cache file is unreadable or does not follow the H3 cache layout."""


class MissingModalityError(CacheFormatError):
    """A sample does not carry both required target modalities."""


@dataclass(frozen=True)
class _TensorRecord:
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


class _SafeTensorFile:
    """Minimal safetensors reader that also handles BF16/FP8 without reference."""

    __slots__ = ("path", "header_len", "tensors", "metadata", "file_size")

    def __init__(self, path: Path):
        self.path = path
        try:
            self.file_size = path.stat().st_size
        except OSError as exc:
            raise CacheFormatError(f"cannot stat cache file {path}: {exc}") from exc

        try:
            with path.open("rb") as stream:
                prefix = stream.read(8)
                if len(prefix) != 8:
                    raise CacheFormatError(f"cache file {path} is too short to be a safetensors file")
                (header_len,) = struct.unpack("<Q", prefix)
                if header_len < 2 or header_len > _MAX_HEADER_BYTES:
                    raise CacheFormatError(
                        f"cache file {path} has invalid safetensors header length {header_len}"
                    )
                if 8 + header_len > self.file_size:
                    raise CacheFormatError(
                        f"cache file {path} claims a {header_len}-byte header but is only {self.file_size} bytes"
                    )
                raw_header = stream.read(header_len)
        except OSError as exc:
            raise CacheFormatError(f"cannot read cache file {path}: {exc}") from exc

        if len(raw_header) != header_len:
            raise CacheFormatError(f"cache file {path} ended inside its safetensors header")
        try:
            header = json.loads(raw_header.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CacheFormatError(f"cache file {path} has an invalid safetensors header: {exc}") from exc
        if not isinstance(header, dict):
            raise CacheFormatError(f"cache file {path} has a non-object safetensors header")

        metadata = header.pop("__metadata__", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise CacheFormatError(f"cache file {path} has non-object safetensors metadata")
        self.metadata = {
            str(key): value if isinstance(value, str) else str(value) for key, value in metadata.items()
        }

        self.header_len = header_len
        data_size = self.file_size - (8 + header_len)
        tensors: dict[str, _TensorRecord] = {}
        for name, record in header.items():
            if not isinstance(name, str) or not name:
                raise CacheFormatError(f"cache file {path} contains an invalid tensor name")
            if not isinstance(record, dict):
                raise CacheFormatError(f"cache file {path} tensor {name!r} has a non-object record")
            dtype = record.get("dtype")
            shape = record.get("shape")
            offsets = record.get("data_offsets")
            if not isinstance(dtype, str) or dtype not in _ST_ITEMSIZE:
                raise CacheFormatError(
                    f"cache file {path} tensor {name!r} uses unsupported safetensors dtype {dtype!r}"
                )
            if not isinstance(shape, list) or any(
                isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape
            ):
                raise CacheFormatError(f"cache file {path} tensor {name!r} has invalid shape {shape!r}")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) for value in offsets)
            ):
                raise CacheFormatError(f"cache file {path} tensor {name!r} has invalid data_offsets {offsets!r}")
            start, end = offsets
            if start < 0 or end < start or end > data_size:
                raise CacheFormatError(
                    f"cache file {path} tensor {name!r} has data_offsets {offsets!r} outside the data area"
                )
            expected = _shape_count(tuple(shape)) * _ST_ITEMSIZE[dtype]
            if end - start != expected:
                raise CacheFormatError(
                    f"cache file {path} tensor {name!r} spans {end - start} bytes, expected {expected}"
                )
            tensors[name] = _TensorRecord(dtype, tuple(shape), start, end)
        self.tensors = tensors

    def keys(self) -> tuple[str, ...]:
        return tuple(self.tensors)

    def read(self, name: str) -> np.ndarray:
        record = self.tensors.get(name)
        if record is None:
            raise CacheFormatError(f"cache file {self.path} has no tensor {name!r}")
        dtype = _numpy_dtype(record.dtype, self.path, name)
        count = _shape_count(record.shape)
        length = record.end - record.start
        try:
            with self.path.open("rb") as stream:
                stream.seek(8 + self.header_len + record.start)
                payload = stream.read(length)
        except OSError as exc:
            raise CacheFormatError(f"cannot read tensor {name!r} from {self.path}: {exc}") from exc
        if len(payload) != length:
            raise CacheFormatError(f"cache file {self.path} ended while reading tensor {name!r}")

        if record.dtype == "BOOL":
            raw = np.frombuffer(payload, dtype=np.uint8, count=count)
            if raw.size and int(raw.max()) > 1:
                raise CacheFormatError(
                    f"cache file {self.path} tensor {name!r} is not a 0/1 boolean array"
                )
            array = raw.astype(np.bool_)
        else:
            array = np.frombuffer(payload, dtype=dtype, count=count)
        if record.shape:
            array = array.reshape(record.shape)
        else:
            array = array.reshape(())
        return np.array(array, copy=True)


@dataclass(frozen=True)
class _Candidate:
    key: str
    base: str
    dtype: str | None
    shape: tuple[int, ...]
    geometry: tuple[int, ...] | None = None


@dataclass(frozen=True)
class CacheSample:
    """Resolved layout of one manifest sample."""

    index: int
    sample_id: str
    latent_path: Path
    text_path: Path
    audio_path: Path
    audio_from_partner: bool
    video_key: str
    video_shape: tuple[int, int, int, int]
    audio_key: str
    audio_shape: tuple[int, int, int]
    text_hidden_key: str
    text_hidden_shape: tuple[int, int]
    text_tags_key: str
    text_task_key: str | None
    text_task_id: int | None
    video_loss_mask_key: str | None
    video_loss_mask_shape: tuple[int, int, int] | None
    audio_loss_mask_key: str | None
    audio_loss_mask_shape: tuple[int, ...] | None


@dataclass(frozen=True)
class CacheIndex:
    """Parsed, validated manifest with no tensor payloads loaded."""

    manifest_path: Path
    root: Path
    format: str
    version: int
    samples: tuple[CacheSample, ...]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> CacheSample:
        return self.samples[index]

    def __iter__(self) -> Iterator[CacheSample]:
        return iter(self.samples)


def _shape_count(shape: tuple[int, ...]) -> int:
    count = 1
    for dim in shape:
        count *= dim
    return count


def _numpy_dtype(st_dtype: str, path: Path, name: str) -> np.dtype:
    simple = _NUMPY_DTYPES.get(st_dtype)
    if simple is not None:
        return np.dtype(simple)
    attribute = _ML_DTYPE_NAMES.get(st_dtype)
    if attribute is None:
        raise CacheFormatError(f"cache file {path} tensor {name!r} uses unsupported dtype {st_dtype!r}")
    try:
        import ml_dtypes
    except ModuleNotFoundError as exc:
        raise CacheFormatError(
            f"cache file {path} tensor {name!r} is {st_dtype}, which needs ml_dtypes; "
            "install the JAX dependency or re-cache as float32/float16"
        ) from exc
    dtype = getattr(ml_dtypes, attribute, None)
    if dtype is None:
        raise CacheFormatError(
            f"cache file {path} tensor {name!r} is {st_dtype}, but the installed ml_dtypes "
            f"does not provide {attribute!r}"
        )
    return np.dtype(dtype)


def _split_dtype_suffix(key: str) -> tuple[str, str | None]:
    for name in _DTYPE_SUFFIX_NAMES:
        suffix = "_" + name
        if key.endswith(suffix):
            return key[: -len(suffix)], name
    return key, None


def _available_keys(tf: _SafeTensorFile) -> str:
    keys = sorted(tf.keys())
    if not keys:
        return "<none>"
    shown = ", ".join(keys[:_MAX_KEYS_IN_ERROR])
    if len(keys) > _MAX_KEYS_IN_ERROR:
        shown += ", ..."
    return shown


def _validate_architecture(tf: _SafeTensorFile, role: str) -> None:
    architecture = tf.metadata.get("architecture")
    if architecture is not None and architecture not in _ACCEPTED_ARCHITECTURES:
        raise CacheFormatError(
            f"{role} cache {tf.path} has metadata architecture {architecture!r}, "
            f"expected {ARCHITECTURE_MINIMAX_H3_FULL!r} (or legacy 'mmh3')"
        )


def _video_candidates(tf: _SafeTensorFile) -> list[_Candidate]:
    result = []
    for key, record in tf.tensors.items():
        base, dtype = _split_dtype_suffix(key)
        match = _VIDEO_RE.fullmatch(base)
        if match:
            geometry = tuple(int(value) for value in match.groups())
            result.append(_Candidate(key, base, dtype, record.shape, geometry))
    return result


def _audio_candidates(tf: _SafeTensorFile) -> list[_Candidate]:
    result = []
    for key, record in tf.tensors.items():
        base, dtype = _split_dtype_suffix(key)
        match = _AUDIO_RE.fullmatch(base)
        if match:
            geometry = tuple(int(value) for value in match.groups())
            result.append(_Candidate(key, base, dtype, record.shape, geometry))
    return result


def _base_candidates(tf: _SafeTensorFile, *base_names: str) -> list[_Candidate]:
    result = []
    for key, record in tf.tensors.items():
        base, dtype = _split_dtype_suffix(key)
        if base in base_names:
            result.append(_Candidate(key, base, dtype, record.shape))
    return result


def _select_candidate(
    candidates: list[_Candidate],
    tf: _SafeTensorFile,
    *,
    label: str,
    pattern: str,
    override: str | None,
) -> _Candidate:
    if override is not None:
        for candidate in candidates:
            if candidate.key == override:
                return candidate
        raise CacheFormatError(
            f"{label} override {override!r} does not match {pattern} in {tf.path}; "
            f"available keys: {_available_keys(tf)}"
        )
    if not candidates:
        raise CacheFormatError(
            f"{label} cache {tf.path} contains no key matching {pattern}; "
            f"available keys: {_available_keys(tf)}"
        )
    if len(candidates) > 1:
        keys = ", ".join(candidate.key for candidate in candidates)
        raise CacheFormatError(
            f"{label} cache {tf.path} contains more than one key matching {pattern}: {keys}; "
            "select one with the matching per-sample key override"
        )
    return candidates[0]


def _resolve_file(
    value: Any,
    root: Path,
    manifest_path: Path,
    sample_index: int,
    field: str,
) -> Path:
    if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
        raise ManifestError(
            f"manifest {manifest_path} sample[{sample_index}]: {field} must be a non-empty path"
        )
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    try:
        path = path.resolve()
    except OSError:
        path = Path(os.path.abspath(os.fspath(path)))
    if not path.is_file():
        raise ManifestError(
            f"manifest {manifest_path} sample[{sample_index}]: {field} cache does not exist "
            f"or is not a file: {path}"
        )
    return path


def _read_manifest_text(path: Path) -> str:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ManifestError(f"cannot read cache manifest {path}: {exc}") from exc
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ManifestError(f"cache manifest {path} is not UTF-8 text: {exc}") from exc


def _parse_manifest(path: Path) -> Mapping[str, Any]:
    text = _read_manifest_text(path)
    suffix = path.suffix.lower()
    looks_json = text.lstrip().startswith("{")

    if suffix == ".json" or (suffix != ".toml" and looks_json):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"invalid JSON in cache manifest {path}: {exc}") from exc
    elif suffix == ".toml" or tomllib is not None:
        if tomllib is None:
            raise ManifestError(
                f"cache manifest {path} is TOML, but this Python has no tomllib; use a JSON manifest"
            )
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise ManifestError(f"invalid TOML in cache manifest {path}: {exc}") from exc
    else:
        raise ManifestError(
            f"cache manifest {path} is neither JSON nor TOML; use a .json or .toml file"
        )

    if not isinstance(data, dict):
        raise ManifestError(f"cache manifest {path} must contain one object at the top level")
    return data


def _alias_value(
    entry: Mapping[str, Any],
    kind: str,
    *,
    manifest_path: Path,
    sample_index: int,
    required: bool,
) -> Any:
    present: list[tuple[str, Any]] = []
    for alias in _PATH_ALIASES[kind]:
        if alias in entry and entry[alias] is not None:
            present.append((alias, entry[alias]))
    if not present:
        if required:
            aliases = ", ".join(_PATH_ALIASES[kind])
            raise ManifestError(
                f"manifest {manifest_path} sample[{sample_index}] needs a {kind} cache path "
                f"(one of: {aliases})"
            )
        return None
    first_alias, first_value = present[0]
    for alias, value in present[1:]:
        if value != first_value:
            raise ManifestError(
                f"manifest {manifest_path} sample[{sample_index}] sets conflicting {kind} paths "
                f"via {first_alias!r} and {alias!r}"
            )
    return first_value


def _optional_string(
    entry: Mapping[str, Any],
    key: str,
    *,
    manifest_path: Path,
    sample_index: int,
) -> str | None:
    value = entry.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ManifestError(
            f"manifest {manifest_path} sample[{sample_index}]: {key} must be a non-empty string"
        )
    return value


def _entry_fields(
    entry: Any,
    *,
    manifest_path: Path,
    sample_index: int,
) -> Mapping[str, Any]:
    if isinstance(entry, Mapping):
        return entry
    if isinstance(entry, (list, tuple)):
        if len(entry) == 2:
            return {"latent": entry[0], "text": entry[1]}
        if len(entry) == 3:
            return {"latent": entry[0], "text": entry[1], "audio": entry[2]}
        raise ManifestError(
            f"manifest {manifest_path} sample[{sample_index}] must be an object or a "
            "[latent, text] / [latent, text, audio] array"
        )
    raise ManifestError(
        f"manifest {manifest_path} sample[{sample_index}] must be an object, "
        f"got {type(entry).__name__}"
    )


def _read_scalar_int(tf: _SafeTensorFile, key: str) -> int:
    record = tf.tensors[key]
    if record.shape != ():
        raise CacheFormatError(
            f"text cache {tf.path} key {key!r} must be a scalar, got shape {record.shape}"
        )
    if record.dtype not in _ST_INTEGER:
        raise CacheFormatError(
            f"text cache {tf.path} key {key!r} must be an integer tensor, got {record.dtype}"
        )
    return int(tf.read(key))


def _build_sample(
    entry: Any,
    index: int,
    *,
    root: Path,
    manifest_path: Path,
    files: dict[Path, _SafeTensorFile],
    sample_id: str,
) -> CacheSample:
    fields = _entry_fields(entry, manifest_path=manifest_path, sample_index=index)

    latent_value = _alias_value(
        fields, "latent", manifest_path=manifest_path, sample_index=index, required=True
    )
    text_value = _alias_value(
        fields, "text", manifest_path=manifest_path, sample_index=index, required=True
    )
    audio_value = _alias_value(
        fields, "audio", manifest_path=manifest_path, sample_index=index, required=False
    )

    latent_path = _resolve_file(latent_value, root, manifest_path, index, "latent")
    text_path = _resolve_file(text_value, root, manifest_path, index, "text")
    audio_path = (
        latent_path
        if audio_value is None
        else _resolve_file(audio_value, root, manifest_path, index, "audio")
    )

    def tensor_file(path: Path) -> _SafeTensorFile:
        cached = files.get(path)
        if cached is None:
            cached = _SafeTensorFile(path)
            files[path] = cached
        return cached

    latent_tf = tensor_file(latent_path)
    text_tf = tensor_file(text_path)
    audio_tf = tensor_file(audio_path)

    _validate_architecture(latent_tf, "latent")
    _validate_architecture(text_tf, "text")
    if audio_path != latent_path:
        _validate_architecture(audio_tf, "audio")

    video_key = _optional_string(
        fields, "video_key", manifest_path=manifest_path, sample_index=index
    )
    audio_key = _optional_string(
        fields, "audio_key", manifest_path=manifest_path, sample_index=index
    )
    text_hidden_key = _optional_string(
        fields, "text_hidden_key", manifest_path=manifest_path, sample_index=index
    )
    text_tags_key = _optional_string(
        fields, "text_tags_key", manifest_path=manifest_path, sample_index=index
    )
    text_task_key = _optional_string(
        fields, "text_task_key", manifest_path=manifest_path, sample_index=index
    )
    video_mask_key = _optional_string(
        fields, "video_loss_mask_key", manifest_path=manifest_path, sample_index=index
    )
    audio_mask_key = _optional_string(
        fields, "audio_loss_mask_key", manifest_path=manifest_path, sample_index=index
    )

    video_candidates = _video_candidates(latent_tf)
    if not video_candidates and video_key is None:
        raise MissingModalityError(
            f"sample[{index}] requires both video and audio target latents, but latent cache "
            f"{latent_path} contains no key matching latents_<F>x<H>x<W>_<dtype>; "
            f"available keys: {_available_keys(latent_tf)}"
        )
    video = _select_candidate(
        video_candidates,
        latent_tf,
        label=f"sample[{index}] video",
        pattern="latents_<F>x<H>x<W>_<dtype>",
        override=video_key,
    )
    if video.geometry is None:
        raise CacheFormatError(f"cache file {latent_path} video key {video.key!r} has no geometry")
    if len(video.shape) != 4:
        raise CacheFormatError(
            f"video latent cache {latent_path} key {video.key!r} must have shape [C, F, H, W], "
            f"got {video.shape}"
        )
    if tuple(video.shape[1:]) != video.geometry:
        raise CacheFormatError(
            f"video latent cache {latent_path} key {video.key!r} has shape {video.shape}, "
            f"expected [C, {', '.join(str(value) for value in video.geometry)}]"
        )
    if video.shape[0] <= 0 or any(dim <= 0 for dim in video.shape[1:]):
        raise MissingModalityError(
            f"video latent cache {latent_path} key {video.key!r} is empty; "
            "basic H3 training requires both video and audio target modalities"
        )

    audio_candidates = _audio_candidates(audio_tf)
    if not audio_candidates and audio_key is None:
        detail = "audio partner cache" if audio_path != latent_path else "latent cache"
        raise MissingModalityError(
            f"sample[{index}] requires both video and audio target latents, but the {detail} "
            f"{audio_path} contains no key matching "
            f"latents_audio_<channels>x<latent_channels>x<T>_<dtype>; "
            f"available keys: {_available_keys(audio_tf)}"
        )
    audio = _select_candidate(
        audio_candidates,
        audio_tf,
        label=f"sample[{index}] audio",
        pattern="latents_audio_<channels>x<latent_channels>x<T>_<dtype>",
        override=audio_key,
    )
    if audio.geometry is None:
        raise CacheFormatError(f"cache file {audio_path} audio key {audio.key!r} has no geometry")
    if len(audio.shape) != 3:
        raise CacheFormatError(
            f"audio latent cache {audio_path} key {audio.key!r} must have shape "
            f"[channels, latent_channels, T], got {audio.shape}"
        )
    if tuple(audio.shape) != audio.geometry:
        raise CacheFormatError(
            f"audio latent cache {audio_path} key {audio.key!r} has shape {audio.shape}, "
            f"expected {audio.geometry}"
        )
    if any(dim <= 0 for dim in audio.shape):
        raise MissingModalityError(
            f"audio latent cache {audio_path} key {audio.key!r} is empty; "
            "basic H3 training requires both video and audio target modalities"
        )

    hidden = _select_candidate(
        _base_candidates(text_tf, _TEXT_HIDDEN_BASE, f"varlen_{_TEXT_HIDDEN_BASE}"),
        text_tf,
        label=f"sample[{index}] text",
        pattern=f"[varlen_]{_TEXT_HIDDEN_BASE}_<dtype>",
        override=text_hidden_key,
    )
    if len(hidden.shape) != 2 or hidden.shape[0] <= 0 or hidden.shape[1] <= 0:
        raise CacheFormatError(
            f"text cache {text_path} key {hidden.key!r} must have non-empty shape "
            f"[tokens, text_dim], got {hidden.shape}"
        )

    tags = _select_candidate(
        _base_candidates(text_tf, _TEXT_TAGS_BASE, f"varlen_{_TEXT_TAGS_BASE}"),
        text_tf,
        label=f"sample[{index}] token tags",
        pattern=f"[varlen_]{_TEXT_TAGS_BASE}_<dtype>",
        override=text_tags_key,
    )
    if tags.shape != (hidden.shape[0],):
        raise CacheFormatError(
            f"text cache {text_path} key {tags.key!r} must have shape [{hidden.shape[0]}], "
            f"got {tags.shape}"
        )
    if text_tf.tensors[tags.key].dtype not in _ST_INTEGER:
        raise CacheFormatError(
            f"text cache {text_path} key {tags.key!r} must be an integer tensor, "
            f"got {text_tf.tensors[tags.key].dtype}"
        )

    task_candidates = _base_candidates(text_tf, _TEXT_TASK_BASE)
    if text_task_key is not None:
        task = _select_candidate(
            task_candidates,
            text_tf,
            label=f"sample[{index}] conditioning task",
            pattern=f"{_TEXT_TASK_BASE}_<dtype>",
            override=text_task_key,
        )
    elif len(task_candidates) > 1:
        keys = ", ".join(candidate.key for candidate in task_candidates)
        raise CacheFormatError(
            f"text cache {text_path} contains more than one key matching {_TEXT_TASK_BASE}_<dtype>: "
            f"{keys}; select one with text_task_key"
        )
    else:
        task = task_candidates[0] if task_candidates else None

    task_id = None
    if task is not None:
        task_id = _read_scalar_int(text_tf, task.key)
        if task_id not in H3_CONDITIONING_TASK_IDS.values():
            raise CacheFormatError(
                f"text cache {text_path} key {task.key!r} has unknown conditioning task id {task_id}; "
                f"expected one of {sorted(set(H3_CONDITIONING_TASK_IDS.values()))}"
            )

    def optional_mask(
        role: str, override: str | None, source: _SafeTensorFile, expected_shape: tuple[int, ...]
    ) -> tuple[str | None, tuple[int, ...] | None]:
        if override is not None:
            key = override
            if key not in source.tensors:
                raise CacheFormatError(
                    f"{role} mask cache {source.path} has no key {key!r}; "
                    f"available keys: {_available_keys(source)}"
                )
        else:
            key = _VIDEO_LOSS_MASK if role == "video" else _AUDIO_LOSS_MASK
            if key not in source.tensors:
                return None, None
        record = source.tensors[key]
        if tuple(record.shape) != expected_shape:
            raise CacheFormatError(
                f"{role} mask {key!r} in {source.path} must have shape {expected_shape}, "
                f"got {record.shape}"
            )
        if record.dtype not in _ST_INTEGER and record.dtype != "BOOL" and record.dtype not in _ST_FLOAT:
            raise CacheFormatError(
                f"{role} mask {key!r} in {source.path} must be boolean, integer, or floating, "
                f"got {record.dtype}"
            )
        return key, tuple(record.shape)

    video_mask_key, video_mask_shape = optional_mask(
        "video", video_mask_key, latent_tf, tuple(video.shape[1:])
    )
    audio_mask_key, audio_mask_shape = optional_mask(
        "audio", audio_mask_key, audio_tf, (audio.shape[2],)
    )

    return CacheSample(
        index=index,
        sample_id=sample_id,
        latent_path=latent_path,
        text_path=text_path,
        audio_path=audio_path,
        audio_from_partner=audio_path != latent_path,
        video_key=video.key,
        video_shape=tuple(int(value) for value in video.shape),  # type: ignore[arg-type]
        audio_key=audio.key,
        audio_shape=tuple(int(value) for value in audio.shape),  # type: ignore[arg-type]
        text_hidden_key=hidden.key,
        text_hidden_shape=(int(hidden.shape[0]), int(hidden.shape[1])),
        text_tags_key=tags.key,
        text_task_key=None if task is None else task.key,
        text_task_id=task_id,
        video_loss_mask_key=video_mask_key,
        video_loss_mask_shape=video_mask_shape,
        audio_loss_mask_key=audio_mask_key,
        audio_loss_mask_shape=audio_mask_shape,
    )


def _manifest_samples(data: Mapping[str, Any], path: Path) -> list[Any]:
    samples: Any = None
    for key in ("samples", "pairs", "items", "entries"):
        if key in data:
            samples = data[key]
            break
    if samples is None and any(key in data for key in _PATH_ALIASES["latent"]):
        samples = data
    if isinstance(samples, Mapping):
        samples = [samples]
    if not isinstance(samples, list) or not samples:
        raise ManifestError(
            f"cache manifest {path} must contain a non-empty samples (or pairs/items/entries) array"
        )
    return samples


def _build_cache_index(
    manifest_path: str | os.PathLike[str],
    *,
    files: dict[Path, _SafeTensorFile],
) -> CacheIndex:
    try:
        manifest_path = Path(manifest_path).expanduser()
    except TypeError as exc:
        raise ManifestError(f"cache manifest path must be a path-like value, got {manifest_path!r}") from exc
    try:
        manifest_path = manifest_path.resolve()
    except OSError:
        manifest_path = Path(os.path.abspath(os.fspath(manifest_path)))
    if not manifest_path.is_file():
        raise ManifestError(f"cache manifest does not exist or is not a file: {manifest_path}")

    data = _parse_manifest(manifest_path)

    version = data.get("version")
    if version is None:
        version = data.get("manifest_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ManifestError(
            f"cache manifest {manifest_path} must declare integer version = {MANIFEST_VERSION}"
        )
    if version != MANIFEST_VERSION:
        raise ManifestError(
            f"cache manifest {manifest_path} uses version {version}; "
            f"this reader supports version {MANIFEST_VERSION}"
        )

    manifest_format = data.get("format")
    if manifest_format is None:
        manifest_format = data.get("manifest_format", MANIFEST_FORMAT)
    if manifest_format != MANIFEST_FORMAT:
        raise ManifestError(
            f"cache manifest {manifest_path} declares format {manifest_format!r}; "
            f"expected {MANIFEST_FORMAT!r}"
        )

    root_value = data.get("root", ".")
    if not isinstance(root_value, (str, os.PathLike)) or not str(root_value).strip():
        raise ManifestError(f"cache manifest {manifest_path}: root must be a non-empty path")
    root = Path(root_value).expanduser()
    if not root.is_absolute():
        root = manifest_path.parent / root
    try:
        root = root.resolve()
    except OSError:
        root = Path(os.path.abspath(os.fspath(root)))
    if not root.is_dir():
        raise ManifestError(f"cache manifest {manifest_path} root is not a directory: {root}")

    raw_samples = _manifest_samples(data, manifest_path)
    samples: list[CacheSample] = []
    seen_ids: dict[str, int] = {}
    for index, entry in enumerate(raw_samples):
        fields = _entry_fields(entry, manifest_path=manifest_path, sample_index=index)
        raw_id = fields.get("id")
        if raw_id is None:
            raw_id = fields.get("name")
        if raw_id is None:
            sample_id = f"sample_{index:06d}"
        elif isinstance(raw_id, str) and raw_id:
            sample_id = raw_id
        else:
            raise ManifestError(
                f"manifest {manifest_path} sample[{index}]: id must be a non-empty string"
            )
        previous = seen_ids.get(sample_id)
        if previous is not None:
            raise ManifestError(
                f"manifest {manifest_path} reuses sample id {sample_id!r} at indices "
                f"{previous} and {index}"
            )
        seen_ids[sample_id] = index
        samples.append(
            _build_sample(
                entry,
                index,
                root=root,
                manifest_path=manifest_path,
                files=files,
                sample_id=sample_id,
            )
        )

    return CacheIndex(
        manifest_path=manifest_path,
        root=root,
        format=manifest_format,
        version=version,
        samples=tuple(samples),
    )


def build_cache_index(manifest_path: str | os.PathLike[str]) -> CacheIndex:
    """Parse and validate a manifest, returning the resolved cache index."""
    return _build_cache_index(manifest_path, files={})


def _coerce_mask(
    array: np.ndarray,
    *,
    role: str,
    path: Path,
    key: str,
) -> np.ndarray:
    if array.dtype == np.bool_:
        return array
    if array.dtype.kind in "iu":
        if array.size and (int(array.min()) < 0 or int(array.max()) > 1):
            raise CacheFormatError(f"{role} mask {key!r} in {path} is not a 0/1 array")
        return array.astype(np.bool_)
    if array.dtype.kind == "f":
        values = array
    else:
        try:
            values = array.astype(np.float32)
        except (TypeError, ValueError) as exc:
            raise CacheFormatError(
                f"{role} mask {key!r} in {path} has unsupported dtype {array.dtype}"
            ) from exc
    if not bool(np.all(np.isfinite(values))):
        raise CacheFormatError(f"{role} mask {key!r} in {path} contains non-finite values")
    if bool(np.any(values < 0)) or bool(np.any(values > 1)):
        raise CacheFormatError(f"{role} mask {key!r} in {path} values must lie in [0, 1]")
    return values


def _with_batch(array: np.ndarray) -> np.ndarray:
    return np.expand_dims(array, axis=0)


class CacheDataset:
    """Manifest-backed dataset of video+audio H3 cache samples.

    ``sample(index)`` reads the pair of safetensors files and returns numpy
    arrays with a leading singleton batch. No encoding or augmentation occurs.
    """

    def __init__(self, manifest_path: str | os.PathLike[str]):
        self._files: dict[Path, _SafeTensorFile] = {}
        self.index = _build_cache_index(manifest_path, files=self._files)

    @property
    def manifest_path(self) -> Path:
        return self.index.manifest_path

    @property
    def root(self) -> Path:
        return self.index.root

    @property
    def version(self) -> int:
        return self.index.version

    @property
    def samples(self) -> tuple[CacheSample, ...]:
        return self.index.samples

    def __len__(self) -> int:
        return len(self.index)

    def _load(
        self,
        path: Path,
        key: str,
        expected_shape: tuple[int, ...],
        *,
        role: str,
    ) -> np.ndarray:
        tf = self._files.get(path)
        if tf is None:
            tf = _SafeTensorFile(path)
            self._files[path] = tf
        array = tf.read(key)
        if tuple(array.shape) != tuple(expected_shape):
            raise CacheFormatError(
                f"{role} cache {path} key {key!r} changed shape: index expected "
                f"{expected_shape}, read {array.shape}"
            )
        return array

    def sample(self, index: int) -> dict[str, np.ndarray]:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(f"sample index must be an integer, got {type(index).__name__}")
        count = len(self)
        if index < 0:
            index += count
        if index < 0 or index >= count:
            raise IndexError(f"sample index {index} is outside a dataset of {count} samples")

        record = self.index.samples[index]
        video = self._load(
            record.latent_path,
            record.video_key,
            record.video_shape,
            role="video",
        )
        audio = self._load(
            record.audio_path,
            record.audio_key,
            record.audio_shape,
            role="audio",
        )
        text = self._load(
            record.text_path,
            record.text_hidden_key,
            record.text_hidden_shape,
            role="text",
        )

        text_length = record.text_hidden_shape[0]
        text_tags = self._load(
            record.text_path,
            record.text_tags_key,
            (text_length,),
            role="text",
        )

        result: dict[str, np.ndarray] = {
            "video": _with_batch(video),
            "audio": _with_batch(audio),
            "text": _with_batch(text),
            "text_mask": np.ones((1, text_length), dtype=np.bool_),
            "text_tags": _with_batch(text_tags),
        }

        if record.video_loss_mask_key is not None:
            mask_shape = record.video_loss_mask_shape
            if mask_shape is None:
                raise CacheFormatError(
                    f"sample[{index}] index is inconsistent: video mask shape is missing"
                )
            mask = self._load(
                record.latent_path,
                record.video_loss_mask_key,
                mask_shape,
                role="video",
            )
            result["video_loss_mask"] = _with_batch(
                _coerce_mask(
                    mask,
                    role="video",
                    path=record.latent_path,
                    key=record.video_loss_mask_key,
                )
            )

        if record.audio_loss_mask_key is not None:
            mask_shape = record.audio_loss_mask_shape
            if mask_shape is None:
                raise CacheFormatError(
                    f"sample[{index}] index is inconsistent: audio mask shape is missing"
                )
            mask = self._load(
                record.audio_path,
                record.audio_loss_mask_key,
                mask_shape,
                role="audio",
            )
            result["audio_loss_mask"] = _with_batch(
                _coerce_mask(
                    mask,
                    role="audio",
                    path=record.audio_path,
                    key=record.audio_loss_mask_key,
                )
            )

        return result

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        return self.sample(index)


__all__ = [
    "ARCHITECTURE_MINIMAX_H3_FULL",
    "CacheDataset",
    "CacheError",
    "CacheFormatError",
    "CacheIndex",
    "CacheSample",
    "H3_CONDITIONING_TASK_IDS",
    "MANIFEST_FORMAT",
    "MANIFEST_VERSION",
    "ManifestError",
    "MissingModalityError",
    "build_cache_index",
]

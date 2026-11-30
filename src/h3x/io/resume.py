"""Atomic, versioned, update-boundary snapshots of adapter training state.

Snapshots are uncompressed NPZ files with a completion marker, per-array
checksums and JSON metadata.  They contain LoRA matrices, fixed scales, AdamW
moments, counters and fingerprints, never frozen weights.  Loading always uses
``allow_pickle=False``.

A save verifies and syncs its new file before publishing it.  It also stages
an intact copy of the old latest before replacing the latest, and then promotes
that copy to the previous generation.  A pending copy left by a crash makes
the two-rename transaction recoverable.  Callers must serialize all access to a
run directory, including generation reconciliation, with its OS advisory lock.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from typing import Any
import zipfile
import zlib

import jax
import numpy as np

from h3x.train.state import TrainState
from h3x.train.adamw8bit import BLOCK_SIZE, MIN_QUANTIZED_SIZE, QuantizedMoment


_FORMAT = "h3jax-adapter-training-state"
_VERSION = 1
_QUANTIZED_VERSION = 2
_COMPLETE = b"h3jax-resume-complete-v1"
_METADATA_LIMIT = 16 * 1024 * 1024


class ResumeError(ValueError):
    """A snapshot cannot be read, is corrupt, or is incompatible with this run."""


class ResumeCorruptError(ResumeError):
    """Physical archive damage or an incomplete/contradictory archive."""


class ResumeIncompatibleError(ResumeError):
    """A readable snapshot is not supported or is not compatible with this run."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _host_array(value: Any, name: str, dtype: Any = np.float32) -> np.ndarray:
    array = np.asarray(jax.device_get(value))
    if array.dtype != np.dtype(dtype):
        raise ResumeError(f"{name} must be stored as {np.dtype(dtype)}, got {array.dtype}")
    if not np.isfinite(array).all():
        raise ResumeError(f"{name} contains nonfinite values")
    # np.ascontiguousarray promotes scalars to rank one; preserve scale shape.
    return np.array(array, copy=True, order="C")


def _array_names(index: int) -> tuple[str, ...]:
    prefix = f"a{index:08d}"
    return tuple(prefix + suffix for suffix in ("_down", "_up", "_m_down", "_m_up", "_v_down", "_v_up", "_scale"))


def _entry_fields(state: TrainState, index: int, path: str) -> dict[str, Any]:
    names = _array_names(index)
    values = (*state.params[path], *state.exp_avg[path], *state.exp_avg_sq[path], state.scales[path])
    fields = {}
    for name, value in zip(names, values, strict=True):
        if isinstance(value, QuantizedMoment):
            fields[name] = value.codes
            fields[name + "_absmax"] = value.scales
        else:
            fields[name] = value
    return fields


def _snapshot_arrays(state: TrainState) -> tuple[list[str], dict[str, np.ndarray]]:
    if state.accumulation_count != 0:
        raise ResumeError("only update-boundary state can be saved")
    if state.optimizer not in ("adamw", "adamw8bit"):
        raise ResumeError(f"unsupported optimizer {state.optimizer!r}")
    for field in ("update_step", "epoch", "position", "micro_step"):
        value = getattr(state, field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ResumeError(f"invalid {field}")
    paths = sorted(state.params)
    if not paths or any(not isinstance(path, str) or not path for path in paths):
        raise ResumeError("snapshot needs nonempty string adapter paths")
    if any(set(tree) != set(paths) for tree in (state.exp_avg, state.exp_avg_sq, state.scales)):
        raise ResumeError("adapter, moment and scale paths do not match")
    arrays: dict[str, np.ndarray] = {}
    for index, path in enumerate(paths):
        pairs = (state.params[path], state.exp_avg[path], state.exp_avg_sq[path])
        if any(not isinstance(pair, (tuple, list)) or len(pair) != 2 for pair in pairs):
            raise ResumeError(f"invalid parameter/moment pair for {path!r}")
        names = _array_names(index)
        fields = _entry_fields(state, index, path)
        down, up, scale = (_host_array(fields[name], f"{path}:{name}") for name in (names[0], names[1], names[6]))
        if down.ndim != 2 or up.ndim != 2 or down.shape[0] != up.shape[1] or min(*down.shape, *up.shape) <= 0:
            raise ResumeError(f"invalid adapter matrix shapes for {path!r}")
        if scale.shape != ():
            raise ResumeError(f"invalid adapter scale for {path!r}")
        arrays.update({names[0]: down, names[1]: up, names[6]: scale})
        for position, (moment, parameter) in enumerate(zip((*pairs[1], *pairs[2]), (down, up, down, up), strict=True)):
            name = names[position + 2]
            quantized = state.optimizer == "adamw8bit" and parameter.size >= MIN_QUANTIZED_SIZE
            if isinstance(moment, QuantizedMoment) != quantized:
                raise ResumeError(f"invalid optimizer moment type for {path}:{name}")
            array = _host_array(fields[name], f"{path}:{name}", np.uint8 if quantized else np.float32)
            if array.shape != parameter.shape or (position >= 2 and not quantized and (array < 0).any()):
                raise ResumeError(f"invalid optimizer moment for {path}:{name}")
            arrays[name] = array
            if quantized:
                scale_name = name + "_absmax"
                scale = _host_array(fields[scale_name], f"{path}:{scale_name}")
                blocks = (parameter.size + BLOCK_SIZE - 1) // BLOCK_SIZE
                if scale.shape != (blocks,) or (scale < 0).any():
                    raise ResumeError(f"invalid optimizer block scales for {path}:{name}")
                arrays[scale_name] = scale
    return paths, arrays


def previous_resume_path(path: str | os.PathLike[str]) -> Path:
    """Return the stable previous-generation name for a latest snapshot."""
    path = Path(path)
    return path.with_name(f"{path.stem}.previous{path.suffix}")


def pending_resume_path(path: str | os.PathLike[str]) -> Path:
    """Return the staged old-latest name used by an interrupted transaction."""
    path = Path(path)
    return path.with_name(f"{path.stem}.pending{path.suffix}")


def _sync_parent(path: Path) -> None:
    # Windows does not expose POSIX directory fsync through os.open.  On POSIX,
    # syncing the directory also persists the rename across a sudden restart.
    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(str(path.parent), flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _discard_temporary(path: str | os.PathLike[str]) -> None:
    try:
        os.unlink(path)
    except OSError:
        # Do not mask the original disk error.  An orphaned uniquely named
        # temporary is never treated as a committed snapshot.
        pass


def _copy_atomically(source: Path, destination: Path, *, verify: Callable[[Path], Any]) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent))
    try:
        target = os.fdopen(fd, "wb")
        fd = -1
        with target, source.open("rb") as original:
            shutil.copyfileobj(original, target, length=1024 * 1024)
            target.flush()
            os.fsync(target.fileno())
        # Even a short write which returned without an exception must never be
        # promoted to a generation.  Reuse the ordinary snapshot checks.
        verify(Path(temporary))
        os.replace(temporary, destination)
        _sync_parent(destination)
    finally:
        if fd >= 0:
            os.close(fd)
        _discard_temporary(temporary)


def _read_metadata(archive: Any) -> dict[str, Any]:
    files = list(archive.files)
    if len(files) != len(set(files)) or "__metadata__" not in files or "__complete__" not in files:
        raise ResumeCorruptError("resume archive has duplicate entries or no completion marker")
    marker = archive["__complete__"]
    if marker.dtype != np.uint8 or marker.ndim != 1 or marker.tobytes() != _COMPLETE:
        raise ResumeCorruptError("resume completion marker is missing or invalid")
    raw = archive["__metadata__"]
    if raw.dtype != np.uint8 or raw.ndim != 1 or raw.size > _METADATA_LIMIT:
        raise ResumeCorruptError("invalid resume metadata")

    def invalid_constant(value: str) -> None:
        raise ValueError(f"nonfinite JSON constant {value}")

    metadata = json.loads(raw.tobytes().decode("utf-8"), parse_constant=invalid_constant)
    if not isinstance(metadata, dict):
        raise ResumeCorruptError("invalid resume metadata")
    if metadata.get("format") != _FORMAT or type(metadata.get("version")) is not int or metadata["version"] not in (_VERSION, _QUANTIZED_VERSION):
        raise ResumeIncompatibleError("unsupported resume format or schema version")
    if metadata.get("complete") is not True:
        raise ResumeCorruptError("resume snapshot is incomplete")
    return metadata


def _counter(cursor: Mapping[str, Any], name: str) -> int:
    value = cursor.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ResumeIncompatibleError(f"invalid resume counter {name!r}")
    return value


def _read_checked_snapshot(
    path: str | os.PathLike[str],
    *,
    template: TrainState,
    fingerprints: Mapping[str, str],
    run_info: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read and check a snapshot without placing arrays on a JAX device.

    Incompatibilities are checked before inspecting the payload, so an
    incompatible latest is never silently replaced by an older trajectory.
    Contradictory array descriptions, checksums, malformed ZIP/NPY data and
    missing completion markers are physical corruption; an I/O/permission
    error, an unsupported schema, or a valid but unsuitable state is not.
    """
    try:
        with np.load(path, allow_pickle=False) as archive:
            metadata = _read_metadata(archive)
            version = _QUANTIZED_VERSION if template.optimizer == "adamw8bit" else _VERSION
            if metadata["version"] != version:
                raise ResumeIncompatibleError("resume optimizer does not match the configured optimizer")
            if metadata.get("fingerprints") != dict(fingerprints):
                raise ResumeIncompatibleError("base, cache, manifest, or configuration fingerprint mismatch")
            if metadata.get("run_info") != dict(run_info):
                raise ResumeIncompatibleError("resume RNG or runtime information does not match")
            paths = metadata.get("paths")
            if (
                not isinstance(paths, list)
                or not paths
                or any(not isinstance(item, str) or not item for item in paths)
                or paths != sorted(paths)
                or len(paths) != len(set(paths))
            ):
                raise ResumeCorruptError("invalid resume adapter path inventory")
            if paths != sorted(template.params):
                raise ResumeIncompatibleError("resume adapter paths do not match the initialized model")
            specs = metadata.get("arrays")
            if not isinstance(specs, dict):
                raise ResumeCorruptError("resume array inventory is missing")
            entries = [_entry_fields(template, index, path) for index, path in enumerate(paths)]
            names = {name for entry in entries for name in entry}
            if set(specs) != names or set(archive.files) != names | {"__metadata__", "__complete__"}:
                raise ResumeCorruptError("resume array inventory does not match its contents")
            cursor = metadata.get("cursor")
            if not isinstance(cursor, dict):
                raise ResumeIncompatibleError("resume cursor is missing")
            update_step = _counter(cursor, "update_step")
            if _counter(cursor, "optimizer_step") != update_step or _counter(cursor, "accumulation_count") != 0:
                raise ResumeIncompatibleError("resume is not an optimizer update boundary")
            _counter(cursor, "epoch")
            _counter(cursor, "position")
            if _counter(cursor, "micro_step") >= 2**64:
                raise ResumeIncompatibleError("resume random-draw counter is out of range")

            arrays: dict[str, np.ndarray] = {}
            for index, (adapter_path, entry) in enumerate(zip(paths, entries, strict=True)):
                entry_names = _array_names(index)
                for name, expected in entry.items():
                    spec = specs[name]
                    if (
                        not isinstance(spec, dict)
                        or not isinstance(spec.get("shape"), list)
                        or any(type(n) is not int or n < 0 for n in spec["shape"])
                        or not isinstance(spec.get("dtype"), str)
                        or not isinstance(spec.get("sha256"), str)
                    ):
                        raise ResumeCorruptError(f"invalid array description for {name}")
                    # A well-described but unsupported dtype is not evidence of
                    # physical damage and must not trigger an older resume.
                    if spec["dtype"] != np.dtype(expected.dtype).str:
                        raise ResumeIncompatibleError(f"invalid shape/dtype for {name}")
                    array = archive[name]
                    if spec["shape"] != list(array.shape) or spec["dtype"] != array.dtype.str:
                        raise ResumeCorruptError(f"invalid array description for {name}")
                    if spec["sha256"] != hashlib.sha256(array.tobytes(order="C")).hexdigest():
                        raise ResumeCorruptError(f"checksum mismatch for {name}")
                    if array.dtype != np.dtype(expected.dtype) or array.shape != tuple(expected.shape):
                        raise ResumeIncompatibleError(f"invalid shape/dtype for {name}")
                    if not np.isfinite(array).all():
                        raise ResumeIncompatibleError(f"nonfinite resume array {name}")
                    arrays[name] = array
                    if (name in entry_names[4:6] or name.endswith("_absmax")) and (array < 0).any():
                        raise ResumeIncompatibleError(f"negative AdamW second moment or block scale for {adapter_path!r}")
                template_scale = np.asarray(jax.device_get(template.scales[adapter_path]), dtype=np.float32)
                if not np.array_equal(arrays[entry_names[6]], template_scale):
                    raise ResumeIncompatibleError(f"immutable adapter scale differs for {adapter_path!r}")
            return metadata, arrays
    except ResumeError:
        raise
    except (zipfile.BadZipFile, EOFError, ValueError, KeyError, TypeError, UnicodeError, AttributeError, OverflowError, struct.error, zlib.error) as exc:
        raise ResumeCorruptError(f"cannot read complete resume snapshot {path!s}: {exc}") from exc
    except OSError as exc:
        # Missing files, permissions, and device I/O errors are not proof that
        # bytes on disk are corrupt.  Do not fall back on those failures.
        raise ResumeError(f"cannot read complete resume snapshot {path!s}: {exc}") from exc


def _is_missing(error: ResumeError) -> bool:
    return isinstance(error.__cause__, FileNotFoundError)


def _file_digest(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def reconcile_resume_generations(
    path: str | os.PathLike[str],
    *,
    template: TrainState,
    fingerprints: Mapping[str, str],
    run_info: Mapping[str, Any],
) -> None:
    """Finish or discard an interrupted generation transaction under the lock.

    A pending file identical to latest was staged before the latest rename and
    must not replace the older previous generation.  If latest differs, the
    latest rename committed and pending is its immediate predecessor.  A
    physically corrupt latest is left for the explicit recovery path instead.
    """
    latest = Path(path)
    pending = pending_resume_path(latest)
    if not pending.exists():
        return
    check = dict(template=template, fingerprints=fingerprints, run_info=run_info)
    try:
        _read_checked_snapshot(latest, **check)
    except ResumeCorruptError:
        return
    except ResumeError as exc:
        if _is_missing(exc):
            return
        raise
    try:
        _read_checked_snapshot(pending, **check)
    except ResumeCorruptError as exc:
        # Latest and the stable previous are untouched.  A damaged staging copy
        # cannot be promoted and must not block future correct saves.
        print(f"h3x: discarding corrupt pending snapshot {pending}: {exc}", file=sys.stderr, flush=True)
        pending.unlink()
        _sync_parent(pending)
        return
    if _file_digest(latest) == _file_digest(pending):
        pending.unlink()
        _sync_parent(pending)
    else:
        os.replace(pending, previous_resume_path(latest))
        _sync_parent(latest)


def save_resume(
    path: str | os.PathLike[str],
    state: TrainState,
    *,
    fingerprints: Mapping[str, str],
    run_info: Mapping[str, Any],
) -> None:
    """Save a complete boundary, retaining the prior intact latest generation.

    The caller must hold its run directory lock.  An aborted write never rotates
    an incomplete file into either generation.  ``fingerprints`` and
    ``run_info`` are compared exactly by ``load_resume``.  Partial gradient
    accumulation is not serializable.
    """
    if not isinstance(fingerprints, Mapping) or not fingerprints:
        raise ResumeError("fingerprints must be a nonempty mapping")
    if any(not isinstance(k, str) or not isinstance(v, str) or not k or not v for k, v in fingerprints.items()):
        raise ResumeError("fingerprint names and values must be nonempty strings")
    if not isinstance(run_info, Mapping):
        raise ResumeError("run_info must be a mapping")
    paths, arrays = _snapshot_arrays(state)
    specs = {
        name: {
            "shape": list(array.shape),
            "dtype": array.dtype.str,
            "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
        }
        for name, array in arrays.items()
    }
    metadata = {
        "format": _FORMAT,
        "version": _QUANTIZED_VERSION if state.optimizer == "adamw8bit" else _VERSION,
        "complete": True,
        "paths": paths,
        "arrays": specs,
        "fingerprints": dict(fingerprints),
        "run_info": dict(run_info),
        "cursor": {
            "update_step": state.update_step,
            "optimizer_step": state.update_step,
            "epoch": state.epoch,
            "position": state.position,
            "micro_step": state.micro_step,
            "accumulation_count": 0,
        },
    }
    try:
        metadata_bytes = _canonical_json(metadata)
    except (TypeError, ValueError) as exc:
        raise ResumeError("resume metadata must be finite JSON data") from exc
    if len(metadata_bytes) > _METADATA_LIMIT:
        raise ResumeError("resume metadata is unexpectedly large")
    archive = dict(arrays)
    archive["__metadata__"] = np.frombuffer(metadata_bytes, dtype=np.uint8)
    archive["__complete__"] = np.frombuffer(_COMPLETE, dtype=np.uint8)

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    check = dict(template=state, fingerprints=fingerprints, run_info=run_info)
    reconcile_resume_generations(destination, **check)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent))
    try:
        file = os.fdopen(fd, "wb")
        fd = -1
        with file:
            np.savez(file, **archive)
            file.flush()
            os.fsync(file.fileno())
        _read_checked_snapshot(temporary, **check)
        try:
            _read_checked_snapshot(destination, **check)
            latest_intact = True
        except ResumeCorruptError as exc:
            latest_intact = False
            print(
                f"h3x: latest snapshot {destination} is corrupt; preserving the previous generation: {exc}",
                file=sys.stderr,
                flush=True,
            )
        except ResumeError as exc:
            if not _is_missing(exc):
                raise
            latest_intact = False

        pending = pending_resume_path(destination)
        if latest_intact:
            _copy_atomically(destination, pending, verify=lambda candidate: _read_checked_snapshot(candidate, **check))
        os.replace(temporary, destination)
        _sync_parent(destination)
        if latest_intact:
            os.replace(pending, previous_resume_path(destination))
            _sync_parent(destination)
        elif pending.exists():
            # If a former latest was corrupt while a valid old-latest staging
            # copy existed, complete that transaction after the new commit.
            reconcile_resume_generations(destination, **check)
    finally:
        if fd >= 0:
            os.close(fd)
        _discard_temporary(temporary)


def load_resume(
    path: str | os.PathLike[str],
    *,
    template: TrainState,
    fingerprints: Mapping[str, str],
    run_info: Mapping[str, Any],
    device: Any = None,
) -> TrainState:
    """Strictly load one completed compatible snapshot into a template shape.

    This function never silently falls back.  ``load_resume_recovering`` is the
    explicit recovery-aware variant.  The caller additionally validates the
    cursor against its dataset and accumulation policy.
    """
    metadata, arrays = _read_checked_snapshot(path, template=template, fingerprints=fingerprints, run_info=run_info)
    params: dict[str, tuple[Any, Any]] = {}
    first: dict[str, tuple[Any, Any]] = {}
    second: dict[str, tuple[Any, Any]] = {}
    scales: dict[str, Any] = {}
    for index, adapter_path in enumerate(metadata["paths"]):
        values = []
        for name in _array_names(index):
            value = jax.device_put(arrays[name], device)
            scale_name = name + "_absmax"
            if scale_name in arrays:
                value = QuantizedMoment(value, jax.device_put(arrays[scale_name], device))
            values.append(value)
        params[adapter_path] = (values[0], values[1])
        first[adapter_path] = (values[2], values[3])
        second[adapter_path] = (values[4], values[5])
        scales[adapter_path] = values[6]
    cursor = metadata["cursor"]
    return TrainState(
        params=params,
        exp_avg=first,
        exp_avg_sq=second,
        scales=scales,
        update_step=_counter(cursor, "update_step"),
        epoch=_counter(cursor, "epoch"),
        position=_counter(cursor, "position"),
        micro_step=_counter(cursor, "micro_step"),
        accumulation_count=0,
        optimizer=template.optimizer,
    )


def load_resume_recovering(
    path: str | os.PathLike[str],
    *,
    template: TrainState,
    fingerprints: Mapping[str, str],
    run_info: Mapping[str, Any],
    device: Any = None,
) -> tuple[TrainState, Path | None]:
    """Load latest, or an intact predecessor *only* if latest is corrupt.

    A missing/inaccessible file, unsupported schema, mismatched fingerprint,
    runtime, adapter, or cursor is an error, not a reason to rewind.  The
    returned second value identifies the recovered generation; no file is
    modified here.  A pending old-latest is newer than the stable previous.
    """
    check = dict(template=template, fingerprints=fingerprints, run_info=run_info, device=device)
    try:
        return load_resume(path, **check), None
    except ResumeCorruptError as latest_error:
        failed: list[str] = []
        for candidate in (pending_resume_path(path), previous_resume_path(path)):
            try:
                state = load_resume(candidate, **check)
            except ResumeCorruptError as exc:
                failed.append(f"{candidate}: {exc}")
                continue
            except ResumeIncompatibleError as exc:
                raise ResumeIncompatibleError(
                    f"latest snapshot {path!s} is corrupt, but previous generation {candidate} is incompatible: {exc}"
                ) from exc
            except ResumeError as exc:
                if _is_missing(exc):
                    continue
                raise
            detail = f"; unusable pending generation: {'; '.join(failed)}" if failed else ""
            print(
                f"h3x: latest snapshot {path!s} is physically corrupt ({latest_error}); "
                f"recovering previous generation {candidate} at update {state.update_step}{detail}",
                file=sys.stderr,
                flush=True,
            )
            return state, candidate
        if failed:
            raise ResumeCorruptError(f"{latest_error}; no intact previous generation: {'; '.join(failed)}") from latest_error
        raise


def restore_resume_generation(
    path: str | os.PathLike[str],
    source: str | os.PathLike[str],
    *,
    template: TrainState,
    fingerprints: Mapping[str, str],
    run_info: Mapping[str, Any],
) -> None:
    """Atomically restore an already validated predecessor under the run lock."""
    destination, source_path = Path(path), Path(source)
    check = dict(template=template, fingerprints=fingerprints, run_info=run_info)
    _copy_atomically(source_path, destination, verify=lambda candidate: _read_checked_snapshot(candidate, **check))
    print(f"h3x: restored {destination} from {source_path}", file=sys.stderr, flush=True)

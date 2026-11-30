"""Bounded staging of frozen, host-backed model weights.

The store never builds a device pytree for the whole checkpoint.  A prefix,
block, or tail is placed as a dynamic JIT argument, waited on, used, and then
released after its consumer finishes. Optionally, one next block can be
staged while the current kernel runs. A bounded set of blocks can be kept
resident.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import operator
from time import perf_counter_ns as _clock_ns
from typing import Any, Callable, Mapping

import jax
import numpy as np


__all__ = ["MemoryMetrics", "select_device"]


@dataclass(frozen=True)
class MemoryMetrics:
    """Snapshot of runtime bookkeeping and the backend's own allocator stats.

    Byte counters are *logical requested bytes*, not measured PCIe traffic or
    an allocation census.  They count pytree leaves, including aliases more
    than once, and omit batch, adapters, gradients, compiler workspaces,
    allocator slack, and the single device-resident invariant state template.
    Checkpoint counters measure the stored boundary data: hidden states for
    shared-invariant checkpoints, or the full state for fallback checkpoints.
    ``checkpoint_saved_bytes`` includes device checkpoints if host
    checkpointing is disabled; ``checkpoint_reloaded_bytes`` counts only
    host-to-device restore requests.  On a CPU these are not PCIe copies.
    Peaks and counters are since construction or ``reset_memory_metrics``.
    ``backend_memory_stats`` is JAX's unmodified device allocator report, if
    available; in particular, its peak is not reset by this runtime.
    """

    device: str
    platform: str
    checkpoint_storage: str
    block_count: int
    configured_resident_blocks: int
    resident_block_indices: tuple[int, ...]
    resident_base_bytes: int
    peak_resident_base_bytes: int
    pinned_host_base_bytes: int
    active_weight_stage: str | None
    active_swap_bytes: int
    peak_active_swap_bytes: int
    peak_in_flight_swap_slots: int
    peak_live_block_count: int
    base_device_put_bytes: Mapping[str, int]
    base_device_put_count: Mapping[str, int]
    resident_evictions: int
    live_checkpoint_bytes: int
    peak_checkpoint_bytes: int
    checkpoint_saved_bytes: int
    checkpoint_reloaded_bytes: int
    backend_memory_stats: Mapping[str, Any] | None

    def as_dict(self) -> dict[str, Any]:
        """Return a detached, serializable-by-convention dictionary snapshot."""
        return asdict(self)


def select_device(device: Any = None) -> Any:
    """Select one *local* JAX device.

    ``None`` selects the first device of JAX's default backend.  A JAX device,
    an ordinal on that backend, or a string such as ``'cpu'``, ``'gpu:0'`` or
    ``'tpu:0'`` is accepted.  String ordinals are local to the named backend;
    ``cuda`` and ``rocm`` are aliases for JAX's ``gpu`` backend.  Remote
    devices are rejected because this scheduler relies on local host staging.
    """
    if device is None:
        devices = jax.local_devices()
        if not devices:
            raise RuntimeError("JAX reported no local devices")
        return devices[0]

    if isinstance(device, str):
        parts = device.lower().split(":")
        if len(parts) > 2 or not parts[0]:
            raise ValueError(f"invalid device specification {device!r}")
        backend = {"cuda": "gpu", "rocm": "gpu"}.get(parts[0], parts[0])
        if backend not in {"cpu", "gpu", "tpu"}:
            raise ValueError(f"unknown JAX backend in device specification {device!r}")
        if len(parts) == 2 and (not parts[1].isascii() or not parts[1].isdigit()):
            raise ValueError(f"invalid local device ordinal in {device!r}")
        ordinal = int(parts[1]) if len(parts) == 2 else 0
        try:
            devices = jax.local_devices(backend=backend)
        except RuntimeError as error:
            raise ValueError(f"JAX backend {backend!r} is unavailable") from error
        if ordinal >= len(devices):
            raise ValueError(f"no local {backend} device at ordinal {ordinal}")
        return devices[ordinal]

    if isinstance(device, bool):
        raise TypeError("device must be a JAX device, local ordinal, or backend string")
    try:
        ordinal = operator.index(device)
    except TypeError:
        ordinal = None
    if ordinal is not None:
        devices = jax.local_devices()
        if ordinal < 0 or ordinal >= len(devices):
            raise ValueError(f"no local default-backend device at ordinal {ordinal}")
        return devices[ordinal]

    platform = getattr(device, "platform", None)
    if not isinstance(platform, str):
        raise TypeError("device must be a JAX device, local ordinal, or backend string")
    try:
        devices = jax.local_devices(backend=platform)
    except RuntimeError as error:
        raise ValueError(f"device backend {platform!r} is unavailable") from error
    if device not in devices:
        raise ValueError(f"device {device!r} is not local to this process")
    return device


def _block_until_ready(tree: Any) -> None:
    """Wait on every array result, without trying to place float0 on a device."""
    for leaf in jax.tree_util.tree_leaves(tree):
        wait = getattr(leaf, "block_until_ready", None)
        if wait is not None:
            wait()


def _tree_nbytes(tree: Any) -> int:
    """Logical leaf bytes; intentionally does not deduplicate shared buffers."""
    total = 0
    for leaf in jax.tree_util.tree_leaves(tree):
        nbytes = getattr(leaf, "nbytes", None)
        if nbytes is not None:
            total += int(nbytes)
        elif isinstance(leaf, (bool, int, float, complex, np.generic)):
            total += int(np.asarray(leaf).nbytes)
    return total


def _validate_host_weights(weights: Any, stage: str) -> None:
    # A checkpoint is a host NumPy pytree.  In particular, never silently
    # device_get a supposedly frozen checkpoint that was already on a GPU.
    for leaf in jax.tree_util.tree_leaves(weights):
        if not isinstance(leaf, (np.ndarray, np.generic, bool, int, float, complex)):
            raise TypeError(
                f"checkpoint {stage} must contain host NumPy arrays/scalars, "
                f"not {type(leaf).__name__}"
            )


def _backend_memory_stats(device: Any) -> Mapping[str, Any] | None:
    try:
        stats = device.memory_stats()
    except (AttributeError, NotImplementedError, RuntimeError):
        return None
    return None if stats is None else dict(stats)


_TIMING_PHASES = ("cold", "steady", "outside_step")
_TIMING_EVENTS = (
    "weight_read",
    "weight_device_put",
    "weight_device_wait",
    "weight_release_wait",
    "resident_eviction_wait",
    "resident_clear_wait",
    "input_device_put",
    "input_device_wait",
    "checkpoint_save_to_host",
    "checkpoint_restore_device_put",
    "checkpoint_restore_device_wait",
    "stage_dispatch",
    "stage_wait",
)


@dataclass
class _Duration:
    count: int = 0
    total_ns: int = 0

    def add(self, duration_ns: int) -> None:
        self.count += 1
        self.total_ns += duration_ns

    def snapshot(self) -> dict[str, Any]:
        return {"count": self.count, "total_seconds": self.total_ns / 1e9}


@dataclass
class _StepDuration(_Duration):
    failures: int = 0

    def snapshot(self) -> dict[str, Any]:
        return {**super().snapshot(), "failures": self.failures}


@dataclass
class _StageDuration:
    count: int = 0
    dispatch_ns: int = 0
    wait_ns: int = 0

    def add(self, dispatch_ns: int, wait_ns: int) -> None:
        self.count += 1
        self.dispatch_ns += dispatch_ns
        self.wait_ns += wait_ns

    def snapshot(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "dispatch_seconds": self.dispatch_ns / 1e9,
            "wait_seconds": self.wait_ns / 1e9,
            "total_seconds": (self.dispatch_ns + self.wait_ns) / 1e9,
        }


class _RuntimeTimings:
    """Opt-in host wall-clock aggregates, sampled only at existing boundaries."""

    def __init__(self) -> None:
        self._seen_step = False
        # Keep only the most recent JIT wrapper for each stage.  In particular,
        # a changed loss callable creates a new finish kernel and a new first.
        self._seen_kernels: dict[str, Callable] = {}
        self._phase = "outside_step"
        self.reset()

    def reset(self) -> None:
        # Resetting observations must not pretend already-used kernels are cold.
        self._steps = {phase: _StepDuration() for phase in ("cold", "steady")}
        self._events: dict[str, dict[str, dict[str, _Duration]]] = {
            event: {} for event in _TIMING_EVENTS
        }
        self._stages: dict[str, dict[str, _StageDuration]] = {}

    def begin_step(self) -> int:
        self._phase = "steady" if self._seen_step else "cold"
        self._seen_step = True
        return _clock_ns()

    def end_step(self, started: int, success: bool) -> None:
        elapsed = _clock_ns() - started
        step = self._steps[self._phase]
        step.add(elapsed)
        step.failures += int(not success)
        self._phase = "outside_step"

    def record(self, event: str, label: str, elapsed_ns: int) -> None:
        phases = self._events[event].setdefault(label, {})
        phases.setdefault(self._phase, _Duration()).add(elapsed_ns)

    def record_stage(
        self, label: str, kernel: Callable, dispatch_ns: int, wait_ns: int
    ) -> None:
        first = self._seen_kernels.get(label) is not kernel
        self._seen_kernels[label] = kernel
        durations = self._stages.setdefault(
            label, {"first": _StageDuration(), "later": _StageDuration()}
        )
        durations["first" if first else "later"].add(dispatch_ns, wait_ns)
        # The event view also partitions every stage by the top-level step.
        self.record("stage_dispatch", label, dispatch_ns)
        self.record("stage_wait", label, wait_ns)

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "unit": "seconds",
            "steps": {phase: value.snapshot() for phase, value in self._steps.items()},
            "events": {
                event: {
                    label: {
                        phase: phases.get(phase, _Duration()).snapshot() for phase in _TIMING_PHASES
                    }
                    for label, phases in labels.items()
                }
                for event, labels in self._events.items()
            },
            "stages": {
                label: {phase: value.snapshot() for phase, value in phases.items()}
                for label, phases in self._stages.items()
            },
        }


def _device_put_and_wait(
    tree: Any, device: Any, timings: _RuntimeTimings | None, kind: str, label: str
) -> Any:
    """Time an existing put and its existing barrier, never adding a barrier."""
    if timings is None:
        result = jax.device_put(tree, device)
        _block_until_ready(result)
        return result
    started = _clock_ns()
    result = jax.device_put(tree, device)
    dispatched = _clock_ns()
    _block_until_ready(result)
    ready = _clock_ns()
    timings.record(f"{kind}_device_put", label, dispatched - started)
    timings.record(f"{kind}_device_wait", label, ready - dispatched)
    return result


class _WeightStore:
    """Own one active slot, one optional prefetch slot and a bounded resident set."""

    def __init__(
        self,
        checkpoint: Any,
        block_indices: tuple[int, ...],
        resident_blocks: int,
        device: Any,
        timings: _RuntimeTimings | None = None,
        *,
        prefetch_weights: bool = False,
        pinned_host_blocks: int = 0,
    ) -> None:
        self.checkpoint = checkpoint
        self.block_indices = block_indices
        self.device = device
        self._timings = timings
        self._prefetch_enabled = prefetch_weights
        self.resident_limit = resident_blocks
        self._eligible = frozenset(block_indices[:resident_blocks])
        self._pinned_indices = frozenset(block_indices[resident_blocks:resident_blocks + pinned_host_blocks])
        self._pinned: dict[int, Any] = {}
        self._pinned_bytes = 0
        if self._pinned_indices:
            single_device = (
                jax.sharding.make_single_device_sharding
                if hasattr(jax.sharding, "make_single_device_sharding")
                else jax.sharding.SingleDeviceSharding
            )
            self._device_sharding = single_device(device)
            self._pinned_sharding = self._device_sharding.with_memory_kind("pinned_host")
        # Ordered by most recent use.  Values are (device pytree, logical bytes).
        self._resident: OrderedDict[int, tuple[Any, int]] = OrderedDict()
        self._resident_bytes = 0
        # (stage, index, weights, is_resident, logical bytes)
        self._active: tuple[str, int | None, Any, bool, int] | None = None
        self._pending = None
        self.reset_metrics()

    def reset_metrics(self) -> None:
        self._put_bytes = {"prefix": 0, "block": 0, "tail": 0}
        self._put_count = {"prefix": 0, "block": 0, "tail": 0}
        self._evictions = 0
        self._peak_resident_bytes = self._resident_bytes
        self._peak_swap_bytes = self._active_swap_bytes()
        self._peak_slots = int(self._active is not None and not self._active[3])
        self._peak_live_blocks = self._live_blocks()

    def _active_swap_bytes(self) -> int:
        if self._active is None or self._active[3]:
            return 0
        return self._active[4]

    def _live_blocks(self) -> int:
        count = len(self._resident)
        if self._active is not None and self._active[0] == "block" and not self._active[3]:
            count += 1
        return count

    def _evict_for_streamed_block(self) -> None:
        # With N > 1, do not let the resident set plus the streamed block
        # become all N blocks at once.  This matters when the requested
        # resident limit is N-1; the LRU block is reloaded later if needed.
        if len(self.block_indices) <= 1:
            return
        while len(self._resident) >= len(self.block_indices) - 1:
            index, entry = self._resident.popitem(last=False)
            try:
                started = _clock_ns() if self._timings is not None else 0
                _block_until_ready(entry[0])
                if self._timings is not None:
                    self._timings.record(
                        "resident_eviction_wait", f"block.{index}", _clock_ns() - started
                    )
            finally:
                self._resident_bytes -= entry[1]
                self._evictions += 1
                del entry

    def _block_source(self, index: int) -> tuple[Any, Any]:
        if index in self._pinned:
            return self._pinned[index], self._device_sharding
        source = self.checkpoint.block(index)
        _validate_host_weights(source, "block")
        if index not in self._pinned_indices:
            return source, self.device
        pinned = jax.device_put(source, self._pinned_sharding)
        _block_until_ready(pinned)
        release_online = getattr(self.checkpoint, "release_online_weights", None)
        if release_online is not None:
            release_online(source)
        self._pinned[index] = pinned
        self._pinned_bytes += _tree_nbytes(pinned)
        return pinned, self._device_sharding

    def prefetch_block(self, index: int) -> None:
        if not self._prefetch_enabled or index in self._eligible:
            return
        if self._pending is not None or self.resident_limit >= len(self.block_indices) - 2:
            return
        label = f"block.{index}"
        started = _clock_ns() if self._timings is not None else 0
        source, target = self._block_source(index)
        if self._timings is not None:
            self._timings.record("weight_read", label, _clock_ns() - started)
        nbytes = _tree_nbytes(source)
        started = _clock_ns() if self._timings is not None else 0
        weights = jax.device_put(source, target)
        self._pending = (index, weights, nbytes, source)
        if self._timings is not None:
            self._timings.record("weight_device_put", label, _clock_ns() - started)
        self._put_bytes["block"] += nbytes
        self._put_count["block"] += 1
        self._peak_slots = max(self._peak_slots, 1 + int(self._active_swap_bytes() > 0))
        self._peak_swap_bytes = max(self._peak_swap_bytes, self._active_swap_bytes() + nbytes)
        self._peak_live_blocks = max(self._peak_live_blocks, self._live_blocks() + 1)

    def drain_prefetch(self) -> None:
        if self._pending is not None:
            pending, self._pending = self._pending, None
            _block_until_ready(pending[1])

    def acquire(
        self, stage: str, index: int | None = None, *, timing_stage: str | None = None
    ) -> Any:
        if self._active is not None:
            raise RuntimeError("the single weight staging slot is already in use")
        if stage == "block":
            if index not in self.block_indices:
                raise KeyError(f"unknown checkpoint block {index!r}")
        elif stage not in {"prefix", "tail"} or index is not None:
            raise ValueError(f"invalid weight stage {stage!r}, index {index!r}")
        label = timing_stage or (f"block.{index}" if stage == "block" else stage)

        is_resident = stage == "block" and index in self._eligible
        if self._pending is not None and stage == "block" and index == self._pending[0]:
            pending, self._pending = self._pending, None
            _, weights, nbytes, _ = pending
            started = _clock_ns() if self._timings is not None else 0
            _block_until_ready(weights)
            if self._timings is not None:
                self._timings.record("weight_device_wait", label, _clock_ns() - started)
        elif is_resident and index in self._resident:
            weights, nbytes = self._resident[index]
            self._resident.move_to_end(index)
        else:
            if stage == "block" and not is_resident:
                self._evict_for_streamed_block()
            started = _clock_ns() if self._timings is not None else 0
            target = self.device
            if stage == "block":
                host_weights, target = self._block_source(index)
            elif stage == "prefix":
                host_weights = self.checkpoint.prefix()
            else:
                host_weights = self.checkpoint.tail()
            if stage != "block":
                _validate_host_weights(host_weights, stage)
            if self._timings is not None:
                self._timings.record("weight_read", label, _clock_ns() - started)
            nbytes = _tree_nbytes(host_weights)
            # Finish H2D before using/releasing the mmap-backed source.
            weights = _device_put_and_wait(host_weights, target, self._timings, "weight", label)
            self._put_bytes[stage] += nbytes
            self._put_count[stage] += 1
            if is_resident:
                self._resident[index] = (weights, nbytes)
                self._resident_bytes += nbytes
                self._peak_resident_bytes = max(self._peak_resident_bytes, self._resident_bytes)
            del host_weights

        self._active = (stage, index, weights, is_resident, nbytes)
        if not is_resident:
            self._peak_swap_bytes = max(self._peak_swap_bytes, nbytes)
            self._peak_slots = max(self._peak_slots, 1)
        self._peak_live_blocks = max(self._peak_live_blocks, self._live_blocks())
        return weights

    def release(self, *, timing_stage: str | None = None) -> None:
        if self._active is None:
            raise RuntimeError("no weight stage is active")
        entry = self._active
        try:
            started = _clock_ns() if self._timings is not None else 0
            _block_until_ready(entry[2])
            if self._timings is not None:
                stage, index = entry[:2]
                label = timing_stage or (f"block.{index}" if stage == "block" else stage)
                self._timings.record("weight_release_wait", label, _clock_ns() - started)
        finally:
            self._active = None
            del entry

    def clear_residents(self) -> None:
        if self._active is not None:
            raise RuntimeError("cannot clear resident weights while a stage is active")
        try:
            for index, (weights, _) in self._resident.items():
                started = _clock_ns() if self._timings is not None else 0
                _block_until_ready(weights)
                if self._timings is not None:
                    self._timings.record(
                        "resident_clear_wait", f"block.{index}", _clock_ns() - started
                    )
        finally:
            self._resident.clear()
            self._resident_bytes = 0

    def snapshot(
        self,
        *,
        checkpoint_storage: str,
        live_checkpoint_bytes: int,
        peak_checkpoint_bytes: int,
        checkpoint_saved_bytes: int,
        checkpoint_reloaded_bytes: int,
    ) -> MemoryMetrics:
        if self._active is None:
            active_stage = None
        elif self._active[0] == "block":
            active_stage = f"block.{self._active[1]}"
        else:
            active_stage = self._active[0]
        return MemoryMetrics(
            device=str(self.device),
            platform=str(self.device.platform),
            checkpoint_storage=checkpoint_storage,
            block_count=len(self.block_indices),
            configured_resident_blocks=self.resident_limit,
            resident_block_indices=tuple(self._resident),
            resident_base_bytes=self._resident_bytes,
            peak_resident_base_bytes=self._peak_resident_bytes,
            pinned_host_base_bytes=self._pinned_bytes,
            active_weight_stage=active_stage,
            active_swap_bytes=self._active_swap_bytes(),
            peak_active_swap_bytes=self._peak_swap_bytes,
            peak_in_flight_swap_slots=self._peak_slots,
            peak_live_block_count=self._peak_live_blocks,
            base_device_put_bytes=dict(self._put_bytes),
            base_device_put_count=dict(self._put_count),
            resident_evictions=self._evictions,
            live_checkpoint_bytes=live_checkpoint_bytes,
            peak_checkpoint_bytes=peak_checkpoint_bytes,
            checkpoint_saved_bytes=checkpoint_saved_bytes,
            checkpoint_reloaded_bytes=checkpoint_reloaded_bytes,
            backend_memory_stats=_backend_memory_stats(self.device),
        )

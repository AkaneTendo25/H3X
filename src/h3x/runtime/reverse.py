"""Explicit blockwise forward and reverse for a host-backed FL2VA model.

Only inputs to blocks are checkpointed.  For FL2VA, each checkpoint contains
only hidden states; the other state leaves share one device-resident template.
The reverse pass reloads one frozen block, recomputes it, immediately applies
its local VJP, waits for all results, and releases the block.  In particular,
no pullback closure or activation residual containing weights from multiple
blocks survives a stage.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
import operator
import threading
from time import perf_counter_ns as _clock_ns
from typing import Any, Callable

import jax
import numpy as np

from .swap import (
    MemoryMetrics,
    _RuntimeTimings,
    _WeightStore,
    _block_until_ready,
    _device_put_and_wait,
    _tree_nbytes,
    select_device,
)


__all__ = ["SwappedModel"]

_NO_LOSS_INPUTS = object()


def _path_parts(key: Any) -> tuple[str, ...]:
    if isinstance(key, str):
        parts = tuple(key.split("."))
        if not all(parts):
            raise ValueError(f"invalid empty component in adapter path {key!r}")
        return parts
    if isinstance(key, bool):
        raise TypeError("boolean adapter path components are not supported")
    try:
        return (str(operator.index(key)),)
    except TypeError as error:
        raise TypeError(f"adapter path component {key!r} must be a string or integer") from error


def _owner(path: tuple[str, ...], known_blocks: frozenset[int]) -> int | None:
    if not path:
        return None
    if path[0] != "blocks":
        raise ValueError(
            "all adapter parameters must be under a blocks.N path; "
            f"got {'.'.join(path)!r}. Prefix and tail adapters are not supported"
        )
    if len(path) == 1:
        return None
    text = path[1]
    if not text.isascii() or not text.isdigit() or (len(text) > 1 and text[0] == "0"):
        raise ValueError(f"invalid block index in adapter path {'.'.join(path)!r}")
    index = int(text)
    if index not in known_blocks:
        raise ValueError(f"adapter path {'.'.join(path)!r} refers to absent block {index}")
    return index


def _mapping_like(template: Mapping[Any, Any], items: list[tuple[Any, Any]]) -> Any:
    if isinstance(template, defaultdict):
        return type(template)(template.default_factory, items)
    try:
        return type(template)(items)
    except (TypeError, ValueError) as error:
        raise TypeError(f"cannot reconstruct adapter mapping {type(template).__name__}") from error


def _sequence_like(template: Any, values: list[Any]) -> Any:
    if isinstance(template, list):
        return type(template)(values)
    if hasattr(template, "_fields"):  # namedtuple
        return type(template)(*values)
    return type(template)(values)


def _partition_adapters(adapters: Any, block_indices: tuple[int, ...]) -> dict[int, Any]:
    """Prune a path-keyed adapter mapping to one structurally compatible slice.

    Flat module paths (the checkpoint/adapter convention) and a nested
    ``{'blocks': {'0': ...}}`` or ``{'blocks': [...]}`` are supported.  Once a
    block is identified, its arbitrary registered pytree is left intact.
    """
    if adapters is None:
        return {}
    if not isinstance(adapters, Mapping):
        raise TypeError("adapters must be a mapping keyed by blocks.N paths, or None")
    known = frozenset(block_indices)

    def split(node: Any, path: tuple[str, ...]) -> dict[int, Any]:
        index = _owner(path, known)
        if index is not None:
            return {index: node}
        if node is None:
            return {}
        if isinstance(node, Mapping):
            grouped: dict[int, list[tuple[Any, Any]]] = {}
            for key, child in node.items():
                for owner, subtree in split(child, path + _path_parts(key)).items():
                    grouped.setdefault(owner, []).append((key, subtree))
            return {owner: _mapping_like(node, items) for owner, items in grouped.items()}
        if path == ("blocks",) and isinstance(node, (list, tuple)):
            grouped_sequences: dict[int, Any] = {}
            for position, child in enumerate(node):
                if position not in known:
                    if not jax.tree_util.tree_leaves(child):
                        continue
                    raise ValueError(f"adapter list refers to absent block {position}")
                for owner, subtree in split(child, path + (str(position),)).items():
                    values = [None] * len(node)
                    values[position] = subtree
                    grouped_sequences[owner] = _sequence_like(node, values)
            return grouped_sequences
        raise TypeError("adapter values outside a blocks.N path must be mappings or a blocks sequence")

    return split(adapters, ())


def _merge_adapter_grads(
    template: Any, pieces: dict[int, Any], block_indices: tuple[int, ...]
) -> Any:
    """Restore the original adapter pytree, including empty/None branches."""
    known = frozenset(block_indices)

    def merge(node: Any, path: tuple[str, ...], branches: dict[int, Any]) -> Any:
        if not branches:
            if not jax.tree_util.tree_leaves(node):
                return node
            raise RuntimeError(f"no gradient was produced for adapter path {'.'.join(path)!r}")
        index = _owner(path, known)
        if index is not None:
            if set(branches) != {index}:
                raise RuntimeError(f"inconsistent block gradients for adapter path {'.'.join(path)!r}")
            return branches[index]
        if isinstance(node, Mapping):
            items = []
            for key, child in node.items():
                child_branches = {
                    owner: grad[key] for owner, grad in branches.items() if key in grad
                }
                items.append((key, merge(child, path + _path_parts(key), child_branches)))
            return _mapping_like(node, items)
        if path == ("blocks",) and isinstance(node, (list, tuple)):
            values = []
            for position, child in enumerate(node):
                child_branches = {
                    owner: grad[position]
                    for owner, grad in branches.items()
                    if grad[position] is not None
                }
                values.append(merge(child, path + (str(position),), child_branches))
            return _sequence_like(node, values)
        raise RuntimeError(f"cannot merge adapter gradients at {'.'.join(path)!r}")

    return merge(template, (), pieces)


def _is_inexact(primal: Any) -> bool:
    dtype = getattr(primal, "dtype", None)
    if dtype is None:
        dtype = np.asarray(primal).dtype
    return bool(jax.dtypes.issubdtype(dtype, np.inexact))


def _pack_cotangent(cotangent: Any, primal: Any) -> Any:
    """Keep inexact cotangents, encoding nondifferentiable leaves as None.

    JAX's float0 is a zero-byte NumPy dtype, not an ordinary device array.  It
    need not travel between separately jitted kernels.  Encoding it here also
    avoids accidentally applying arithmetic or device_put to a float0 leaf.
    """
    def pack(grad: Any, value: Any) -> Any:
        if value is None or not _is_inexact(value):
            return None
        return grad

    return jax.tree_util.tree_map(pack, cotangent, primal, is_leaf=lambda x: x is None)


def _unpack_cotangent(packed: Any, primal: Any) -> Any:
    def unpack(grad: Any, value: Any) -> Any:
        if value is None:
            return None
        if _is_inexact(value):
            if grad is None:
                raise TypeError("a differentiable state/adapter leaf is missing its cotangent")
            return grad
        shape = getattr(value, "shape", ())
        return np.zeros(shape, dtype=jax.dtypes.float0)

    return jax.tree_util.tree_map(unpack, packed, primal, is_leaf=lambda x: x is None)


def _same_pytree_objects(left: Any, right: Any) -> bool:
    """Compare static structure and leaf identities without inspecting array values."""
    left_leaves, left_tree = jax.tree_util.tree_flatten(left)
    right_leaves, right_tree = jax.tree_util.tree_flatten(right)
    return (
        left_tree == right_tree
        and len(left_leaves) == len(right_leaves)
        and all(a is b for a, b in zip(left_leaves, right_leaves))
    )


def _hidden_state_template(state: Any) -> Any | None:
    """Remove hidden states only when a functional, lossless replace is available."""
    replace = getattr(state, "replace", None)
    if not callable(replace) or not hasattr(state, "hidden_states"):
        return None
    try:
        template = replace(hidden_states=None)
        if not hasattr(template, "hidden_states") or template.hidden_states is not None:
            return None
        rebuilt = template.replace(hidden_states=state.hidden_states)
    except (AttributeError, TypeError, ValueError):
        return None
    if not _same_pytree_objects(state, rebuilt):
        return None
    # The hidden value must actually be a dynamic subtree of the state, and
    # removing it must leave all other dynamic leaves untouched.  This also
    # keeps unusual replace methods or static hidden metadata on the safe path.
    state_leaves = jax.tree_util.tree_leaves(state)
    template_leaves = jax.tree_util.tree_leaves(template)
    hidden_leaves = jax.tree_util.tree_leaves(state.hidden_states)
    if len(state_leaves) != len(template_leaves) + len(hidden_leaves):
        return None
    if sorted(map(id, state_leaves)) != sorted(map(id, template_leaves + hidden_leaves)):
        return None
    return template


def _matches_state_template(template: Any, state: Any) -> bool:
    """Check that this exact boundary can be reconstructed without array copies."""
    try:
        rebuilt = template.replace(hidden_states=state.hidden_states)
    except (AttributeError, TypeError, ValueError):
        return False
    return _same_pytree_objects(state, rebuilt)


def _preserves_state_invariants(state: Any, output: Any) -> bool:
    """Prove, at trace time, that non-hidden leaves are exact passthroughs."""
    template = _hidden_state_template(state)
    if template is None:
        return False
    output_template = _hidden_state_template(output)
    if output_template is None or not _same_pytree_objects(template, output_template):
        return False
    # The host dispatcher reconstructs the output this way.  In addition to
    # checking the invariants, make sure that this replace really reproduces
    # the entire output, including its hidden leaf and static metadata.
    return _matches_state_template(state, output)


def _make_block_kernels(model: Any, index: int) -> tuple[Callable, Callable]:
    # Capture only model structure and the static index, never checkpoint data.
    block = model.block

    def forward(weights: Any, adapters: Any, state: Any) -> Any:
        output = block(index, weights, adapters, state)
        if _preserves_state_invariants(state, output):
            # A one-element result says the input invariants were returned
            # verbatim.  Do not return them as additional device outputs.
            return (output.hidden_states,)
        # For arbitrary models, preserve the complete output instead of
        # assuming that fields other than hidden_states are invariant.
        return (output, None)

    def backward(weights: Any, adapters: Any, state: Any, packed_cotangent: Any) -> Any:
        frozen = jax.tree_util.tree_map(jax.lax.stop_gradient, weights)

        def local_block(local_adapters: Any, local_state: Any) -> Any:
            return block(index, frozen, local_adapters, local_state)

        # The pullback exists only inside this compiled invocation.  remat
        # keeps block-internal residuals out of the cross-block schedule.  The
        # whole state remains differentiable: sharing a primal checkpoint does
        # not justify discarding conditioning or other invariant cotangents.
        output, pullback = jax.vjp(jax.checkpoint(local_block), adapters, state)
        output_cotangent = _unpack_cotangent(packed_cotangent, output)
        adapter_cotangent, state_cotangent = pullback(output_cotangent)
        return (
            _pack_cotangent(adapter_cotangent, adapters),
            _pack_cotangent(state_cotangent, state),
        )

    return jax.jit(forward), jax.jit(backward)


def _canonical_block_kernels(checkpoint, model, indices):
    """Share executables for structurally identical FL2VA blocks."""
    from ..model.fl2va import FL2VAModel

    if type(model) is not FL2VAModel or not indices:
        return None

    def strip(index, fields):
        prefix = f"blocks.{index}."
        return {key.removeprefix(prefix): value for key, value in fields.items() if key.startswith(prefix)}

    first = indices[0]
    shapes = strip(first, checkpoint.shapes)
    groups = strip(first, checkpoint.groups)
    if not shapes or any(
        strip(index, checkpoint.shapes) != shapes or strip(index, checkpoint.groups) != groups
        for index in indices[1:]
    ):
        return None

    fwd, bwd = _make_block_kernels(model, first)

    def remap(tree, source, target):
        src, dst = f"blocks.{source}.", f"blocks.{target}."
        if not all(key.startswith(src) for key in tree):
            raise ValueError("block tensors do not match the selected block")
        return {dst + key[len(src):]: value for key, value in tree.items()}

    def for_index(index):
        def forward(weights, adapters, state):
            return fwd(remap(weights, index, first), remap(adapters, index, first), state)

        def backward(weights, adapters, state, cotangent):
            grad, state_grad = bwd(remap(weights, index, first), remap(adapters, index, first), state, cotangent)
            return remap(grad, first, index), state_grad
        return forward, backward

    return {index: (fwd, bwd) if index == first else for_index(index) for index in indices}


def _make_loss_kernel(
    model: Any, loss_fn: Callable, takes_inputs: bool
) -> Callable:
    finish = model.finish

    def finish_and_grad(weights: Any, state: Any, loss_inputs: Any) -> Any:
        frozen = jax.tree_util.tree_map(jax.lax.stop_gradient, weights)

        def objective(local_state: Any) -> Any:
            predictions = jax.checkpoint(lambda s: finish(frozen, s))(local_state)
            if takes_inputs:
                return loss_fn(predictions, loss_inputs)
            return loss_fn(predictions)

        (loss, aux), state_cotangent = jax.value_and_grad(
            objective, has_aux=True, allow_int=True
        )(state)
        return loss, aux, _pack_cotangent(state_cotangent, state)

    return jax.jit(finish_and_grad)


class SwappedModel:
    """Execute ``prepare -> blocks -> finish`` with bounded weight staging.

    ``checkpoint`` supplies ``block_indices`` and host NumPy pytrees through
    ``prefix()``, ``block(index)`` and ``tail()``.  ``model`` supplies the pure
    functions ``prepare(weights, batch)``, ``block(index, weights, adapters,
    state)`` and ``finish(weights, state)``.  Neither the model nor its returned
    state/predictions may retain or alias base weight buffers.  The state must
    be a JAX pytree of numeric arrays and static pytree metadata.  Forward and
    recomputation must be deterministic; any RNG state must be carried
    explicitly in the state.  FL2VAModel requires a flat adapter mapping keyed
    by exact module paths; nested mappings are preserved, not flattened, and
    require a model that itself accepts that representation.

    Base weights are never differentiated.  The full state is differentiated
    at each boundary, not just its token leaf: cotangents from pass-through
    conditioning and other floating inputs therefore reach earlier blocks.
    Integer/bool state leaves use JAX float0 cotangents.  This API returns only
    adapter gradients, so it does not differentiate ``prepare`` or return a
    batch gradient.  Every inexact adapter leaf is considered trainable; fixed
    LoRA scales/metadata should be excluded or held fixed by the optimizer.

    States with a functional ``replace(hidden_states=...)`` can share one
    device-resident invariant template and checkpoint only ``hidden_states``.
    Each block is checked at JIT trace time: its other leaves must be the very
    same input objects, and static pytree metadata must be unchanged.  Each
    hidden-only boundary must also reconstruct exactly from that template.
    If these checks fail, later checkpoints fall back to the full state; states
    without that protocol always use full-state checkpoints.  Complete state
    cotangents are still propagated, even for shared invariants.

    ``resident_blocks`` is a maximum for the first N block indices, with at
    least one block required to remain streamed.  In a model with multiple
    blocks, an LRU resident is evicted if necessary to avoid having *all*
    blocks on device while a nonresident block is in use.  Residents are
    loaded lazily and can persist across calls. With ``prefetch_weights=True``
    and at least three streamed blocks, the next streamed block can be in
    flight alongside the current computation. ``checkpoint_to_host=False``
    deliberately retains every block input checkpoint on the device and can
    use O(number of blocks) activation memory.  By default, full-precision
    boundary checkpoints are saved on the host; the shared template remains
    on device.  Set ``collect_timings=True`` to collect host wall-clock timings
    at the existing read, transfer, kernel and synchronization boundaries; see
    ``timing_metrics()`` for their interpretation.  No additional device
    synchronization is introduced, including on the default (untimed) path.
    This object is a synchronous host dispatcher, not itself suitable for
    ``jax.jit``, ``jax.grad``, or concurrent/reentrant calls.
    """

    def __init__(
        self,
        checkpoint: Any,
        model: Any,
        *,
        resident_blocks: int = 0,
        checkpoint_to_host: bool = True,
        prefetch_weights: bool = False,
        pinned_host_blocks: int = 0,
        device: Any = None,
        collect_timings: bool = False,
    ) -> None:
        for name in ("prefix", "tail", "block"):
            if not callable(getattr(checkpoint, name, None)):
                raise TypeError(f"checkpoint must provide {name}()")
        for name in ("prepare", "block", "finish"):
            if not callable(getattr(model, name, None)):
                raise TypeError(f"model must provide {name}()")
        try:
            raw_indices = tuple(checkpoint.block_indices)
        except (AttributeError, TypeError) as error:
            raise TypeError("checkpoint must provide block_indices") from error
        indices = []
        for raw in raw_indices:
            if isinstance(raw, bool):
                raise TypeError("block indices must be nonnegative integers")
            try:
                index = operator.index(raw)
            except TypeError as error:
                raise TypeError("block indices must be nonnegative integers") from error
            if index < 0:
                raise ValueError("block indices must be nonnegative")
            indices.append(index)
        if len(set(indices)) != len(indices):
            raise ValueError("checkpoint contains duplicate block indices")
        self.block_indices = tuple(sorted(indices))

        if isinstance(resident_blocks, bool):
            raise TypeError("resident_blocks must be an integer")
        try:
            resident_blocks = operator.index(resident_blocks)
        except TypeError as error:
            raise TypeError("resident_blocks must be an integer") from error
        max_resident = max(0, len(self.block_indices) - 1)
        if not 0 <= resident_blocks <= max_resident:
            raise ValueError(
                f"resident_blocks must be between 0 and {max_resident}; "
                "at least one block must be streamed"
            )
        if not isinstance(checkpoint_to_host, bool):
            raise TypeError("checkpoint_to_host must be a bool")
        if not isinstance(prefetch_weights, bool):
            raise TypeError("prefetch_weights must be a bool")
        if not isinstance(collect_timings, bool):
            raise TypeError("collect_timings must be a bool")
        self.checkpoint = checkpoint
        self.model = model
        self.device = select_device(device)
        if isinstance(pinned_host_blocks, bool):
            raise TypeError("pinned_host_blocks must be an integer")
        try:
            pinned_host_blocks = operator.index(pinned_host_blocks)
        except TypeError as error:
            raise TypeError("pinned_host_blocks must be an integer") from error
        max_pinned = len(self.block_indices) - resident_blocks
        if not 0 <= pinned_host_blocks <= max_pinned:
            raise ValueError(f"pinned_host_blocks must be between 0 and {max_pinned}")
        if pinned_host_blocks and self.device.platform != "gpu":
            raise ValueError("pinned_host_blocks requires a GPU training device")
        self.checkpoint_to_host = checkpoint_to_host
        self.resident_blocks = resident_blocks
        self._timings = _RuntimeTimings() if collect_timings else None
        self._weights = _WeightStore(
            checkpoint, self.block_indices, resident_blocks, self.device, self._timings,
            prefetch_weights=prefetch_weights,
            pinned_host_blocks=pinned_host_blocks,
        )
        self._prepare = jax.jit(model.prepare)
        self._predict_finish = jax.jit(model.finish)
        self._forward: dict[int, Callable] = {}
        self._reverse: dict[int, Callable] = {}
        shared = _canonical_block_kernels(checkpoint, model, self.block_indices)
        for index in self.block_indices:
            pair = _make_block_kernels(model, index) if shared is None else shared[index]
            self._forward[index], self._reverse[index] = pair
        self._cached_loss_fn: Callable | None = None
        self._cached_takes_inputs: bool | None = None
        self._cached_finish: Callable | None = None
        self._lock = threading.Lock()
        self._live_checkpoint_bytes = 0
        self._peak_checkpoint_bytes = 0
        self._checkpoint_saved_bytes = 0
        self._checkpoint_reloaded_bytes = 0

    def _enter(self) -> None:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("SwappedModel is busy; concurrent or reentrant use is not supported")

    def _weighted(
        self,
        stage: str,
        index: int | None,
        kernel: Callable,
        *args: Any,
        timing_stage: str | None = None,
        next_block: int | None = None,
        timing_kernel: Callable | None = None,
    ) -> Any:
        label = timing_stage or (f"block.{index}" if stage == "block" else stage)
        weights = self._weights.acquire(stage, index, timing_stage=label)
        result = None
        try:
            started = _clock_ns() if self._timings is not None else 0
            result = kernel(weights, *args)
            dispatched = _clock_ns() if self._timings is not None else 0
            try:
                if next_block is not None:
                    self._weights.prefetch_block(next_block)
            finally:
                # Drain the current kernel even if staging the next block fails.
                _block_until_ready(result)
            if self._timings is not None:
                self._timings.record_stage(label, timing_kernel or kernel, dispatched - started, _clock_ns() - dispatched)
            return result
        finally:
            try:
                self._weights.release(timing_stage=label)
            finally:
                # Also drop references if an exception traceback is retained.
                del result, weights

    def _finish_kernel(self, loss_fn: Callable, takes_inputs: bool) -> Callable:
        if self._cached_loss_fn is not loss_fn or self._cached_takes_inputs != takes_inputs:
            self._cached_finish = _make_loss_kernel(self.model, loss_fn, takes_inputs)
            self._cached_loss_fn = loss_fn
            self._cached_takes_inputs = takes_inputs
        return self._cached_finish

    def value_and_grad(
        self,
        batch: Any,
        adapters: Any,
        loss_fn: Callable,
        loss_inputs: Any = _NO_LOSS_INPUTS,
    ) -> tuple[Any, Any, Any]:
        """Return ``(loss, aux, adapter_grad_tree)`` for one microbatch.

        Preferred form: ``loss_fn((video, audio), loss_inputs) -> (scalar,
        aux)``.  Pass changing targets/masks through ``loss_inputs`` and reuse
        the same callable to avoid embedding them in a JIT closure and
        recompiling each step.  For compatibility, omitting ``loss_inputs``
        calls the one-argument ``loss_fn(predictions)`` instead.  Inputs, aux,
        and adapter leaves must be valid JAX pytrees.  The gradient has the
        original adapter structure; integer/bool adapter leaves have float0
        gradients.  Other gradient leaves, loss, and aux are on the selected
        device.  No gradients with respect to batch or frozen weights are
        returned.
        """
        self._enter()
        try:
            if self._timings is None:
                return self._value_and_grad(batch, adapters, loss_fn, loss_inputs)
            started = self._timings.begin_step()
            success = False
            try:
                result = self._value_and_grad(batch, adapters, loss_fn, loss_inputs)
                success = True
                return result
            finally:
                self._timings.end_step(started, success)
        finally:
            self._lock.release()

    def __call__(
        self,
        batch: Any,
        adapters: Any,
        loss_fn: Callable,
        loss_inputs: Any = _NO_LOSS_INPUTS,
    ) -> tuple[Any, Any, Any]:
        return self.value_and_grad(batch, adapters, loss_fn, loss_inputs)

    def value_and_grad_group(self, batches, adapters, loss_fn):
        """Run independent microbatches against each staged block before releasing it."""
        if not batches:
            raise ValueError("an accumulation group cannot be empty")
        self._enter()
        started = None
        success = False
        try:
            if self._timings is not None:
                started = self._timings.begin_step()
            result = self._value_and_grad_group(batches, adapters, loss_fn)
            success = True
            return result
        finally:
            try:
                self._weights.drain_prefetch()
            finally:
                self._live_checkpoint_bytes = 0
                try:
                    if started is not None:
                        self._timings.end_step(started, success)
                finally:
                    self._lock.release()

    def _value_and_grad_group(self, batches, adapters, loss_fn):
        indices = self.block_indices
        partitions = _partition_adapters(adapters, indices)
        boundaries = [[] for _ in batches]
        gradient_parts = [{} for _ in batches]

        def stage(group, kernel, arguments, *, index=None, next_block=None, label):
            def dispatch(weights):
                values = []
                try:
                    for args in arguments:
                        values.append(kernel(weights, *args))
                except BaseException:
                    _block_until_ready(values)
                    values.clear()
                    raise
                return values

            return self._weighted(group, index, dispatch, timing_stage=label, next_block=next_block,
                                  timing_kernel=kernel)

        def transfer(value, stage_name, label):
            return _device_put_and_wait(value, self.device, self._timings, stage_name, label)

        states = stage("prefix", self._prepare,
                       [(transfer(batch, "input", "batch"),) for batch, _ in batches], label="prefix.forward")
        templates = [_hidden_state_template(state) for state in states]
        for position, index in enumerate(indices):
            label = f"block.{index}"
            for stack, state, template in zip(boundaries, states, templates, strict=True):
                shared = template is not None and _matches_state_template(template, state)
                saved = state.hidden_states if shared else state
                if self.checkpoint_to_host:
                    started = _clock_ns() if self._timings is not None else 0
                    saved = jax.device_get(saved)
                    if self._timings is not None:
                        self._timings.record("checkpoint_save_to_host", label, _clock_ns() - started)
                nbytes = _tree_nbytes(saved)
                stack.append((saved, nbytes, shared))
                self._live_checkpoint_bytes += nbytes
                self._checkpoint_saved_bytes += nbytes
                self._peak_checkpoint_bytes = max(self._peak_checkpoint_bytes, self._live_checkpoint_bytes)
            adapter = transfer(partitions.get(index, {}), "input", f"{label}.forward_adapters")
            next_block = indices[position + 1] if position + 1 < len(indices) else None
            values = stage("block", self._forward[index], [(adapter, state) for state in states],
                           index=index, next_block=next_block, label=f"{label}.forward")
            states = [state.replace(hidden_states=value[0]) if len(value) == 1 else value[0]
                      for state, value in zip(states, values, strict=True)]

        finish = self._finish_kernel(loss_fn, True)
        finished = stage("tail", finish,
                         [(state, transfer(inputs, "input", "loss_inputs"))
                          for state, (_, inputs) in zip(states, batches, strict=True)], label="tail.forward_backward")
        cotangents = [item[2] for item in finished]
        del states
        for position in range(len(indices) - 1, -1, -1):
            index = indices[position]
            label = f"block.{index}"
            restored = []
            for stack, template in zip(boundaries, templates, strict=True):
                saved, nbytes, shared = stack.pop()
                if self.checkpoint_to_host:
                    saved = transfer(saved, "checkpoint_restore", label)
                    self._checkpoint_reloaded_bytes += nbytes
                restored.append(template.replace(hidden_states=saved) if shared else saved)
                self._live_checkpoint_bytes -= nbytes
            adapter = transfer(partitions.get(index, {}), "input", f"{label}.backward_adapters")
            values = stage("block", self._reverse[index],
                           [(adapter, state, cotangent) for state, cotangent in zip(restored, cotangents, strict=True)],
                           index=index, next_block=indices[position - 1] if position else None, label=f"{label}.backward")
            cotangents = [item[1] for item in values]
            if index in partitions:
                for parts, (gradient, _) in zip(gradient_parts, values, strict=True):
                    parts[index] = _unpack_cotangent(gradient, adapter)
        return [(loss, aux, _merge_adapter_grads(adapters, parts, indices))
                for (loss, aux, _), parts in zip(finished, gradient_parts, strict=True)]

    def predict(self, batch: Any, adapters: Any) -> Any:
        """Run the streamed forward pass without retaining activation checkpoints."""
        self._enter()
        try:
            partitions = _partition_adapters(adapters, self.block_indices)
            batch = _device_put_and_wait(batch, self.device, self._timings, "input", "batch")
            state = self._weighted("prefix", None, self._prepare, batch, timing_stage="prefix.forward")
            del batch
            for position, index in enumerate(self.block_indices):
                block_adapters = _device_put_and_wait(
                    partitions.get(index, {}), self.device, self._timings,
                    "input", f"block.{index}.forward_adapters",
                )
                next_block = self.block_indices[position + 1] if position + 1 < len(self.block_indices) else None
                result = self._weighted(
                    "block", index, self._forward[index], block_adapters, state,
                    timing_stage=f"block.{index}.forward", next_block=next_block,
                )
                state = state.replace(hidden_states=result[0]) if len(result) == 1 else result[0]
            return self._weighted("tail", None, self._predict_finish, state, timing_stage="tail.forward")
        finally:
            try:
                self._weights.drain_prefetch()
            finally:
                self._lock.release()

    def _value_and_grad(
        self, batch: Any, adapters: Any, loss_fn: Callable, loss_inputs: Any
    ) -> tuple[Any, Any, Any]:
        if not callable(loss_fn):
            raise TypeError("loss_fn must be callable")
        partitions = _partition_adapters(adapters, self.block_indices)
        takes_inputs = loss_inputs is not _NO_LOSS_INPUTS
        finish_kernel = self._finish_kernel(loss_fn, takes_inputs)
        # The flag on each checkpoint records whether it contains just the
        # hidden leaf or a complete state (for models with changing invariants).
        boundaries: list[tuple[Any, int, bool]] = []
        gradient_parts: dict[int, Any] = {}
        device_batch = device_adapters = device_loss_inputs = None
        state = state_cotangent = saved_state = packed_adapter_grad = None
        state_template = forward_result = restored = None
        try:
            device_batch = _device_put_and_wait(batch, self.device, self._timings, "input", "batch")
            state = self._weighted(
                "prefix", None, self._prepare, device_batch, timing_stage="prefix.forward"
            )
            device_batch = None
            state_template = _hidden_state_template(state) if self.block_indices else None
            share_invariants = state_template is not None

            for position, index in enumerate(self.block_indices):
                if share_invariants and not _matches_state_template(state_template, state):
                    # Be conservative for nonstandard replace implementations:
                    # every hidden-only checkpoint must reconstruct exactly.
                    share_invariants = False
                saved_state = state.hidden_states if share_invariants else state
                if self.checkpoint_to_host:
                    if self._timings is None:
                        saved_state = jax.device_get(saved_state)
                    else:
                        started = _clock_ns()
                        saved_state = jax.device_get(saved_state)
                        self._timings.record(
                            "checkpoint_save_to_host", f"block.{index}", _clock_ns() - started
                        )
                nbytes = _tree_nbytes(saved_state)
                boundaries.append((saved_state, nbytes, share_invariants))
                saved_state = None
                self._live_checkpoint_bytes += nbytes
                self._checkpoint_saved_bytes += nbytes
                self._peak_checkpoint_bytes = max(
                    self._peak_checkpoint_bytes, self._live_checkpoint_bytes
                )
                device_adapters = _device_put_and_wait(
                    partitions.get(index, {}), self.device, self._timings,
                    "input", f"block.{index}.forward_adapters",
                )
                forward_result = self._weighted(
                    "block", index, self._forward[index], device_adapters, state,
                    timing_stage=f"block.{index}.forward",
                    next_block=self.block_indices[position + 1] if position + 1 < len(self.block_indices) else None,
                )
                if len(forward_result) == 1:
                    state = state.replace(hidden_states=forward_result[0])
                else:
                    # This block's input was checkpointed correctly, but its
                    # output is not a proven passthrough of the template.
                    state = forward_result[0]
                    share_invariants = False
                forward_result = device_adapters = None

            if takes_inputs:
                device_loss_inputs = _device_put_and_wait(
                    loss_inputs, self.device, self._timings, "input", "loss_inputs"
                )
            loss, aux, state_cotangent = self._weighted(
                "tail", None, finish_kernel, state, device_loss_inputs,
                timing_stage="tail.forward_backward",
            )
            state = device_loss_inputs = None

            for position in range(len(self.block_indices) - 1, -1, -1):
                index = self.block_indices[position]
                saved_state, nbytes, shared = boundaries.pop()
                if self.checkpoint_to_host:
                    restored = _device_put_and_wait(
                        saved_state, self.device, self._timings,
                        "checkpoint_restore", f"block.{index}",
                    )
                    self._checkpoint_reloaded_bytes += nbytes
                else:
                    restored = saved_state
                state = state_template.replace(hidden_states=restored) if shared else restored
                self._live_checkpoint_bytes -= nbytes
                saved_state = restored = None
                device_adapters = _device_put_and_wait(
                    partitions.get(index, {}), self.device, self._timings,
                    "input", f"block.{index}.backward_adapters",
                )
                packed_adapter_grad, state_cotangent = self._weighted(
                    "block", index, self._reverse[index], device_adapters, state, state_cotangent,
                    timing_stage=f"block.{index}.backward",
                    next_block=self.block_indices[position - 1] if position else None,
                )
                if index in partitions:
                    gradient_parts[index] = _unpack_cotangent(packed_adapter_grad, device_adapters)
                device_adapters = state = packed_adapter_grad = None

            gradients = _merge_adapter_grads(adapters, gradient_parts, self.block_indices)
            return loss, aux, gradients
        finally:
            try:
                self._weights.drain_prefetch()
            finally:
                boundaries.clear()
                gradient_parts.clear()
                self._live_checkpoint_bytes = 0
                device_batch = device_adapters = device_loss_inputs = None
                state = state_cotangent = saved_state = packed_adapter_grad = None
                state_template = forward_result = restored = None

    def timing_metrics(self) -> dict[str, Any]:
        """Return a detached, JSON-serializable snapshot of opt-in host timings.

        With the default ``collect_timings=False``, ``enabled`` is false and
        ``steps``, ``events`` and ``stages`` are empty; no clock samples are
        taken.  Otherwise the snapshot has ``enabled=True``, ``unit='seconds'``
        and these aggregates, all measured using a monotonic host clock:

        * ``steps[cold|steady]`` contains ``count``, ``total_seconds`` and
          ``failures``. Each step is one gradient call for a microbatch or an
          accumulation group. It excludes data loading and optimizer/save work.
          Cold is the first attempted call after construction (even if it
          fails); later calls are steady.
        * ``events[event][label][cold|steady|outside_step]`` contains ``count``
          and ``total_seconds``.  The event names are ``weight_read``,
          ``weight_device_put``, ``weight_device_wait``,
          ``weight_release_wait``, ``resident_eviction_wait``,
          ``resident_clear_wait``, ``input_device_put``, ``input_device_wait``,
          ``checkpoint_save_to_host``, ``checkpoint_restore_device_put``,
          ``checkpoint_restore_device_wait``, ``stage_dispatch`` and
          ``stage_wait``.  Weight and stage events use the stage labels below;
          input labels are ``batch``, ``loss_inputs`` and
          ``block.N.forward_adapters``/``block.N.backward_adapters``.  Save,
          restore, resident eviction and clear use ``block.N``.  Operations
          not observed have no label entry; all phases of an observed label
          are present.  Resident clear happens outside a step.
        * ``stages[label][first|later]`` contains ``count``,
          ``dispatch_seconds``, ``wait_seconds`` and ``total_seconds``.
          Labels are ``prefix.forward``, ``block.N.forward``,
          ``tail.forward_backward`` and ``block.N.backward``.  First means
          the first successfully recorded invocation of the current JIT
          wrapper at that label, not a guarantee of actual compilation; a new
          loss callable creates a new tail wrapper.  Later invocations can
          still recompile for changed shapes.

        Dispatch can include tracing/compilation and wait can include any
        pending device work.  These are host elapsed times, not device kernel
        or PCIe measurements.  Events and stages are alternative views of the
        same intervals, not independent totals to add to the enclosing step.
        Existing synchronization is timed but no new device barrier is added.
        A failed step contributes a failure and any already completed events.
        """
        self._enter()
        try:
            if self._timings is None:
                return {"enabled": False, "unit": "seconds", "steps": {}, "events": {}, "stages": {}}
            return self._timings.snapshot()
        finally:
            self._lock.release()

    def reset_timing_metrics(self) -> None:
        """Clear timing aggregates without changing cold/first history.

        Already attempted steps remain steady and already observed JIT
        wrappers remain later after a reset.  This is a no-op when timings are
        disabled and does not reset memory metrics or backend allocator stats.
        """
        self._enter()
        try:
            if self._timings is not None:
                self._timings.reset()
        finally:
            self._lock.release()

    def memory_metrics(self) -> MemoryMetrics:
        """Return logical staging/checkpoint counters plus raw JAX allocator stats."""
        self._enter()
        try:
            return self._weights.snapshot(
                checkpoint_storage="host" if self.checkpoint_to_host else "device",
                live_checkpoint_bytes=self._live_checkpoint_bytes,
                peak_checkpoint_bytes=self._peak_checkpoint_bytes,
                checkpoint_saved_bytes=self._checkpoint_saved_bytes,
                checkpoint_reloaded_bytes=self._checkpoint_reloaded_bytes,
            )
        finally:
            self._lock.release()

    def reset_memory_metrics(self) -> None:
        """Reset runtime counters/peaks, but not JAX's backend allocator stats."""
        self._enter()
        try:
            self._weights.reset_metrics()
            self._peak_checkpoint_bytes = self._live_checkpoint_bytes
            self._checkpoint_saved_bytes = 0
            self._checkpoint_reloaded_bytes = 0
        finally:
            self._lock.release()

    def clear_resident_blocks(self) -> None:
        """Synchronize and release cached resident blocks; later calls reload them."""
        self._enter()
        try:
            self._weights.clear_residents()
        finally:
            self._lock.release()

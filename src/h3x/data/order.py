"""Deterministic sampler order and exact update-boundary cursor.

Algorithm report
================

Identifier: ``h3x.data.order.fisher-yates-sha256.v1``.

For each epoch ``e`` the dataset indices ``0..N-1`` are permuted with a
Fisher-Yates shuffle. The random draw is a SHA-256 counter stream keyed by
``(seed, e)`` and the domain string ``h3x.data.order.v1``. Four little-endian
uint64 words are taken from every digest. The stream, the shuffle direction,
and the modulo reduction are part of the versioned algorithm: changing any of
them requires a new identifier so old states cannot be resumed silently. The
algorithm does not depend on NumPy's random generator, Python's ``random``
module, or their versions.

An optimizer update consumes ``micro_batch_size *
gradient_accumulation_steps`` indices from the current epoch permutation.
The final update of an epoch may be partial; it still advances the cursor.
A cursor is always at an update boundary and denotes the *next update to
consume*, never a prefetched update. Use :meth:`DeterministicOrder.peek_update`
to look ahead without advancing and :meth:`DeterministicOrder.next_update`
when the update has actually been consumed.

Public API
==========

* :func:`shuffled_indices` - stable permutation for one epoch.
* :class:`OrderCursor` (alias :data:`DataCursor`) - ``(epoch, update)``.
* :class:`UpdatePlan` - one update's flat indices, micro-batches, next cursor.
* :class:`DeterministicOrder` - stateful cursor, peek/advance, state dict.
* :data:`ORDER_ALGORITHM` - the algorithm identifier stored in state.

Resume state is produced with :meth:`DeterministicOrder.state_dict` and
restored with :meth:`DeterministicOrder.from_state_dict`. The state also records
``num_samples``, batch shape, and the algorithm identifier so an incompatible
resume is rejected instead of producing a different order.
"""

from __future__ import annotations

import hashlib
import numbers
import struct
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np


ORDER_ALGORITHM = "h3x.data.order.fisher-yates-sha256.v1"

_MASK64 = (1 << 64) - 1
_DOMAIN = b"h3x.data.order.v1\x00"


def _as_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def _seed_word(seed: int) -> int:
    return seed & _MASK64


def _uint64_stream(seed: int, epoch: int) -> Iterator[int]:
    prefix = hashlib.sha256(
        _DOMAIN + struct.pack("<Q", _seed_word(seed)) + struct.pack("<Q", epoch)
    )
    counter = 0
    while True:
        digest = prefix.copy()
        digest.update(struct.pack("<Q", counter))
        block = digest.digest()
        yield struct.unpack_from("<Q", block, 0)[0]
        yield struct.unpack_from("<Q", block, 8)[0]
        yield struct.unpack_from("<Q", block, 16)[0]
        yield struct.unpack_from("<Q", block, 24)[0]
        counter += 1


def shuffled_indices(num_samples: int, *, seed: int, epoch: int = 0) -> np.ndarray:
    """Return the deterministic permutation of ``0..num_samples-1`` for an epoch."""
    count = _as_int(num_samples, "num_samples", minimum=0)
    seed = _as_int(seed, "seed")
    epoch = _as_int(epoch, "epoch", minimum=0)
    if epoch > _MASK64:
        raise ValueError(f"epoch must fit in uint64, got {epoch}")
    order = np.arange(count, dtype=np.int64)
    if count <= 1:
        return order

    stream = _uint64_stream(seed, epoch)
    for index in range(count - 1, 0, -1):
        swap = next(stream) % (index + 1)
        if swap != index:
            order[index], order[swap] = order[swap], order[index]
    return order


@dataclass(frozen=True, order=True)
class OrderCursor:
    """Next update to consume, expressed at an update boundary."""

    epoch: int
    update: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.epoch, bool)
            or not isinstance(self.epoch, numbers.Integral)
            or self.epoch < 0
        ):
            raise ValueError(f"cursor epoch must be a non-negative integer, got {self.epoch!r}")
        if (
            isinstance(self.update, bool)
            or not isinstance(self.update, numbers.Integral)
            or self.update < 0
        ):
            raise ValueError(f"cursor update must be a non-negative integer, got {self.update!r}")
        object.__setattr__(self, "epoch", int(self.epoch))
        object.__setattr__(self, "update", int(self.update))


DataCursor = OrderCursor


@dataclass(frozen=True)
class UpdatePlan:
    """One optimizer update's indices and the cursor that follows it."""

    epoch: int
    update: int
    sample_indices: np.ndarray
    micro_batches: tuple[np.ndarray, ...]
    next_cursor: OrderCursor


class DeterministicOrder:
    """Deterministic epoch order with an exact update-boundary cursor."""

    def __init__(
        self,
        num_samples: int,
        *,
        seed: int,
        micro_batch_size: int = 1,
        gradient_accumulation_steps: int = 1,
        cursor: OrderCursor | None = None,
        epoch: int = 0,
        update: int = 0,
    ):
        self._num_samples = _as_int(num_samples, "num_samples", minimum=1)
        self._seed = _as_int(seed, "seed")
        self._micro_batch_size = _as_int(micro_batch_size, "micro_batch_size", minimum=1)
        self._gradient_accumulation_steps = _as_int(
            gradient_accumulation_steps, "gradient_accumulation_steps", minimum=1
        )
        self._samples_per_update = self._micro_batch_size * self._gradient_accumulation_steps
        self._updates_per_epoch = (
            self._num_samples + self._samples_per_update - 1
        ) // self._samples_per_update

        if cursor is not None:
            if epoch != 0 or update != 0:
                raise TypeError("pass cursor or epoch/update, not both")
            if not isinstance(cursor, OrderCursor):
                raise TypeError(f"cursor must be an OrderCursor, got {type(cursor).__name__}")
            start = cursor
        else:
            start = OrderCursor(
                _as_int(epoch, "epoch", minimum=0),
                _as_int(update, "update", minimum=0),
            )

        self._cursor = self._normalize_cursor(start)
        self._cached_epoch: int | None = None
        self._cached_order: np.ndarray | None = None

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def num_samples(self) -> int:
        return self._num_samples

    @property
    def micro_batch_size(self) -> int:
        return self._micro_batch_size

    @property
    def gradient_accumulation_steps(self) -> int:
        return self._gradient_accumulation_steps

    @property
    def samples_per_update(self) -> int:
        return self._samples_per_update

    @property
    def updates_per_epoch(self) -> int:
        return self._updates_per_epoch

    @property
    def cursor(self) -> OrderCursor:
        return self._cursor

    @property
    def sample_position(self) -> int:
        """Next sample position in the epoch permutation at the update boundary."""
        return self._cursor.update * self._samples_per_update

    def _normalize_cursor(self, cursor: OrderCursor) -> OrderCursor:
        epoch = cursor.epoch
        update = cursor.update
        if update > self._updates_per_epoch:
            raise ValueError(
                f"cursor update {update} exceeds epoch {epoch}'s "
                f"{self._updates_per_epoch} updates"
            )
        while update >= self._updates_per_epoch:
            epoch += 1
            update -= self._updates_per_epoch
        return OrderCursor(epoch, update)

    def epoch_order(self, epoch: int | None = None) -> np.ndarray:
        """Read-only permutation for an epoch (the cursor epoch by default)."""
        target = self._cursor.epoch if epoch is None else _as_int(epoch, "epoch", minimum=0)
        if self._cached_order is None or self._cached_epoch != target:
            order = shuffled_indices(self._num_samples, seed=self._seed, epoch=target)
            order.flags.writeable = False
            self._cached_order = order
            self._cached_epoch = target
        return self._cached_order

    def _plan(self) -> UpdatePlan:
        cursor = self._cursor
        order = self.epoch_order(cursor.epoch)
        start = cursor.update * self._samples_per_update
        end = min(start + self._samples_per_update, self._num_samples)
        indices = np.array(order[start:end], dtype=np.int64, copy=True)
        indices.flags.writeable = False

        step = self._micro_batch_size
        micro_batches: list[np.ndarray] = []
        for offset in range(0, indices.size, step):
            chunk = indices[offset : offset + step]
            chunk.flags.writeable = False
            micro_batches.append(chunk)

        if cursor.update + 1 >= self._updates_per_epoch:
            next_cursor = OrderCursor(cursor.epoch + 1, 0)
        else:
            next_cursor = OrderCursor(cursor.epoch, cursor.update + 1)

        return UpdatePlan(
            epoch=cursor.epoch,
            update=cursor.update,
            sample_indices=indices,
            micro_batches=tuple(micro_batches),
            next_cursor=next_cursor,
        )

    def peek_update(self) -> UpdatePlan:
        """Return the next update without advancing the cursor."""
        return self._plan()

    def next_update(self) -> UpdatePlan:
        """Return the next update and advance the cursor past it."""
        plan = self._plan()
        self._cursor = plan.next_cursor
        return plan

    def iter_updates(self, count: int | None = None) -> Iterator[UpdatePlan]:
        """Yield updates; ``count=None`` is unbounded, otherwise exactly that many."""
        if count is None:
            while True:
                yield self.next_update()
            return
        remaining = _as_int(count, "count", minimum=0)
        for _ in range(remaining):
            yield self.next_update()

    def seek(self, epoch: int, update: int = 0) -> None:
        """Move to an update boundary. The cursor never represents prefetch."""
        self._cursor = self._normalize_cursor(
            OrderCursor(
                _as_int(epoch, "epoch", minimum=0),
                _as_int(update, "update", minimum=0),
            )
        )

    def state_dict(self) -> dict[str, Any]:
        """Resume state for the next unconsumed update."""
        return {
            "algorithm": ORDER_ALGORITHM,
            "seed": self._seed,
            "num_samples": self._num_samples,
            "micro_batch_size": self._micro_batch_size,
            "gradient_accumulation_steps": self._gradient_accumulation_steps,
            "epoch": self._cursor.epoch,
            "update": self._cursor.update,
        }

    def report(self) -> dict[str, Any]:
        """Human- and log-friendly description of the order configuration."""
        return {
            "algorithm": ORDER_ALGORITHM,
            "seed": self._seed,
            "num_samples": self._num_samples,
            "micro_batch_size": self._micro_batch_size,
            "gradient_accumulation_steps": self._gradient_accumulation_steps,
            "samples_per_update": self._samples_per_update,
            "updates_per_epoch": self._updates_per_epoch,
            "cursor": {
                "epoch": self._cursor.epoch,
                "update": self._cursor.update,
                "sample_position": self.sample_position,
            },
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "DeterministicOrder":
        """Restore an order state and reject a different algorithm/config."""
        if not isinstance(state, Mapping):
            raise TypeError(f"order state must be a mapping, got {type(state).__name__}")
        required = (
            "algorithm",
            "seed",
            "num_samples",
            "micro_batch_size",
            "gradient_accumulation_steps",
            "epoch",
            "update",
        )
        missing = [key for key in required if key not in state]
        if missing:
            raise ValueError(f"order state is missing keys: {', '.join(missing)}")
        algorithm = state["algorithm"]
        if algorithm != ORDER_ALGORITHM:
            raise ValueError(
                f"order state uses algorithm {algorithm!r}; "
                f"this reader expects {ORDER_ALGORITHM!r}"
            )
        return cls(
            num_samples=state["num_samples"],
            seed=state["seed"],
            micro_batch_size=state["micro_batch_size"],
            gradient_accumulation_steps=state["gradient_accumulation_steps"],
            cursor=OrderCursor(state["epoch"], state["update"]),
        )


__all__ = [
    "ORDER_ALGORITHM",
    "DataCursor",
    "DeterministicOrder",
    "OrderCursor",
    "UpdatePlan",
    "shuffled_indices",
]
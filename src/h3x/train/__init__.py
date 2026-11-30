"""Prompt-only LoRA training.

Call ``train(config)`` or construct ``Trainer(config).run()``.  The complete
schema, reduction and resume rules are documented in ``h3x.train.trainer``.
Imports are lazy so the flow/state modules can be used independently of the
model and cache implementations.
"""

from __future__ import annotations

from typing import Any

__all__ = ["Trainer", "train"]


def train(config: dict[str, Any]) -> Any:
    from .trainer import train as run_training

    return run_training(config)


def __getattr__(name: str) -> Any:
    if name == "Trainer":
        from .trainer import Trainer

        return Trainer
    raise AttributeError(name)

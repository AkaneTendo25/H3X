"""Single-device, prompt-only joint LoRA trainer.

Public entry points are ``train(config: dict) -> TrainState`` and
``Trainer(config).run() -> TrainState``.  The exact config schema is:

Required keys:
  checkpoint_path: path to one frozen checkpoint file (``Checkpoint(path)``)
  manifest_path: path accepted by ``CacheDataset(path)``
  output_dir: directory for snapshots and adapter exports
  rank: positive integer LoRA rank
  alpha: finite positive LoRA alpha
  epochs: positive integer, absolute epoch limit

Optional keys (default in parentheses):
  seed (0): integer in [0, 2**32)
  accumulation_steps (1): positive integer, singleton samples per update
  max_steps (None): optional positive integer, absolute update limit
  shuffle (True): shared deterministic per-epoch Fisher–Yates/SHA-256 ordering
  learning_rate (1e-4): finite positive constant AdamW learning rate
  optimizer ("adamw"): "adamw" or "adamw8bit"
  beta1 (0.9), beta2 (0.999): AdamW betas in [0, 1)
  epsilon (1e-8): finite positive AdamW epsilon
  weight_decay (0.01): finite nonnegative decoupled decay
  max_grad_norm (None): optional finite positive global norm clip
  video_shift (1.0), audio_shift (1.0): finite positive flow shifts
  sigma_sampling ('uniform'): 'uniform' or 'logit_normal'
  logit_mean (0.0), logit_std (1.0): logit-normal parameters; std > 0
  time_weighting ('none'): 'none', 'sigma_sqrt', or 'cosmap'
  mask_normalization ('valid'): 'valid' or 'all', per example and modality
  video_loss_weight (1.0), audio_loss_weight (1.0): nonnegative, not both zero
  model_extra_keys (['text_tags']): unique sample keys to forward to the model
  resident_blocks (0): nonnegative integer for SwappedModel
  checkpoint_to_host (True): boolean for SwappedModel
  prefetch_weights (False): overlap transfer of one next block with current compute
  layerwise_accumulation (False): share staged weights across an accumulation group
  pinned_host_blocks (0): number of streamed blocks to retain in pinned host memory
  cudnn_attention (False): use cuDNN for supported unmasked BF16 attention
  convrot_large_backward_tiles (False): use larger tiles for ConvRot input gradients
  device (None): None or 'cpu[:index]', 'gpu[:index]', 'tpu[:index]'
  online_convrot (False): lazily quantize eligible dense block weights on device
  online_convrot_group_size (256): power of four >= 4; nondefault only in online mode
  profile (False): emit opt-in host timing records and runtime timing metrics
  save_every (1), export_every (1): positive update intervals
  resume_from (None): optional path to a complete resume NPZ
  checkpoint_sha256 (None): optional expected SHA-256 of the entire base file
  dataset_sha256 (None): optional expected canonical cache-content SHA-256

Unknown keys are rejected.  The dataset digest streams every sample's video,
audio, text, text_mask, optional video_loss_mask/audio_loss_mask (also accepted
as loss_mask_video/loss_mask_audio), and named model extras, including dtype,
shape, presence and raw values.  Its computation and the full checkpoint hash
can be expensive but catch content changes even if the manifest is unchanged.
``CacheDataset.sample(i)`` must itself be deterministic and return a singleton
batch.  The manifest is hashed independently.  Snapshot resume compares these
fingerprints, the trajectory configuration, RNG algorithm, software versions
and selected device.  Snapshots using the old SHA-256 sort order are not
compatible. Output paths, save intervals and the epoch/update limits may be
changed to extend a run; optimizer and sampling choices may not.

Each update emits a JSON record with losses, update time (before save/export),
and the runtime memory metrics snapshot. Its logical byte counters are not
measured transfer traffic or total device memory usage.  With ``profile=true``,
additional ``profile_init`` and ``profile_io`` JSON events report initialization
and each completed save/export, and updates include cumulative runtime timing
metrics and per-update cache-read and non-runtime wall times.  All timings are
host elapsed seconds, not CPU utilization, kernel, or PCIe measurements.  The
post-last-microstep interval includes AdamW as well as final loss/gradient
handling, norm/clipping and bookkeeping; it is not an isolated optimizer time.
Profiling is not a trajectory setting and adds no device synchronization,
including when disabled.

Periodic exports are ``adapter-step-XXXXXXXX.safetensors`` and the final export
is ``adapter-final.safetensors``.  A locked run maintains ``resume.npz`` and
``resume.previous.npz`` as atomic generations, starting at update zero.  A
populated output directory requires an explicit ``resume_from``.  A physically
corrupt latest can be recovered from an intact predecessor, with diagnostics;
incompatible snapshots are never silently rewound.  SIGINT and SIGTERM are
deferred until an entire optimizer update and its snapshot are complete (when
run in Python's main thread).  The trainer uses constant-LR FP32 AdamW only and
averages the actual number of examples in the last incomplete accumulation
group of an epoch.

The sampler, shift, weighting and masking are defined in ``flow.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
import numbers
import os
from pathlib import Path
import signal
from time import perf_counter
from typing import Any

import jax
import jaxlib
import numpy as np

from h3x.data.order import ORDER_ALGORITHM, shuffled_indices
from h3x.io.adapter import init_adapters
from h3x.io.base import Checkpoint, _is_power_of_four
from h3x.io.cache import H3_CONDITIONING_TASK_IDS, CacheDataset
from h3x.io.resume import (
    ResumeError,
    load_resume_recovering,
    reconcile_resume_generations,
    restore_resume_generation,
    save_resume,
)
from h3x.model import FL2VAModel
from h3x.runtime import SwappedModel

from .export import export_adapters
from .flow import FlowConfig
from .run_directory import RunDirectory, UpdateBoundarySignals
from .state import TrainState, initialize_state
from .step import PRNG_ALGORITHM, adapter_init_key, update_group


_DATA_ALGORITHM = "h3jax-cache-content-v1"
_DEFAULT_MODEL_EXTRA_KEYS = ("text_tags",)
_REFERENCE_REVISION = "36c415106396f89c2214ff9b6a47de97b319048a"
_DEFAULT_ONLINE_CONVROT_GROUP_SIZE = 256
_REQUIRED = {"checkpoint_path", "manifest_path", "output_dir", "rank", "alpha", "epochs"}
_DEFAULTS: dict[str, Any] = {
    "seed": 0,
    "accumulation_steps": 1,
    "max_steps": None,
    "shuffle": True,
    "learning_rate": 1e-4,
    "optimizer": "adamw",
    "beta1": 0.9,
    "beta2": 0.999,
    "epsilon": 1e-8,
    "weight_decay": 0.01,
    "max_grad_norm": None,
    "video_shift": 1.0,
    "audio_shift": 1.0,
    "sigma_sampling": "uniform",
    "logit_mean": 0.0,
    "logit_std": 1.0,
    "time_weighting": "none",
    "mask_normalization": "valid",
    "video_loss_weight": 1.0,
    "audio_loss_weight": 1.0,
    "model_extra_keys": _DEFAULT_MODEL_EXTRA_KEYS,
    "resident_blocks": 0,
    "checkpoint_to_host": True,
    "prefetch_weights": False,
    "layerwise_accumulation": False,
    "pinned_host_blocks": 0,
    "cudnn_attention": False,
    "convrot_large_backward_tiles": False,
    "device": None,
    "online_convrot": False,
    "online_convrot_group_size": _DEFAULT_ONLINE_CONVROT_GROUP_SIZE,
    "profile": False,
    "save_every": 1,
    "export_every": 1,
    "resume_from": None,
    "checkpoint_sha256": None,
    "dataset_sha256": None,
}
_TRAJECTORY_KEYS = (
    "rank", "alpha", "seed", "accumulation_steps", "shuffle",
    "learning_rate", "beta1", "beta2", "epsilon", "weight_decay", "max_grad_norm",
    "video_shift", "audio_shift", "sigma_sampling", "logit_mean", "logit_std",
    "time_weighting", "mask_normalization", "video_loss_weight", "audio_loss_weight",
    "model_extra_keys", "resident_blocks", "checkpoint_to_host", "device",
)
_SAMPLE_FIELDS = (
    "video", "audio", "text", "text_mask", "video_loss_mask", "audio_loss_mask",
    "loss_mask_video", "loss_mask_audio",
)


def _as_path(value: Any, name: str) -> str:
    try:
        path = os.fspath(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be a filesystem path") from exc
    if not isinstance(path, str) or not path:
        raise ValueError(f"{name} must be a nonempty text path")
    return path


def _as_int(value: Any, name: str, minimum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _as_float(value: Any, name: str) -> float:
    if not isinstance(value, numbers.Real) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _normalize_config(config: dict[str, Any]) -> tuple[dict[str, Any], FlowConfig]:
    if not isinstance(config, dict):
        raise TypeError("config must be a dict")
    missing = _REQUIRED - set(config)
    unknown = set(config) - _REQUIRED - set(_DEFAULTS)
    if missing:
        raise ValueError(f"missing config keys: {sorted(missing)}")
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    result = dict(_DEFAULTS)
    result.update(config)
    for name in ("checkpoint_path", "manifest_path", "output_dir"):
        result[name] = _as_path(result[name], name)
    if result["resume_from"] is not None:
        result["resume_from"] = _as_path(result["resume_from"], "resume_from")
    for name in ("rank", "epochs", "accumulation_steps", "save_every", "export_every"):
        result[name] = _as_int(result[name], name, 1)
    result["resident_blocks"] = _as_int(result["resident_blocks"], "resident_blocks", 0)
    result["pinned_host_blocks"] = _as_int(result["pinned_host_blocks"], "pinned_host_blocks", 0)
    result["seed"] = _as_int(result["seed"], "seed", 0)
    if result["seed"] >= 2**32 or result["epochs"] >= 2**64:
        raise ValueError("seed must fit uint32 and epochs must fit uint64")
    if result["max_steps"] is not None:
        result["max_steps"] = _as_int(result["max_steps"], "max_steps", 1)
    for name in (
        "shuffle", "checkpoint_to_host", "prefetch_weights", "layerwise_accumulation", "cudnn_attention",
        "convrot_large_backward_tiles", "online_convrot", "profile",
    ):
        if not isinstance(result[name], bool):
            raise TypeError(f"{name} must be boolean")
    group = _as_int(result["online_convrot_group_size"], "online_convrot_group_size", 4)
    if not _is_power_of_four(group):
        raise ValueError("online_convrot_group_size must be a power of four >= 4")
    if not result["online_convrot"] and group != _DEFAULT_ONLINE_CONVROT_GROUP_SIZE:
        raise ValueError("a nondefault online_convrot_group_size requires online_convrot = true")
    # The trainer fingerprints the whole source file, not each shard of an index.
    if result["online_convrot"] and Path(result["checkpoint_path"]).suffix != ".safetensors":
        raise ValueError("online_convrot training requires a single .safetensors checkpoint_path")
    for name in (
        "alpha", "learning_rate", "beta1", "beta2", "epsilon", "weight_decay",
        "video_shift", "audio_shift", "logit_mean", "logit_std",
        "video_loss_weight", "audio_loss_weight",
    ):
        result[name] = _as_float(result[name], name)
    if result["max_grad_norm"] is not None:
        result["max_grad_norm"] = _as_float(result["max_grad_norm"], "max_grad_norm")
        if result["max_grad_norm"] <= 0:
            raise ValueError("max_grad_norm must be positive")
    for name in ("alpha", "learning_rate", "epsilon"):
        if result[name] <= 0:
            raise ValueError(f"{name} must be positive")
    if not (0 <= result["beta1"] < 1 and 0 <= result["beta2"] < 1):
        raise ValueError("beta1 and beta2 must be in [0, 1)")
    if result["optimizer"] not in ("adamw", "adamw8bit"):
        raise ValueError("optimizer must be adamw or adamw8bit")
    if result["optimizer"] == "adamw8bit" and any(np.float32(result[key]) >= 1 for key in ("beta1", "beta2")):
        raise ValueError("AdamW8bit beta values must be below one in FP32")
    if result["weight_decay"] < 0:
        raise ValueError("weight_decay must be nonnegative")
    extras = result["model_extra_keys"]
    if not isinstance(extras, (list, tuple)):
        raise TypeError("model_extra_keys must be a list or tuple of strings")
    result["model_extra_keys"] = tuple(extras)
    if result["device"] is not None and not isinstance(result["device"], str):
        raise TypeError("device must be None or a platform[:index] string")
    for name in ("checkpoint_sha256", "dataset_sha256"):
        value = result[name]
        if value is not None:
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdefABCDEF" for c in value):
                raise ValueError(f"{name} must be a 64-character hexadecimal SHA-256")
            result[name] = value.lower()
    flow = FlowConfig(
        video_shift=result["video_shift"],
        audio_shift=result["audio_shift"],
        sigma_sampling=result["sigma_sampling"],
        logit_mean=result["logit_mean"],
        logit_std=result["logit_std"],
        time_weighting=result["time_weighting"],
        mask_normalization=result["mask_normalization"],
        video_loss_weight=result["video_loss_weight"],
        audio_loss_weight=result["audio_loss_weight"],
        model_extra_keys=result["model_extra_keys"],
    )
    return result, flow


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_part(digest: Any, value: bytes) -> None:
    digest.update(len(value).to_bytes(8, "big"))
    digest.update(value)


def dataset_fingerprint(
    dataset: Any, model_extra_keys: tuple[str, ...] = _DEFAULT_MODEL_EXTRA_KEYS,
) -> str:
    """Hash the ordered, actually consumed cache fields without retaining them."""
    length = len(dataset)
    if length <= 0 or length >= 2**64:
        raise ValueError("cache dataset must have between 1 and 2**64-1 samples")
    digest = hashlib.sha256()
    _hash_part(digest, _DATA_ALGORITHM.encode("ascii"))
    _hash_part(digest, length.to_bytes(8, "big"))
    fields = sorted(set(_SAMPLE_FIELDS) | set(model_extra_keys))
    for index in range(length):
        sample = dataset.sample(index)
        if not isinstance(sample, Mapping):
            raise TypeError(f"cache sample {index} must be a mapping")
        for required in ("video", "audio", "text", "text_mask", *model_extra_keys):
            if required not in sample or sample[required] is None:
                raise ValueError(f"cache sample {index} is missing {required!r}")
        _hash_part(digest, index.to_bytes(8, "big"))
        for name in fields:
            _hash_part(digest, name.encode("utf-8"))
            if name not in sample or sample[name] is None:
                _hash_part(digest, b"absent")
                continue
            _hash_part(digest, b"present")
            array = np.asarray(jax.device_get(sample[name]))
            if array.dtype.hasobject or array.dtype.kind in "US":
                raise TypeError(f"cache field {name!r} must be a numeric array")
            _hash_part(digest, array.dtype.str.encode("ascii"))
            _hash_part(digest, str(array.dtype).encode("ascii"))
            _hash_part(digest, json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
            contiguous = np.ascontiguousarray(array)
            digest.update(contiguous.nbytes.to_bytes(8, "big"))
            # Viewing as bytes also supports extension dtypes such as bfloat16,
            # whose buffer format is not necessarily understood by memoryview.
            digest.update(memoryview(contiguous.view(np.uint8)).cast("B"))
    return digest.hexdigest()


def _config_fingerprint(config: Mapping[str, Any], *, online_algorithm: str | None = None) -> str:
    trajectory = {name: config[name] for name in _TRAJECTORY_KEYS}
    if config.get("cudnn_attention", False):
        trajectory["attention"] = "cudnn-unmasked-bf16-v1"
    if config.get("convrot_large_backward_tiles", False):
        trajectory["convrot_backward"] = "large-tiles-v1"
    # Do not add defaults to the native trajectory: old snapshots must match.
    if config.get("online_convrot", False):
        if not online_algorithm:
            raise ValueError("online ConvRot algorithm is required for the trajectory fingerprint")
        trajectory.update(
            online_convrot=True,
            online_convrot_algorithm=online_algorithm,
            online_convrot_group_size=config["online_convrot_group_size"],
        )
    trajectory.update(
        schema=1,
        optimizer="adamw8bit-block256-v1" if config.get("optimizer") == "adamw8bit" else "adamw-fp32-constant-lr-v1",
        loss_reduction="mean-of-singleton-separate-modality-means-v1",
        epoch_grouping="short-last-group-v1",
        prng=PRNG_ALGORITHM,
        order=ORDER_ALGORITHM,
        data_digest=_DATA_ALGORITHM,
        reference_revision=_REFERENCE_REVISION,
    )
    encoded = json.dumps(trajectory, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _resolve_device(spec: str | None) -> Any:
    if spec is None:
        return jax.devices()[0]
    parts = spec.split(":")
    if len(parts) not in (1, 2) or parts[0] not in {"cpu", "gpu", "tpu"}:
        raise ValueError("device must be 'cpu[:index]', 'gpu[:index]' or 'tpu[:index]'")
    if len(parts) == 2 and (not parts[1].isdigit() or not parts[1]):
        raise ValueError("device index must be a nonnegative integer")
    index = int(parts[1]) if len(parts) == 2 else 0
    devices = jax.devices(parts[0])
    if index >= len(devices):
        raise ValueError(f"device {spec!r} is not available")
    return devices[index]


def epoch_order(length: int, seed: int, epoch: int, shuffle: bool) -> list[int]:
    """Recreate an epoch's order from its seed and epoch."""
    if length <= 0 or length >= 2**64 or not 0 <= seed < 2**32 or not 0 <= epoch < 2**64:
        raise ValueError("invalid length, seed or epoch for deterministic ordering")
    if not shuffle:
        return list(range(length))
    return shuffled_indices(length, seed=seed, epoch=epoch).tolist()


class TrainingInterrupted(RuntimeError):
    """A termination signal was honored after saving an optimizer boundary."""

    def __init__(self, signum: int, state: TrainState, snapshot: Path):
        self.signum = signum
        self.state = state
        self.snapshot = snapshot
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = str(signum)
        super().__init__(
            f"training interrupted by {name} after update {state.update_step}; "
            f"complete resume snapshot saved at {snapshot}"
        )


class _TimedSamples:
    """Measure only the cache reads already performed by update_group."""

    def __init__(self, dataset: Any):
        self.dataset = dataset
        self.seconds = 0.0

    def sample(self, index: int) -> Any:
        started = perf_counter()
        try:
            return self.dataset.sample(index)
        finally:
            self.seconds += perf_counter() - started


class Trainer:
    """Own the frozen runtime separately from its adapter-only train state."""

    def __init__(self, config: dict[str, Any]):
        self.config, self.flow = _normalize_config(config)
        profiling = self.config["profile"]
        init_started = perf_counter() if profiling else 0.0
        phase_started = init_started
        self._init_timings: dict[str, float] = {}
        self._io_timings = {
            "save": {"count": 0, "total_seconds": 0.0},
            "export": {"count": 0, "total_seconds": 0.0},
        } if profiling else {}
        self._runtime_seconds = 0.0

        def mark_initialization(name: str) -> None:
            nonlocal phase_started
            if profiling:
                now = perf_counter()
                self._init_timings[name] = now - phase_started
                phase_started = now

        self.output_dir = Path(self.config["output_dir"]).expanduser().resolve()
        self._resume_path = (
            Path(self.config["resume_from"]).expanduser().resolve()
            if self.config["resume_from"] is not None else None
        )
        self._last_saved_step: int | None = None
        self._has_run = False
        self.dataset = CacheDataset(self.config["manifest_path"])
        self.length = len(self.dataset)
        if self.length <= 0 or self.length >= 2**64:
            raise ValueError("cache dataset must be nonempty and fit a uint64 cursor")
        for index, record in enumerate(self.dataset.samples):
            if record.text_task_id not in (None, H3_CONDITIONING_TASK_IDS["t2va"]):
                raise ValueError(
                    f"cache sample {index} has conditioning task id {record.text_task_id}; "
                    "training supports only prompt-only T2VA (id 0)"
                )
        mark_initialization("dataset_index_seconds")
        base_digest = _file_sha256(self.config["checkpoint_path"])
        mark_initialization("checkpoint_hash_seconds")
        manifest_digest = _file_sha256(self.config["manifest_path"])
        mark_initialization("manifest_hash_seconds")
        data_digest = dataset_fingerprint(self.dataset, self.flow.model_extra_keys)
        mark_initialization("dataset_content_hash_seconds")
        if self.config["checkpoint_sha256"] is not None and self.config["checkpoint_sha256"] != base_digest:
            raise ValueError("checkpoint_sha256 does not match the checkpoint file")
        if self.config["dataset_sha256"] is not None and self.config["dataset_sha256"] != data_digest:
            raise ValueError("dataset_sha256 does not match the cache content")
        # Initialize the device after host-only integrity checks. Large frozen
        # checkpoints can take minutes to hash on a mounted filesystem.
        self.device = _resolve_device(self.config["device"])
        mark_initialization("device_select_seconds")
        self.checkpoint = Checkpoint(
            self.config["checkpoint_path"],
            online_convrot=self.config["online_convrot"],
            quantization_device=self.device,
            group_size=self.config["online_convrot_group_size"],
        )
        mark_initialization("checkpoint_index_seconds")
        metadata = self.checkpoint.metadata
        self._online_algorithm = (
            metadata["h3x.online_convrot_algorithm"] if self.config["online_convrot"] else None
        )
        self.fingerprints = {
            "base_sha256": base_digest,
            "manifest_sha256": manifest_digest,
            "dataset_sha256": data_digest,
            "config_sha256": _config_fingerprint(self.config, online_algorithm=self._online_algorithm),
        }
        self.run_info = {
            "prng": PRNG_ALGORITHM,
            "order": ORDER_ALGORITHM,
            "seed": self.config["seed"],
            "jax_version": jax.__version__,
            "jaxlib_version": jaxlib.__version__,
            "numpy_version": np.__version__,
            "jax_enable_x64": bool(jax.config.jax_enable_x64),
            "jax_threefry_partitionable": bool(getattr(jax.config, "jax_threefry_partitionable", False)),
            "device_platform": str(self.device.platform),
            "device_kind": str(self.device.device_kind),
            "device_id": int(self.device.id),
        }
        mark_initialization("metadata_seconds")
        with jax.default_device(self.device):
            adapters = init_adapters(
                self.checkpoint, adapter_init_key(self.config["seed"]), self.config["rank"], self.config["alpha"]
            )
            state = initialize_state(adapters, device=self.device, optimizer=self.config["optimizer"])
        mark_initialization("adapter_init_seconds")
        self.state = state
        if self._resume_path is not None:
            if self._resume_path.parent == self.output_dir:
                # Export-only users also read the resume state in __init__.
                # Hold the same writer lock while inspecting or repairing it.
                with RunDirectory(self.output_dir):
                    self.state = self._load_resume_state(self._resume_path, source_locked=True)
            else:
                # A nested directory has its *own* lock, too: ownership of its
                # parent is not ownership of the nested run.  Treat snapshots
                # outside this exact directory as read-only and never repair
                # or reconcile their generations under the wrong lock.
                self.state = self._load_resume_state(self._resume_path, source_locked=False)
        else:
            self._validate_cursor(self.state)
        mark_initialization("resume_load_seconds")
        use_cudnn = (
            self.config["cudnn_attention"] and self.device.platform == "gpu"
            and self.device.client.platform_version.lower().startswith("cuda")
        )
        model = FL2VAModel(
            metadata, self.checkpoint.shapes, self.checkpoint.groups,
            cudnn_attention=use_cudnn,
            convrot_large_backward_tiles=self.config["convrot_large_backward_tiles"],
        )
        self.runtime = SwappedModel(
            self.checkpoint,
            model,
            resident_blocks=self.config["resident_blocks"],
            checkpoint_to_host=self.config["checkpoint_to_host"],
            prefetch_weights=self.config["prefetch_weights"],
            pinned_host_blocks=self.config["pinned_host_blocks"],
            device=self.device,
            collect_timings=profiling,
        )
        self.last_metrics: dict[str, Any] | None = None
        self._order_epoch: int | None = None
        self._order: list[int] = []
        mark_initialization("runtime_init_seconds")
        if profiling:
            self._init_timings["total_seconds"] = phase_started - init_started

    def _load_resume_state(self, source: Path, *, source_locked: bool) -> TrainState:
        check = dict(template=self.state, fingerprints=self.fingerprints, run_info=self.run_info)
        state, recovered = load_resume_recovering(source, **check, device=self.device)
        # A readable but unsuitable predecessor is an error, not permission to
        # rewrite latest.  Dataset/limit checks belong to the trainer.
        self._validate_cursor(state)
        if source_locked:
            if recovered is not None:
                restore_resume_generation(source, recovered, **check)
            # Complete a transaction interrupted between its two renames, or
            # discard an uncommitted staging copy identical to latest.
            reconcile_resume_generations(source, **check)
        return state

    def _validate_cursor(self, state: TrainState) -> None:
        if state.accumulation_count != 0 or not 0 <= state.position < self.length:
            raise ResumeError("resume cursor is not a valid update boundary")
        if state.epoch >= 2**64 or state.micro_step != state.epoch * self.length + state.position:
            raise ResumeError("resume cursor and random-draw counter disagree")
        accumulation = self.config["accumulation_steps"]
        if state.position % accumulation:
            raise ResumeError("resume cursor is inside an accumulation group")
        updates_per_epoch = (self.length + accumulation - 1) // accumulation
        if state.update_step != state.epoch * updates_per_epoch + state.position // accumulation:
            raise ResumeError("resume update step and data cursor disagree")
        if state.epoch > self.config["epochs"] or (state.epoch == self.config["epochs"] and state.position):
            raise ResumeError("requested epoch limit is behind the resume cursor")
        if self.config["max_steps"] is not None and state.update_step > self.config["max_steps"]:
            raise ResumeError("requested max_steps is behind the resume update")

    def _current_order(self) -> list[int]:
        if self._order_epoch != self.state.epoch:
            self._order = epoch_order(self.length, self.config["seed"], self.state.epoch, self.config["shuffle"])
            self._order_epoch = self.state.epoch
        return self._order

    def _record_io_timing(self, operation: str, path: Path, started: float) -> None:
        elapsed = perf_counter() - started
        totals = self._io_timings[operation]
        totals["count"] += 1
        totals["total_seconds"] += elapsed
        print(json.dumps({
            "event": "profile_io",
            "operation": operation,
            "update_step": self.state.update_step,
            "path": str(path),
            "seconds": elapsed,
        }, sort_keys=True), flush=True)

    def _save(self) -> None:
        path = self.output_dir / "resume.npz"
        started = perf_counter() if self.config["profile"] else 0.0
        save_resume(path, self.state, fingerprints=self.fingerprints, run_info=self.run_info)
        self._last_saved_step = self.state.update_step
        if self.config["profile"]:
            self._record_io_timing("save", path, started)

    def _stop_at_boundary(self, signals: UpdateBoundarySignals) -> None:
        if signals.requested is None:
            return
        if self._last_saved_step != self.state.update_step:
            self._save()
        raise TrainingInterrupted(signals.requested, self.state, self.output_dir / "resume.npz")

    def _export_metadata(self) -> dict[str, str]:
        metadata = {
            "h3jax_step": str(self.state.update_step),
            "h3jax_base_sha256": self.fingerprints["base_sha256"],
            "h3jax_dataset_sha256": self.fingerprints["dataset_sha256"],
            "h3jax_config_sha256": self.fingerprints["config_sha256"],
        }
        if self._online_algorithm is not None:
            metadata.update(
                h3jax_online_convrot="true",
                h3jax_online_convrot_algorithm=self._online_algorithm,
                h3jax_online_convrot_group_size=str(self.config["online_convrot_group_size"]),
            )
        return metadata

    def _export(self, path: Path) -> None:
        started = perf_counter() if self.config["profile"] else 0.0
        export_adapters(path, self.state, metadata=self._export_metadata())
        if self.config["profile"]:
            self._record_io_timing("export", path, started)

    def run(self) -> TrainState:
        """Run under exclusive ownership; a signal raises after a safe save.

        Construction can read a snapshot for export-only callers.  The state
        is deliberately reloaded after acquiring the run lock: another writer
        might have completed between construction and this call.
        """
        if self._has_run:
            raise RuntimeError("a Trainer can run only once; explicitly resume with a new Trainer")
        cfg = self.config
        with UpdateBoundarySignals() as signals, RunDirectory(self.output_dir) as run_dir:
            self._has_run = True
            if self._resume_path is None:
                run_dir.require_empty_for_new_run()
                self._last_saved_step = None
            else:
                reload_started = perf_counter() if cfg["profile"] else 0.0
                self.state = self._load_resume_state(
                    self._resume_path, source_locked=self._resume_path.parent == self.output_dir
                )
                if cfg["profile"]:
                    self._init_timings["run_resume_reload_seconds"] = perf_counter() - reload_started
                self._order_epoch, self._order = None, []
                self._last_saved_step = (
                    self.state.update_step if self._resume_path == self.output_dir / "resume.npz" else None
                )
            if cfg["profile"]:
                print(json.dumps({
                    "event": "profile_init",
                    "unit": "seconds",
                    "timings": self._init_timings,
                }, sort_keys=True), flush=True)
            # A new run, or a resume into a different output directory, gets a
            # complete baseline before starting any optimizer update.  Thus a
            # hard kill during the first group still leaves a resume boundary.
            if self._last_saved_step is None:
                self._save()
            self._stop_at_boundary(signals)
            while self.state.epoch < cfg["epochs"] and (
                cfg["max_steps"] is None or self.state.update_step < cfg["max_steps"]
            ):
                self._stop_at_boundary(signals)
                position = self.state.position
                count = min(cfg["accumulation_steps"], self.length - position)
                indices = self._current_order()[position:position + count]
                next_position = position + count
                next_epoch = self.state.epoch
                if next_position == self.length:
                    next_epoch += 1
                    next_position = 0
                timed_samples = _TimedSamples(self.dataset) if cfg["profile"] else None
                update_started = perf_counter()
                result = update_group(
                    self.runtime,
                    timed_samples if timed_samples is not None else self.dataset,
                    self.state,
                    indices,
                    next_epoch=next_epoch,
                    next_position=next_position,
                    seed=cfg["seed"],
                    flow=self.flow,
                    learning_rate=cfg["learning_rate"],
                    beta1=cfg["beta1"],
                    beta2=cfg["beta2"],
                    epsilon=cfg["epsilon"],
                    weight_decay=cfg["weight_decay"],
                    max_grad_norm=cfg["max_grad_norm"],
                    device=self.device,
                    cudnn_attention=self.runtime.model.cudnn_attention,
                    layerwise_accumulation=cfg["layerwise_accumulation"],
                )
                self.state = result.state
                update_seconds = perf_counter() - update_started
                self.last_metrics = {
                    **result.metrics,
                    "update_seconds": update_seconds,
                    "memory_metrics": self.runtime.memory_metrics().as_dict(),
                }
                if cfg["profile"]:
                    timings = self.runtime.timing_metrics()
                    runtime_total = sum(phase["total_seconds"] for phase in timings["steps"].values())
                    runtime_seconds = max(0.0, runtime_total - self._runtime_seconds)
                    self._runtime_seconds = runtime_total
                    assert timed_samples is not None
                    self.last_metrics["runtime_timing_metrics"] = timings
                    self.last_metrics["profile"] = {
                        "unit": "seconds",
                        "initialization": self._init_timings,
                        "cache_read_seconds": timed_samples.seconds,
                        "runtime_microsteps_seconds": runtime_seconds,
                        # Includes RNG/batch creation, gradient accumulation,
                        # scalar reads, norm/clipping and AdamW.  It is not an
                        # isolated optimizer time; update_group exposes no
                        # optimizer timing hook.
                        "other_update_host_seconds": max(
                            0.0, update_seconds - timed_samples.seconds - runtime_seconds
                        ),
                        "optimizer_host_seconds": None,
                        # Cumulative, including baseline/final I/O. Separate
                        # profile_io records describe each completed operation.
                        "io_totals": self._io_timings,
                    }
                print(json.dumps({"event": "update", **self.last_metrics}, sort_keys=True), flush=True)
                self._stop_at_boundary(signals)
                if self.state.update_step % cfg["save_every"] == 0:
                    self._save()
                self._stop_at_boundary(signals)
                if self.state.update_step % cfg["export_every"] == 0:
                    self._export(self.output_dir / f"adapter-step-{self.state.update_step:08d}.safetensors")
            self._stop_at_boundary(signals)
            if self._last_saved_step != self.state.update_step:
                self._save()
            self._stop_at_boundary(signals)
            self._export(self.output_dir / "adapter-final.safetensors")
            self._stop_at_boundary(signals)
            return self.state


def train(config: dict[str, Any]) -> TrainState:
    """Construct and run a trainer; see this module's docstring for the schema."""
    return Trainer(config).run()

"""Read-only, uncompiled preflight for a trainer configuration.

The cache index covers the entire manifest; tensor values are inspected only
for up to three representative samples. The checkpoint is indexed only.
Transfer figures use stored bytes for native tensors and effective bytes for
online ConvRot; neither is measured device traffic or memory.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
from importlib.metadata import version
import os
from pathlib import Path
import re
import shutil
from typing import Any

import numpy as np

from .io.base import Checkpoint
from .io.cache import CacheDataset, H3_CONDITIONING_TASK_IDS
from .model import FL2VAModel
from .runtime.swap import select_device
from .train.trainer import _normalize_config, _resolve_device


__all__ = ["diagnose", "config_error_report"]

# These failures describe invalid inputs or unavailable resources. Programming
# errors are deliberately not hidden behind a successful-looking report.
_INPUT_ERRORS = (OSError, ValueError, TypeError, RuntimeError, KeyError, IndexError, OverflowError)
_SAMPLE_LIMIT = 3


def _report(config_path: str | Path | None) -> dict[str, Any]:
    return {
        "ok": False,
        "config_path": None if config_path is None else str(Path(config_path).expanduser().resolve()),
        "checks": {},
        "errors": [],
        "warnings": [],
        "scope": [
            "No training, compilation, adapter initialization, or output writes are performed.",
            "The entire manifest and cache headers are indexed; only selected sample payloads are checked.",
            "The checkpoint is indexed without quantizing weights.",
            "Checkpoint and dataset content hashes and resume compatibility are not verified.",
            "File permissions and free space are best-effort observations, not a guarantee of future writes.",
        ],
    }


def _error(report: dict[str, Any], check: str, message: str) -> None:
    report["errors"].append({"check": check, "message": message})


def config_error_report(error: Exception, config_path: str | Path | None = None) -> dict[str, Any]:
    """Make the same structured report when the TOML cannot be loaded."""
    report = _report(config_path)
    report["checks"]["config"] = {"ok": False, "error": str(error)}
    _error(report, "config", str(error))
    return report


def _known_int8_autotune_issue(device: Any, flags: str, jaxlib_version: str) -> bool:
    if (
        device.platform != "gpu" or "RTX 5090" not in device.device_kind
        or jaxlib_version != "0.12.1"
        or not device.client.platform_version.lower().startswith("cuda 12")
    ):
        return False
    autotune = re.findall(r"(?:^|\s)--xla_gpu_autotune_level(?:=|\s+)(\d+)(?=\s|$)", flags)
    deterministic = re.findall(
        r"(?:^|\s)--xla_gpu_deterministic_ops(?:=(true|false))?(?=\s|$)", flags, re.IGNORECASE,
    )
    return bool(autotune and autotune[-1] == "0" and (not deterministic or deterministic[-1].lower() == "false"))


def _transfer_estimate(
    sizes: dict[str, int], indices: tuple[int, ...], resident: int, *, online_convrot: bool = False,
    prefetch_weights: bool = False,
    pinned_host_blocks: int = 0,
) -> dict[str, Any]:
    """Simulate the weight store's LRU for cold and subsequent microsteps."""
    count = len(indices)
    maximum = max(0, count - 1)
    if not 0 <= resident <= maximum:
        raise ValueError(f"resident_blocks must be between 0 and {maximum}; at least one block must be streamed")
    block_sizes = {
        i: sum(size for name, size in sizes.items() if name.startswith(f"blocks.{i}."))
        for i in indices
    }
    tail = sum(size for name, size in sizes.items() if name == "final_layer" or name.startswith("final_layer."))
    prefix = sum(sizes.values()) - tail - sum(block_sizes.values())
    eligible = set(indices[:resident])
    streamed = [block_sizes[i] for i in indices[resident:]]
    if not 0 <= pinned_host_blocks <= len(streamed):
        raise ValueError(f"pinned_host_blocks must be between 0 and {len(streamed)}")
    prefetch_active = prefetch_weights and len(streamed) >= 3
    peak_staged = max([prefix, tail, *streamed])
    if prefetch_active:
        peak_staged = max(peak_staged, max(a + b for a, b in zip(streamed, streamed[1:])))
    residents: OrderedDict[int, None] = OrderedDict()
    bytes_key = "effective_bytes" if online_convrot else "stored_bytes"
    total_key = f"total_{bytes_key}"

    def phase() -> dict[str, Any]:
        return {
            "prefix": {"count": 0, bytes_key: 0},
            "blocks": {"count": 0, bytes_key: 0, "indices": []},
            "tail": {"count": 0, bytes_key: 0},
            "resident_hits": [],
            "resident_evictions": [],
            total_key: 0,
        }

    def acquire_block(index: int, result: dict[str, Any]) -> None:
        if index in eligible and index in residents:
            residents.move_to_end(index)
            result["resident_hits"].append(index)
            return
        if index not in eligible and count > 1:
            while len(residents) >= count - 1:
                evicted, _ = residents.popitem(last=False)
                result["resident_evictions"].append(evicted)
        result["blocks"]["count"] += 1
        result["blocks"][bytes_key] += block_sizes[index]
        result["blocks"]["indices"].append(index)
        if index in eligible:
            residents[index] = None

    def microstep() -> dict[str, Any]:
        forward, backward = phase(), phase()
        forward["prefix"] = {"count": 1, bytes_key: prefix}
        for index in indices:
            acquire_block(index, forward)
        # Runtime's finish-and-loss-gradient kernel stages the tail once.
        forward["tail"] = {"count": 1, bytes_key: tail}
        for index in reversed(indices):
            acquire_block(index, backward)
        for part in (forward, backward):
            part[total_key] = sum(part[name][bytes_key] for name in ("prefix", "blocks", "tail"))
        return {
            "forward_and_loss": forward, "backward_blocks": backward,
            total_key: forward[total_key] + backward[total_key],
            "resident_after": list(residents),
        }

    cold = microstep()
    warm = microstep()
    basis = "effective online ConvRot" if online_convrot else "on-disk"
    return {
        "basis": f"Checkpoint.tensor_nbytes {basis} sizes, summed per scheduled device_put",
        "note": (
            "Estimates, not measured H2D traffic or device memory: scale/dtype conversion may change bytes; "
            "on CPU a device_put is not necessarily a transfer. Excludes online quantization input/workspace, "
            "activations, checkpoint restores, batches, adapters, optimizer, compiler buffers and allocator overhead."
        ),
        "schedule": "prefix, blocks ascending, tail+loss gradient, blocks descending; no prefix backward",
        "configured_resident_blocks": resident,
        "max_nonresident_weight_slots": 2 if prefetch_active else 1,
        "peak_nonresident_weight_bytes": peak_staged,
        "pinned_host_weight_bytes": sum(streamed[:pinned_host_blocks]),
        "eligible_resident_indices": list(indices[:resident]),
        f"{bytes_key}_by_stage": {"prefix": prefix, "blocks": {str(i): block_sizes[i] for i in indices}, "tail": tail},
        "cold_microstep": cold,
        "steady_microstep": warm,
    }


def _mask_shape_error(shape: tuple[int, ...], target: tuple[int, ...]) -> str | None:
    """Mirror flow's host-side mask broadcasting rules without making JAX arrays."""
    def broadcasts(candidate: tuple[int, ...]) -> bool:
        try:
            return tuple(np.broadcast_shapes(candidate, target)) == target
        except ValueError:
            return False

    original = shape
    rank, batch = len(target), target[0]
    if len(shape) == 1 and shape[0] == batch:
        shape = (batch,) + (1,) * (rank - 1)
    elif len(shape) == 2 and shape[0] == batch and rank > 2:
        length = shape[1]
        if length == 1:
            shape = (batch,) + (1,) * (rank - 1)
        else:
            axes = [axis for axis in range(1, rank) if target[axis] == length]
            if len(axes) != 1:
                return f"mask shape {original} is ambiguous for {target}"
            shape_list = [batch] + [1] * (rank - 1)
            shape_list[axes[0]] = length
            shape = tuple(shape_list)
    elif len(shape) == rank - 1 and len(shape) > 1 and shape[0] == batch:
        candidates = {
            shape[:axis] + (1,) + shape[axis:]
            for axis in range(1, rank)
            if broadcasts(shape[:axis] + (1,) + shape[axis:])
        }
        if len(candidates) > 1:
            return f"mask shape {original} is ambiguous for {target}"
        if candidates:
            shape = candidates.pop()
    if not broadcasts(shape):
        return f"mask shape {original} cannot broadcast to {target}"
    return None


def _representatives(records: tuple[Any, ...]) -> list[int]:
    # Prefer different bucket/mask/partner layouts; fill remaining slots with
    # first, middle and last. This remains bounded even with many buckets.
    chosen: list[int] = []
    seen: set[tuple[Any, ...]] = set()
    for record in records:
        signature = (record.video_shape, record.audio_shape, record.text_hidden_shape,
                     record.video_loss_mask_key is not None, record.audio_loss_mask_key is not None,
                     record.audio_from_partner)
        if signature not in seen:
            seen.add(signature)
            chosen.append(record.index)
            if len(chosen) == _SAMPLE_LIMIT:
                return chosen
    for index in (0, len(records) // 2, len(records) - 1):
        if index not in chosen and len(chosen) < _SAMPLE_LIMIT:
            chosen.append(index)
    return chosen


def _sample_summary(dataset: CacheDataset, index: int, extras: tuple[str, ...]) -> dict[str, Any]:
    sample = dataset.sample(index)  # also checks actual mask values/ranges
    record = dataset.samples[index]
    for key in ("video", "audio", "text", "text_mask", *extras):
        if key not in sample or sample[key] is None:
            raise ValueError(f"sample {record.sample_id!r} is missing {key!r}")
    for key in ("video", "audio", "text"):
        array = np.asarray(sample[key])
        if array.dtype.kind != "f" and not (array.dtype.name == "bfloat16" or array.dtype.name.startswith("float8")):
            raise TypeError(f"sample {record.sample_id!r} {key} must be floating point, got {array.dtype}")
        if not np.isfinite(array).all():
            raise ValueError(f"sample {record.sample_id!r} {key} contains non-finite values")
    if "text_tags" in extras:
        tags = np.asarray(sample["text_tags"])
        if np.any((tags < 0) | (tags > 2)):
            raise ValueError(f"sample {record.sample_id!r} has text tags outside 0..2")
    fields = {name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in sample.items()}
    masks: dict[str, Any] = {}
    for modality in ("video", "audio"):
        key = f"{modality}_loss_mask"
        if key not in sample:
            masks[modality] = {"present": False, "default": "all valid"}
        else:
            mask = np.asarray(sample[key])
            masks[modality] = {
                "present": True, "shape": list(mask.shape), "dtype": str(mask.dtype),
                "min": float(mask.min()), "max": float(mask.max()), "nonzero": int(np.count_nonzero(mask)),
            }
    text_mask = np.asarray(sample["text_mask"])
    tags = np.asarray(sample["text_tags"])
    return {
        "index": index, "label": record.sample_id, "audio_from_partner": record.audio_from_partner,
        "text_task_id": record.text_task_id, "fields": fields, "loss_masks": masks,
        "text_mask": {"shape": list(text_mask.shape), "valid_tokens": int(np.count_nonzero(text_mask)),
                      "total_tokens": int(text_mask.size)},
        "text_tags": {"forwarded": "text_tags" in extras, "min": int(tags.min()), "max": int(tags.max())},
    }


def _dataset_check(dataset: CacheDataset, model: FL2VAModel | None, extras: tuple[str, ...], report: dict[str, Any]) -> dict[str, Any]:
    records = dataset.samples
    result: dict[str, Any] = {
        "ok": True, "manifest_path": str(dataset.manifest_path), "root": str(dataset.root),
        "version": dataset.version, "sample_count": len(records), "buckets": [],
        "model_shape_compatibility": "checked" if model is not None else "not checked: base spec unavailable",
        "representative_samples": [], "issues": [],
    }
    buckets: dict[tuple[Any, ...], dict[str, Any]] = {}

    def issue(message: str) -> None:
        result["issues"].append(message)
        _error(report, "dataset", message)
        result["ok"] = False

    for record in records:
        key = (record.video_shape, record.audio_shape, record.text_hidden_shape)
        if key not in buckets:
            buckets[key] = {
                "video_shape": [1, *record.video_shape], "audio_shape": [1, *record.audio_shape],
                "text_shape": [1, *record.text_hidden_shape], "text_mask_shape": [1, record.text_hidden_shape[0]],
                "labels": [], "count": 0, "video_loss_masks": 0, "audio_loss_masks": 0,
                "audio_partner_samples": 0,
            }
        bucket = buckets[key]
        bucket["labels"].append(record.sample_id)
        bucket["count"] += 1
        bucket["video_loss_masks"] += int(record.video_loss_mask_key is not None)
        bucket["audio_loss_masks"] += int(record.audio_loss_mask_key is not None)
        bucket["audio_partner_samples"] += int(record.audio_from_partner)
        prefix = f"sample {record.index} ({record.sample_id!r})"
        if record.text_task_id not in (None, H3_CONDITIONING_TASK_IDS["t2va"]):
            issue(f"{prefix} conditioning task id {record.text_task_id} is not prompt-only T2VA (0)")
        if model is not None:
            spec = model.config
            if record.video_shape[0] != spec.in_channels:
                issue(f"{prefix} video channels {record.video_shape[0]} != model {spec.in_channels}")
            if tuple(record.audio_shape[:2]) != (2, spec.audio_in_channels):
                issue(f"{prefix} audio channels {record.audio_shape[:2]} != model (2, {spec.audio_in_channels})")
            if record.text_hidden_shape[1] != spec.text_dim:
                issue(f"{prefix} text width {record.text_hidden_shape[1]} != model {spec.text_dim}")
            if any(dim % patch for dim, patch in zip(record.video_shape[1:], spec.patch_size)):
                issue(f"{prefix} video shape {record.video_shape} is not divisible by patch {spec.patch_size}")
        for modality, mask_shape, target in (
            ("video", record.video_loss_mask_shape, (1, *record.video_shape)),
            ("audio", record.audio_loss_mask_shape, (1, *record.audio_shape)),
        ):
            if mask_shape is not None:
                problem = _mask_shape_error((1, *mask_shape), target)
                if problem:
                    issue(f"{prefix} {modality} loss {problem}")
    result["buckets"] = list(buckets.values())
    result["payload_indices_attempted"] = _representatives(records)
    for index in result["payload_indices_attempted"]:
        try:
            result["representative_samples"].append(_sample_summary(dataset, index, extras))
        except _INPUT_ERRORS as exc:
            issue(f"sample {index} ({records[index].sample_id!r}) payload: {exc}")
    result["payloads_checked"] = len(result["representative_samples"])
    result["payload_sample_limit"] = _SAMPLE_LIMIT
    return result


def _output_check(path: Path, protected: set[Path]) -> dict[str, Any]:
    path = path.expanduser().resolve()
    ancestor = path
    while not ancestor.exists():
        if ancestor.is_symlink():
            raise ValueError(f"dangling output path symlink: {ancestor}")
        if ancestor == ancestor.parent:
            raise ValueError(f"no existing ancestor of output directory {path}")
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise ValueError(f"output directory or its ancestor is not a directory: {ancestor}")
    if not os.access(ancestor, os.W_OK | os.X_OK):
        raise ValueError(f"output directory or its existing ancestor is not writable/searchable: {ancestor}")
    existing_outputs = []
    for name in ("resume.npz", "adapter-final.safetensors"):
        target = path / name
        if target.is_dir():
            raise ValueError(f"planned output is a directory: {target}")
        if target.resolve() in protected:
            raise ValueError(f"planned output would replace an input: {target}")
        if target.exists() or target.is_symlink():
            existing_outputs.append(str(target))
    for source in protected:
        if source.parent == path and re.fullmatch(r"adapter-step-\d{8,}\.safetensors", source.name):
            raise ValueError(f"periodic output could replace an input: {source}")
    return {"ok": True, "path": str(path), "exists": path.exists(), "existing_ancestor": str(ancestor),
            "ancestor_writable_searchable": True, "free_bytes": shutil.disk_usage(ancestor).free,
            "existing_planned_outputs": existing_outputs,
            "note": "No directories or probe files were created; ACLs, quotas, races and later writes are not guaranteed."}


def diagnose(config: dict[str, Any], *, config_path: str | Path | None = None) -> dict[str, Any]:
    """Return a JSON-serializable preflight report without constructing a Trainer."""
    report = _report(config_path)
    checks = report["checks"]
    try:
        cfg, flow = _normalize_config(config)
    except _INPUT_ERRORS as exc:
        checks["config"] = {"ok": False, "error": str(exc)}
        _error(report, "config", str(exc))
        return report
    checks["config"] = {"ok": True, "checkpoint_path": cfg["checkpoint_path"],
                        "manifest_path": cfg["manifest_path"], "output_dir": cfg["output_dir"],
                        "rank": cfg["rank"], "accumulation_steps": cfg["accumulation_steps"],
                        "checkpoint_to_host": cfg["checkpoint_to_host"],
                        "prefetch_weights": cfg["prefetch_weights"],
                        "pinned_host_blocks": cfg["pinned_host_blocks"],
                        "cudnn_attention": cfg["cudnn_attention"],
                        "convrot_large_backward_tiles": cfg["convrot_large_backward_tiles"],
                        "online_convrot": cfg["online_convrot"],
                        "online_convrot_group_size": cfg["online_convrot_group_size"]}

    try:
        device = select_device(_resolve_device(cfg["device"]))
        if cfg["pinned_host_blocks"] and device.platform != "gpu":
            raise ValueError("pinned_host_blocks requires a GPU training device")
        checks["device"] = {"ok": True, "requested": cfg["device"], "platform": str(device.platform),
                            "id": int(device.id), "kind": str(device.device_kind)}
    except _INPUT_ERRORS as exc:
        checks["device"] = {"ok": False, "requested": cfg["device"], "error": str(exc)}
        _error(report, "device", str(exc))

    model = None
    try:
        checkpoint = Checkpoint(
            cfg["checkpoint_path"],
            online_convrot=cfg["online_convrot"],
            group_size=cfg["online_convrot_group_size"],
        )
        sizes = checkpoint.tensor_nbytes
        disk_sizes = checkpoint.on_disk_tensor_nbytes
        checks["base"] = {
            "ok": True, "path": str(checkpoint.path), "metadata": checkpoint.metadata,
            "tensor_count": len(sizes), "total_stored_tensor_bytes": sum(disk_sizes.values()),
            "total_effective_tensor_bytes": sum(sizes.values()),
            "block_indices": list(checkpoint.block_indices), "convrot_module_count": len(checkpoint.groups),
        }
        if (
            checkpoint.groups and checks["device"]["ok"]
            and _known_int8_autotune_issue(device, os.environ.get("XLA_FLAGS", ""), version("jaxlib"))
        ):
            report["warnings"].append(
                "RTX 5090 with JAX 0.12.1 CUDA 12 and disabled XLA autotuning produced incorrect signed "
                "INT8 GEMM results in validation. Use default autotuning with --xla_gpu_deterministic_ops=true "
                "to match the tested configuration."
            )
        if not Path(cfg["checkpoint_path"]).is_file():
            raise ValueError("trainer requires checkpoint_path to be a file for its checkpoint hash")
        model = FL2VAModel(checkpoint.metadata, checkpoint.shapes, checkpoint.groups)
        checks["base"]["fl2va"] = {"spec": asdict(model.config), "pruned": model.config.pruned,
                                   "compute_dtype": model.compute_dtype}
        try:
            checks["base"]["transfer_estimates"] = _transfer_estimate(
                sizes, checkpoint.block_indices, cfg["resident_blocks"], online_convrot=checkpoint.online_convrot,
                prefetch_weights=cfg["prefetch_weights"],
                pinned_host_blocks=cfg["pinned_host_blocks"],
            )
        except _INPUT_ERRORS as exc:
            checks["base"]["ok"] = False
            checks["base"]["transfer_estimates"] = {"error": str(exc)}
            _error(report, "base", str(exc))
    except _INPUT_ERRORS as exc:
        checks.setdefault("base", {})
        checks["base"].update(ok=False, error=str(exc))
        _error(report, "base", str(exc))

    protected = {Path(cfg[key]).expanduser().resolve() for key in ("checkpoint_path", "manifest_path")}
    if config_path is not None:
        protected.add(Path(config_path).expanduser().resolve())
    try:
        dataset = CacheDataset(cfg["manifest_path"])
        checks["dataset"] = _dataset_check(dataset, model, flow.model_extra_keys, report)
        for record in dataset.samples:
            protected.update((record.latent_path.resolve(), record.audio_path.resolve(), record.text_path.resolve()))
    except _INPUT_ERRORS as exc:
        checks["dataset"] = {"ok": False, "error": str(exc)}
        _error(report, "dataset", str(exc))

    if cfg["resume_from"] is not None:
        resume = Path(cfg["resume_from"])
        if not resume.is_file() or not os.access(resume, os.R_OK):
            checks["resume"] = {"ok": False, "path": str(resume), "error": "resume file is missing or unreadable"}
            _error(report, "resume", "resume file is missing or unreadable")
        else:
            checks["resume"] = {"ok": True, "path": str(resume), "note": "Contents and compatibility not checked."}
            # Replacing output_dir/resume.npz after loading is intentional.
            if resume.resolve() != (Path(cfg["output_dir"]) / "resume.npz").resolve():
                protected.add(resume.resolve())

    try:
        checks["output"] = _output_check(Path(cfg["output_dir"]), protected)
    except _INPUT_ERRORS as exc:
        checks["output"] = {"ok": False, "path": cfg["output_dir"], "error": str(exc)}
        _error(report, "output", str(exc))
    if cfg["checkpoint_sha256"] is not None or cfg["dataset_sha256"] is not None:
        report["warnings"].append("Configured expected hashes were not checked; the trainer checks them against full content.")
    report["ok"] = not report["errors"]
    return report

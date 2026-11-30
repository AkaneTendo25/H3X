"""CPU-only preflight coverage using the real synthetic checkpoint and caches."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

from h3x.cli import _load_config
from h3x.doctor import _known_int8_autotune_issue, _mask_shape_error, _transfer_estimate, diagnose


def test_known_int8_autotune_warning_matches_reproduced_configuration():
    from types import SimpleNamespace

    device = SimpleNamespace(
        platform="gpu", device_kind="NVIDIA GeForce RTX 5090",
        client=SimpleNamespace(platform_version="cuda 12090"),
    )
    disabled = "--xla_gpu_autotune_level=0"
    assert _known_int8_autotune_issue(device, disabled, "0.12.1")
    assert not _known_int8_autotune_issue(device, disabled + " --xla_gpu_deterministic_ops=true", "0.12.1")
    assert not _known_int8_autotune_issue(device, "", "0.12.1")
    assert not _known_int8_autotune_issue(device, disabled, "0.12.2")
from h3x.io.base import Checkpoint


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def _copy_cache(source: Path, destination: Path, changes: dict[str, np.ndarray]) -> None:
    with safe_open(str(source), framework="np") as handle:
        metadata = dict(handle.metadata() or {})
        tensors = {key: np.array(handle.get_tensor(key), copy=True) for key in handle.keys()}
    tensors.update(changes)
    save_file(tensors, str(destination), metadata=metadata)


def test_cli_doctor_is_read_only_and_reports_schedule(synthetic_cpu, cpu_cli):
    config = synthetic_cpu.train_config("doctor", "must-not-be-created", resident_blocks=1)
    before = _snapshot(synthetic_cpu.root)
    result = cpu_cli("doctor", config)
    report = json.loads(result.stdout)
    assert report["ok"] and not report["errors"]
    checks = report["checks"]
    assert checks["config"]["checkpoint_path"] == str(synthetic_cpu.checkpoint.resolve())
    assert checks["config"]["manifest_path"] == str(synthetic_cpu.manifest.resolve())
    assert checks["device"]["platform"] == "cpu"
    assert checks["output"]["ok"] and not checks["output"]["exists"]
    assert not synthetic_cpu.run_dir("must-not-be-created").exists()
    assert _snapshot(synthetic_cpu.root) == before

    checkpoint = Checkpoint(synthetic_cpu.checkpoint)
    base = checks["base"]
    assert base["total_stored_tensor_bytes"] == sum(checkpoint.tensor_nbytes.values())
    assert base["block_indices"] == [0, 1]
    assert base["fl2va"]["spec"]["in_channels"] == 2
    assert base["fl2va"]["spec"]["audio_in_channels"] == 4
    assert base["fl2va"]["spec"]["text_dim"] == 6
    assert base["convrot_module_count"] == 8

    data = checks["dataset"]
    assert data["sample_count"] == 3 and data["payloads_checked"] == 3
    bucket, = data["buckets"]
    assert bucket["video_shape"] == [1, 2, 1, 2, 2]
    assert bucket["audio_shape"] == [1, 2, 4, 3]
    assert bucket["text_shape"] == [1, 3, 6]
    assert bucket["labels"] == ["clip-0", "clip-1", "clip-2"]
    assert bucket["video_loss_masks"] == bucket["audio_loss_masks"] == 3
    assert bucket["audio_partner_samples"] == 1
    assert all(sample["loss_masks"]["video"]["present"] for sample in data["representative_samples"])

    estimates = base["transfer_estimates"]
    cold, warm = estimates["cold_microstep"], estimates["steady_microstep"]
    # With N=2 and N-1 residents, staging the streamed block evicts block 0.
    assert cold["forward_and_loss"]["blocks"]["indices"] == [0, 1]
    assert cold["forward_and_loss"]["resident_evictions"] == [0]
    assert cold["backward_blocks"]["blocks"]["indices"] == [1, 0]
    assert warm["forward_and_loss"]["blocks"]["indices"] == [1]
    assert warm["forward_and_loss"]["resident_hits"] == [0]
    assert warm["backward_blocks"]["blocks"]["indices"] == [1, 0]
    stages = estimates["stored_bytes_by_stage"]
    block0, block1 = stages["blocks"]["0"], stages["blocks"]["1"]
    assert cold["forward_and_loss"]["total_stored_bytes"] == stages["prefix"] + block0 + block1 + stages["tail"]
    assert cold["backward_blocks"]["total_stored_bytes"] == block1 + block0
    assert warm["forward_and_loss"]["total_stored_bytes"] == stages["prefix"] + block1 + stages["tail"]
    assert warm["backward_blocks"]["prefix"]["count"] == 0


def test_doctor_does_not_compile_or_construct_trainer(synthetic_cpu, monkeypatch):
    import jax
    from h3x.train.trainer import Trainer

    config_path = synthetic_cpu.train_config("no-jit", "no-training")
    config = _load_config(config_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("preflight must not compile or construct a trainer")

    monkeypatch.setattr(jax, "jit", forbidden)
    monkeypatch.setattr(Trainer, "__init__", forbidden)
    report = diagnose(config, config_path=config_path)
    assert report["ok"], report["errors"]
    assert not synthetic_cpu.run_dir("no-training").exists()


def test_full_manifest_task_checks_with_bounded_payload_sampling(synthetic_cpu):
    source = synthetic_cpu.cache_dir / synthetic_cpu.rows[0]["text"]
    other = synthetic_cpu.cache_dir / "conditioned_mmh3_te.safetensors"
    _copy_cache(source, other, {"mmh3_conditioning_task_int64": np.array(1, dtype=np.int64)})
    rows = []
    for index in range(5):
        row = dict(synthetic_cpu.rows[0], id=f"many-{index}")
        if index == 1:
            row["text"] = other.name
        rows.append(row)
    synthetic_cpu.write_manifest("many.toml", rows)
    config_path = synthetic_cpu.train_config("many", "unused", manifest_path="../many.toml")
    report = diagnose(_load_config(config_path), config_path=config_path)
    assert not report["ok"]
    data = report["checks"]["dataset"]
    assert data["sample_count"] == 5 and data["payloads_checked"] == 3
    assert [item["index"] for item in data["representative_samples"]] == [0, 2, 4]
    assert any("many-1" in issue and "T2VA" in issue for issue in data["issues"])
    assert data["buckets"][0]["labels"] == [f"many-{i}" for i in range(5)]


def test_bad_mask_payload_and_model_shape_are_reported(synthetic_cpu):
    row = dict(synthetic_cpu.rows[0])
    source = synthetic_cpu.cache_dir / row["latent"]
    bad = synthetic_cpu.cache_dir / "bad_mmh3.safetensors"
    _copy_cache(source, bad, {
        "latents_1x2x2_float32": np.zeros((3, 1, 2, 2), dtype=np.float32),
        "video_loss_mask": np.full((1, 2, 2), 2.0, dtype=np.float32),
    })
    row["latent"] = bad.name
    synthetic_cpu.write_manifest("bad.toml", [row])
    config_path = synthetic_cpu.train_config("bad", "unused", manifest_path="../bad.toml")
    report = diagnose(_load_config(config_path), config_path=config_path)
    assert not report["ok"]
    issues = report["checks"]["dataset"]["issues"]
    assert any("video channels" in issue for issue in issues)
    assert any("mask" in issue and "[0, 1]" in issue for issue in issues)
    assert not synthetic_cpu.run_dir("unused").exists()


def test_multiple_buckets_missing_masks_and_missing_modality(synthetic_cpu):
    variant = synthetic_cpu.cache_dir / "variant_mmh3.safetensors"
    tensors = {
        "latents_1x4x2_float32": np.zeros((2, 1, 4, 2), dtype=np.float32),
        "latents_audio_2x4x3_float32": np.zeros((2, 4, 3), dtype=np.float32),
    }
    metadata = {"architecture": "minimax_h3", "format": "pt"}
    save_file(tensors, str(variant), metadata=metadata)
    row = dict(synthetic_cpu.rows[0], id="different-bucket", latent=variant.name)
    synthetic_cpu.write_manifest("buckets.toml", [synthetic_cpu.rows[0], row])
    config_path = synthetic_cpu.train_config("buckets", "unused", manifest_path="../buckets.toml")
    report = diagnose(_load_config(config_path), config_path=config_path)
    assert report["ok"], report["errors"]
    first, second = report["checks"]["dataset"]["buckets"]
    assert first["labels"] == ["clip-0"]
    assert second["labels"] == ["different-bucket"] and second["video_shape"] == [1, 2, 1, 4, 2]
    sample = report["checks"]["dataset"]["representative_samples"][1]
    assert not sample["loss_masks"]["video"]["present"]
    assert sample["loss_masks"]["audio"]["default"] == "all valid"
    assert sample["text_mask"]["valid_tokens"] == 3

    missing = synthetic_cpu.cache_dir / "missing-audio_mmh3.safetensors"
    save_file({"latents_1x4x2_float32": tensors["latents_1x4x2_float32"]}, str(missing), metadata=metadata)
    row["latent"] = missing.name
    synthetic_cpu.write_manifest("missing.toml", [row])
    config_path = synthetic_cpu.train_config("missing", "unused", manifest_path="../missing.toml")
    report = diagnose(_load_config(config_path), config_path=config_path)
    assert not report["ok"] and not report["checks"]["dataset"]["ok"]
    assert "both video and audio" in report["checks"]["dataset"]["error"]
    assert not synthetic_cpu.run_dir("unused").exists()


def test_output_collision_is_reported_without_modifying_inputs(synthetic_cpu):
    import shutil

    source = synthetic_cpu.cache_dir / synthetic_cpu.rows[0]["latent"]
    target = synthetic_cpu.cache_dir / "adapter-final.safetensors"
    shutil.copyfile(source, target)
    row = dict(synthetic_cpu.rows[0], latent=target.name)
    synthetic_cpu.write_manifest("collision.toml", [row])
    config_path = synthetic_cpu.train_config(
        "collision", "unused", manifest_path="../collision.toml", output_dir="../caches"
    )
    before = _snapshot(synthetic_cpu.root)
    report = diagnose(_load_config(config_path), config_path=config_path)
    assert not report["ok"] and "replace an input" in report["checks"]["output"]["error"]
    assert _snapshot(synthetic_cpu.root) == before


def test_device_output_and_invalid_config_failures_are_structured(synthetic_cpu, monkeypatch):
    import h3x.doctor as doctor

    config_path = synthetic_cpu.train_config("unavailable", "unused", output_dir="../base.safetensors")

    def unavailable(_spec):
        raise RuntimeError("synthetic unavailable device")

    monkeypatch.setattr(doctor, "_resolve_device", unavailable)
    report = diagnose(_load_config(config_path), config_path=config_path)
    assert not report["ok"]
    assert "synthetic unavailable" in report["checks"]["device"]["error"]
    assert not report["checks"]["output"]["ok"]
    assert report["checks"]["base"]["ok"] and report["checks"]["dataset"]["ok"]
    invalid = diagnose({})
    assert not invalid["ok"] and invalid["errors"][0]["check"] == "config"


def test_mask_ambiguity_and_zero_resident_transfer_estimate():
    assert _mask_shape_error((1, 3), (1, 2, 4, 3)) is None
    assert "ambiguous" in _mask_shape_error((1, 2), (1, 2, 4, 2))
    sizes = {"condition_proj.weight": 10, "blocks.0.weight": 20,
             "blocks.1.weight": 30, "final_layer.weight": 40}
    estimate = _transfer_estimate(sizes, (0, 1), 0)
    for key in ("cold_microstep", "steady_microstep"):
        step = estimate[key]
        assert step["forward_and_loss"]["total_stored_bytes"] == 100
        assert step["backward_blocks"]["total_stored_bytes"] == 50
        assert step["backward_blocks"]["blocks"]["indices"] == [1, 0]
    with pytest.raises(ValueError, match="at least one block"):
        _transfer_estimate(sizes, (0, 1), 2)

    sizes["blocks.2.weight"] = 50
    estimate = _transfer_estimate(sizes, (0, 1, 2), 1)
    cold, warm = estimate["cold_microstep"], estimate["steady_microstep"]
    assert cold["forward_and_loss"]["total_stored_bytes"] == 150
    assert cold["backward_blocks"]["total_stored_bytes"] == 80
    assert warm["forward_and_loss"]["total_stored_bytes"] == 130
    assert warm["backward_blocks"]["total_stored_bytes"] == 80
    assert warm["forward_and_loss"]["resident_evictions"] == []
    assert estimate["max_nonresident_weight_slots"] == 1
    assert estimate["peak_nonresident_weight_bytes"] == 50
    prefetched = _transfer_estimate(sizes, (0, 1, 2), 0, prefetch_weights=True)
    assert prefetched["max_nonresident_weight_slots"] == 2
    assert prefetched["peak_nonresident_weight_bytes"] == 80
    limited = _transfer_estimate(sizes, (0, 1, 2), 1, prefetch_weights=True)
    assert limited["max_nonresident_weight_slots"] == 1
    assert limited["peak_nonresident_weight_bytes"] == 50
    pinned = _transfer_estimate(sizes, (0, 1, 2), 1, pinned_host_blocks=2)
    assert pinned["pinned_host_weight_bytes"] == 80
    with pytest.raises(ValueError, match="pinned_host_blocks"):
        _transfer_estimate(sizes, (0, 1, 2), 1, pinned_host_blocks=3)

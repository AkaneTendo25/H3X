"""CPU coverage for online ConvRot configuration, inventory and snapshots."""

from __future__ import annotations

import json

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

from h3x.cli import _load_config, main
from h3x.io.base import Checkpoint
from h3x.train.trainer import _config_fingerprint, _normalize_config


@pytest.fixture
def dense_base(synthetic_cpu):
    # Replace native INT8 fixture tensors with small, invented dense values;
    # this fixture need not reconstruct the native weights or match its output.
    with safe_open(str(synthetic_cpu.checkpoint), framework="np") as source:
        metadata = source.metadata()
        tensors = {}
        for name in source.keys():
            if name.endswith((".weight_quant", ".weight_scale", ".scale_weight")):
                continue
            value = np.array(source.get_tensor(name), copy=True)
            tensors[name] = value.astype(np.float32) * np.float32(0.012) if value.dtype == np.int8 else value
    path = synthetic_cpu.root / "dense.safetensors"
    save_file(tensors, str(path), metadata=metadata)
    return path


def test_config_defaults_preserve_native_fingerprint(synthetic_cpu):
    path = synthetic_cpu.train_config("default", "unused")
    source = _load_config(path)
    native, _ = _normalize_config(source)
    explicit, _ = _normalize_config(dict(source, online_convrot=False, online_convrot_group_size=256))
    assert native["online_convrot"] is False
    assert native["online_convrot_group_size"] == 256
    assert _config_fingerprint(native) == _config_fingerprint(explicit)
    fused, _ = _normalize_config(dict(source, cudnn_attention=True))
    assert native["cudnn_attention"] is False
    assert _config_fingerprint(native) != _config_fingerprint(fused)
    large_tiles, _ = _normalize_config(dict(source, convrot_large_backward_tiles=True))
    assert native["convrot_large_backward_tiles"] is False
    assert _config_fingerprint(native) != _config_fingerprint(large_tiles)


@pytest.mark.parametrize(("changes", "error", "message"), [
    ({"online_convrot": "true"}, TypeError, "must be boolean"),
    ({"online_convrot": True, "online_convrot_group_size": 8}, ValueError, "power of four"),
    ({"online_convrot": True, "online_convrot_group_size": True}, ValueError, "must be an integer"),
    ({"online_convrot": False, "online_convrot_group_size": 4}, ValueError, "requires online_convrot = true"),
    ({"online_convrot": True, "checkpoint_path": "model.safetensors.index.json"}, ValueError, "single .safetensors"),
])
def test_invalid_quantization_config(synthetic_cpu, changes, error, message):
    source = _load_config(synthetic_cpu.train_config("invalid", "unused"))
    with pytest.raises(error, match=message):
        _normalize_config(dict(source, **changes))


def test_inspect_and_doctor_report_effective_sizes_without_conversion(synthetic_cpu, dense_base, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("inventory and preflight must not read or quantize model tensors")

    monkeypatch.setattr(Checkpoint, "_read_many", forbidden)
    monkeypatch.setattr(Checkpoint, "_online_pair", forbidden)
    before = dense_base.read_bytes()

    assert main(["inspect", str(dense_base), "--tensors"]) == 0
    native = json.loads(capsys.readouterr().out)
    assert native["online_convrot"] is False and native["convrot_module_count"] == 0
    assert native["total_tensor_bytes"] == native["total_on_disk_tensor_bytes"]

    assert main([
        "inspect", str(dense_base), "--online-convrot", "--online-convrot-group-size", "4", "--tensors",
    ]) == 0
    online = json.loads(capsys.readouterr().out)
    assert online["online_convrot"] is True
    assert set(online["convrot_groups"].values()) == {4}
    assert online["on_disk_tensor_nbytes"] == native["tensor_nbytes"]
    module = "blocks.0.attn.qkv_proj"
    assert online["convrot_groups"][module] == 4
    assert online["on_disk_tensor_nbytes"][module + ".weight"] == 24 * 8 * 4
    assert online["tensor_nbytes"][module + ".weight"] == 24 * 8
    assert online["tensor_nbytes"][module + ".scale_weight"] == 24 * 4
    assert online["shapes"][module + ".scale_weight"] == [24, 1]
    assert module + ".scale_weight" not in online["on_disk_tensor_nbytes"]
    assert online["total_tensor_bytes"] < online["total_on_disk_tensor_bytes"]

    config = synthetic_cpu.train_config(
        "doctor-online", "unused", checkpoint_path="../dense.safetensors",
        online_convrot=True, online_convrot_group_size=4,
    )
    assert main(["doctor", str(config)]) == 0
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert checks["config"]["online_convrot"] is True
    assert checks["config"]["online_convrot_group_size"] == 4
    base = checks["base"]
    assert base["metadata"] == online["metadata"]
    assert base["total_stored_tensor_bytes"] == online["total_on_disk_tensor_bytes"]
    assert base["total_effective_tensor_bytes"] == online["total_tensor_bytes"]
    assert base["convrot_module_count"] == online["convrot_module_count"]
    estimates = base["transfer_estimates"]
    assert estimates["effective_bytes_by_stage"]["blocks"] == {
        prefix.removeprefix("blocks."): nbytes for prefix, nbytes in online["block_tensor_bytes"].items()
    }
    cold = estimates["cold_microstep"]
    assert cold["forward_and_loss"]["total_effective_bytes"] == online["total_tensor_bytes"]
    assert cold["backward_blocks"]["total_effective_bytes"] == sum(online["block_tensor_bytes"].values())
    assert dense_base.read_bytes() == before
    assert not synthetic_cpu.run_dir("unused").exists()


def test_online_preflight_rejects_native_int8(synthetic_cpu, capsys):
    path = synthetic_cpu.train_config("wrong-base", "unused", online_convrot=True, online_convrot_group_size=4)
    assert main(["doctor", str(path)]) == 1
    assert "prequantized" in json.loads(capsys.readouterr().out)["checks"]["base"]["error"]
    with pytest.raises(SystemExit) as exc:
        main(["inspect", str(synthetic_cpu.checkpoint), "--online-convrot"])
    assert exc.value.code == 1
    assert "prequantized" in capsys.readouterr().err


def test_online_resume_and_export_require_same_policy(synthetic_cpu, dense_base, capsys):
    def config(name, steps, *, online=True, group=4):
        return synthetic_cpu.train_config(
            name, "online", checkpoint_path=str(dense_base), max_steps=steps,
            accumulation_steps=1, online_convrot=online, online_convrot_group_size=group,
        )

    start = config("online-start", 1)
    extended = config("online-resume", 2)
    run = synthetic_cpu.run_dir("online")
    snapshot = run / "resume.npz"
    before = dense_base.read_bytes()
    assert main(["train", str(start)]) == 0
    first_snapshot = snapshot.read_bytes()

    disabled = config("online-disabled", 2, online=False, group=256)
    different_group = config("online-different-group", 2, group=16)
    for wrong_config in (disabled, different_group):
        capsys.readouterr()
        with pytest.raises(SystemExit) as exc:
            main(["resume", str(wrong_config)])
        assert exc.value.code == 1
        assert "fingerprint mismatch" in capsys.readouterr().err
        assert snapshot.read_bytes() == first_snapshot

    assert main(["resume", str(extended)]) == 0
    destination = run / "reloaded.safetensors"
    assert main(["export", str(extended), str(destination)]) == 0
    with safe_open(str(run / "adapter-final.safetensors"), framework="np") as final:
        trained_metadata = final.metadata()
    with safe_open(str(destination), framework="np") as reloaded:
        assert reloaded.metadata() == trained_metadata
    assert trained_metadata["h3jax_step"] == "2"
    assert trained_metadata["h3jax_online_convrot"] == "true"
    assert trained_metadata["h3jax_online_convrot_group_size"] == "4"
    assert trained_metadata["h3jax_online_convrot_algorithm"]
    assert dense_base.read_bytes() == before

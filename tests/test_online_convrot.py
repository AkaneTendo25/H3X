"""Online ConvRot numerics, bounded transfers, and lazy checkpoint integration."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import h3x.io.online_convrot as online
from h3x.io.base import Checkpoint, CheckpointError


_BF16 = np.dtype(jnp.bfloat16)
_H4 = np.array(
    ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1)),
    dtype=np.float32,
)


def _values(rows, width, seed, dtype=_BF16):
    # Binary fractions make the independent FP32 matrix reduction exact for
    # these small groups, including when the source itself is F16 or F32.
    rng = np.random.default_rng(seed)
    values = rng.integers(-500, 501, size=(rows, width), dtype=np.int32).astype(np.float32)
    values /= np.float32(128)
    if rows:
        values[0] = 0
    return values.astype(dtype)


def _reference_quantize(rotated):
    dtype = rotated.dtype
    value = rotated.astype(np.float32)
    maximum = np.max(np.abs(value), axis=-1, keepdims=True)
    scale = np.maximum(maximum / np.float32(127), np.float32(1e-30))
    # Match reference's _int8_scale_for_math: the saved FP32 scale is narrowed for
    # the division, and a narrowed zero becomes the dtype's smallest normal.
    source_scale = scale.astype(dtype)
    tiny = np.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    source_scale = np.where(source_scale == 0, tiny, source_scale)
    # The division uses the narrowed denominator and the quotient is rounded
    # back to the rotated source dtype before the integer round.
    quotient = (
        rotated.astype(np.float32) / source_scale.astype(np.float32)
    ).astype(dtype).astype(np.float32)
    weight = np.clip(np.rint(quotient), -128, 127).astype(np.int8)
    return weight, scale


def _reference_weight(source, group):
    matrix = _H4
    size = 4
    while size < group:
        matrix = np.kron(matrix, _H4)
        size *= 4
    matrix = matrix * np.float32(1 / math.sqrt(group))
    grouped = source.astype(np.float32).reshape(-1, group)
    rotated = (grouped @ matrix).reshape(source.shape).astype(source.dtype)
    return _reference_quantize(rotated)


def _write_safetensors(path, tensors, metadata=None):
    """Write a genuine safetensors header, including native BF16 payloads."""
    codes = {
        _BF16: "BF16",
        np.dtype(np.float16): "F16",
        np.dtype(np.float32): "F32",
        np.dtype(np.int8): "I8",
    }
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    chunks = []
    offset = 0
    for name, value in tensors.items():
        value = np.ascontiguousarray(value)
        payload = value.tobytes()
        header[name] = {
            "dtype": codes[value.dtype],
            "shape": list(value.shape),
            "data_offsets": [offset, offset + len(payload)],
        }
        chunks.append(payload)
        offset += len(payload)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(chunks))


@pytest.fixture
def dense_checkpoint(tmp_path):
    tensors = {
        "blocks.0.attn.qkv.weight": _values(11, 16, 10),
        "blocks.0.attn.qkv.bias": np.linspace(-1, 1, 11, dtype=np.float32),
        "blocks.0.norm.weight": _values(2, 16, 11),
        "blocks.0.extra.weight": _values(3, 15, 12),
        "blocks.2.mlp.fc1.weight": _values(7, 16, 13),
        "condition_proj.weight": _values(4, 16, 14),
        "final_layer.linear.weight": _values(4, 16, 15),
    }
    path = tmp_path / "dense.safetensors"
    _write_safetensors(path, tensors, {"fixture": "online"})
    return path, tensors


def test_reference_source_dtype_scale_ties_and_clamp():
    # The saved FP32 scale is narrowed for the division.  For row 0 that moves
    # 100/127 upward, so the row maximum quantizes to 126 rather than 127.
    # Row 1 has an exact scale of one and exposes round-to-even ties.  Row 2
    # casts 175/127 downward enough for the negative maximum to reach -128.
    rotated = np.array(
        [
            [100, 1.96875, -1.96875, 2.75, -2.75, 0],
            [127, 2.5, 3.5, -2.5, -3.5, -127],
            [-175, 175, -175, 175, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=_BF16,
    )
    cpu = jax.local_devices(backend="cpu")[0]
    quantized, scale = jax.jit(online._quantize_rotated_rows)(jax.device_put(rotated, cpu))
    np.testing.assert_array_equal(
        np.asarray(quantized),
        [
            [126, 2, -2, 3, -3, 0],
            [127, 2, 4, -2, -4, -127],
            [-128, 127, -128, 127, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
    )
    expected_scale = np.array(
        [
            [np.float32(100) / np.float32(127)],
            [1],
            [np.float32(175) / np.float32(127)],
            [1e-30],
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(np.asarray(scale), expected_scale)
    # Dividing by the saved FP32 scale would keep the maximum at 127; the
    # narrowed denominator is what moves it to 126.
    direct_fp32 = np.rint(rotated[0].astype(np.float32) / expected_scale[0, 0])
    assert direct_fp32[0] == 127 and direct_fp32[1] == 3
    assert np.asarray(quantized)[0, 0] == 126
    # 1.96875 / narrowed scale is 2.495, which narrows to the BF16 tie 2.5.
    assert np.asarray(quantized)[0, 1] == 2
    assert np.asarray(quantized).dtype == np.int8
    assert np.asarray(scale).dtype == np.float32


def test_fp32_scales_and_bf16_quotients_match_reference_under_jit():
    rng = np.random.default_rng(472)
    rotated = rng.normal(size=(257, 272)).astype(_BF16)
    rotated[0] = 0
    rotated[1] = np.float32(1e-35)
    expected_weight, expected_scale = _reference_quantize(rotated)
    cpu = jax.local_devices(backend="cpu")[0]
    actual_weight, actual_scale = jax.jit(online._quantize_rotated_rows)(jax.device_put(rotated, cpu))
    np.testing.assert_array_equal(np.asarray(actual_weight), expected_weight)
    np.testing.assert_array_equal(np.asarray(actual_scale), expected_scale)
    assert expected_scale[0, 0] == np.float32(1e-30)
    assert expected_scale[1, 0] == np.float32(1e-30)


@pytest.mark.parametrize(
    ("group", "width", "dtype"),
    [
        (4, 12, _BF16),
        (16, 32, _BF16),
        (16, 32, np.float16),
        (16, 32, np.float32),
        (256, 256, _BF16),
    ],
)
def test_weight_rotation_and_quantization_against_independent_reference(group, width, dtype):
    source = _values(17, width, 120 + group, dtype)
    expected_weight, expected_scale = _reference_weight(source, group)
    weight, scale = online.quantize_mmap_weight(source, group, "cpu:0")
    np.testing.assert_array_equal(weight, expected_weight)
    np.testing.assert_array_equal(scale, expected_scale)
    assert weight.shape == source.shape and weight.dtype == np.int8
    assert scale.shape == (source.shape[0], 1) and scale.dtype == np.float32
    assert not weight.flags.writeable and not scale.flags.writeable



def test_readonly_bf16_mmap_is_transferred_in_bounded_row_tiles(tmp_path, monkeypatch):
    values = _values(19, 16, 141)
    path = tmp_path / "weight.raw"
    path.write_bytes(values.tobytes())
    source = np.memmap(path, mode="r", dtype=_BF16, shape=values.shape)
    assert not source.flags.writeable
    monkeypatch.setattr(online, "_ROW_TILE", 8)
    cpu = jax.local_devices(backend="cpu")[0]
    original_put = jax.device_put
    transfers = []

    def record_put(value, *args, **kwargs):
        if isinstance(value, np.ndarray) and value.ndim == 2 and np.shares_memory(value, source):
            device = args[0] if args else kwargs.get("device")
            transfers.append((value.shape, device))
        return original_put(value, *args, **kwargs)

    monkeypatch.setattr(online.jax, "device_put", record_put)
    weight, scale = online.quantize_mmap_weight(source, 4, cpu)
    assert transfers == [((8, 16), cpu), ((8, 16), cpu), ((3, 16), cpu)]
    expected_weight, expected_scale = _reference_weight(values, 4)
    np.testing.assert_array_equal(weight, expected_weight)
    np.testing.assert_array_equal(scale, expected_scale)
    np.testing.assert_array_equal(source.astype(np.float32), values.astype(np.float32))
    assert not np.shares_memory(weight, source) and not np.shares_memory(scale, source)
    with pytest.raises(ValueError):
        weight[0, 0] = 1
    with pytest.raises(ValueError):
        scale[0, 0] = 1


def test_device_selectors_and_committed_jit_result():
    default = jax.local_devices()[0]
    cpu = jax.local_devices(backend="cpu")[0]
    assert online._resolve_device(None) == default
    assert online._resolve_device(0) == default
    assert online._resolve_device(np.int64(0)) == default
    assert online._resolve_device("cpu") == cpu
    assert online._resolve_device("cpu:0") == cpu
    assert online._resolve_device(cpu) == cpu
    tile = jax.device_put(_values(3, 16, 151), cpu)
    weight, scale = online._quantize_tile(tile, 4)
    assert weight.devices() == {cpu}
    assert scale.devices() == {cpu}


def test_explicit_nondefault_device():
    # JAX must see the two-device flag before initializing its CPU backend.
    script = """
import jax
import numpy as np
from h3x.io.online_convrot import _quantize_tile, quantize_mmap_weight

first, other = jax.local_devices()
source = np.arange(48, dtype=np.float32).reshape(3, 16)
weight, scale = _quantize_tile(jax.device_put(source, other), 4)
assert first != other and weight.devices() == scale.devices() == {other}
host_weight, host_scale = quantize_mmap_weight(source, 4, other)
expected_weight, expected_scale = jax.device_get((weight, scale))
np.testing.assert_array_equal(host_weight, expected_weight)
np.testing.assert_array_equal(host_scale, expected_scale)
"""
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=2")
    source = Path(__file__).resolve().parents[1] / "src"
    if source.is_dir():
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(source), env.get("PYTHONPATH"))))
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("device_request", "error"),
    [
        (True, TypeError),
        (0.5, TypeError),
        (-1, ValueError),
        ("", ValueError),
        ("cpu:-1", ValueError),
        ("cpu:0:1", ValueError),
        ("cpu:999999", ValueError),
        ("not-a-real-backend:0", ValueError),
    ],
)
def test_invalid_device_requests(device_request, error):
    with pytest.raises(error):
        online._resolve_device(device_request)


@pytest.mark.parametrize(
    ("source", "error"),
    [
        (np.zeros(8, dtype=np.float32), ValueError),
        (np.zeros((0, 8), dtype=np.float32), ValueError),
        (np.zeros((2, 0), dtype=np.float32), ValueError),
        (np.zeros((2, 8), dtype=np.int8), TypeError),
        (np.zeros((2, 8), dtype=np.float64), TypeError),
        ([[0.0] * 8], TypeError),
    ],
)
def test_invalid_source_is_rejected(source, error):
    with pytest.raises(error):
        online.quantize_mmap_weight(source, 4, "cpu:0")


@pytest.mark.parametrize(
    ("group", "error"),
    [(True, TypeError), (4.0, TypeError), (0, ValueError), (3, ValueError), (8, ValueError), (16, ValueError)],
)
def test_invalid_group_is_rejected(group, error):
    with pytest.raises(error):
        online.quantize_mmap_weight(np.zeros((2, 8), dtype=np.float32), group, "cpu:0")


def test_checkpoint_inventory_lazy_blocks_cache_and_unchanged_file(dense_checkpoint):
    path, tensors = dense_checkpoint
    original_file = path.read_bytes()
    checkpoint = Checkpoint(path, online_convrot=True, group_size=4, quantization_device="cpu:0")
    weight0 = "blocks.0.attn.qkv.weight"
    scale0 = "blocks.0.attn.qkv.scale_weight"
    weight2 = "blocks.2.mlp.fc1.weight"
    scale2 = "blocks.2.mlp.fc1.scale_weight"

    assert checkpoint.online_convrot
    assert checkpoint.block_indices == (0, 2)
    assert checkpoint.groups == {"blocks.0.attn.qkv": 4, "blocks.2.mlp.fc1": 4}
    assert checkpoint.shapes[weight0] == tensors[weight0].shape
    assert checkpoint.shapes[scale0] == (tensors[weight0].shape[0], 1)
    assert scale0 not in checkpoint.on_disk_tensor_nbytes
    assert checkpoint.on_disk_tensor_nbytes[weight0] == tensors[weight0].nbytes
    assert checkpoint.tensor_nbytes[weight0] == tensors[weight0].size
    assert checkpoint.tensor_nbytes[scale0] == tensors[weight0].shape[0] * 4
    assert checkpoint.on_disk_metadata == {"fixture": "online"}
    assert checkpoint.metadata["fixture"] == "online"
    assert checkpoint.metadata["h3x.online_convrot"] == "true"
    assert checkpoint.metadata["h3x.online_convrot_group_size"] == "4"
    assert checkpoint.online_cached_nbytes == 0

    prefix = checkpoint.prefix()
    tail = checkpoint.tail()
    assert set(prefix) == {"condition_proj.weight"}
    assert set(tail) == {"final_layer.linear.weight"}
    assert not prefix["condition_proj.weight"].flags.writeable
    assert not tail["final_layer.linear.weight"].flags.writeable
    assert checkpoint.online_cached_nbytes == 0

    block0 = checkpoint.block(0)
    expected0, expected_scale0 = _reference_weight(tensors[weight0], 4)
    np.testing.assert_array_equal(block0[weight0], expected0)
    np.testing.assert_array_equal(block0[scale0], expected_scale0)
    for name in ("blocks.0.norm.weight", "blocks.0.extra.weight", "blocks.0.attn.qkv.bias"):
        np.testing.assert_array_equal(block0[name].astype(np.float32), tensors[name].astype(np.float32))
        assert not block0[name].flags.writeable
    assert "blocks.0.norm.scale_weight" not in block0
    assert "blocks.0.extra.scale_weight" not in block0
    assert checkpoint.online_cached_nbytes == expected0.nbytes + expected_scale0.nbytes
    assert not block0[weight0].flags.writeable and not block0[scale0].flags.writeable
    repeated = checkpoint.block(0)
    assert repeated[weight0] is block0[weight0] and repeated[scale0] is block0[scale0]
    assert checkpoint.online_cached_nbytes == expected0.nbytes + expected_scale0.nbytes

    block2 = checkpoint.block(2)
    expected2, expected_scale2 = _reference_weight(tensors[weight2], 4)
    np.testing.assert_array_equal(block2[weight2], expected2)
    np.testing.assert_array_equal(block2[scale2], expected_scale2)
    assert checkpoint.online_cached_nbytes == sum(
        array.nbytes for array in (expected0, expected_scale0, expected2, expected_scale2)
    )
    assert path.read_bytes() == original_file
    assert {entry.name for entry in path.parent.iterdir()} == {path.name}


def test_online_disabled_leaves_bf16_and_ignores_device_and_group(dense_checkpoint):
    path, tensors = dense_checkpoint
    checkpoint = Checkpoint(path, online_convrot=False, group_size=8, quantization_device="not:a:device")
    name = "blocks.0.attn.qkv.weight"
    assert not checkpoint.online_convrot
    assert checkpoint.groups == {}
    assert "blocks.0.attn.qkv.scale_weight" not in checkpoint.shapes
    actual = checkpoint.block(0)[name]
    assert actual.dtype == _BF16 and not actual.flags.writeable
    np.testing.assert_array_equal(actual.astype(np.float32), tensors[name].astype(np.float32))
    assert checkpoint.online_cached_nbytes == 0


def test_device_errors_are_deferred_and_do_not_populate_cache(dense_checkpoint):
    path, _ = dense_checkpoint
    checkpoint = Checkpoint(path, online_convrot=True, group_size=4, quantization_device="cpu:999999")
    assert checkpoint.groups and checkpoint.shapes and checkpoint.metadata
    checkpoint.prefix()
    checkpoint.tail()
    assert checkpoint.online_cached_nbytes == 0
    with pytest.raises(ValueError, match="device"):
        checkpoint.block(0)
    assert checkpoint.online_cached_nbytes == 0


def test_failed_conversion_is_not_cached_and_can_be_retried(dense_checkpoint, monkeypatch):
    path, tensors = dense_checkpoint
    checkpoint = Checkpoint(path, online_convrot=True, group_size=4, quantization_device="cpu:0")
    real_quantize = online.quantize_mmap_weight
    calls = []

    def fail_once(source, group, device):
        calls.append((source.shape, source.dtype, source.flags.writeable, group, device))
        if len(calls) == 1:
            raise RuntimeError("injected conversion failure")
        return real_quantize(source, group, device)

    monkeypatch.setattr(online, "quantize_mmap_weight", fail_once)
    with pytest.raises(RuntimeError, match="injected"):
        checkpoint.block(0)
    assert checkpoint.online_cached_nbytes == 0
    block = checkpoint.block(0)
    assert len(calls) == 2
    assert calls[0] == (tensors["blocks.0.attn.qkv.weight"].shape, _BF16, False, 4, "cpu:0")
    expected, expected_scale = _reference_weight(tensors["blocks.0.attn.qkv.weight"], 4)
    np.testing.assert_array_equal(block["blocks.0.attn.qkv.weight"], expected)
    np.testing.assert_array_equal(block["blocks.0.attn.qkv.scale_weight"], expected_scale)
    assert checkpoint.online_cached_nbytes == expected.nbytes + expected_scale.nbytes


def test_concurrent_block_reads_share_one_completed_conversion(dense_checkpoint, monkeypatch):
    path, _ = dense_checkpoint
    checkpoint = Checkpoint(path, online_convrot=True, group_size=4, quantization_device="cpu:0")
    real_quantize = online.quantize_mmap_weight
    calls = []
    call_lock = threading.Lock()
    start = threading.Barrier(4)

    def counted(source, group, device):
        with call_lock:
            calls.append(source.shape)
        return real_quantize(source, group, device)

    def read_block(_):
        start.wait(timeout=20)
        return checkpoint.block(0)

    monkeypatch.setattr(online, "quantize_mmap_weight", counted)
    with ThreadPoolExecutor(max_workers=4) as executor:
        blocks = list(executor.map(read_block, range(4)))
    assert calls == [(11, 16)]
    for block in blocks[1:]:
        assert block["blocks.0.attn.qkv.weight"] is blocks[0]["blocks.0.attn.qkv.weight"]
        assert block["blocks.0.attn.qkv.scale_weight"] is blocks[0]["blocks.0.attn.qkv.scale_weight"]


def test_online_sharded_index_is_lazy_per_block(tmp_path):
    first = {"blocks.0.proj.weight": _values(5, 16, 201)}
    second = {"blocks.2.proj.weight": _values(7, 16, 202)}
    _write_safetensors(tmp_path / "part-1.safetensors", first)
    _write_safetensors(tmp_path / "part-2.safetensors", second)
    index = {
        "metadata": {"total_size": sum(array.nbytes for array in (*first.values(), *second.values()))},
        "weight_map": {**{name: "part-1.safetensors" for name in first}, **{name: "part-2.safetensors" for name in second}},
    }
    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")
    checkpoint = Checkpoint(index_path, online_convrot=True, group_size=4, quantization_device="cpu:0")
    assert checkpoint.online_cached_nbytes == 0
    block2 = checkpoint.block(2)
    expected2, scale2 = _reference_weight(second["blocks.2.proj.weight"], 4)
    np.testing.assert_array_equal(block2["blocks.2.proj.weight"], expected2)
    np.testing.assert_array_equal(block2["blocks.2.proj.scale_weight"], scale2)
    assert checkpoint.online_cached_nbytes == expected2.nbytes + scale2.nbytes
    block0 = checkpoint.block(0)
    expected0, scale0 = _reference_weight(first["blocks.0.proj.weight"], 4)
    np.testing.assert_array_equal(block0["blocks.0.proj.weight"], expected0)
    np.testing.assert_array_equal(block0["blocks.0.proj.scale_weight"], scale0)
    assert checkpoint.online_cached_nbytes == sum(a.nbytes for a in (expected0, scale0, expected2, scale2))
    assert {path.name for path in tmp_path.iterdir()} == {
        "part-1.safetensors", "part-2.safetensors", "model.safetensors.index.json"
    }


def test_online_rejects_already_quantized_weights(tmp_path):
    path = tmp_path / "quantized.safetensors"
    _write_safetensors(path, {"blocks.0.proj.weight": np.ones((3, 16), dtype=np.int8)})
    with pytest.raises(CheckpointError, match="prequantized"):
        Checkpoint(path, online_convrot=True, group_size=4)

"""Small, deterministic on-disk FL2VA inputs shared by CPU integration tests.

These are invented weights and caches, not a reduced real checkpoint.  They
retain the native module names, compact AdaLN, refiner, two transformer blocks,
and a real reference INT8 ConvRot marker/scale on *every* default LoRA target.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

# Set these before importing anything that might initialize JAX.  Subprocesses
# also get an explicit CPU-only environment and the trainer selects cpu:0.
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Use this checkout's real package, even when pytest was invoked without an
# editable install.  The subprocess helper makes the same source available.
_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file


ADAPTER_SUFFIXES = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
VIDEO_KEY = "latents_1x2x2_float32"
AUDIO_KEY = "latents_audio_2x4x3_float32"
TEXT_KEY = "mmh3_hidden_states_float32"
TAGS_KEY = "mmh3_token_tags_int64"
TASK_KEY = "mmh3_conditioning_task_int64"
CACHE_METADATA = {"architecture": "minimax_h3", "format": "pt", "fixture": "synthetic-cpu"}


def _save(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str]) -> None:
    # ascontiguousarray promotes scalars to [1]; preserve scalar task/scale
    # tensors while ensuring every payload is suitable for safetensors.
    arrays = {name: np.array(value, copy=True, order="C") for name, value in tensors.items()}
    save_file(arrays, str(path), metadata=metadata)


def _write_base(path: Path) -> None:
    rng = np.random.default_rng(0x48334A58)
    hidden, head_dim, ffn, text_dim, time_dim = 8, 8, 12, 6, 4
    tensors: dict[str, np.ndarray] = {}

    def dense(name: str, out_width: int, in_width: int, *, bias: bool = False) -> None:
        tensors[name + ".weight"] = rng.normal(0.0, 0.16, (out_width, in_width)).astype(np.float32)
        if bias:
            tensors[name + ".bias"] = rng.normal(0.0, 0.03, out_width).astype(np.float32)

    def norm(name: str, width: int) -> None:
        tensors[name + ".weight"] = np.ones((width,), dtype=np.float32)

    def convrot(name: str, out_width: int, in_width: int) -> None:
        assert in_width % 4 == 0
        tensors[name + ".weight"] = rng.integers(-40, 41, (out_width, in_width), dtype=np.int8)
        # Exercise both accepted scale names and both scalar/per-output scales.
        scale_suffix = ".scale_weight" if name.endswith(".fc2") else ".weight_scale"
        if name.endswith(".fc1"):
            scale = np.asarray(0.012, dtype=np.float32)
        else:
            scale = rng.uniform(0.009, 0.015, out_width).astype(np.float32)
        tensors[name + scale_suffix] = scale
        marker = json.dumps(
            {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 4},
            sort_keys=True,
        ).encode("utf-8")
        tensors[name + ".weight_quant"] = np.frombuffer(marker, dtype=np.uint8).copy()

    def attention(name: str, *, quantized: bool) -> None:
        linear = convrot if quantized else dense
        linear(name + ".qkv_proj", 3 * head_dim, hidden)
        norm(name + ".q_norm", head_dim)
        norm(name + ".k_norm", head_dim)
        linear(name + ".out_proj", hidden, head_dim)

    def mlp(name: str, *, quantized: bool) -> None:
        linear = convrot if quantized else dense
        linear(name + ".fc1", 2 * ffn, hidden)
        linear(name + ".fc2", hidden, ffn)

    # Released patch geometry is (1, 2, 2).  Video has two latent channels;
    # audio is stereo with four latent channels per side.
    dense("video_patch_proj", hidden, 2 * 4, bias=True)
    dense("audio_patch_proj", hidden, 4, bias=True)
    dense("condition_proj", hidden, text_dim, bias=True)
    tensors["adaln_t_table"] = rng.normal(0.0, 0.2, (5, time_dim)).astype(np.float32)
    tensors["rope.inv_freq"] = np.asarray([0.37], dtype=np.float32)

    refiner = "token_refiner.blocks.0"
    norm(refiner + ".norm1", hidden)
    attention(refiner + ".attn", quantized=False)
    norm(refiner + ".norm2", hidden)
    mlp(refiner + ".mlp", quantized=False)
    norm("token_refiner.final_norm", hidden)

    for index in range(2):
        block = f"blocks.{index}"
        norm(block + ".norm1", hidden)
        attention(block + ".attn", quantized=True)
        norm(block + ".norm2", hidden)
        mlp(block + ".mlp", quantized=True)
        dense(block + ".adaln_proj.linear", 3 * 6 * hidden, time_dim, bias=True)
        # Nonzero attention and MLP gates for all three modality tags: updates
        # should reach every path rather than merely exercising zero branches.
        bias = rng.normal(0.0, 0.025, (3, 6, hidden)).astype(np.float32)
        bias[:, 2, :] += np.float32(0.6)
        bias[:, 5, :] += np.float32(0.6)
        tensors[block + ".adaln_proj.linear.bias"] = bias.reshape(-1)

    norm("final_layer.norm", hidden)
    dense("final_layer.adaln_proj.linear", 2 * hidden, time_dim, bias=True)
    dense("final_layer.video_out", 2 * 4, hidden, bias=True)
    dense("final_layer.audio_out", 4, hidden, bias=True)
    _save(path, tensors, {"format": "pt", "h3x.compute_dtype": "float32", "fixture": "synthetic-cpu"})


@dataclass
class SyntheticCPU:
    root: Path
    checkpoint: Path
    manifest: Path
    cache_dir: Path
    work_dir: Path
    rows: tuple[dict[str, str], ...]

    @property
    def adapter_paths(self) -> tuple[str, ...]:
        return tuple(f"blocks.{i}.{suffix}" for i in range(2) for suffix in ADAPTER_SUFFIXES)

    def write_manifest(self, name: str, rows: list[dict[str, str]] | None = None) -> Path:
        """Write a versioned TOML manifest rooted at the actual cache files."""
        path = self.root / name
        lines = ['format = "h3jax-cache-manifest"', "version = 1", 'root = "caches"']
        for row in self.rows if rows is None else rows:
            lines.append("\n[[samples]]")
            for key in ("id", "latent", "text", "audio"):
                if key in row:
                    lines.append(f"{key} = {json.dumps(row[key])}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def train_config(self, name: str, output: str, **changes: Any) -> Path:
        """Flat CLI TOML, with paths relative to the config, not the cwd."""
        values: dict[str, Any] = {
            "checkpoint_path": "../base.safetensors",
            "manifest_path": "../dataset.toml",
            "output_dir": f"../runs/{output}",
            "rank": 2,
            "alpha": 3.0,  # deliberately different from rank
            "epochs": 2,
            "max_steps": 3,
            "accumulation_steps": 2,
            "seed": 7321,
            "shuffle": True,
            "learning_rate": 0.004,
            "weight_decay": 0.0,
            "video_shift": 1.25,
            "audio_shift": 0.75,
            "mask_normalization": "valid",
            # Omit model_extra_keys to test the real default: text_tags.
            "device": "cpu:0",
            "resident_blocks": 0,
            "checkpoint_to_host": True,
            "save_every": 1,
            "export_every": 1,
        }
        values.update(changes)
        config_dir = self.root / "configs"
        config_dir.mkdir(exist_ok=True)
        path = config_dir / f"{name}.toml"
        # All selected values are also valid TOML scalars/arrays in JSON form.
        lines = [f"{key} = {json.dumps(value, allow_nan=False)}" for key, value in values.items() if value is not None]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def run_dir(self, name: str) -> Path:
        return self.root / "runs" / name

    def checkpoint_with_compute_dtype(self, compute_dtype: str) -> Path:
        """Copy these fixture tensors, overriding only the metadata compute dtype."""
        with safe_open(str(self.checkpoint), framework="np") as source:
            metadata = dict(source.metadata() or {})
            tensors = {name: np.array(source.get_tensor(name), copy=True) for name in source.keys()}
        metadata["h3x.compute_dtype"] = compute_dtype
        path = self.root / f"base-{compute_dtype}.safetensors"
        _save(path, tensors, metadata)
        return path


@pytest.fixture
def synthetic_cpu(tmp_path: Path) -> SyntheticCPU:
    """Actual safetensors checkpoint and three paired T2VA cache examples."""
    checkpoint = tmp_path / "base.safetensors"
    cache_dir = tmp_path / "caches"
    work_dir = tmp_path / "different-working-directory"
    cache_dir.mkdir()
    work_dir.mkdir()
    _write_base(checkpoint)

    rng = np.random.default_rng(0xCACE123)
    video_masks = (
        [[[1.0, 0.0], [0.5, 1.0]]],
        [[[0.25, 1.0], [1.0, 0.0]]],
        [[[1.0, 1.0], [0.0, 0.75]]],
    )
    audio_masks = ([1.0, 0.0, 0.5], [0.25, 1.0, 0.0], [1.0, 0.75, 0.0])
    # The second row deliberately exercises all valid tag values; the other
    # rows use the ordinary TEXT tag.  All explicitly declare T2VA task 0.
    tags = ([1, 1, 1], [1, 2, 0], [1, 1, 1])
    rows: list[dict[str, str]] = []
    for i in range(3):
        latent_name = f"clip_{i}_mmh3.safetensors"
        text_name = f"clip_{i}_mmh3_te.safetensors"
        latent = {
            VIDEO_KEY: rng.normal(0.1 * i, 0.4, (2, 1, 2, 2)).astype(np.float32),
            "video_loss_mask": np.asarray(video_masks[i], dtype=np.float32),
        }
        audio = {
            AUDIO_KEY: rng.normal(-0.1 * i, 0.4, (2, 4, 3)).astype(np.float32),
            "audio_loss_mask": np.asarray(audio_masks[i], dtype=np.float32),
        }
        row = {"id": f"clip-{i}", "latent": latent_name, "text": text_name}
        if i == 1:
            # Exercise the separately paired audio cache as well as embedded audio.
            audio_name = f"clip_{i}_audio_mmh3.safetensors"
            _save(cache_dir / audio_name, audio, CACHE_METADATA)
            row["audio"] = audio_name
        else:
            latent.update(audio)
        _save(cache_dir / latent_name, latent, CACHE_METADATA)
        _save(
            cache_dir / text_name,
            {
                TEXT_KEY: rng.normal(0.05 * i, 0.4, (3, 6)).astype(np.float32),
                TAGS_KEY: np.asarray(tags[i], dtype=np.int64),
                TASK_KEY: np.asarray(0, dtype=np.int64),
            },
            CACHE_METADATA,
        )
        rows.append(row)

    fixture = SyntheticCPU(tmp_path, checkpoint, tmp_path / "dataset.toml", cache_dir, work_dir, tuple(rows))
    fixture.write_manifest("dataset.toml")
    return fixture


@pytest.fixture
def cpu_cli(synthetic_cpu: SyntheticCPU):
    """Invoke the installed module entry point in a fresh CPU-only process."""
    env = os.environ.copy()
    env.update(
        JAX_PLATFORMS="cpu",
        JAX_PLATFORM_NAME="cpu",
        CUDA_VISIBLE_DEVICES="",
        JAX_ENABLE_X64="false",
        JAX_DISABLE_JIT="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        TF_NUM_INTRAOP_THREADS="1",
        TF_NUM_INTEROP_THREADS="1",
        XLA_FLAGS="--xla_cpu_multi_thread_eigen=false",
    )
    env["PYTHONPATH"] = str(_SRC) + os.pathsep + env.get("PYTHONPATH", "")

    def invoke(*arguments: str | Path, expected: int = 0) -> subprocess.CompletedProcess[str]:
        argv = [sys.executable, "-m", "h3x.cli", *(str(item) for item in arguments)]
        result = subprocess.run(
            argv,
            cwd=synthetic_cpu.work_dir,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=300,
            check=False,
        )
        assert result.returncode == expected, (
            f"{argv!r} exited {result.returncode}, expected {expected}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        return result

    return invoke

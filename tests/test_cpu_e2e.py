"""CPU end-to-end regressions against the real h3x package and file formats.

The fixture is synthetic: these tests do not establish reference-oracle parity,
real-checkpoint compatibility, GPU swapping, or a VRAM/memory-fit claim.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file


_VIDEO = "latents_1x2x2_float32"
_AUDIO = "latents_audio_2x4x3_float32"
_TAGS = "mmh3_token_tags_int64"
_TASK = "mmh3_conditioning_task_int64"
_CACHE_METADATA = {"architecture": "minimax_h3", "format": "pt", "fixture": "synthetic-cpu"}


def _safetensors(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    with safe_open(str(path), framework="np") as source:
        metadata = dict(source.metadata() or {})
        tensors = {name: np.array(source.get_tensor(name), copy=True) for name in source.keys()}
    return metadata, tensors


def _save_tensors(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str]) -> None:
    # Preserve rank-zero tensors (in particular the conditioning task).
    save_file(
        {key: np.array(value, copy=True, order="C") for key, value in tensors.items()},
        str(path),
        metadata=metadata,
    )


def _json_records(text: str) -> list[dict]:
    """The CLI writes one JSON object per update, then a pretty JSON summary."""
    decoder = json.JSONDecoder()
    position = 0
    records = []
    while True:
        while position < len(text) and text[position].isspace():
            position += 1
        if position == len(text):
            break
        value, position = decoder.raw_decode(text, position)
        assert isinstance(value, dict)
        records.append(value)
    return records


def _run_records(result):
    records = _json_records(result.stdout)
    assert records and all(record.get("event") == "update" for record in records[:-1])
    assert "output_dir" in records[-1]
    return records[:-1], records[-1]


def _archive(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as source:
        return {name: np.array(source[name], copy=True) for name in source.files}


def _snapshot(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    archive = _archive(path)
    assert archive.pop("__complete__").tobytes() == b"h3jax-resume-complete-v1"
    metadata = json.loads(archive.pop("__metadata__").tobytes().decode("utf-8"))
    assert metadata["format"] == "h3jax-adapter-training-state"
    assert metadata["version"] == 1 and metadata["complete"] is True
    return metadata, archive


def _cursor(update: int, epoch: int, position: int, micro: int) -> dict[str, int]:
    return {
        "update_step": update,
        "optimizer_step": update,
        "epoch": epoch,
        "position": position,
        "micro_step": micro,
        "accumulation_count": 0,
    }


def _assert_adapter_files_close(left: Path, right: Path) -> None:
    left_metadata, left_tensors = _safetensors(left)
    right_metadata, right_tensors = _safetensors(right)
    assert left_metadata == right_metadata
    assert set(left_tensors) == set(right_tensors)
    for key in left_tensors:
        np.testing.assert_allclose(left_tensors[key], right_tensors[key], rtol=5e-6, atol=1e-7, err_msg=key)


def test_cli_inspect_indexes_real_convrot_checkpoint(synthetic_cpu, cpu_cli):
    from h3x.io.base import Checkpoint

    result = cpu_cli("inspect", synthetic_cpu.checkpoint, "--tensors")
    inventory = json.loads(result.stdout)
    checkpoint = Checkpoint(synthetic_cpu.checkpoint)
    expected_groups = {path: 4 for path in synthetic_cpu.adapter_paths}
    assert inventory["path"] == str(synthetic_cpu.checkpoint.resolve())
    assert inventory["metadata"]["fixture"] == "synthetic-cpu"
    assert inventory["metadata"]["h3x.compute_dtype"] == "float32"
    assert inventory["block_indices"] == [0, 1]
    assert inventory["block_count"] == 2
    assert inventory["convrot_module_count"] == 8
    assert inventory["convrot_groups"] == checkpoint.groups == expected_groups
    assert inventory["tensor_count"] == len(checkpoint.shapes) == len(inventory["shapes"])
    assert inventory["total_tensor_bytes"] == sum(checkpoint.tensor_nbytes.values())
    assert all(value > 0 for value in inventory["block_tensor_bytes"].values())
    assert inventory["shapes"]["adaln_t_table"] == [5, 4]
    assert inventory["shapes"]["token_refiner.blocks.0.attn.qkv_proj.weight"] == [24, 8]
    assert inventory["shapes"]["blocks.0.attn.qkv_proj.weight"] == [24, 8]
    assert inventory["shapes"]["blocks.1.mlp.fc1.weight"] == [24, 8]
    assert inventory["shapes"]["blocks.1.mlp.fc2.weight"] == [8, 12]

    raw_metadata, raw = _safetensors(synthetic_cpu.checkpoint)
    assert raw_metadata["fixture"] == "synthetic-cpu"
    for path in synthetic_cpu.adapter_paths:
        marker = json.loads(raw[path + ".weight_quant"].tobytes().decode("utf-8"))
        assert marker == {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 4}
        assert raw[path + ".weight"].dtype == np.int8
        scale_key = path + (".scale_weight" if path.endswith(".fc2") else ".weight_scale")
        assert raw[scale_key].dtype == np.float32
        assert path + ".weight_quant" not in checkpoint.shapes
        assert checkpoint.block(int(path.split(".")[1]))[path + ".weight"].dtype == np.int8

    summary = json.loads(cpu_cli("inspect", synthetic_cpu.checkpoint).stdout)
    assert summary["block_count"] == 2 and summary["convrot_module_count"] == 8
    assert "shapes" not in summary and "convrot_groups" not in summary


def test_cli_train_resume_export_and_snapshot_failures(synthetic_cpu, cpu_cli):
    # Three rows, accumulation=2: the split is in the middle of epoch 0;
    # the next update is a one-example short group, followed by epoch 1.
    full_config = synthetic_cpu.train_config("full", "full")
    split_config = synthetic_cpu.train_config("split", "split", max_steps=1)
    resume_config = synthetic_cpu.train_config(
        "resume", "resumed", resume_from="../deliberately-missing.npz"
    )
    full_events, full_summary = _run_records(cpu_cli("train", full_config))
    split_events, split_summary = _run_records(cpu_cli("train", split_config))
    first_snapshot = synthetic_cpu.run_dir("split") / "resume.npz"
    assert first_snapshot.is_file()
    first_meta, first_arrays = _snapshot(first_snapshot)
    # --state overrides even an explicitly configured, nonexistent resume_from.
    resumed_events, resumed_summary = _run_records(
        cpu_cli("resume", resume_config, "--state", first_snapshot)
    )

    assert [event["update_step"] for event in full_events] == [1, 2, 3]
    assert [event["microbatches"] for event in full_events] == [2, 1, 2]
    assert [event["sample_indices"] for event in full_events] == [
        event["sample_indices"] for event in split_events + resumed_events
    ]
    assert sorted(full_events[0]["sample_indices"] + full_events[1]["sample_indices"]) == [0, 1, 2]
    assert len(set(full_events[2]["sample_indices"])) == 2
    assert len(split_events) == 1 and len(resumed_events) == 2
    for actual, expected in zip(split_events + resumed_events, full_events):
        for key in ("loss", "video_loss", "audio_loss", "gradient_norm"):
            assert np.isfinite(actual[key]) and actual[key] > 0
            np.testing.assert_allclose(actual[key], expected[key], rtol=5e-6, atol=1e-7, err_msg=key)
        np.testing.assert_allclose(actual["loss"], actual["video_loss"] + actual["audio_loss"], rtol=1e-6)
        metrics = actual["memory_metrics"]
        assert metrics["platform"] == "cpu" and metrics["block_count"] == 2
        assert metrics["configured_resident_blocks"] == 0
        assert metrics["checkpoint_storage"] == "host"
        assert metrics["peak_in_flight_swap_slots"] == 1
        assert metrics["peak_live_block_count"] == 1
        assert metrics["checkpoint_saved_bytes"] > 0 and metrics["checkpoint_reloaded_bytes"] > 0
        assert metrics["live_checkpoint_bytes"] == 0 and metrics["active_weight_stage"] is None

    assert first_meta["cursor"] == _cursor(1, 0, 2, 2)
    assert {key: split_summary[key] for key in ("update_step", "epoch", "position", "micro_step")} == {
        "update_step": 1, "epoch": 0, "position": 2, "micro_step": 2
    }
    expected_summary = {"update_step": 3, "epoch": 1, "position": 2, "micro_step": 5}
    for summary in (full_summary, resumed_summary):
        assert {key: summary[key] for key in expected_summary} == expected_summary
        assert summary["last_metrics"]["update_step"] == 3

    full_dir, resumed_dir = synthetic_cpu.run_dir("full"), synthetic_cpu.run_dir("resumed")
    full_meta, full_arrays = _snapshot(full_dir / "resume.npz")
    resumed_meta, resumed_arrays = _snapshot(resumed_dir / "resume.npz")
    assert full_meta["cursor"] == resumed_meta["cursor"] == _cursor(3, 1, 2, 5)
    assert full_meta["paths"] == resumed_meta["paths"] == first_meta["paths"] == sorted(synthetic_cpu.adapter_paths)
    assert full_meta["fingerprints"] == resumed_meta["fingerprints"] == first_meta["fingerprints"]
    assert full_meta["run_info"] == resumed_meta["run_info"] == first_meta["run_info"]
    assert full_meta["run_info"]["device_platform"] == "cpu"
    assert all(len(value) == 64 for value in full_meta["fingerprints"].values())
    assert set(full_arrays) == set(resumed_arrays) == set(first_arrays)
    for name, expected in full_arrays.items():
        actual = resumed_arrays[name]
        assert expected.dtype == actual.dtype == np.float32
        assert expected.shape == actual.shape and np.isfinite(expected).all() and np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, rtol=5e-6, atol=1e-7, err_msg=name)
        if "_v_" in name:
            assert (actual >= 0).all()

    # Step exports and the explicit export CLI must represent the same states.
    _assert_adapter_files_close(
        full_dir / "adapter-step-00000001.safetensors",
        synthetic_cpu.run_dir("split") / "adapter-step-00000001.safetensors",
    )
    for step in (2, 3):
        name = f"adapter-step-{step:08d}.safetensors"
        _assert_adapter_files_close(full_dir / name, resumed_dir / name)
    _assert_adapter_files_close(full_dir / "adapter-final.safetensors", resumed_dir / "adapter-final.safetensors")
    exported = synthetic_cpu.root / "explicit-export.safetensors"
    export_result = cpu_cli("export", resume_config, exported, "--state", resumed_dir / "resume.npz")
    assert "Exported update 3" in export_result.stdout
    _assert_adapter_files_close(resumed_dir / "adapter-final.safetensors", exported)

    adapter_meta, tensors = _safetensors(exported)
    assert adapter_meta["format"] == "pt" and adapter_meta["h3jax_format"] == "adapter-v1"
    assert adapter_meta["h3jax_step"] == "3"
    for key in ("base_sha256", "dataset_sha256", "config_sha256"):
        assert adapter_meta["h3jax_" + key] == full_meta["fingerprints"][key]
    expected_keys = set()
    for index, path in enumerate(full_meta["paths"]):
        prefix = f"a{index:08d}"
        native = "lora_unet_" + path.replace(".", "_")
        expected_keys.update({native + ".lora_down.weight", native + ".lora_up.weight", native + ".alpha"})
        down, up = tensors[native + ".lora_down.weight"], tensors[native + ".lora_up.weight"]
        np.testing.assert_array_equal(down, resumed_arrays[prefix + "_down"])
        np.testing.assert_array_equal(up, resumed_arrays[prefix + "_up"])
        assert tensors[native + ".alpha"].shape == ()
        assert float(tensors[native + ".alpha"]) == 3.0
        assert float(resumed_arrays[prefix + "_scale"]) == 1.5
        assert down.shape[0] == up.shape[1] == 2
        # Up starts at zero.  After the first and subsequent real updates,
        # every target has learned, including the formerly-zero down gradient.
        assert np.any(first_arrays[prefix + "_up"] != 0), path
        assert np.any(first_arrays[prefix + "_up"] != resumed_arrays[prefix + "_up"]), path
        assert np.any(first_arrays[prefix + "_down"] != resumed_arrays[prefix + "_down"]), path
        assert np.any(resumed_arrays[prefix + "_m_up"] != 0), path
        assert np.any(resumed_arrays[prefix + "_v_up"] > 0), path
        assert np.any(resumed_arrays[prefix + "_m_down"] != 0), path
    assert set(tensors) == expected_keys  # no base weights or optimizer tensors

    reject_config = synthetic_cpu.train_config("reject", "rejected")
    truncated = synthetic_cpu.root / "truncated.npz"
    snapshot_bytes = first_snapshot.read_bytes()
    truncated.write_bytes(snapshot_bytes[: len(snapshot_bytes) // 2])
    failure = cpu_cli("resume", reject_config, "--state", truncated, expected=1)
    assert "cannot read complete resume snapshot" in failure.stderr

    missing_marker = _archive(first_snapshot)
    missing_marker.pop("__complete__")
    incomplete = synthetic_cpu.root / "incomplete.npz"
    np.savez(incomplete, **missing_marker)
    failure = cpu_cli("resume", reject_config, "--state", incomplete, expected=1)
    assert "completion marker" in failure.stderr

    corrupt_arrays = _archive(first_snapshot)
    corrupt_arrays["a00000000_up"].flat[0] += np.float32(0.5)
    corrupt = synthetic_cpu.root / "corrupt.npz"
    np.savez(corrupt, **corrupt_arrays)
    failure = cpu_cli("resume", reject_config, "--state", corrupt, expected=1)
    assert "checksum mismatch" in failure.stderr

    wrong_config = synthetic_cpu.train_config("wrong-alpha", "wrong-alpha", alpha=4.0)
    failure = cpu_cli("resume", wrong_config, "--state", first_snapshot, expected=1)
    assert "fingerprint mismatch" in failure.stderr
    assert not synthetic_cpu.run_dir("rejected").exists()
    assert not synthetic_cpu.run_dir("wrong-alpha").exists()

    # Same manifest and valid cache format, but a changed default-forwarded tag:
    # resuming must detect the changed cache *contents*, not just file paths.
    text_path = synthetic_cpu.cache_dir / synthetic_cpu.rows[0]["text"]
    metadata, altered_text = _safetensors(text_path)
    altered_text[_TAGS][0] = 2
    replacement = synthetic_cpu.cache_dir / "changed-text.safetensors"
    _save_tensors(replacement, altered_text, metadata)
    replacement.replace(text_path)
    failure = cpu_cli("resume", reject_config, "--state", first_snapshot, expected=1)
    assert "fingerprint mismatch" in failure.stderr
    assert not synthetic_cpu.run_dir("rejected").exists()


@pytest.mark.parametrize("kind", ["truncated", "architecture", "missing_audio", "tag_shape"])
def test_bad_real_cache_files_are_rejected(synthetic_cpu, kind):
    from h3x.io.cache import CacheDataset, CacheFormatError, MissingModalityError

    rows = [dict(row) for row in synthetic_cpu.rows]
    if kind == "tag_shape":
        original = synthetic_cpu.cache_dir / rows[0]["text"]
        metadata, tensors = _safetensors(original)
        tensors[_TAGS] = tensors[_TAGS][:-1].copy()
        bad = synthetic_cpu.cache_dir / "bad-text.safetensors"
        _save_tensors(bad, tensors, metadata)
        rows[0]["text"] = bad.name
        exception, message = CacheFormatError, "must have shape"
    else:
        original = synthetic_cpu.cache_dir / rows[0]["latent"]
        bad = synthetic_cpu.cache_dir / f"bad-{kind}.safetensors"
        if kind == "truncated":
            bad.write_bytes(original.read_bytes()[:-9])
            exception, message = CacheFormatError, "outside the data area"
        else:
            metadata, tensors = _safetensors(original)
            if kind == "architecture":
                metadata["architecture"] = "not_minimax_h3"
                exception, message = CacheFormatError, "metadata architecture"
            else:
                del tensors[_AUDIO]
                exception, message = MissingModalityError, "requires both video and audio"
            _save_tensors(bad, tensors, metadata)
        rows[0]["latent"] = bad.name
    manifest = synthetic_cpu.write_manifest(f"bad-{kind}.toml", rows)
    with pytest.raises(exception, match=message):
        CacheDataset(manifest)


def test_reads_variable_length_text_keys(synthetic_cpu):
    from h3x.io.cache import CacheDataset

    rows = [dict(row) for row in synthetic_cpu.rows]
    original = synthetic_cpu.cache_dir / rows[0]["text"]
    metadata, tensors = _safetensors(original)
    for key in ("mmh3_hidden_states_float32", _TAGS):
        tensors[f"varlen_{key}"] = tensors.pop(key)
    tensors["mmh3_conditioning_task"] = tensors.pop(_TASK)
    replacement = synthetic_cpu.cache_dir / "varlen-text.safetensors"
    _save_tensors(replacement, tensors, metadata)
    rows[0]["text"] = replacement.name
    manifest = synthetic_cpu.write_manifest("varlen-text.toml", rows)
    assert CacheDataset(manifest).samples[0].text_task_id == 0


def test_write_t2va_encoder_outputs_round_trip(tmp_path):
    from ml_dtypes import bfloat16

    from h3x.io.cache import CacheDataset
    from h3x.io.cache_write import write_joint_latents, write_t2va_text

    video = np.full((24, 2, 2, 4), 0.5, dtype=np.float16)
    audio = np.stack([np.zeros((32, 3)), np.ones((32, 3))]).astype(np.float32)
    hidden = np.full((2, 5120), -0.25, dtype=bfloat16)
    tags = np.array([1, 1], dtype=np.int64)
    mask = np.array([True, True, False])
    latent_path = tmp_path / "clip_0016x0032_mmh3.safetensors"
    text_path = tmp_path / "clip_mmh3_te.safetensors"
    write_joint_latents(latent_path, video, audio, audio_loss_mask=mask)
    write_t2va_text(text_path, hidden, tags)
    manifest = tmp_path / "dataset.json"
    manifest.write_text(json.dumps({
        "format": "h3jax-cache-manifest",
        "version": 1,
        "samples": [{"id": "clip", "latent": latent_path.name, "text": text_path.name}],
    }), encoding="utf-8")

    dataset = CacheDataset(manifest)
    assert dataset.samples[0].text_task_id == 0
    sample = dataset[0]
    for key, expected in (("video", video), ("audio", audio), ("text", hidden),
                          ("text_tags", tags), ("audio_loss_mask", mask)):
        np.testing.assert_array_equal(sample[key][0], expected)


@pytest.mark.parametrize(
    ("container_type", "rate", "start_frame", "video_delay", "audio_delay", "expected"),
    [("mkv", 12, 0, 0, 0, [0, 0, 1, 1, 2]),
     ("mkv", 60, 24, 0, 0, [60, 62, 65, 67, 70]),
     ("mkv", 24, 0, 0, 3200, [0, 1, 2, 3, 4]),
     ("mkv", 24, 0, 3, 7200, [0, 1, 2, 3, 4]),
     ("avi", 12, 43, 0, 0, [21, 22, 22, 23, 23])],
)
def test_cache_samples_video_and_audio_on_one_timeline(
    tmp_path, container_type, rate, start_frame, video_delay, audio_delay, expected
):
    from fractions import Fraction

    import av

    from h3x.data.media import decode_t2va_clip

    path = tmp_path / f"input.{container_type}"
    with av.open(str(path), "w") as container:
        video = container.add_stream("ffv1", rate=rate)
        video.width = video.height = 32
        video.pix_fmt = "bgr0"
        audio = container.add_stream("pcm_s16le", rate=32_000)
        audio.layout = "stereo"
        for index in range(2 * rate):
            rgb = np.full((32, 32, 3), index, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = index + video_delay, Fraction(1, rate)
            container.mux(video.encode(frame))
        container.mux(video.encode())
        samples = np.full((2, 64_000), 2048, dtype=np.int16)
        frame = av.AudioFrame.from_ndarray(samples, format="s16p", layout="stereo")
        frame.pts, frame.time_base, frame.sample_rate = audio_delay, Fraction(1, 32_000), 32_000
        container.mux(audio.encode(frame))
        container.mux(audio.encode())

    window = dict(width=32, height=32, frame_count=5, start_frame=start_frame)
    clip = decode_t2va_clip(path, **window)
    np.testing.assert_array_equal(clip.frames[:, 0, 0, 0], expected)
    expected_silence = max(0, audio_delay - round((video_delay / rate + start_frame / 24) * 32_000))
    assert np.flatnonzero(clip.stereo[0])[0] == expected_silence
    np.testing.assert_array_equal(clip.audio_loss_mask, np.arange(8) * 800 >= expected_silence)
    with pytest.raises(ValueError, match="has no audio stream"):
        decode_t2va_clip(path, audio_stream=1, **window)
    with pytest.raises(FileNotFoundError):
        decode_t2va_clip(path, audio_path=tmp_path / "missing.wav", **window)


def test_cache_command_reuses_unchanged_outputs(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from h3x.cli import main
    from h3x.data import cache_dataset as pipeline
    from h3x.io.cache import CacheDataset

    class Encoder:
        def __init__(self, *args):
            pass

        def encode(self, array, **kwargs):
            if isinstance(array, str):
                return np.zeros((1, 5120), dtype=np.float32), np.array([1], dtype=np.int64)
            return array

    for name in ("VideoVAEEncoder", "AudioVAEEncoder", "QwenTextEncoder"):
        monkeypatch.setattr(pipeline, name, Encoder)
    count = []

    def decode(*args, **kwargs):
        count.append(1)
        return SimpleNamespace(frames=np.zeros((24, 2, 2, 2), dtype=np.float32),
                               stereo=np.zeros((2, 32, 8), dtype=np.float32),
                               audio_loss_mask=np.ones(8, dtype=np.bool_))

    monkeypatch.setattr(pipeline, "decode_t2va_clip", decode)
    for name in ("video", "audio", "text", "tokenizer", "clip", "caption"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    config = tmp_path / "cache.toml"
    config.write_text('''output_dir = "cache"
video_vae = "video"
audio_vae = "audio"
text_encoder = "text"
tokenizer = "tokenizer"
device = "cpu"
[[samples]]
id = "clip"
video = "clip"
caption = "caption"
width = 32
height = 32
frame_count = 5
''', encoding="utf-8")
    manifest = tmp_path / "cache" / "dataset.json"
    assert main(["cache", str(config)]) == 0
    first = CacheDataset(manifest).samples[0]
    assert main(["cache", str(config)]) == 0
    assert len(count) == 1
    (tmp_path / "caption").write_text("new caption", encoding="utf-8")
    published = manifest.read_bytes()

    def interrupted_write(*args, **kwargs):
        raise OSError("simulated interrupted cache write")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(pipeline, "write_t2va_text", interrupted_write)
        with pytest.raises(SystemExit) as error:
            main(["cache", str(config)])
        assert error.value.code == 1
    assert manifest.read_bytes() == published and first.text_path.is_file()

    assert main(["cache", str(config)]) == 0
    latest = CacheDataset(manifest).samples[0]
    assert len(count) == 1 and first.latent_path == latest.latent_path
    assert first.text_path != latest.text_path and first.text_path.is_file()


def test_cli_rejects_explicit_non_t2va_task(synthetic_cpu, cpu_cli):
    from h3x.io.cache import CacheDataset

    rows = [dict(row) for row in synthetic_cpu.rows]
    original = synthetic_cpu.cache_dir / rows[0]["text"]
    metadata, tensors = _safetensors(original)
    tensors[_TASK] = np.asarray(2, dtype=np.int64)  # known FL2VA, but not prompt-only T2VA
    bad = synthetic_cpu.cache_dir / "conditioned-text.safetensors"
    _save_tensors(bad, tensors, metadata)
    rows[0]["text"] = bad.name
    manifest = synthetic_cpu.write_manifest("non-t2va.toml", rows)
    assert CacheDataset(manifest).samples[0].text_task_id == 2
    config = synthetic_cpu.train_config("bad-task", "bad-task", manifest_path="../non-t2va.toml")
    result = cpu_cli("train", config, expected=1)
    assert "training supports only prompt-only T2VA (id 0)" in result.stderr
    assert not synthetic_cpu.run_dir("bad-task").exists()


# The all-resident and streamed runtimes compile the same FP32 model math as
# different programs, so device layouts can reassociate additions and ConvRot
# dequantization.  On CPU this legitimately moves gradients by a few FP32
# rounding steps: observed residuals include qkv up at abs 2.98e-8 and
# blocks.0.attn.out_proj up at abs 1.83e-7 for magnitude 1.12e-2, both of which
# exceed rtol alone.  Float32 epsilon is 1.19e-7, so give only the
# resident-vs-streamed gradient and AdamW moment comparisons an additive
# cancellation floor of about four eps.  That stays far below meaningful
# gradient magnitudes; exact counters, bitwise resume, and the independent
# direct-model checks remain strict.
_FP32_RESIDENT_SWAP_ATOL = 5e-7


def _assert_pairs_close(left, right, *, rtol: float, atol: float):
    assert set(left) == set(right)
    for path in left:
        assert len(left[path]) == len(right[path]) == 2
        for part, expected, actual in zip(("down", "up"), left[path], right[path]):
            np.testing.assert_allclose(
                np.asarray(actual), np.asarray(expected), rtol=rtol, atol=atol, err_msg=f"{path}:{part}"
            )


def test_model_loss_gradients_and_updates_match_resident_and_swapped(synthetic_cpu):
    import jax
    import jax.numpy as jnp

    from h3x.io.adapter import init_adapters
    from h3x.io.base import Checkpoint
    from h3x.io.cache import CacheDataset
    from h3x.model import FL2VAModel
    from h3x.runtime import SwappedModel
    from h3x.train.flow import FlowConfig, joint_loss, prepare_joint_batch
    from h3x.train.state import adamw_update, assemble_adapters, initialize_state, trainable_gradients
    from h3x.train.step import adapter_init_key

    device = jax.local_devices(backend="cpu")[-1]
    assert device.platform == "cpu"
    dataset = CacheDataset(synthetic_cpu.manifest)
    assert len(dataset) == 3
    assert [record.text_task_id for record in dataset.samples] == [0, 0, 0]
    assert [record.audio_from_partner for record in dataset.samples] == [False, True, False]
    sample = dataset.sample(1)
    assert sample["video"].shape == (1, 2, 1, 2, 2)
    assert sample["audio"].shape == (1, 2, 4, 3)
    assert sample["text"].shape == (1, 3, 6)
    np.testing.assert_array_equal(sample["text_mask"], [[True, True, True]])
    np.testing.assert_array_equal(sample["text_tags"], [[1, 2, 0]])
    assert np.any(sample["video_loss_mask"] == 0) and np.any(sample["audio_loss_mask"] == 0)
    assert not np.array_equal(dataset.sample(0)["video"], sample["video"])

    checkpoint = Checkpoint(synthetic_cpu.checkpoint)
    model = FL2VAModel(checkpoint.metadata, checkpoint.shapes, checkpoint.groups)
    assert model.config.pruned and model.config.adaln_t_table_size == 5
    assert model.config.num_layers == 2 and model.config.num_refiner_layers == 1
    assert model.config.hidden_size == 8 and model.config.ffn_dim == 12
    assert model.config.num_attention_heads == 1 and model.config.attention_head_dim == 8

    video_noise = np.linspace(-0.8, 0.7, sample["video"].size, dtype=np.float32).reshape(sample["video"].shape)
    audio_noise = np.linspace(0.9, -0.6, sample["audio"].size, dtype=np.float32).reshape(sample["audio"].shape)
    flow = FlowConfig(video_shift=1.25, audio_shift=0.75, model_extra_keys=("text_tags",))
    with jax.default_device(device):
        batch, loss_inputs = prepare_joint_batch(
            sample,
            base_sigma=np.asarray([0.375], dtype=np.float32),
            video_noise=video_noise,
            audio_noise=audio_noise,
            config=flow,
        )
        np.testing.assert_array_equal(batch["text_tags"], sample["text_tags"])
        for modality, shift, noise in (("video", 1.25, video_noise), ("audio", 0.75, audio_noise)):
            sigma = shift * 0.375 / (1.0 + (shift - 1.0) * 0.375)
            np.testing.assert_allclose(batch[modality + "_timestep"], [1.0 - sigma], rtol=1e-6)
            np.testing.assert_allclose(
                batch[modality], (1.0 - sigma) * sample[modality] + sigma * noise, rtol=1e-6, atol=1e-7
            )
            np.testing.assert_allclose(loss_inputs[modality + "_target"], sample[modality] - noise, rtol=1e-6, atol=1e-7)

        initial = init_adapters(checkpoint, adapter_init_key(7321), rank=2, alpha=3.0)
        assert set(initial) == set(synthetic_cpu.adapter_paths)
        assert all(np.count_nonzero(np.asarray(up)) == 0 for _, up, _ in initial.values())
        # The real initializer's zero up matrices make all down gradients zero
        # on the first update.  Use nonzero synthetic ups here to compare both
        # factors and their AdamW updates; the CLI test covers real init.
        rng = np.random.default_rng(994)
        nonzero = {
            path: (down, jnp.asarray(rng.normal(0.0, 0.08, up.shape), dtype=jnp.float32), scale)
            for path, (down, up, scale) in sorted(initial.items())
        }
        state = initialize_state(nonzero, device=device)
        adapters = assemble_adapters(state)
        prefix, blocks, tail = checkpoint.prefix(), tuple(checkpoint.block(i) for i in (0, 1)), checkpoint.tail()

        # Independent all-resident differentiation of the public pure model.
        # Base arrays are explicit arguments, not captured compiled constants.
        def objective(params, scales, model_batch, targets, prefix_weights, block_weights, tail_weights):
            local = {path: (pair[0], pair[1], scales[path]) for path, pair in params.items()}
            boundary = model.prepare(prefix_weights, model_batch)
            first_text = None
            for index, weights in enumerate(block_weights):
                boundary = model.block(index, weights, local, boundary)
                if index == 0:
                    first_text = boundary.hidden_states[:, :boundary.text_length]
            predictions = model.finish(tail_weights, boundary)
            loss, aux = joint_loss(predictions, targets)
            return loss, (aux, predictions, first_text)

        direct = jax.jit(jax.value_and_grad(objective, has_aux=True))
        (reference_loss, (reference_aux, predictions, first_text)), reference_grads = direct(
            state.params, state.scales, batch, loss_inputs, prefix, blocks, tail
        )
        assert predictions[0].shape == sample["video"].shape
        assert predictions[1].shape == sample["audio"].shape
        assert np.isfinite(np.asarray(reference_loss))
        for modality, prediction in zip(("video", "audio"), predictions):
            target = np.asarray(loss_inputs[modality + "_target"])
            mask = np.broadcast_to(np.asarray(loss_inputs[modality + "_mask"]), target.shape)
            numerator = np.sum((np.asarray(prediction) - target) ** 2 * mask)
            denominator = np.sum(mask)
            assert denominator > 0 and np.isfinite(np.asarray(prediction)).all()
            np.testing.assert_allclose(reference_aux[modality + "_numerator"], numerator, rtol=2e-6, atol=1e-7)
            np.testing.assert_allclose(reference_aux[modality + "_denominator"], denominator, rtol=1e-6)
            np.testing.assert_allclose(reference_aux[modality + "_loss"], numerator / denominator, rtol=2e-6)
        np.testing.assert_allclose(
            reference_loss, reference_aux["video_loss"] + reference_aux["audio_loss"], rtol=1e-6
        )

        all_text_batch = dict(batch)
        all_text_batch["text_tags"] = jnp.ones_like(batch["text_tags"])
        (_, (_, _, all_text_hidden)), _ = direct(
            state.params, state.scales, all_text_batch, loss_inputs, prefix, blocks, tail
        )
        assert np.max(np.abs(np.asarray(first_text) - np.asarray(all_text_hidden))) > 1e-6

        # Model padding must zero supplied garbage and hide the padded text key.
        padded = {key: np.array(value, copy=True) for key, value in batch.items()}
        padded["text_mask"] = np.asarray([[True, True, False]])
        padded["text_tags"] = np.asarray([[1, 2, -1]], dtype=np.int32)
        changed_padding = dict(padded)
        changed_padding["text"] = padded["text"].copy()
        changed_padding["text"][0, -1] = 10000.0
        prepare = jax.jit(model.prepare)
        before = prepare(prefix, padded)
        after = prepare(prefix, changed_padding)
        np.testing.assert_array_equal(before.hidden_states, after.hidden_states)
        np.testing.assert_array_equal(before.text_tags, [[1.0, 2.0, -1.0]])
        np.testing.assert_array_equal(before.key_mask[0, 0, 0], [1, 1, 0, 1, 1, 1, 1, 1, 1, 1])

        swapped = SwappedModel(checkpoint, model, resident_blocks=0, checkpoint_to_host=True, device=device)
        # Two-block runtimes can keep at most one block resident; the other is
        # always streamed.  Also exercise device versus host activation saves.
        resident = SwappedModel(checkpoint, model, resident_blocks=1, checkpoint_to_host=False, device=device)
        swap_loss, swap_aux, swap_full_grads = swapped.value_and_grad(batch, adapters, joint_loss, loss_inputs)
        resident_loss, resident_aux, resident_full_grads = resident.value_and_grad(batch, adapters, joint_loss, loss_inputs)
        assert swap_loss.devices() == resident_loss.devices() == {device}
        assert all(leaf.devices() == {device} for leaf in jax.tree_util.tree_leaves(swap_full_grads))
        swap_grads = trainable_gradients(swap_full_grads, state)
        resident_grads = trainable_gradients(resident_full_grads, state)
        np.testing.assert_allclose(resident_loss, swap_loss, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(reference_loss, swap_loss, rtol=5e-3, atol=1e-5)
        for key in ("video_loss", "audio_loss", "video_numerator", "audio_numerator", "video_denominator", "audio_denominator"):
            np.testing.assert_allclose(resident_aux[key], swap_aux[key], rtol=1e-6, atol=1e-7, err_msg=key)
            np.testing.assert_allclose(reference_aux[key], swap_aux[key], rtol=5e-3, atol=1e-5, err_msg=key)
        _assert_pairs_close(
            swap_grads, resident_grads, rtol=1e-6, atol=_FP32_RESIDENT_SWAP_ATOL
        )
        # The fused all-resident program may round BF16 dense intermediates or
        # ConvRot quantization boundaries differently from separate block JITs.
        _assert_pairs_close(reference_grads, swap_grads, rtol=3e-2, atol=2e-5)
        for path, (down_grad, up_grad) in reference_grads.items():
            assert np.any(np.asarray(down_grad) != 0), path
            assert np.any(np.asarray(up_grad) != 0), path
            assert np.isfinite(np.asarray(down_grad)).all() and np.isfinite(np.asarray(up_grad)).all()

        def update(grads):
            return adamw_update(
                state, grads, learning_rate=0.004, beta1=0.9, beta2=0.99,
                epsilon=1e-3, weight_decay=0.0,
            )

        reference_update, swap_update, resident_update = map(update, (reference_grads, swap_grads, resident_grads))
        assert reference_update.update_step == swap_update.update_step == resident_update.update_step == 1
        for field in ("params", "exp_avg", "exp_avg_sq"):
            _assert_pairs_close(
                getattr(swap_update, field), getattr(resident_update, field),
                rtol=1e-6, atol=_FP32_RESIDENT_SWAP_ATOL,
            )
            _assert_pairs_close(getattr(reference_update, field), getattr(swap_update, field), rtol=3e-2, atol=3e-5)
        for path in state.params:
            assert np.any(np.asarray(swap_update.params[path][0]) != np.asarray(state.params[path][0])), path
            assert np.any(np.asarray(swap_update.params[path][1]) != np.asarray(state.params[path][1])), path

        swap_metrics, resident_metrics = swapped.memory_metrics(), resident.memory_metrics()
        assert swap_metrics.platform == resident_metrics.platform == "cpu"
        assert swap_metrics.configured_resident_blocks == 0 and resident_metrics.configured_resident_blocks == 1
        assert swap_metrics.peak_in_flight_swap_slots == resident_metrics.peak_in_flight_swap_slots == 1
        assert swap_metrics.peak_live_block_count == resident_metrics.peak_live_block_count == 1
        assert swap_metrics.base_device_put_count["block"] == 4
        assert swap_metrics.checkpoint_saved_bytes == swap_metrics.checkpoint_reloaded_bytes > 0
        assert resident_metrics.checkpoint_saved_bytes > 0 and resident_metrics.checkpoint_reloaded_bytes == 0
        assert resident_metrics.resident_evictions >= 1
        assert swap_metrics.live_checkpoint_bytes == resident_metrics.live_checkpoint_bytes == 0
        assert swap_metrics.active_weight_stage is None and resident_metrics.active_weight_stage is None

        swapped.reset_memory_metrics()
        group = swapped.value_and_grad_group([(batch, loss_inputs), (padded, loss_inputs)], adapters, joint_loss)
        assert swapped.memory_metrics().base_device_put_count["block"] == 4
        assert swapped.memory_metrics().live_checkpoint_bytes == 0
        for actual, expected_batch in zip(group, (batch, padded), strict=True):
            expected = swapped.value_and_grad(expected_batch, adapters, joint_loss, loss_inputs)
            for actual_leaf, expected_leaf in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
                np.testing.assert_array_equal(actual_leaf, expected_leaf)


def test_cli_train_bf16_compute_override_one_update(synthetic_cpu, cpu_cli):
    """The same FP32 fixture runs one real update with BF16 compute metadata."""
    checkpoint = synthetic_cpu.checkpoint_with_compute_dtype("bfloat16")
    inventory = json.loads(cpu_cli("inspect", checkpoint).stdout)
    assert inventory["metadata"]["h3x.compute_dtype"] == "bfloat16"
    # Only metadata changes; the stored tensors remain the FP32 fixture.
    _, raw = _safetensors(checkpoint)
    assert raw["condition_proj.weight"].dtype == np.float32

    config = synthetic_cpu.train_config(
        "bf16",
        "bf16",
        checkpoint_path=checkpoint.as_posix(),
        epochs=1,
        max_steps=1,
        accumulation_steps=1,
    )
    events, summary = _run_records(cpu_cli("train", config))
    assert len(events) == 1
    event = events[0]
    assert event["update_step"] == 1 and event["microbatches"] == 1
    assert len(event["sample_indices"]) == 1 and 0 <= event["sample_indices"][0] < 3
    for key in ("loss", "video_loss", "audio_loss", "gradient_norm"):
        assert np.isfinite(event[key]) and event[key] > 0, key
    np.testing.assert_allclose(event["loss"], event["video_loss"] + event["audio_loss"], rtol=1e-6)
    assert event["memory_metrics"]["platform"] == "cpu"
    assert event["memory_metrics"]["block_count"] == 2

    assert summary["update_step"] == 1 and summary["last_metrics"]["update_step"] == 1
    run_dir = synthetic_cpu.run_dir("bf16")
    meta, arrays = _snapshot(run_dir / "resume.npz")
    assert meta["cursor"] == _cursor(1, 0, 1, 1)
    assert meta["paths"] == sorted(synthetic_cpu.adapter_paths)
    for name, array in arrays.items():
        assert np.isfinite(array).all(), name
    for index, path in enumerate(meta["paths"]):
        prefix = f"a{index:08d}"
        down, up = arrays[prefix + "_down"], arrays[prefix + "_up"]
        assert down.dtype == up.dtype == np.float32
        # Up starts at exactly zero, so nonzero values are real updates.
        assert np.any(up != 0), path
        assert np.any(arrays[prefix + "_m_up"] != 0), path
        assert np.any(arrays[prefix + "_v_up"] > 0), path

    adapter_metadata, tensors = _safetensors(run_dir / "adapter-final.safetensors")
    assert adapter_metadata["format"] == "pt"
    assert adapter_metadata["h3jax_format"] == "adapter-v1"
    assert adapter_metadata["h3jax_step"] == "1"
    expected = set()
    for path in synthetic_cpu.adapter_paths:
        native = "lora_unet_" + path.replace(".", "_")
        expected.update({native + ".lora_down.weight", native + ".lora_up.weight", native + ".alpha"})
        up = tensors[native + ".lora_up.weight"]
        assert up.dtype == np.float32 and np.isfinite(up).all()
        assert np.any(up != 0), path
    assert set(tensors) == expected

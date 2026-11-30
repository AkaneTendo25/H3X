"""Run ownership, crash recovery and update-boundary shutdown on CPU.

These tests use synthetic states and the on-disk synthetic FL2VA fixture, not
real model assets.  The lock contender is a separate process: an in-process
mock would not establish OS lock release after an ungraceful process exit.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

from h3x.io import resume as resume_io
from h3x.train.run_directory import LOCK_NAME, RunDirectory, RunDirectoryBusyError
from h3x.train.state import TrainState


_SRC = Path(__file__).resolve().parents[1] / "src"
_FINGERPRINTS = {"base_sha256": "base", "dataset_sha256": "data", "config_sha256": "config"}
_RUN_INFO = {"prng": "synthetic", "device_platform": "cpu"}
_PATH = "blocks.0.attn.qkv_proj"


def _state(step: int) -> TrainState:
    """Small, distinct FP32 generations with a fixed LoRA scale."""
    down = np.asarray([[1.0 + step, 2.0 + step]], dtype=np.float32)
    up = np.asarray([[step], [step + 0.5]], dtype=np.float32)
    return TrainState(
        params={_PATH: (down, up)},
        exp_avg={_PATH: (np.full_like(down, step / 4), np.full_like(up, step / 4))},
        exp_avg_sq={_PATH: (np.full_like(down, step / 8), np.full_like(up, step / 8))},
        scales={_PATH: np.asarray(1.5, dtype=np.float32)},
        update_step=step,
        epoch=0,
        position=step,
        micro_step=step,
    )


def _check(template: TrainState | None = None) -> dict:
    return {"template": _state(0) if template is None else template, "fingerprints": _FINGERPRINTS, "run_info": _RUN_INFO}


def _save(path: Path, state: TrainState) -> None:
    resume_io.save_resume(path, state, fingerprints=_FINGERPRINTS, run_info=_RUN_INFO)


def _assert_state(actual: TrainState, expected: TrainState) -> None:
    for field in ("update_step", "epoch", "position", "micro_step", "accumulation_count"):
        assert getattr(actual, field) == getattr(expected, field), field
    for field in ("params", "exp_avg", "exp_avg_sq", "scales"):
        actual_tree, expected_tree = getattr(actual, field), getattr(expected, field)
        assert actual_tree.keys() == expected_tree.keys()
        for key in expected_tree:
            a, b = actual_tree[key], expected_tree[key]
            if isinstance(b, (tuple, list)):
                assert len(a) == len(b)
                for left, right in zip(a, b):
                    np.testing.assert_array_equal(np.asarray(left), np.asarray(right), err_msg=f"{field}:{key}")
            else:
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=f"{field}:{key}")


def test_adamw8bit_resume_matches_uninterrupted_update(tmp_path):
    import jax

    from h3x.train.adamw8bit import QuantizedMoment
    from h3x.train.state import adamw_update, initialize_state

    down = np.linspace(-0.2, 0.3, 4097, dtype=np.float32).reshape(1, -1)
    up = np.zeros((8, 1), dtype=np.float32)
    template = initialize_state({_PATH: (down, up, 1.0)}, optimizer="adamw8bit")
    options = dict(learning_rate=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01)
    first = adamw_update(template, {_PATH: (down + 0.1, up + 0.2)}, **options)
    assert isinstance(first.exp_avg[_PATH][0], QuantizedMoment)
    assert not isinstance(first.exp_avg[_PATH][1], QuantizedMoment)
    path = tmp_path / "resume.npz"
    _save(path, first)
    loaded = resume_io.load_resume(path, **_check(template))
    second_gradients = {_PATH: (down - 0.2, up - 0.3)}
    expected = adamw_update(first, second_gradients, **options)
    actual = adamw_update(loaded, second_gradients, **options)
    assert actual.update_step == expected.update_step == 2
    assert actual.optimizer == expected.optimizer == "adamw8bit"
    trees = ("params", "exp_avg", "exp_avg_sq", "scales")
    for field in trees:
        left, left_structure = jax.tree_util.tree_flatten(getattr(actual, field))
        right, right_structure = jax.tree_util.tree_flatten(getattr(expected, field))
        assert left_structure == right_structure
        for a, b in zip(left, right, strict=True):
            np.testing.assert_array_equal(a, b, err_msg=field)


def _rewrite_archive(path: Path, mutate) -> None:
    """Rewrite a valid NPZ without relying on pickle, optionally changing metadata."""
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: np.array(archive[name], copy=True) for name in archive.files}
    metadata = json.loads(arrays["__metadata__"].tobytes().decode("utf-8"))
    mutate(metadata, arrays)
    arrays["__metadata__"] = np.frombuffer(json.dumps(metadata, sort_keys=True).encode("utf-8"), dtype=np.uint8)
    with path.open("wb") as file:
        np.savez(file, **arrays)


def test_os_lock_rejects_other_writer_and_is_released_on_forced_exit(tmp_path):
    output, ready = tmp_path / "run", tmp_path / "child-ready"
    script = """
import sys
from pathlib import Path
from h3x.train.run_directory import RunDirectory
with RunDirectory(sys.argv[1]):
    Path(sys.argv[2]).write_text('ready', encoding='utf-8')
    sys.stdin.read()
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_SRC) + os.pathsep + env.get("PYTHONPATH", "")
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(output), str(ready)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=env,
    )
    try:
        deadline = time.monotonic() + 30
        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        if not ready.exists():
            if process.poll() is not None:
                _, stderr = process.communicate(timeout=10)
                pytest.fail(f"lock-holder exited {process.returncode}: {stderr}")
            pytest.fail("lock-holder did not acquire the lock within 30 seconds")
        assert (output / LOCK_NAME).is_file()
        with pytest.raises(RunDirectoryBusyError, match="locked by another writer"):
            with RunDirectory(output):
                pytest.fail("a second writer entered a locked directory")
        assert {item.name for item in output.iterdir()} == {LOCK_NAME}

        # kill() does not run __exit__, so a persistent lock file must not act
        # like a stale PID lock on either Windows or POSIX.
        process.kill()
        process.wait(timeout=30)
        assert process.returncode != 0
        assert (output / LOCK_NAME).is_file()
        with ExitStack() as stack:
            # Windows can finish process termination before it finishes
            # releasing the byte-range lock. Check eventual release there.
            release_deadline = time.monotonic() + 5
            while True:
                try:
                    owner = stack.enter_context(RunDirectory(output))
                    break
                except RunDirectoryBusyError:
                    if os.name != "nt" or time.monotonic() >= release_deadline:
                        raise
                    time.sleep(0.02)
            owner.require_empty_for_new_run()
            with pytest.raises(RunDirectoryBusyError):
                with RunDirectory(output):
                    pytest.fail("nested ownership must not succeed")
        with RunDirectory(output) as owner:
            owner.require_empty_for_new_run()
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=30)


def test_new_training_refuses_existing_nonempty_output(synthetic_cpu):
    from h3x.train.trainer import Trainer

    output = synthetic_cpu.run_dir("already-populated")
    output.mkdir(parents=True)
    existing = {"resume.npz": b"old resume", "adapter-final.safetensors": b"old adapter", "notes.txt": b"keep"}
    for name, contents in existing.items():
        (output / name).write_bytes(contents)
    trainer = Trainer({
        "checkpoint_path": str(synthetic_cpu.checkpoint),
        "manifest_path": str(synthetic_cpu.manifest),
        "output_dir": str(output),
        "rank": 2,
        "alpha": 3.0,
        "epochs": 1,
        "max_steps": 1,
        "device": "cpu:0",
    })
    with pytest.raises(FileExistsError, match="already contains run data"):
        trainer.run()
    assert {item.name for item in output.iterdir()} == set(existing) | {LOCK_NAME}
    for name, contents in existing.items():
        assert (output / name).read_bytes() == contents


@pytest.mark.parametrize("fail_at", ["latest", "previous"])
def test_atomic_generations_survive_failed_publication(tmp_path, monkeypatch, fail_at):
    latest = tmp_path / "run" / "resume.npz"
    previous = resume_io.previous_resume_path(latest)
    pending = resume_io.pending_resume_path(latest)
    with RunDirectory(latest.parent):
        _save(latest, _state(0))
        _save(latest, _state(1))
        before_latest, before_previous = latest.read_bytes(), previous.read_bytes()
        real_replace = os.replace
        target = latest if fail_at == "latest" else previous

        def fail_rename(source, destination):
            if Path(destination) == target:
                raise OSError(f"injected failure publishing {fail_at}")
            return real_replace(source, destination)

        with monkeypatch.context() as patch:
            patch.setattr(resume_io.os, "replace", fail_rename)
            with pytest.raises(OSError, match="injected failure"):
                _save(latest, _state(2))

        assert previous.read_bytes() == before_previous
        assert pending.read_bytes() == before_latest
        _assert_state(resume_io.load_resume(previous, **_check()), _state(0))
        if fail_at == "latest":
            assert latest.read_bytes() == before_latest
            _assert_state(resume_io.load_resume(latest, **_check()), _state(1))
        else:
            _assert_state(resume_io.load_resume(latest, **_check()), _state(2))

        # A restart under the lock discards an uncommitted pending copy, or
        # promotes it if the new latest was already committed.
        resume_io.reconcile_resume_generations(latest, **_check())
        assert not pending.exists()
        expected_previous = _state(0 if fail_at == "latest" else 1)
        _assert_state(resume_io.load_resume(previous, **_check()), expected_previous)


def test_partial_snapshot_write_does_not_change_committed_generations(tmp_path, monkeypatch):
    latest = tmp_path / "run" / "resume.npz"
    previous = resume_io.previous_resume_path(latest)
    with RunDirectory(latest.parent):
        _save(latest, _state(0))
        _save(latest, _state(1))
        before = latest.read_bytes(), previous.read_bytes()

        def interrupted_write(file, **arrays):
            file.write(b"partial archive")
            raise OSError("injected interrupted write")

        with monkeypatch.context() as patch:
            patch.setattr(resume_io.np, "savez", interrupted_write)
            with pytest.raises(OSError, match="injected interrupted write"):
                _save(latest, _state(2))
        assert (latest.read_bytes(), previous.read_bytes()) == before
        assert not resume_io.pending_resume_path(latest).exists()
        _assert_state(resume_io.load_resume(latest, **_check()), _state(1))
        _assert_state(resume_io.load_resume(previous, **_check()), _state(0))


def test_corrupt_latest_recovers_previous_only_then_explicitly_restores(tmp_path, capsys):
    latest = tmp_path / "run" / "resume.npz"
    previous = resume_io.previous_resume_path(latest)
    with RunDirectory(latest.parent):
        _save(latest, _state(0))
        _save(latest, _state(1))
        old_previous = previous.read_bytes()
        complete_latest = latest.read_bytes()
        latest.write_bytes(complete_latest[: len(complete_latest) // 2])
        corrupt = latest.read_bytes()
        with pytest.raises(resume_io.ResumeCorruptError):
            resume_io.load_resume(latest, **_check())
        recovered, source = resume_io.load_resume_recovering(latest, **_check())
        assert source == previous
        _assert_state(recovered, _state(0))
        assert latest.read_bytes() == corrupt  # loading is read-only
        assert previous.read_bytes() == old_previous
        assert "physically corrupt" in capsys.readouterr().err
        resume_io.restore_resume_generation(latest, source, **_check())
        resume_io.reconcile_resume_generations(latest, **_check())
        assert latest.read_bytes() == previous.read_bytes() == old_previous
        _assert_state(resume_io.load_resume(latest, **_check()), _state(0))


def test_corrupt_latest_prefers_intact_pending_to_older_previous(tmp_path, capsys):
    latest = tmp_path / "run" / "resume.npz"
    previous = resume_io.previous_resume_path(latest)
    pending = resume_io.pending_resume_path(latest)
    with RunDirectory(latest.parent):
        _save(latest, _state(0))
        _save(latest, _state(1))
        shutil.copyfile(latest, pending)
        latest.write_bytes(b"interrupted archive")
        recovered, source = resume_io.load_resume_recovering(latest, **_check())
        assert source == pending
        _assert_state(recovered, _state(1))
        assert "physically corrupt" in capsys.readouterr().err
        resume_io.restore_resume_generation(latest, source, **_check())
        resume_io.reconcile_resume_generations(latest, **_check())
        assert not pending.exists()
        _assert_state(resume_io.load_resume(latest, **_check()), _state(1))
        _assert_state(resume_io.load_resume(previous, **_check()), _state(0))


def test_checksum_corruption_falls_back_but_corrupt_predecessors_do_not(tmp_path, capsys):
    latest = tmp_path / "run" / "resume.npz"
    previous = resume_io.previous_resume_path(latest)
    pending = resume_io.pending_resume_path(latest)
    with RunDirectory(latest.parent):
        _save(latest, _state(0))
        _save(latest, _state(1))

        def change_payload(metadata, arrays):
            arrays["a00000000_up"][0, 0] += np.float32(1.0)

        _rewrite_archive(latest, change_payload)
        pending.write_bytes(b"corrupt pending")
        recovered, source = resume_io.load_resume_recovering(latest, **_check())
        assert source == previous
        _assert_state(recovered, _state(0))
        diagnostic = capsys.readouterr().err
        assert "checksum mismatch" in diagnostic and "unusable pending" in diagnostic
        previous.write_bytes(b"corrupt previous")
        with pytest.raises(resume_io.ResumeCorruptError, match="no intact previous generation"):
            resume_io.load_resume_recovering(latest, **_check())


@pytest.mark.parametrize("incompatibility", ["fingerprint", "version", "run_info", "cursor", "scale"])
def test_readable_incompatible_latest_never_falls_back(tmp_path, capsys, incompatibility):
    latest = tmp_path / "run" / "resume.npz"
    previous = resume_io.previous_resume_path(latest)
    with RunDirectory(latest.parent):
        _save(latest, _state(0))
        _save(latest, _state(1))

        def make_incompatible(metadata, arrays):
            if incompatibility == "fingerprint":
                metadata["fingerprints"]["base_sha256"] = "different"
            elif incompatibility == "version":
                metadata["version"] += 1
            elif incompatibility == "run_info":
                metadata["run_info"]["prng"] = "different"
            elif incompatibility == "cursor":
                metadata["cursor"]["micro_step"] = -1
            else:
                name = "a00000000_scale"
                arrays[name] = np.asarray(2.0, dtype=np.float32)
                metadata["arrays"][name]["sha256"] = hashlib.sha256(arrays[name].tobytes()).hexdigest()

        _rewrite_archive(latest, make_incompatible)
        before = latest.read_bytes(), previous.read_bytes()
        with pytest.raises(resume_io.ResumeIncompatibleError):
            resume_io.load_resume_recovering(latest, **_check())
        assert (latest.read_bytes(), previous.read_bytes()) == before
        assert "recovering previous generation" not in capsys.readouterr().err
        # Saving must not silently overwrite an incompatible latest either.
        with pytest.raises(resume_io.ResumeIncompatibleError):
            _save(latest, _state(2))
        assert (latest.read_bytes(), previous.read_bytes()) == before


def test_missing_latest_and_incompatible_pending_are_not_fallback_permission(tmp_path):
    latest = tmp_path / "run" / "resume.npz"
    previous = resume_io.previous_resume_path(latest)
    pending = resume_io.pending_resume_path(latest)
    with RunDirectory(latest.parent):
        _save(latest, _state(0))
        _save(latest, _state(1))
        latest.unlink()
        with pytest.raises(resume_io.ResumeError) as error:
            resume_io.load_resume_recovering(latest, **_check())
        assert not isinstance(error.value, resume_io.ResumeCorruptError)
        assert previous.exists()

        shutil.copyfile(previous, pending)
        _rewrite_archive(pending, lambda metadata, arrays: metadata["fingerprints"].update(base_sha256="other"))
        latest.write_bytes(b"corrupt latest")
        with pytest.raises(resume_io.ResumeIncompatibleError, match="previous generation.*incompatible"):
            resume_io.load_resume_recovering(latest, **_check())
        assert previous.exists() and pending.exists()


def test_requested_stop_finishes_accumulation_and_persists_update_boundary(synthetic_cpu, monkeypatch, capsys):
    import h3x.train.trainer as trainer_module
    from h3x.train.trainer import Trainer, TrainingInterrupted, epoch_order

    output = synthetic_cpu.run_dir("interrupted")
    config = {
        "checkpoint_path": str(synthetic_cpu.checkpoint),
        "manifest_path": str(synthetic_cpu.manifest),
        "output_dir": str(output),
        "rank": 2,
        "alpha": 3.0,
        "epochs": 2,
        "max_steps": 2,
        "accumulation_steps": 2,
        "seed": 7321,
        "shuffle": True,
        "save_every": 99,
        "export_every": 99,
        "device": "cpu:0",
    }
    trainer = Trainer(config)
    initial_state = trainer.state
    assert trainer.runtime.timing_metrics()["enabled"] is False

    def unexpected_timing_read():
        raise AssertionError("disabled profiling must not read runtime timing metrics")

    monkeypatch.setattr(trainer.runtime, "timing_metrics", unexpected_timing_read)

    # A safe, deterministic request during the first microbatch, without
    # sending an actual signal to pytest.  The real update_group still executes
    # both microbatches and the real optimizer before the trainer observes it.
    class StopEvent:
        requested = None

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

    stop = StopEvent()
    monkeypatch.setattr(trainer_module, "UpdateBoundarySignals", lambda: stop)
    original_sample = trainer.dataset.sample
    seen = []

    def request_during_sample(index):
        seen.append(index)
        if len(seen) == 1:
            assert trainer.state is initial_state
            stop.requested = signal.SIGTERM
        return original_sample(index)

    monkeypatch.setattr(trainer.dataset, "sample", request_during_sample)
    with pytest.raises(TrainingInterrupted) as interrupted:
        trainer.run()
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(events) == 1 and events[0]["event"] == "update"
    assert "runtime_timing_metrics" not in events[0] and "profile" not in events[0]
    assert interrupted.value.signum == signal.SIGTERM
    assert interrupted.value.state is trainer.state
    latest = output / "resume.npz"
    previous = resume_io.previous_resume_path(latest)
    assert interrupted.value.snapshot == latest
    assert seen == epoch_order(3, 7321, 0, True)[:2]
    assert (trainer.state.update_step, trainer.state.epoch, trainer.state.position, trainer.state.micro_step) == (1, 0, 2, 2)
    assert trainer.state.accumulation_count == 0
    check = dict(template=initial_state, fingerprints=trainer.fingerprints, run_info=trainer.run_info, device=trainer.device)
    _assert_state(resume_io.load_resume(latest, **check), trainer.state)
    _assert_state(resume_io.load_resume(previous, **check), initial_state)
    assert not (output / "adapter-final.safetensors").exists()
    assert not (output / "adapter-step-00000001.safetensors").exists()
    # The forced snapshot is loadable by an ordinary fresh Trainer and points
    # at the short final group rather than repeating the interrupted group.
    resumed = Trainer({**config, "resume_from": str(latest)})
    _assert_state(resumed.state, trainer.state)
    assert resumed._current_order()[resumed.state.position:] == epoch_order(3, 7321, 0, True)[2:]

    # A structurally readable but semantically invalid cursor is incompatible,
    # not a reason to rewind and overwrite it with the intact predecessor.
    def inside_group(metadata, arrays):
        metadata["cursor"]["position"] = 1
        metadata["cursor"]["micro_step"] = 1

    _rewrite_archive(latest, inside_group)
    incompatible, prior = latest.read_bytes(), previous.read_bytes()
    with pytest.raises(resume_io.ResumeError, match="inside an accumulation group"):
        Trainer({**config, "resume_from": str(latest)})
    assert (latest.read_bytes(), previous.read_bytes()) == (incompatible, prior)

    latest.write_bytes(b"physically damaged")
    recovered = Trainer({**config, "resume_from": str(latest)})
    _assert_state(recovered.state, initial_state)
    assert latest.read_bytes() == previous.read_bytes() == prior
    diagnostic = capsys.readouterr().err
    assert "physically corrupt" in diagnostic and "restored" in diagnostic


def test_nested_source_is_read_only_even_while_child_run_is_locked(synthetic_cpu, monkeypatch):
    import h3x.train.trainer as trainer_module
    from h3x.train.trainer import Trainer, TrainingInterrupted

    parent = synthetic_cpu.run_dir("parent")
    child = parent / "nested-run"
    latest = child / "resume.npz"
    previous = resume_io.previous_resume_path(latest)
    config = {
        "checkpoint_path": str(synthetic_cpu.checkpoint),
        "manifest_path": str(synthetic_cpu.manifest),
        "output_dir": str(child),
        "rank": 2,
        "alpha": 3.0,
        "epochs": 2,
        "max_steps": 2,
        "accumulation_steps": 1,
        "device": "cpu:0",
    }
    source = Trainer(config)
    initial = source.state

    class AlreadyStopped:
        requested = signal.SIGTERM

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

    monkeypatch.setattr(trainer_module, "UpdateBoundarySignals", AlreadyStopped)
    with RunDirectory(child):
        source._save()
        source.state = replace(initial, update_step=1, position=1, micro_step=1)
        source._save()
        old_previous = previous.read_bytes()
        latest.write_bytes(b"physically damaged child snapshot")
        corrupt = latest.read_bytes()

        # The parent lock does not protect a nested run's files.  Construction
        # and run may read/recover a copy, but must not repair the child's
        # latest or touch its generations while a different writer owns it.
        copied = Trainer({**config, "output_dir": str(parent), "resume_from": str(latest)})
        _assert_state(copied.state, initial)
        assert latest.read_bytes() == corrupt and previous.read_bytes() == old_previous
        with pytest.raises(TrainingInterrupted):
            copied.run()  # writes a new baseline only in the parent directory
        assert latest.read_bytes() == corrupt and previous.read_bytes() == old_previous
        _assert_state(resume_io.load_resume(
            parent / "resume.npz", template=initial,
            fingerprints=copied.fingerprints, run_info=copied.run_info, device=copied.device,
        ), initial)


def test_profile_option_is_strict_boolean_and_not_part_of_trajectory():
    from h3x.train.trainer import _config_fingerprint, _normalize_config

    config = {
        "checkpoint_path": "base.safetensors", "manifest_path": "data.toml",
        "output_dir": "run", "rank": 2, "alpha": 2.0, "epochs": 1,
    }
    disabled, _ = _normalize_config(config)
    enabled, _ = _normalize_config({**config, "profile": True})
    assert disabled["profile"] is False and enabled["profile"] is True
    assert _config_fingerprint(disabled) == _config_fingerprint(enabled)
    for invalid in (None, 1, "true"):
        with pytest.raises(TypeError, match="profile must be boolean"):
            _normalize_config({**config, "profile": invalid})


def test_profile_emits_real_runtime_and_distinct_io_timings(synthetic_cpu, capsys):
    from h3x.train.trainer import Trainer

    output = synthetic_cpu.run_dir("profiled")
    config = {
        "checkpoint_path": str(synthetic_cpu.checkpoint),
        "manifest_path": str(synthetic_cpu.manifest),
        "output_dir": str(output),
        "rank": 2,
        "alpha": 3.0,
        "epochs": 1,
        "max_steps": 1,
        "accumulation_steps": 2,
        "device": "cpu:0",
        "save_every": 1,
        "export_every": 1,
        "profile": True,
    }
    trainer = Trainer(config)
    assert trainer.runtime.timing_metrics()["enabled"] is True
    trainer.run()
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    initializations = [record for record in records if record["event"] == "profile_init"]
    updates = [record for record in records if record["event"] == "update"]
    io_events = [record for record in records if record["event"] == "profile_io"]
    assert len(initializations) == len(updates) == 1
    assert initializations[0]["unit"] == "seconds"
    init = initializations[0]["timings"]
    for key in (
        "total_seconds", "dataset_index_seconds", "checkpoint_index_seconds", "checkpoint_hash_seconds",
        "manifest_hash_seconds", "dataset_content_hash_seconds", "adapter_init_seconds", "runtime_init_seconds",
    ):
        assert np.isfinite(init[key]) and init[key] >= 0, key
    update = updates[0]
    assert update["microbatches"] == 2 and update["update_step"] == 1
    runtime = update["runtime_timing_metrics"]
    assert runtime["enabled"] is True and runtime["unit"] == "seconds"
    assert runtime["steps"]["cold"]["count"] == 1
    assert runtime["steps"]["steady"]["count"] == 1
    assert runtime["stages"]["block.0.forward"]["first"]["count"] == 1
    assert runtime["stages"]["block.0.forward"]["later"]["count"] == 1
    assert runtime["events"]["weight_read"]
    profile = update["profile"]
    for key in ("cache_read_seconds", "runtime_microsteps_seconds", "other_update_host_seconds"):
        assert np.isfinite(profile[key]) and profile[key] >= 0, key
    if profile["optimizer_host_seconds"] is not None:
        assert np.isfinite(profile["optimizer_host_seconds"]) and profile["optimizer_host_seconds"] >= 0
    assert profile["initialization"] == init
    assert profile["io_totals"]["save"]["count"] == 1  # baseline was saved before this update

    saves = [event for event in io_events if event["operation"] == "save"]
    exports = [event for event in io_events if event["operation"] == "export"]
    assert [event["update_step"] for event in saves] == [0, 1]
    assert [Path(event["path"]).name for event in exports] == [
        "adapter-step-00000001.safetensors", "adapter-final.safetensors",
    ]
    assert all(np.isfinite(event["seconds"]) and event["seconds"] >= 0 for event in io_events)
    assert trainer.last_metrics is not None
    totals = trainer.last_metrics["profile"]["io_totals"]
    assert totals["save"]["count"] == len(saves) and totals["export"]["count"] == len(exports)
    assert totals["save"]["total_seconds"] == pytest.approx(sum(event["seconds"] for event in saves))
    assert totals["export"]["total_seconds"] == pytest.approx(sum(event["seconds"] for event in exports))
    # The complete metrics tree, including runtime snapshots, is JSON-safe.
    json.dumps(trainer.last_metrics, allow_nan=False)

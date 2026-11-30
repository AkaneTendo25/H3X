"""CPU regressions for opt-in host timings, not GPU performance measurements."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest


def test_prefetch_reuses_staged_weights_and_bounds_live_slots():
    import jax
    from h3x.runtime.swap import _WeightStore

    reads = []

    class Checkpoint:
        def block(self, index):
            reads.append(index)
            return {"weight": np.full((2, 2), index, dtype=np.float32)}

    store = _WeightStore(
        Checkpoint(), (0, 1, 2), 0, jax.local_devices(backend="cpu")[0],
        prefetch_weights=True,
    )
    store.acquire("block", 0)
    store.prefetch_block(1)
    store.prefetch_block(2)
    assert reads == [0, 1]
    store.release()
    weights = store.acquire("block", 1)
    np.testing.assert_array_equal(weights["weight"], np.ones((2, 2)))
    store.release()
    store.drain_prefetch()
    assert reads == [0, 1]
    metrics = store.snapshot(
        checkpoint_storage="host", live_checkpoint_bytes=0, peak_checkpoint_bytes=0,
        checkpoint_saved_bytes=0, checkpoint_reloaded_bytes=0,
    )
    assert metrics.peak_in_flight_swap_slots == 2
    assert metrics.peak_live_block_count == 2
    assert metrics.base_device_put_count["block"] == 2


_EVENTS = {
    "weight_read",
    "weight_device_put",
    "weight_device_wait",
    "weight_release_wait",
    "resident_eviction_wait",
    "resident_clear_wait",
    "input_device_put",
    "input_device_wait",
    "checkpoint_save_to_host",
    "checkpoint_restore_device_put",
    "checkpoint_restore_device_wait",
    "stage_dispatch",
    "stage_wait",
}
_STAGES = {
    "prefix.forward",
    "block.0.forward",
    "block.1.forward",
    "tail.forward_backward",
    "block.0.backward",
    "block.1.backward",
}
_INPUTS = {
    "batch",
    "loss_inputs",
    "block.0.forward_adapters",
    "block.1.forward_adapters",
    "block.0.backward_adapters",
    "block.1.backward_adapters",
}
_BLOCKS = {"block.0", "block.1"}


def _duration(record, count):
    assert set(record) == {"count", "total_seconds"}
    assert record["count"] == count
    assert isinstance(record["total_seconds"], float)
    assert math.isfinite(record["total_seconds"]) and record["total_seconds"] >= 0
    if count == 0:
        assert record["total_seconds"] == 0.0


def _step(record, count, failures=0):
    assert set(record) == {"count", "total_seconds", "failures"}
    assert record["failures"] == failures
    _duration({key: record[key] for key in ("count", "total_seconds")}, count)


def _stage(record, count):
    assert set(record) == {"count", "dispatch_seconds", "wait_seconds", "total_seconds"}
    assert record["count"] == count
    for key in ("dispatch_seconds", "wait_seconds", "total_seconds"):
        assert isinstance(record[key], float)
        assert math.isfinite(record[key]) and record[key] >= 0
        if count == 0:
            assert record[key] == 0.0
    assert record["total_seconds"] == pytest.approx(
        record["dispatch_seconds"] + record["wait_seconds"], rel=1e-12, abs=1e-12
    )


def _event_labels(events, event, labels, *, cold=1, steady=1, outside=0):
    assert set(events[event]) == labels
    for phases in events[event].values():
        assert set(phases) == {"cold", "steady", "outside_step"}
        for phase, count in (("cold", cold), ("steady", steady), ("outside_step", outside)):
            _duration(phases[phase], count)


def _empty_enabled(metrics):
    assert set(metrics) == {"enabled", "unit", "steps", "events", "stages"}
    assert metrics["enabled"] is True and metrics["unit"] == "seconds"
    assert set(metrics["steps"]) == {"cold", "steady"}
    _step(metrics["steps"]["cold"], 0)
    _step(metrics["steps"]["steady"], 0)
    assert set(metrics["events"]) == _EVENTS
    assert all(not labels for labels in metrics["events"].values())
    assert metrics["stages"] == {}
    json.dumps(metrics, allow_nan=False)


def _assert_results_close(expected, actual):
    import jax

    assert len(expected) == len(actual) == 3
    # Match the existing CPU resident/swap regression's FP32 gradient floor;
    # keep the loss and auxiliary comparisons tighter.
    for name, left_tree, right_tree, atol in zip(
        ("loss", "aux", "gradients"), expected, actual, (1e-7, 1e-7, 5e-7)
    ):
        expected_leaves, expected_structure = jax.tree_util.tree_flatten(left_tree)
        actual_leaves, actual_structure = jax.tree_util.tree_flatten(right_tree)
        assert actual_structure == expected_structure
        assert expected_leaves
        for index, (left, right) in enumerate(zip(expected_leaves, actual_leaves)):
            left, right = np.asarray(left), np.asarray(right)
            assert left.shape == right.shape and left.dtype == right.dtype
            assert np.isfinite(left).all() and np.isfinite(right).all()
            np.testing.assert_allclose(right, left, rtol=1e-6, atol=atol, err_msg=f"{name} leaf {index}")


def _run_with_wait_counts(monkeypatch, runtime, pairs, adapters, loss_fn):
    # Spy on the two existing runtime barrier helpers, not JAX internals.
    # Their invocation counts should not change when timings are enabled.
    from h3x.runtime import reverse, swap

    reverse_wait, swap_wait = reverse._block_until_ready, swap._block_until_ready
    calls = {"stage": 0, "transfer_or_release": 0}

    def stage_wait(tree):
        calls["stage"] += 1
        return reverse_wait(tree)

    def transfer_or_release_wait(tree):
        calls["transfer_or_release"] += 1
        return swap_wait(tree)

    results, wait_counts = [], []
    with monkeypatch.context() as patch:
        patch.setattr(reverse, "_block_until_ready", stage_wait)
        patch.setattr(swap, "_block_until_ready", transfer_or_release_wait)
        for batch, loss_inputs in pairs:
            before = calls.copy()
            results.append(runtime.value_and_grad(batch, adapters, loss_fn, loss_inputs))
            wait_counts.append({key: calls[key] - before[key] for key in calls})
    return results, wait_counts


def test_profiling_is_opt_in_and_preserves_each_result(synthetic_cpu, monkeypatch):
    import jax
    import jax.numpy as jnp

    from h3x.io.adapter import init_adapters
    from h3x.io.base import Checkpoint
    from h3x.io.cache import CacheDataset
    from h3x.model import FL2VAModel
    from h3x.runtime import SwappedModel, reverse, swap
    from h3x.train.flow import FlowConfig, joint_loss, prepare_joint_batch
    from h3x.train.step import adapter_init_key

    device = jax.local_devices(backend="cpu")[0]
    checkpoint = Checkpoint(synthetic_cpu.checkpoint)
    assert checkpoint.block_indices == (0, 1)
    model = FL2VAModel(checkpoint.metadata, checkpoint.shapes, checkpoint.groups)
    dataset = CacheDataset(synthetic_cpu.manifest)
    flow = FlowConfig(video_shift=1.25, audio_shift=0.75, model_extra_keys=("text_tags",))
    rng = np.random.default_rng(994)
    with jax.default_device(device):
        initial = init_adapters(checkpoint, adapter_init_key(7321), rank=2, alpha=3.0)
        assert set(initial) == set(synthetic_cpu.adapter_paths)
        # Nonzero up factors exercise both LoRA factor gradients, rather than
        # comparing only zero down-gradients from the standard initializer.
        adapters = {
            path: (down, jnp.asarray(rng.normal(0, 0.08, up.shape), dtype=jnp.float32),
                   jnp.asarray(scale, dtype=jnp.float32))
            for path, (down, up, scale) in sorted(initial.items())
        }
        pairs = []
        for index, sigma in ((1, 0.375), (2, 0.625)):
            sample = dataset.sample(index)
            video_noise = np.linspace(-0.8, 0.7, sample["video"].size, dtype=np.float32).reshape(
                sample["video"].shape
            )
            audio_noise = np.linspace(0.9, -0.6, sample["audio"].size, dtype=np.float32).reshape(
                sample["audio"].shape
            )
            pairs.append(prepare_joint_batch(
                sample, base_sigma=np.asarray([sigma], dtype=np.float32),
                video_noise=video_noise, audio_noise=audio_noise, config=flow,
            ))

    disabled_snapshot = {"enabled": False, "unit": "seconds", "steps": {}, "events": {}, "stages": {}}

    def unexpected_clock():
        raise AssertionError("the default runtime must not sample a timing clock")

    # Patch both aliases before construction; all normal stages, metrics
    # access, and reset must work without reading either timing clock.
    with monkeypatch.context() as patch:
        patch.setattr(reverse, "_clock_ns", unexpected_clock)
        patch.setattr(swap, "_clock_ns", unexpected_clock)
        untimed = SwappedModel(checkpoint, model, resident_blocks=0, checkpoint_to_host=True, device=device)
        assert untimed.timing_metrics() == disabled_snapshot
        baseline, baseline_waits = _run_with_wait_counts(patch, untimed, pairs, adapters, joint_loss)
        untimed.reset_timing_metrics()
        assert untimed.timing_metrics() == disabled_snapshot

    assert set(baseline[0][1]) == {
        "video_loss", "audio_loss", "video_numerator", "audio_numerator",
        "video_denominator", "audio_denominator",
    }
    assert set(baseline[0][2]) == set(synthetic_cpu.adapter_paths)
    for down, up, _scale in baseline[0][2].values():
        assert np.any(np.asarray(down) != 0) and np.any(np.asarray(up) != 0)

    timed = SwappedModel(
        checkpoint, model, resident_blocks=0, checkpoint_to_host=True,
        device=device, collect_timings=True,
    )
    _empty_enabled(timed.timing_metrics())
    observed, timed_waits = _run_with_wait_counts(monkeypatch, timed, pairs, adapters, joint_loss)
    assert timed_waits == baseline_waits
    assert all(all(count > 0 for count in counts.values()) for counts in timed_waits)
    for expected, actual in zip(baseline, observed):
        _assert_results_close(expected, actual)  # loss, every aux leaf, every adapter gradient

    metrics = timed.timing_metrics()
    assert metrics["enabled"] is True and metrics["unit"] == "seconds"
    assert set(metrics) == {"enabled", "unit", "steps", "events", "stages"}
    assert set(metrics["steps"]) == {"cold", "steady"}
    _step(metrics["steps"]["cold"], 1)
    _step(metrics["steps"]["steady"], 1)
    assert metrics["steps"]["cold"]["total_seconds"] > 0
    assert metrics["steps"]["steady"]["total_seconds"] > 0
    events = metrics["events"]
    assert set(events) == _EVENTS
    for event in (
        "weight_read", "weight_device_put", "weight_device_wait", "weight_release_wait",
        "stage_dispatch", "stage_wait",
    ):
        _event_labels(events, event, _STAGES)
    for event in ("input_device_put", "input_device_wait"):
        _event_labels(events, event, _INPUTS)
    for event in ("checkpoint_save_to_host", "checkpoint_restore_device_put", "checkpoint_restore_device_wait"):
        _event_labels(events, event, _BLOCKS)
    assert events["resident_eviction_wait"] == events["resident_clear_wait"] == {}
    assert sum(phases["cold"]["total_seconds"] for phases in events["weight_read"].values()) > 0
    assert sum(phases["cold"]["total_seconds"] for phases in events["stage_dispatch"].values()) > 0

    assert set(metrics["stages"]) == _STAGES
    for label, phases in metrics["stages"].items():
        assert set(phases) == {"first", "later"}
        for stage_phase, step_phase in (("first", "cold"), ("later", "steady")):
            record = phases[stage_phase]
            _stage(record, 1)
            assert record["dispatch_seconds"] == events["stage_dispatch"][label][step_phase]["total_seconds"]
            assert record["wait_seconds"] == events["stage_wait"][label][step_phase]["total_seconds"]
    json.dumps(metrics, allow_nan=False)

    # Returned snapshots are detached, and resetting timing observations does
    # not reset memory counters or relabel previously seen kernels as cold.
    metrics["events"]["weight_read"]["prefix.forward"]["cold"]["count"] = 999
    saved = timed.timing_metrics()
    assert saved["events"]["weight_read"]["prefix.forward"]["cold"]["count"] == 1
    before_memory = timed.memory_metrics()
    timed.reset_timing_metrics()
    _empty_enabled(timed.timing_metrics())
    assert saved["steps"]["cold"]["count"] == 1
    after_memory = timed.memory_metrics()
    assert after_memory.base_device_put_count == before_memory.base_device_put_count
    assert after_memory.checkpoint_saved_bytes == before_memory.checkpoint_saved_bytes
    repeated = timed.value_and_grad(pairs[0][0], adapters, joint_loss, pairs[0][1])
    _assert_results_close(baseline[0], repeated)
    after_reset = timed.timing_metrics()
    _step(after_reset["steps"]["cold"], 0)
    _step(after_reset["steps"]["steady"], 1)
    assert set(after_reset["stages"]) == _STAGES
    for phases in after_reset["stages"].values():
        _stage(phases["first"], 0)
        _stage(phases["later"], 1)
    _event_labels(after_reset["events"], "checkpoint_restore_device_put", _BLOCKS, cold=0)


def test_conditional_events_failures_and_wrapper_history(synthetic_cpu):
    import jax.numpy as jnp

    from h3x.io.base import Checkpoint
    from h3x.runtime import SwappedModel

    # Use the real fixture's file-backed two-block checkpoint with a tiny pure
    # model to cheaply exercise resident, device-checkpoint and failure paths.
    class TinyModel:
        def prepare(self, weights, batch):
            return batch

        def block(self, index, weights, adapters, state):
            return state * (1 + adapters[f"blocks.{index}.gain"])

        def finish(self, weights, state):
            return state

    def loss_fn(prediction):
        return jnp.sum(prediction * prediction), {"mean": jnp.mean(prediction)}

    checkpoint = Checkpoint(synthetic_cpu.checkpoint)
    model = TinyModel()
    with pytest.raises(TypeError, match="collect_timings must be a bool"):
        SwappedModel(checkpoint, model, device="cpu:0", collect_timings=1)
    runtime = SwappedModel(
        checkpoint, model, resident_blocks=1, checkpoint_to_host=False,
        device="cpu:0", collect_timings=True,
    )
    batch = np.asarray([0.3, -0.7, 1.0], dtype=np.float32)
    adapters = {
        "blocks.0.gain": np.asarray(0.125, dtype=np.float32),
        "blocks.1.gain": np.asarray(-0.25, dtype=np.float32),
    }
    cold_failure = SwappedModel(checkpoint, model, device="cpu:0", collect_timings=True)
    with pytest.raises(TypeError, match="loss_fn must be callable"):
        cold_failure.value_and_grad(batch, adapters, None)
    _step(cold_failure.timing_metrics()["steps"]["cold"], 1, failures=1)
    _step(cold_failure.timing_metrics()["steps"]["steady"], 0)

    results = [runtime.value_and_grad(batch, adapters, loss_fn) for _ in range(2)]
    _assert_results_close(results[0], results[1])
    expected_prediction = batch * np.float32(1.125) * np.float32(0.75)
    expected_sum_squares = float(np.sum(batch * batch))
    np.testing.assert_allclose(results[0][0], np.sum(expected_prediction**2), rtol=1e-6)
    np.testing.assert_allclose(results[0][1]["mean"], np.mean(expected_prediction), rtol=1e-6)
    np.testing.assert_allclose(results[0][2]["blocks.0.gain"], 2 * expected_sum_squares * 1.125 * 0.75**2, rtol=1e-6)
    np.testing.assert_allclose(results[0][2]["blocks.1.gain"], 2 * expected_sum_squares * 1.125**2 * 0.75, rtol=1e-6)

    before_clear = runtime.timing_metrics()
    events = before_clear["events"]
    assert set(events) == _EVENTS
    _event_labels(events, "resident_eviction_wait", {"block.0"})
    _event_labels(events, "input_device_put", _INPUTS - {"loss_inputs"})
    _event_labels(events, "input_device_wait", _INPUTS - {"loss_inputs"})
    for event in ("checkpoint_save_to_host", "checkpoint_restore_device_put", "checkpoint_restore_device_wait"):
        assert events[event] == {}
    # The resident survives the reverse pass and is reused by the next forward;
    # a stage still executes, but its weight read/put do not happen again.
    for event in ("weight_read", "weight_device_put", "weight_device_wait"):
        _duration(events[event]["block.0.forward"]["cold"], 1)
        _duration(events[event]["block.0.forward"]["steady"], 0)
    _duration(events["stage_dispatch"]["block.0.forward"]["steady"], 1)
    assert runtime.memory_metrics().resident_block_indices == (0,)

    runtime.clear_resident_blocks()
    assert before_clear["events"]["resident_clear_wait"] == {}  # detached snapshot
    after_clear = runtime.timing_metrics()
    _event_labels(after_clear["events"], "resident_clear_wait", {"block.0"}, cold=0, steady=0, outside=1)
    assert runtime.memory_metrics().resident_block_indices == ()

    runtime.reset_timing_metrics()
    _empty_enabled(runtime.timing_metrics())
    with pytest.raises(TypeError, match="loss_fn must be callable"):
        runtime.value_and_grad(batch, adapters, None)
    failed = runtime.timing_metrics()
    _step(failed["steps"]["cold"], 0)
    _step(failed["steps"]["steady"], 1, failures=1)
    assert all(not labels for labels in failed["events"].values()) and failed["stages"] == {}

    def new_loss_fn(prediction):
        return loss_fn(prediction)

    _assert_results_close(results[0], runtime.value_and_grad(batch, adapters, new_loss_fn))
    after_new_loss = runtime.timing_metrics()
    _step(after_new_loss["steps"]["steady"], 2, failures=1)
    assert set(after_new_loss["stages"]) == _STAGES
    for label, phases in after_new_loss["stages"].items():
        # Changing the callable replaces only the tail JIT wrapper.  Reset
        # itself did not turn previously observed block/prefix wrappers cold.
        _stage(phases["first"], int(label == "tail.forward_backward"))
        _stage(phases["later"], int(label != "tail.forward_backward"))

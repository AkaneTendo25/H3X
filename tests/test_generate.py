from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from h3x.io.adapter import MergedAdapterCheckpoint, export_adapters, load_adapters
from h3x.io.base import Checkpoint
from h3x.io.cache import CacheDataset
from h3x.model import FL2VAModel
from h3x.model.block import _gated_residual, _modulate, adaln_linear, frozen_linear, rms_norm
from h3x.model.geometry import pack_audio, patchify_video
from h3x.model.video_vae import VideoVAEDecoder
from h3x.generate import _deblock_video


def test_generate_cli_defaults_to_fifty_euler_updates(monkeypatch):
    from h3x.cli import main

    calls = []

    def record_generation(**options):
        calls.append((options["steps"], options["online_convrot_group_size"]))

    monkeypatch.setattr("h3x.generate.generate", record_generation)
    args = [
        "generate", "model.safetensors", "output.mp4", "--prompt", "A quiet workshop.",
        "--text-encoder", "text.safetensors", "--tokenizer", "tokenizer.json",
        "--video-vae", "video.safetensors", "--audio-vae", "audio.safetensors",
        "--width", "608", "--height", "352", "--frames", "22",
    ]
    assert main(args) == 0
    assert main([*args, "--steps", "24"]) == 0
    assert main([*args, "--online-convrot", "--online-convrot-group-size", "64"]) == 0
    assert calls == [(51, None), (24, None), (51, 64)]


def test_deblock_video_softens_small_patch_jumps_and_preserves_edges():
    video = np.full((1, 32, 32, 3), 0.25, dtype=np.float32)
    video[:, :, 16:] += 0.035
    video[:, 16:] += 0.40
    before = video.copy()

    filtered = _deblock_video(video)

    np.testing.assert_array_equal(video, before)
    np.testing.assert_array_equal(filtered[:, :, :15], video[:, :, :15])
    np.testing.assert_array_equal(filtered[:, :, 17:], video[:, :, 17:])
    jumps = np.abs(np.diff(filtered, axis=2))
    grid = jumps[:, :, 15].mean()
    off_grid = (jumps.sum() - jumps[:, :, 15].sum()) / (jumps.size - jumps[:, :, 15].size)
    assert off_grid - 1e-7 <= grid < 0.0035
    np.testing.assert_allclose(filtered[:, 16] - filtered[:, 15], 0.40, rtol=0, atol=1e-7)


def test_deblock_video_preserves_weak_boundaries_without_a_grid():
    line = np.cumsum(np.where(np.arange(32) == 16, 0.02, 0.03), dtype=np.float32)
    video = np.broadcast_to(line[None, None, :, None], (2, 32, 32, 3))
    np.testing.assert_array_equal(_deblock_video(video), video)


def test_deblock_video_uses_repeated_seams_and_preserves_a_single_aligned_contour():
    video = np.zeros((2, 64, 64, 3), dtype=np.float32)
    video[:, 32:] = 0.20
    np.testing.assert_array_equal(_deblock_video(video), video)

    video[:, 16:32] = 0.20
    video[:, 32:48] = 0
    filtered = _deblock_video(video)
    jumps = np.abs(np.diff(filtered, axis=1))
    assert jumps[:, 15::16].max() < 0.20
    assert np.abs(filtered - video).max() <= 6 / 255 + 1e-7
from h3x.runtime import SwappedModel
from h3x.sample import sample_euler


def test_joint_euler_uses_data_ward_velocity_and_separate_timesteps():
    video = jnp.zeros((1, 1, 1, 1, 1), dtype=jnp.float32)
    audio = jnp.zeros((1, 2, 1, 1), dtype=jnp.float32)
    calls = []

    def predict(batch):
        calls.append((float(batch["video_timestep"][0]), float(batch["audio_timestep"][0])))
        return jnp.ones_like(video), 2 * jnp.ones_like(audio)

    v, a = sample_euler(predict, {}, video, audio, sigma_points=3)
    np.testing.assert_allclose(calls, [(0, 0), (1 / 13, 1 / 4)], rtol=1e-6)
    np.testing.assert_array_equal(v, np.ones(video.shape))
    np.testing.assert_array_equal(a, np.full(audio.shape, 2))


def test_reference_euler_distinguishes_model_times_from_integration_grid():
    video = jnp.zeros((1, 1, 1, 1, 1), dtype=jnp.float32)
    audio = jnp.zeros((1, 2, 1, 1), dtype=jnp.float32)
    trace = []

    def predict(batch):
        trace.append(tuple(float(batch[key].reshape(-1)[0]) for key in (
            "video", "audio", "video_timestep", "audio_timestep",
        )))
        return jnp.ones_like(video), jnp.ones_like(audio)

    sample_euler(predict, {}, video, audio, sigma_points=51, reference_schedule=True)

    assert len(trace) == 50
    # CUDA multiplies the scaled sigma by a rounded reciprocal at step 2.
    np.testing.assert_array_equal(trace[1], (
        0.001697838306427002, 0.006756842136383057,
        0.0016977787017822266, 0.006756842136383057,
    ))
    # The model's sigma conversion changes rounding at this grid point.
    np.testing.assert_array_equal(trace[5], (
        0.009174346923828125, 0.03571432828903198,
        0.00917428731918335, 0.035714149475097656,
    ))


def test_streamed_sampling_loads_and_applies_exported_adapter(synthetic_cpu):
    checkpoint = Checkpoint(synthetic_cpu.checkpoint)
    model = FL2VAModel(checkpoint.metadata, checkpoint.shapes, checkpoint.groups)
    runtime = SwappedModel(checkpoint, model, device="cpu:0")
    batch = CacheDataset(synthetic_cpu.manifest).sample(0)
    path = "blocks.0.attn.qkv_proj"
    outputs, inputs = checkpoint.shapes[path + ".weight"]
    down = np.full((2, inputs), .2, dtype=np.float32)
    up = np.full((outputs, 2), .3, dtype=np.float32)
    file = synthetic_cpu.work_dir / "generate-lora.safetensors"
    export_adapters(file, {path: (down, up, np.float32(1))}, alpha=2)
    adapter = load_adapters(file, checkpoint, multiplier=.5)
    assert adapter[path][2].item() == .5

    def sample(params):
        return sample_euler(
            lambda inputs: runtime.predict(inputs, params),
            batch, batch["video"], batch["audio"], sigma_points=3,
        )

    base = sample({})
    adapted = sample(adapter)
    repeat = sample(adapter)
    for expected, actual, repeated in zip(base, adapted, repeat):
        assert np.isfinite(actual).all() and not np.array_equal(expected, actual)
        np.testing.assert_array_equal(actual, repeated)


def test_dense_lora_merge_reads_policy_without_mutating_source(tmp_path):
    name = "blocks.0.attn.out_proj"
    key = name + ".weight"
    original = np.ones((2, 4), dtype=np.float32)

    class Source:
        groups = {}

        def block(self, index):
            assert index == 0
            return {key: original}

    policy = tmp_path / "modes.json"
    policy.write_text(
        '{"diffusion_model.blocks.0.attn.out_proj.weight": [["reference.float16", "reference.float32", "cuda"]]}',
        encoding="utf-8",
    )
    adapter = {name: (np.ones((1, 4), np.float32), np.ones((2, 1), np.float32), np.float32(0.5))}
    checkpoint = MergedAdapterCheckpoint(Source(), adapter, policy, jax.devices("cpu")[0])
    np.testing.assert_array_equal(checkpoint.block(0)[key], 1.5)
    np.testing.assert_array_equal(original, 1)


def test_optional_adaln_bf16_projection_only_packs_equal_rows():
    dtype = jnp.bfloat16
    name = "adaln"
    weights = {name + ".weight": jnp.ones((3, 4), dtype), name + ".bias": jnp.ones(3, dtype)}

    def project(rows, weight, bias):
        assert rows.shape == (1, 1, 4)
        return jnp.full((*rows.shape[:-1], weight.shape[0]), 7, dtype) + bias

    run = jax.jit(lambda rows: adaln_linear(
        rows, weights, name, groups={}, adapters=None, activation_dtype=dtype,
        shared_bf16_projection=project,
    ))
    shared = jnp.ones((1, 2, 4), dtype)
    np.testing.assert_array_equal(run(shared), 8)
    np.testing.assert_array_equal(
        run(shared.at[:, 1].set(2))[0], [[5, 5, 5], [9, 9, 9]],
    )

    def project_native(rows, weight, bias):
        return jnp.full((*rows.shape[:-1], weight.shape[0]), rows.shape[1], dtype)

    native = jax.jit(lambda rows: adaln_linear(
        rows, weights, name, groups={}, adapters=None, activation_dtype=dtype,
        shared_bf16_projection=project_native, project_distinct_rows=True,
    ))
    np.testing.assert_array_equal(native(shared), 1)
    np.testing.assert_array_equal(native(shared.at[:, 1].set(2)), 2)


def test_optional_dense_bf16_projection_preserves_separate_lora():
    name = "test"
    dtype = jnp.bfloat16
    x = jnp.ones((1, 2, 4), dtype)
    weights = {name + ".weight": jnp.ones((3, 4), dtype)}
    adapters = {name: (jnp.ones((1, 4), dtype), jnp.ones((3, 1), dtype), jnp.float32(0.5))}

    def project(rows, weight):
        return jnp.full((*rows.shape[:-1], weight.shape[0]), 7, dtype)

    result = jax.jit(lambda rows: frozen_linear(
        rows, weights, name, groups={}, adapters=adapters, bf16_projection=project,
    ))(x)
    np.testing.assert_array_equal(result, 9)
    result = jax.jit(lambda rows: frozen_linear(
        rows, weights, name, groups={}, adapters=adapters,
        bf16_projection=project, adapter_projection=project,
    ))(x)
    np.testing.assert_array_equal(result, 10.5)


def test_streamed_prediction_uses_optional_reference_output_projection(synthetic_cpu):
    checkpoint = Checkpoint(synthetic_cpu.checkpoint)
    batch = CacheDataset(synthetic_cpu.manifest).sample(0)
    batch = dict(batch, video_timestep=jnp.zeros(1), audio_timestep=jnp.zeros(1))
    audio_width = checkpoint.shapes["final_layer.audio_out.weight"][0]

    def project(rows, weight, bias):
        assert rows.shape[-1] == weight.shape[-1]
        assert bias.shape == (weight.shape[0],)
        value = 2 if weight.shape[0] == audio_width else 3
        return jnp.full((*rows.shape[:-1], weight.shape[0]), value, dtype=jnp.float32)

    model = FL2VAModel(
        checkpoint.metadata, checkpoint.shapes, checkpoint.groups,
        reference_output_head=True, reference_head_projection=project,
    )
    runtime = SwappedModel(checkpoint, model, device="cpu:0")
    video, audio = runtime.predict(batch, {})
    assert video.shape == batch["video"].shape and audio.shape == batch["audio"].shape
    np.testing.assert_array_equal(video, 3)
    np.testing.assert_array_equal(audio, 2)


def test_reference_patch_projections_use_fp32_only_for_media(synthetic_cpu):
    checkpoint = Checkpoint(synthetic_cpu.checkpoint)
    metadata = {**checkpoint.metadata, "h3x.compute_dtype": "bfloat16"}
    ordinary = FL2VAModel(metadata, checkpoint.shapes, checkpoint.groups, model_dtype_residual=True)
    reference = FL2VAModel(
        metadata, checkpoint.shapes, checkpoint.groups, model_dtype_residual=True,
        reference_patch_projections=True,
    )
    weights = checkpoint.prefix()
    batch = CacheDataset(synthetic_cpu.manifest).sample(0)
    batch.update(video_timestep=jnp.zeros(1), audio_timestep=jnp.zeros(1))
    baseline = jax.jit(ordinary.prepare)(weights, batch)
    state = jax.jit(reference.prepare)(weights, batch)
    audio = frozen_linear(
        pack_audio(batch["audio"]), weights, "audio_patch_proj",
        groups=checkpoint.groups, compute_dtype=jnp.float32, has_bias=True,
    )
    video = frozen_linear(
        patchify_video(batch["video"], reference.config.patch_size), weights, "video_patch_proj",
        groups=checkpoint.groups, compute_dtype=jnp.float32, has_bias=True,
    )
    text = state.text_length
    assert state.hidden_states.dtype == jnp.bfloat16
    np.testing.assert_array_equal(state.hidden_states[:, :text], baseline.hidden_states[:, :text])
    np.testing.assert_array_equal(
        state.hidden_states[:, text:], jnp.concatenate((audio, video), axis=1).astype(jnp.bfloat16),
    )
    assert not np.array_equal(state.hidden_states[:, text:], baseline.hidden_states[:, text:])


def test_reference_fp32_time_uses_one_row_only_for_shared_times(synthetic_cpu):
    checkpoint = Checkpoint(synthetic_cpu.checkpoint)
    shapes = dict(checkpoint.shapes)
    _, time_width = shapes.pop("adaln_t_table")
    shapes.update({
        "time_embedder.proj_in.weight": (4, 4),
        "time_embedder.proj_in.bias": (4,),
        "time_embedder.proj_out.weight": (time_width, 4),
        "time_embedder.proj_out.bias": (time_width,),
    })

    class RowTracingModel(FL2VAModel):
        def _time_embedding(self, weights, times, dtype):
            rows = times.astype(dtype) + times.shape[1]
            return jnp.broadcast_to(rows[..., None], (*rows.shape, time_width))

    model = RowTracingModel(
        checkpoint.metadata, shapes, checkpoint.groups,
        fp32_time_embedding=True, reference_block_modulation=True,
    )
    weights = checkpoint.prefix()
    batch = CacheDataset(synthetic_cpu.manifest).sample(0)
    batch.update(video_timestep=jnp.array([0.25]), audio_timestep=jnp.array([0.25]))
    prepare = jax.jit(model.prepare)
    shared = prepare(weights, batch).timestep_embedding
    distinct = prepare(weights, dict(batch, audio_timestep=jnp.array([0.5]))).timestep_embedding
    np.testing.assert_array_equal(shared[0, :, 0], [1.25, 1.25])
    np.testing.assert_array_equal(distinct[0, :, 0], [2.25, 2.5])

    class PrecisionTracingModel(FL2VAModel):
        def _time_embedding(self, weights, times, dtype):
            return jnp.full((*times.shape, time_width), dtype == jnp.float32, dtype=dtype)

    weights = {**weights, **{name: jnp.zeros(shape) for name, shape in shapes.items()
                            if name.startswith("time_embedder.")}}
    dense_shapes = {name: shape for name, shape in shapes.items()
                    if not name.endswith((".weight_scale", ".scale_weight"))}
    metadata = {**checkpoint.metadata, "h3x.compute_dtype": "bfloat16"}
    auto = PrecisionTracingModel(metadata, dense_shapes, {}, fp32_time_embedding=None)
    off = PrecisionTracingModel(metadata, dense_shapes, {}, fp32_time_embedding=False)
    np.testing.assert_array_equal(jax.jit(auto.prepare)(weights, batch).timestep_embedding, 1)
    np.testing.assert_array_equal(jax.jit(off.prepare)(weights, batch).timestep_embedding, 0)


def test_reference_block_modulation_preserves_bf16_rounding_under_jit():
    dtype = jnp.bfloat16
    x = jnp.broadcast_to(jnp.array([1, 2, 3, 7], dtype=dtype), (1, 4, 4))
    weight = jnp.ones(4, dtype=dtype)
    shift = jnp.array([0.13, -0.31, 0.57, -0.24], dtype=dtype)
    scale = jnp.array([0.12, 0.34, -0.29, 0.48], dtype=dtype)
    mod = jnp.zeros((1, 2, 3, 6, 4), dtype=dtype)
    mod = mod.at[:, :, :, 0].set(shift).at[:, :, :, 1].set(scale)
    state = SimpleNamespace(text_length=1, audio_length=1, text_tags=jnp.zeros((1, 1)))

    normalized = rms_norm(x, weight, 1e-5).astype(dtype)
    multiplier = (scale.astype(jnp.float32) + 1).astype(dtype)
    product = (normalized.astype(jnp.float32) * multiplier.astype(jnp.float32)).astype(dtype)
    expected = (product.astype(jnp.float32) + shift.astype(jnp.float32)).astype(dtype)
    actual = jax.jit(
        lambda x, w, m: _modulate(x, w, m, 0, state, 1e-5, round_intermediates=True)
    )(x, weight, mod)

    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, expected)
    ordinary = _modulate(x, weight, mod, 0, state, 1e-5).astype(dtype)
    assert not np.array_equal(ordinary, expected)


def test_reference_gated_residual_rounds_inputs_before_fp32_accumulation():
    dtype = jnp.bfloat16
    x = jnp.full((1, 4, 1), -1.015625, dtype=dtype)
    gate = jnp.full((1, 2, 3, 6, 1), 1.0078125, dtype=dtype)
    state = SimpleNamespace(text_length=1, audio_length=1, text_tags=jnp.zeros((1, 1)))
    branch = jnp.full(x.shape, 1.008, dtype=jnp.float32)

    actual = jax.jit(
        lambda x, b, m: _gated_residual(x, b.astype(dtype), m, 2, state, reference=True)
    )(x, branch, gate)

    np.testing.assert_array_equal(actual, jnp.full(x.shape, 2**-14, dtype=dtype))


def test_reference_rotary_rounds_coefficients_without_changing_hidden_states(synthetic_cpu):
    checkpoint = Checkpoint(synthetic_cpu.checkpoint)
    metadata = {**checkpoint.metadata, "h3x.compute_dtype": "bfloat16"}
    ordinary = FL2VAModel(metadata, checkpoint.shapes, checkpoint.groups)
    reference = FL2VAModel(metadata, checkpoint.shapes, checkpoint.groups, reference_rotary=True)
    weights = checkpoint.prefix()
    batch = CacheDataset(synthetic_cpu.manifest).sample(0)
    batch.update(video_timestep=jnp.zeros(1), audio_timestep=jnp.zeros(1))

    baseline = jax.jit(ordinary.prepare)(weights, batch)
    state = jax.jit(reference.prepare)(weights, batch)

    for actual, expected in ((state.rotary_cos, baseline.rotary_cos), (state.rotary_sin, baseline.rotary_sin)):
        assert actual.dtype == jnp.bfloat16
        np.testing.assert_array_equal(actual, expected.astype(jnp.bfloat16))
    np.testing.assert_array_equal(state.hidden_states, baseline.hidden_states)


def test_exported_adapter_preserves_ordered_bf16_inference_scales(synthetic_cpu):
    checkpoint = Checkpoint(synthetic_cpu.checkpoint)
    module = "blocks.0.attn.qkv_proj"
    outputs, inputs = checkpoint.shapes[module + ".weight"]
    down = np.eye(2, inputs, dtype=np.float32)
    up = np.eye(outputs, 2, dtype=np.float32)
    file = synthetic_cpu.work_dir / "scaled-lora.safetensors"
    export_adapters(file, {module: (down, up, np.float32(1.5))}, alpha=3)
    multiplier = 1 + 2**-8
    adapters = load_adapters(file, checkpoint, multiplier=multiplier)
    np.testing.assert_array_equal(adapters[module][2], [multiplier, 1.5])
    weights = {module + ".weight": jnp.zeros((outputs, inputs), dtype=jnp.bfloat16)}
    x = jnp.asarray(down[:1], dtype=jnp.bfloat16)

    @jax.jit
    def run(params):
        return frozen_linear(x, weights, module, groups={}, adapters=params, compute_dtype=jnp.bfloat16)

    np.testing.assert_array_equal(run(adapters)[0, 0], 1.5)
    collapsed = {module: (down, up, jnp.float32(multiplier * 1.5))}
    np.testing.assert_array_equal(run(collapsed)[0, 0], 1.5078125)


def test_load_bf16_adapter_preserves_weight_dtype_and_values(synthetic_cpu):
    from safetensors.numpy import save_file

    checkpoint = Checkpoint(synthetic_cpu.checkpoint)
    module = "blocks.0.attn.qkv_proj"
    outputs, inputs = checkpoint.shapes[module + ".weight"]
    down = np.eye(2, inputs, dtype=jnp.bfloat16)
    up = np.eye(outputs, 2, dtype=jnp.bfloat16)
    name = "lora_unet_blocks_0_attn_qkv_proj"
    path = synthetic_cpu.work_dir / "bf16-lora.safetensors"
    save_file({f"{name}.lora_down.weight": down, f"{name}.lora_up.weight": up,
               f"{name}.alpha": np.asarray(2, dtype=np.float32)}, str(path))

    loaded_down, loaded_up, scale = load_adapters(path, checkpoint)[module]
    assert loaded_down.dtype == loaded_up.dtype == jnp.bfloat16
    np.testing.assert_array_equal(loaded_down, down)
    np.testing.assert_array_equal(loaded_up, up)
    np.testing.assert_array_equal(scale, 1.0)


def test_video_decoder_temporal_windows_preserve_requested_frame_count():
    class GeometryOnlyDecoder(VideoVAEDecoder):
        def __init__(self):
            self._device = None
            self._dtype = jnp.float32
            self._mean = jnp.zeros(24)
            self._std = jnp.ones(24)

        def _clip(self, x):
            return jnp.zeros((x.shape[0], 3, 4 * x.shape[2], 16, 16))

    decoder = GeometryOnlyDecoder()
    for tokens, frames in ((1, 1), (2, 5), (7, 22), (12, 39), (17, 56)):
        result = decoder.decode(jnp.zeros((1, 24, tokens, 1, 1)))
        assert result.shape == (1, 3, frames, 16, 16)

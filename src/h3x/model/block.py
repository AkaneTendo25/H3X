"""Functional H3 refiner and transformer block, using original reference paths.

No parameters are captured in a compiled closure: every call receives only its
resident prefix or one block's flat weight dictionary.  ConvRot, its surrogate
VJP, and the separate LoRA path are delegated to :mod:`h3x.ops.convrot`.
"""

from __future__ import annotations

from typing import Any, Mapping

import jax
import jax.numpy as jnp

from h3x.ops.attention import attention
from h3x.ops.convrot import linear, preserve_rounding


def _linear_scale_key(weights: Mapping[str, Any], name: str) -> str | None:
    keys = [key for key in (name + ".weight_scale", name + ".scale_weight") if key in weights]
    if len(keys) > 1:
        raise ValueError(f"{name!r} has both ConvRot scale names")
    return keys[0] if keys else None


def frozen_linear(
    x: Any,
    weights: Mapping[str, Any],
    name: str,
    *,
    groups: Mapping[str, int],
    adapters: Mapping[str, Any] | None = None,
    compute_dtype: Any | None = None,
    has_bias: bool = False,
    large_backward_tiles: bool = False,
    bf16_projection=None,
    adapter_projection=None,
):
    """Apply one frozen checkpoint linear and, if supplied, its LoRA.

    Dense weights/biases are cast to the activation compute dtype, emulating
    reference autocast. Quantized weights and scales remain in checkpoint storage
    precision. Constructing the small dict does not copy the base arrays.
    """
    weight_key = name + ".weight"
    if weight_key not in weights:
        raise KeyError(f"missing H3 linear weight {weight_key!r}")
    weight = jax.lax.stop_gradient(jnp.asarray(weights[weight_key]))
    x = jnp.asarray(x)
    if weight.ndim != 2 or x.ndim < 1 or x.shape[-1] != weight.shape[1]:
        raise ValueError(f"H3 {weight_key!r} shape {weight.shape} is incompatible with input {x.shape}")
    dtype = x.dtype if compute_dtype is None else jnp.dtype(compute_dtype)
    projection_input = x.astype(dtype)
    local = {}
    scale_key = _linear_scale_key(weights, name)
    bias_key = name + ".bias"
    if has_bias and bias_key not in weights:
        raise KeyError(f"missing H3 linear bias {bias_key!r}")
    if not has_bias and bias_key in weights:
        raise ValueError(f"unexpected bias for bias-free H3 linear {name!r}")
    if bias_key in weights and jnp.shape(weights[bias_key]) != (weight.shape[0],):
        raise ValueError(f"H3 {bias_key!r} must have shape {(weight.shape[0],)}")
    if name in groups:
        if weight.dtype != jnp.int8:
            raise TypeError(f"ConvRot {weight_key!r} must be int8, got {weight.dtype}")
        if scale_key is None:
            raise KeyError(f"missing ConvRot scale for {name!r}")
        scale = jax.lax.stop_gradient(jnp.asarray(weights[scale_key]))
        if scale.dtype != jnp.float32 or scale.size not in (1, weight.shape[0]):
            raise ValueError(
                f"ConvRot {scale_key!r} must be FP32 and scalar or contain {weight.shape[0]} values, "
                f"got {scale.dtype} {scale.shape}"
            )
        local[weight_key] = weight
        local[scale_key] = scale
        if bias_key in weights:
            # The reference wrapper casts bias before its FP32 INT8 epilogue.
            bias = jax.lax.stop_gradient(jnp.asarray(weights[bias_key]))
            rounded_bias = bias.astype(dtype)
            if dtype in (jnp.float16, jnp.bfloat16) and bias.dtype != dtype:
                rounded_bias = preserve_rounding(rounded_bias)
            local[bias_key] = rounded_bias
    else:
        if weight.dtype == jnp.int8:
            raise ValueError(f"{weight_key!r} is int8 but no static ConvRot group was provided")
        if scale_key is not None:
            raise ValueError(f"{scale_key!r} was supplied without a static ConvRot group")
        if not jnp.issubdtype(weight.dtype, jnp.floating):
            raise TypeError(f"H3 dense weight {weight_key!r} must be floating, got {weight.dtype}")
        local[weight_key] = weight.astype(dtype)
        if bias_key in weights:
            local[bias_key] = jax.lax.stop_gradient(jnp.asarray(weights[bias_key])).astype(dtype)
    if dtype == jnp.bfloat16 and adapters is not None and name in adapters:
        down, up, scale = adapters[name]
        # Cast the operands as autocast does. Gradients still reach the FP32
        # master matrices through these casts.
        adapters = {name: (jnp.asarray(down).astype(dtype), jnp.asarray(up).astype(dtype), scale)}
    return linear(
        projection_input, local, name, adapters=adapters, groups=groups,
        large_backward_tiles=large_backward_tiles,
        adapter_input=x if dtype == jnp.bfloat16 else None,
        bf16_projection=bf16_projection,
        adapter_projection=adapter_projection,
    )


def adaln_linear(
    time: Any,
    weights: Mapping[str, Any],
    name: str,
    *,
    groups: Mapping[str, int],
    adapters: Mapping[str, Any] | None,
    activation_dtype: Any,
    large_backward_tiles: bool = False,
    shared_bf16_projection=None,
    project_distinct_rows: bool = False,
):
    """AdaLN's explicit pre-cast followed by reference autocast/custom ConvRot.

    reference casts the table coefficients to the dense projection's storage
    dtype *before* its autocast linear. Thus released FP16 AdaLN first rounds
    FP32 coefficients to FP16 and then to BF16 under BF16 autocast. A ConvRot
    projection first casts to its FP32 scale dtype. Its custom CUDA wrapper
    then applies autocast to the activation and bias before quantizing.
    """
    if name in groups:
        scale_key = _linear_scale_key(weights, name)
        if scale_key is None:
            raise KeyError(f"missing ConvRot scale for {name!r}")
        input_dtype = jnp.asarray(weights[scale_key]).dtype
    else:
        input_dtype = jnp.asarray(weights[name + ".weight"]).dtype
    projection_input = time.astype(input_dtype)
    if (
        input_dtype in (jnp.float16, jnp.bfloat16)
        and input_dtype != activation_dtype
        and input_dtype != time.dtype
    ):
        # Do not let CUDA collapse the storage cast into the later autocast.
        projection_input = preserve_rounding(projection_input)
    def project_rows():
        if project_distinct_rows:
            weight = jax.lax.stop_gradient(jnp.asarray(weights[name + ".weight"], jnp.bfloat16))
            bias = jax.lax.stop_gradient(jnp.asarray(weights[name + ".bias"], jnp.bfloat16))
            return shared_bf16_projection(projection_input.astype(jnp.bfloat16), weight, bias)
        return frozen_linear(
            projection_input, weights, name, groups=groups, adapters=adapters,
            compute_dtype=activation_dtype, has_bias=True, large_backward_tiles=large_backward_tiles,
        )

    eligible = (shared_bf16_projection is not None and name not in groups
                and (adapters is None or name not in adapters) and activation_dtype == jnp.bfloat16)
    project_distinct_rows = project_distinct_rows and eligible
    if not eligible or projection_input.shape[:2] != (1, 2):
        return project_rows()

    def project_shared():
        weight = jax.lax.stop_gradient(jnp.asarray(weights[name + ".weight"], jnp.bfloat16))
        bias = jax.lax.stop_gradient(jnp.asarray(weights[name + ".bias"], jnp.bfloat16))
        result = shared_bf16_projection(projection_input[:, :1].astype(jnp.bfloat16), weight, bias)
        return jnp.broadcast_to(result, (1, 2, result.shape[-1]))

    return jax.lax.cond(
        jnp.all(projection_input[:, 0] == projection_input[:, 1]), project_shared, project_rows,
    )


def rms_norm(x: Any, weight: Any, eps: float):
    """RMSNorm under CUDA autocast returns FP32, including the weight product."""
    weight = jax.lax.stop_gradient(jnp.asarray(weight))
    if not jnp.issubdtype(weight.dtype, jnp.floating):
        raise TypeError(f"H3 RMSNorm weight must be floating, got {weight.dtype}")
    if weight.shape != (x.shape[-1],):
        raise ValueError(f"H3 RMSNorm weight shape {weight.shape} does not match input {x.shape}")
    xf = x.astype(jnp.float32)
    inverse = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return xf * inverse * weight.astype(jnp.float32)


def native_rms_norm(x: Any, weight: Any, eps: float):
    """Match the CUDA reduction used by the reference FP32 RMSNorm."""
    width = x.shape[-1]
    if width not in (128, 5376) or eps != 1e-5:
        return rms_norm(x, weight, eps)
    xf = x.astype(jnp.float32)
    rows = xf.reshape(-1, width)
    padded = jnp.pad(rows, ((0, 0), (0, (-width) % 512)))
    values = padded.reshape(rows.shape[0], -1, 128, 4).transpose(1, 3, 0, 2).reshape(-1, rows.shape[0], 128)

    def accumulate(total, value):
        wide = value.astype(jnp.float64)
        return (total.astype(jnp.float64) + wide * wide).astype(jnp.float32), None

    totals, _ = jax.lax.scan(accumulate, jnp.zeros(values.shape[1:], jnp.float32), values)
    totals = totals.reshape(rows.shape[0], 4, 32)
    for offset in (16, 8, 4, 2, 1):
        totals = totals[..., :offset] + totals[..., offset:]
    totals = totals[..., 0]
    totals = totals[..., :2] + totals[..., 2:]
    mean = ((totals[..., 0] + totals[..., 1]).astype(jnp.float64) / width).astype(jnp.float32)
    inverse = jax.lax.rsqrt(mean.reshape(*x.shape[:-1], 1) + jnp.float32(eps))
    return jax.lax.optimization_barrier(xf * inverse) * jax.lax.stop_gradient(weight.astype(jnp.float32))


def silu(x: Any):
    """SiLU evaluated in opmath precision and rounded to the input dtype."""
    xf = x.astype(jnp.float32) if x.dtype in (jnp.float16, jnp.bfloat16) else x
    return (xf * jax.nn.sigmoid(xf)).astype(x.dtype)


def _reference_partial_qk_norm(x: Any, weight: Any, eps: float):
    """Match the CUDA lane accumulation for partial RoPE on BF16 H3 heads."""
    xf = x.astype(jnp.float32)
    barrier = jax.lax.optimization_barrier
    # BF16 squares are exact in FP32 at the activation magnitudes used here.
    # Each lane adds four strided squares before the warp reduction.
    a, b, c, d = jnp.split(barrier(xf * xf), 4, axis=-1)
    total = barrier(barrier(a + b) + c) + d
    for offset in (16, 8, 4, 2, 1):
        total = total[..., :offset] + total[..., offset:]
    inverse = jax.lax.rsqrt(barrier(total / 128) + eps)
    return barrier(xf * inverse) * jax.lax.stop_gradient(weight.astype(jnp.float32))


def _reference_refiner_qk_norm(x: Any, weight: Any, eps: float):
    xf = x.astype(jnp.float32)
    barrier = jax.lax.optimization_barrier
    # The CUDA vectorized reducer reads four adjacent values per lane.
    # A 128-wide head fills one warp of the 128-thread block.
    squares = barrier(xf * xf).reshape(*x.shape[:-1], 32, 4)
    a, b, c, d = (squares[..., index] for index in range(4))
    total = barrier(barrier(a + b) + c) + d
    for offset in (16, 8, 4, 2, 1):
        total = total[..., :offset] + total[..., offset:]
    mean = barrier(total / 128)
    product = barrier(xf * jax.lax.rsqrt(mean + eps)) * jax.lax.stop_gradient(weight.astype(jnp.float32))
    return preserve_rounding(product.astype(x.dtype))


def _reference_wide_mean(total: Any):
    # 5376 = 21 * 256. Divide the FP32 significand as an integer so the
    # quotient rounds once, independent of the GPU reciprocal instruction.
    fraction, exponent = jnp.frexp(total)
    significand = (fraction * (1 << 24)).astype(jnp.int32)
    shift = jnp.where(significand < (21 << 19), 5, 4)
    quotient = ((significand << shift) + 10) // 21
    mean = jnp.ldexp(quotient.astype(jnp.float32), exponent - shift - 32)
    return jnp.where(jnp.isfinite(total), mean, total)


def _reference_wide_norm(x: Any, weight: Any, eps: float):
    xf = x.astype(jnp.float32)
    barrier = jax.lax.optimization_barrier
    # Group four consecutive BF16 squares per lane, then accumulate across
    # tiles in order. The final partial tile has only 64 participating lanes.
    blocks = jnp.pad(xf, [(0, 0)] * (x.ndim - 1) + [(0, 256)])
    blocks = blocks.reshape(-1, 11, 128, 4).transpose(1, 3, 0, 2)
    values = blocks.reshape(44, -1, 128)

    def add(sums, value):
        return sums + barrier(value * value), None

    totals, _ = jax.lax.scan(add, jnp.zeros(values.shape[1:], jnp.float32), values)
    totals = totals.reshape(-1, 4, 32)
    for offset in (16, 8, 4, 2, 1):
        totals = totals[..., :offset] + totals[..., offset:]
    totals = totals[..., 0]
    totals = totals[..., :2] + totals[..., 2:]
    total = totals[..., 0] + totals[..., 1]
    mean = barrier(_reference_wide_mean(total)).reshape(*x.shape[:-1], 1)
    inverse = jax.lax.rsqrt(mean + eps)
    return barrier(xf * inverse) * jax.lax.stop_gradient(weight.astype(jnp.float32))


def _rotate_half(x: Any, cos: Any, sin: Any, *, round_products: bool = False):
    width = cos.shape[-1]
    rotary, rest = x[..., :width], x[..., width:]
    first, second = jnp.split(rotary, 2, axis=-1)
    rotated = jnp.concatenate((-second, first), axis=-1)
    cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    real, imaginary = rotary * cos, rotated * sin
    if round_products:
        real, imaginary = preserve_rounding((real, imaginary))
    return jnp.concatenate((real + imaginary, rest), axis=-1)


def self_attention(
    x: Any,
    weights: Mapping[str, Any],
    name: str,
    *,
    heads: int,
    head_dim: int,
    qk_eps: float,
    groups: Mapping[str, int],
    adapters: Mapping[str, Any] | None,
    rotary: tuple[Any, Any] | None,
    key_mask: Any | None,
    compute_dtype: Any,
    cudnn_attention: bool = False,
    large_backward_tiles: bool = False,
    reference_rotary: bool = False,
    bf16_projection=None,
    qkv_bf16_projection=None,
    flash_attention=None,
    native_int8: bool = False,
):
    """Fused QKV, per-head Q/K RMSNorm, split-half RoPE and dense attention."""
    qkv = frozen_linear(
        x, weights, name + ".qkv_proj", groups=groups, adapters=adapters,
        compute_dtype=compute_dtype, large_backward_tiles=large_backward_tiles,
        bf16_projection=qkv_bf16_projection,
        adapter_projection=bf16_projection if native_int8 else None,
    )
    q, k, v = jnp.split(qkv, 3, axis=-1)
    shape = (x.shape[0], x.shape[1], heads, head_dim)
    q, k, v = q.reshape(shape), k.reshape(shape), v.reshape(shape)
    norm = rms_norm
    if native_int8:
        norm = native_rms_norm
    elif reference_rotary and rotary is not None and head_dim == 128 and rotary[0].shape[-1] < head_dim and q.dtype == jnp.bfloat16:
        norm = _reference_partial_qk_norm
    elif qkv_bf16_projection is not None and rotary is None and head_dim == 128 and q.dtype == jnp.bfloat16:
        norm = _reference_refiner_qk_norm
    q = norm(q, weights[name + ".q_norm.weight"], qk_eps)
    k = norm(k, weights[name + ".k_norm.weight"], qk_eps)
    if rotary is not None:
        if reference_rotary:
            q, k = preserve_rounding((q.astype(v.dtype), k.astype(v.dtype)))
            q, k = q.astype(jnp.float32), k.astype(jnp.float32)
            rotary = tuple(table.astype(jnp.float32) for table in rotary)
        q = _rotate_half(q, *rotary, round_products=native_int8)
        k = _rotate_half(k, *rotary, round_products=native_int8)
    # The reference casts *after* norm and RoPE to the V/projection dtype.
    q, k = q.astype(v.dtype), k.astype(v.dtype)
    mask = None if key_mask is None else key_mask.astype(jnp.bool_)
    if flash_attention is not None and mask is None and v.dtype == jnp.bfloat16 and head_dim == 128:
        attended = flash_attention(q, k, v)
    elif cudnn_attention and mask is None and v.dtype == jnp.bfloat16 and head_dim == 128:
        sequence_length = q.shape[1]
        if sequence_length % 2:
            # cuDNN's JAX backward needs even physical sequence lengths.
            # Pass the logical lengths so the extra key never enters softmax.
            padding = ((0, 0), (0, 1), (0, 0), (0, 0))
            lengths = jnp.full((q.shape[0],), sequence_length, dtype=jnp.int32)
            attended = jax.nn.dot_product_attention(
                *(jnp.pad(tensor, padding) for tensor in (q, k, v)),
                query_seq_lengths=lengths, key_value_seq_lengths=lengths, implementation="cudnn",
            )[:, :sequence_length]
        else:
            attended = jax.nn.dot_product_attention(q, k, v, implementation="cudnn")
    else:
        attended = attention(q, k, v, mask=mask)
    attended = attended.reshape(x.shape[0], x.shape[1], heads * head_dim)
    return frozen_linear(
        attended, weights, name + ".out_proj", groups=groups, adapters=adapters,
        compute_dtype=compute_dtype, large_backward_tiles=large_backward_tiles,
        bf16_projection=bf16_projection,
        adapter_projection=bf16_projection if native_int8 else None,
    )


def feed_forward(
    x: Any,
    weights: Mapping[str, Any],
    name: str,
    *,
    groups: Mapping[str, int],
    adapters: Mapping[str, Any] | None,
    compute_dtype: Any,
    large_backward_tiles: bool = False,
    bf16_projection=None,
    native_int8: bool = False,
):
    fused = frozen_linear(
        x, weights, name + ".fc1", groups=groups, adapters=adapters,
        compute_dtype=compute_dtype, large_backward_tiles=large_backward_tiles,
        bf16_projection=bf16_projection,
        adapter_projection=bf16_projection if native_int8 else None,
    )
    gate, value = jnp.split(fused, 2, axis=-1)
    return frozen_linear(
        silu(gate) * value, weights, name + ".fc2", groups=groups, adapters=adapters,
        compute_dtype=compute_dtype, large_backward_tiles=large_backward_tiles,
        bf16_projection=bf16_projection,
        adapter_projection=bf16_projection if native_int8 else None,
    )


def refine_text(
    x: Any, weights: Mapping[str, Any], config: Any, groups: Mapping[str, int], *,
    cudnn_attention: bool = False, bf16_projection=None, flash_attention=None, native_int8: bool = False,
):
    """Frozen token refiner. The pinned reference refiner has NO attention mask."""
    dtype = x.dtype
    def normalize(rows, weight, eps):
        if native_int8:
            return native_rms_norm(rows, weight, eps)
        if bf16_projection is not None and dtype == jnp.bfloat16:
            norm = _reference_wide_norm if rows.shape[-1] == 5376 else rms_norm
            return preserve_rounding(norm(rows, weight, eps).astype(dtype))
        return rms_norm(rows, weight, eps)

    for i in range(config.num_refiner_layers):
        prefix = f"token_refiner.blocks.{i}"
        h = normalize(x, weights[prefix + ".norm1.weight"], config.norm_eps)
        x = x + self_attention(
            h, weights, prefix + ".attn", heads=config.num_attention_heads, head_dim=config.attention_head_dim,
            qk_eps=config.qk_norm_eps, groups=groups, adapters=None, rotary=None, key_mask=None, compute_dtype=dtype,
            cudnn_attention=cudnn_attention,
            bf16_projection=bf16_projection, qkv_bf16_projection=bf16_projection,
            flash_attention=flash_attention, native_int8=native_int8,
        )
        h = normalize(x, weights[prefix + ".norm2.weight"], config.norm_eps)
        x = x + feed_forward(
            h, weights, prefix + ".mlp", groups=groups, adapters=None, compute_dtype=dtype,
            bf16_projection=bf16_projection,
        )
    return normalize(x, weights["token_refiner.final_norm.weight"], config.final_norm_eps)


def _text_select(table: Any, text_tags: Any):
    """Gather [B,3,H] modulation by text token tag, accumulating VJPs in FP32."""
    tags = text_tags.astype(jnp.int32)
    # Padded tag -1 clamps to VIDEO in reference. Invalid positive tags are made
    # conspicuous rather than silently choosing another modality inside jit.
    selected = table.astype(jnp.float32)[jnp.arange(table.shape[0])[:, None], jnp.clip(tags, 0, 2)]
    selected = selected.astype(table.dtype)
    return jnp.where((tags <= 2)[..., None], selected, jnp.asarray(jnp.nan, dtype=table.dtype))


def _repeat_select(table: Any, length: int):
    """Broadcast a rounded modulation row, like FP32-accumulating gather_adaln."""
    wide = table.astype(jnp.float32)[:, None, :]
    return jnp.broadcast_to(wide, (table.shape[0], length, table.shape[-1])).astype(table.dtype)


def _selected_rows(mod: Any, component: int, text_tags: Any, audio_rows: int, video_rows: int):
    # mod is [B,2 timesteps,3 modalities,6 components,H]. Text uses the video
    # timestep but its own tag; video is tag 0, audio is tag 2. The reference
    # flattens [time, modality] in precisely that order before gathering.
    text = _text_select(mod[:, 0, :, component, :], text_tags)
    audio = _repeat_select(mod[:, 1, 2, component, :], audio_rows)
    video = _repeat_select(mod[:, 0, 0, component, :], video_rows)
    return text, audio, video


def _modulate(
    x: Any, norm_weight: Any, mod: Any, component: int, state: Any, eps: float,
    *, round_intermediates: bool = False, native_int8: bool = False,
):
    text_len, audio_len = state.text_length, 2 * state.audio_length
    video_len = x.shape[1] - text_len - audio_len
    if native_int8:
        norm = native_rms_norm
    else:
        norm = _reference_wide_norm if round_intermediates and x.dtype == jnp.bfloat16 and x.shape[-1] == 5376 else rms_norm
    normalized = norm(x, norm_weight, eps)
    if round_intermediates:
        normalized = preserve_rounding(normalized.astype(x.dtype))
    shifts = _selected_rows(mod, component, state.text_tags, audio_len, video_len)
    scales = _selected_rows(mod, component + 1, state.text_tags, audio_len, video_len)
    sections = (normalized[:, :text_len], normalized[:, text_len:text_len + audio_len], normalized[:, text_len + audio_len:])
    if round_intermediates:
        rows = []
        for part, scale, shift in zip(sections, scales, shifts, strict=True):
            multiplier = preserve_rounding((1.0 + scale).astype(x.dtype))
            product = preserve_rounding((part * multiplier).astype(x.dtype))
            rows.append((product + shift).astype(x.dtype))
        return jnp.concatenate(rows, axis=1)
    return jnp.concatenate(tuple(part * (1.0 + scale) + shift for part, shift, scale in zip(sections, shifts, scales)), axis=1)


def _gated_residual(
    x: Any, branch: Any, mod: Any, component: int, state: Any, *, reference: bool = False,
):
    text_len, audio_len = state.text_length, 2 * state.audio_length
    video_len = x.shape[1] - text_len - audio_len
    gates = _selected_rows(mod, component, state.text_tags, audio_len, video_len)
    xs = (x[:, :text_len], x[:, text_len:text_len + audio_len], x[:, text_len + audio_len:])
    ys = (branch[:, :text_len], branch[:, text_len:text_len + audio_len], branch[:, text_len + audio_len:])
    if reference:
        # the reference addcmul_ uses FP32 intermediates for BF16 residuals.
        # Its inputs have already been written in the model dtype.
        xs, ys, gates = preserve_rounding((xs, ys, gates))
        accumulator = jnp.promote_types(x.dtype, jnp.float32)
        return jnp.concatenate(tuple(
            (a.astype(accumulator) + gate.astype(accumulator) * b.astype(accumulator)).astype(x.dtype)
            for a, b, gate in zip(xs, ys, gates, strict=True)
        ), axis=1)
    return jnp.concatenate(tuple(a + gate * b for a, b, gate in zip(xs, ys, gates)), axis=1)


def transformer_block(
    index: int, weights: Mapping[str, Any], adapters: Mapping[str, Any] | None, state: Any,
    config: Any, groups: Mapping[str, int], *, cudnn_attention: bool = False,
    large_backward_tiles: bool = False,
    reference_block_modulation: bool = False,
    reference_rotary: bool = False,
    bf16_projection=None,
    flash_attention=None,
    native_int8: bool = False,
):
    """Advance one immutable packed state by one main transformer block."""
    prefix = f"blocks.{index}"
    x = state.hidden_states
    dtype = state.projection_dtype
    time = state.timestep_embedding
    # Pruned checkpoints already store coefficients of silu(time_embedding).
    # Applying SiLU to them a second time is a significant, silent error.
    if not config.pruned:
        time = silu(time)
    modulation = adaln_linear(
        time, weights, prefix + ".adaln_proj.linear", groups=groups, adapters=adapters, activation_dtype=dtype,
        large_backward_tiles=large_backward_tiles,
        shared_bf16_projection=bf16_projection if reference_block_modulation or native_int8 else None,
        project_distinct_rows=native_int8,
    )
    modulation = modulation.reshape(x.shape[0], 2, 3, 6, config.hidden_size).astype(x.dtype)
    normed = _modulate(
        x, weights[prefix + ".norm1.weight"], modulation, 0, state, config.norm_eps,
        round_intermediates=reference_block_modulation, native_int8=native_int8,
    )
    branch = self_attention(
        normed, weights, prefix + ".attn", heads=config.num_attention_heads, head_dim=config.attention_head_dim,
        qk_eps=config.qk_norm_eps, groups=groups, adapters=adapters,
        rotary=(state.rotary_cos, state.rotary_sin), key_mask=state.key_mask, compute_dtype=dtype,
        cudnn_attention=cudnn_attention,
        large_backward_tiles=large_backward_tiles,
        reference_rotary=reference_rotary,
        bf16_projection=bf16_projection,
        flash_attention=flash_attention, native_int8=native_int8,
    )
    x = _gated_residual(x, branch, modulation, 2, state, reference=reference_block_modulation)
    normed = _modulate(
        x, weights[prefix + ".norm2.weight"], modulation, 3, state, config.norm_eps,
        round_intermediates=reference_block_modulation, native_int8=native_int8,
    )
    branch = feed_forward(
        normed, weights, prefix + ".mlp", groups=groups, adapters=adapters, compute_dtype=dtype,
        large_backward_tiles=large_backward_tiles,
        bf16_projection=bf16_projection, native_int8=native_int8,
    )
    x = _gated_residual(x, branch, modulation, 5, state, reference=reference_block_modulation)
    return state.replace(hidden_states=x)

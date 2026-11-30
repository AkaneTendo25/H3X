"""Pure JAX MiniMax H3 joint prompt-only video/audio transformer.

``FL2VAModel(metadata, shapes, groups=None)`` retains architecture metadata,
not parameter arrays. ``shapes`` uses root-level reference module paths.
``groups`` is a static ``{module_path: int}`` parsed by the checkpoint loader
from each ``module_path.weight_quant`` marker. The marker must say
``format=int8_tensorwise``, ``convrot=true``, and provide that group size.
Scales can use the on-disk ``.weight_scale`` or the checkpoint format's in-memory
``.scale_weight`` name (but not both for the same module) and contain either
one value per output or a single baked value. See ``FL2VAModel`` for the batch,
state, precision, and gradient contracts.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping

import jax
import jax.numpy as jnp

from h3x.ops.convrot import preserve_rounding

from .block import (
    _reference_wide_norm,
    _repeat_select,
    adaln_linear,
    frozen_linear,
    native_rms_norm,
    refine_text,
    rms_norm,
    silu,
    transformer_block,
)
from .geometry import PATCH_SIZE, pack_audio, patchify_video, prompt_positions, rotary_tables, unpack_audio, unpatchify_video


@dataclass(frozen=True)
class H3Config:
    """Static released architecture; widths/layer counts are read from shapes."""

    hidden_size: int
    num_attention_heads: int
    attention_head_dim: int
    num_layers: int
    num_refiner_layers: int
    ffn_dim: int
    in_channels: int
    audio_in_channels: int
    text_dim: int
    time_embed_dim: int
    adaln_t_table_size: int | None
    freq_dim: int | None
    time_embed_hidden_dim: int | None
    rope_freq_dim: int
    patch_size: tuple[int, int, int] = PATCH_SIZE
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5

    @property
    def pruned(self) -> bool:
        return self.adaln_t_table_size is not None


def _shape(shapes: Mapping[str, tuple[int, ...]], key: str, ndim: int | None = None) -> tuple[int, ...]:
    if key not in shapes:
        raise KeyError(
            f"missing H3 shape {key!r}; use unprefixed reference module paths, not Diffusers names"
        )
    shape = tuple(int(d) for d in shapes[key])
    if ndim is not None and len(shape) != ndim:
        raise ValueError(f"H3 {key} must have rank {ndim}, got {shape}")
    if any(d <= 0 for d in shape):
        raise ValueError(f"H3 {key} has a non-positive dimension: {shape}")
    return shape


def _indices(shapes: Mapping[str, tuple[int, ...]], prefix: str) -> tuple[int, ...]:
    pattern = re.compile(r"^" + re.escape(prefix) + r"\.(\d+)\.")
    found = sorted({int(m.group(1)) for key in shapes if (m := pattern.match(key))})
    if found != list(range(len(found))):
        raise ValueError(f"H3 {prefix} indices must be contiguous from zero, got {found}")
    return tuple(found)


def _power_of_four(value: int) -> bool:
    if value < 4:
        return False
    while value > 1 and value % 4 == 0:
        value //= 4
    return value == 1


def _infer_config(shapes: Mapping[str, tuple[int, ...]]) -> tuple[H3Config, set[str]]:
    hidden, text_dim = _shape(shapes, "condition_proj.weight", 2)
    video_hidden, video_width = _shape(shapes, "video_patch_proj.weight", 2)
    audio_hidden, audio_width = _shape(shapes, "audio_patch_proj.weight", 2)
    if video_hidden != hidden or audio_hidden != hidden or video_width % math.prod(PATCH_SIZE):
        raise ValueError("H3 input projection dimensions disagree with the released (1,2,2) patch topology")
    block_ids = _indices(shapes, "blocks")
    if not block_ids:
        raise ValueError("H3 requires at least one main transformer block")
    refiner_ids = _indices(shapes, "token_refiner.blocks")
    head_dim, = _shape(shapes, "blocks.0.attn.q_norm.weight", 1)
    qkv_width, qkv_in = _shape(shapes, "blocks.0.attn.qkv_proj.weight", 2)
    if qkv_in != hidden or qkv_width % (3 * head_dim):
        raise ValueError("H3 fused QKV shape is not compatible with the per-head Q norm")
    heads = qkv_width // (3 * head_dim)
    ffn_out, ffn_in = _shape(shapes, "blocks.0.mlp.fc1.weight", 2)
    if ffn_in != hidden or ffn_out % 2:
        raise ValueError("H3 SwiGLU fc1 must have shape [2*ffn_dim, hidden]")
    ffn_dim = ffn_out // 2
    rope_dim, = _shape(shapes, "rope.inv_freq", 1)
    if 6 * rope_dim > head_dim:
        raise ValueError("H3 three-axis rotary width exceeds its attention head width")

    if "adaln_t_table" in shapes:
        table_size, time_dim = _shape(shapes, "adaln_t_table", 2)
        if table_size < 2:
            raise ValueError("H3 compact AdaLN table must have at least two rows")
        if any(k.startswith("time_embedder.") for k in shapes):
            raise ValueError("H3 checkpoint must contain either adaln_t_table or time_embedder, not both")
        freq_dim = time_hidden = None
    else:
        time_hidden, freq_dim = _shape(shapes, "time_embedder.proj_in.weight", 2)
        time_dim, out_in = _shape(shapes, "time_embedder.proj_out.weight", 2)
        if out_in != time_hidden:
            raise ValueError("H3 time embedder projection dimensions disagree")
        table_size = None
    config = H3Config(
        hidden_size=hidden, num_attention_heads=heads, attention_head_dim=head_dim,
        num_layers=len(block_ids), num_refiner_layers=len(refiner_ids), ffn_dim=ffn_dim,
        in_channels=video_width // math.prod(PATCH_SIZE), audio_in_channels=audio_width,
        text_dim=text_dim, time_embed_dim=time_dim, adaln_t_table_size=table_size,
        freq_dim=freq_dim, time_embed_hidden_dim=time_hidden, rope_freq_dim=rope_dim,
    )

    expected: dict[str, tuple[int, ...]] = {}
    linears: set[str] = set()

    def add_linear(name: str, out_features: int, in_features: int, bias: bool):
        linears.add(name)
        expected[name + ".weight"] = (out_features, in_features)
        if bias:
            expected[name + ".bias"] = (out_features,)

    def add_norm(name: str, width: int):
        expected[name + ".weight"] = (width,)

    def add_attention(name: str):
        add_linear(name + ".qkv_proj", 3 * heads * head_dim, hidden, False)
        add_norm(name + ".q_norm", head_dim)
        add_norm(name + ".k_norm", head_dim)
        add_linear(name + ".out_proj", hidden, heads * head_dim, False)

    def add_mlp(name: str):
        add_linear(name + ".fc1", 2 * ffn_dim, hidden, False)
        add_linear(name + ".fc2", hidden, ffn_dim, False)

    add_linear("video_patch_proj", hidden, video_width, True)
    add_linear("audio_patch_proj", hidden, audio_width, True)
    add_linear("condition_proj", hidden, text_dim, True)
    if config.pruned:
        expected["adaln_t_table"] = (table_size, time_dim)
    else:
        add_linear("time_embedder.proj_in", time_hidden, freq_dim, True)
        add_linear("time_embedder.proj_out", time_dim, time_hidden, True)
    expected["rope.inv_freq"] = (rope_dim,)
    for i in refiner_ids:
        prefix = f"token_refiner.blocks.{i}"
        add_norm(prefix + ".norm1", hidden)
        add_attention(prefix + ".attn")
        add_norm(prefix + ".norm2", hidden)
        add_mlp(prefix + ".mlp")
    add_norm("token_refiner.final_norm", hidden)
    for i in block_ids:
        prefix = f"blocks.{i}"
        add_norm(prefix + ".norm1", hidden)
        add_attention(prefix + ".attn")
        add_norm(prefix + ".norm2", hidden)
        add_mlp(prefix + ".mlp")
        add_linear(prefix + ".adaln_proj.linear", 3 * 6 * hidden, time_dim, True)
    add_norm("final_layer.norm", hidden)
    add_linear("final_layer.adaln_proj.linear", 2 * hidden, time_dim, True)
    add_linear("final_layer.video_out", video_width, hidden, True)
    add_linear("final_layer.audio_out", audio_width, hidden, True)
    for key, wanted in expected.items():
        actual = _shape(shapes, key, len(wanted))
        if actual != wanted:
            raise ValueError(f"H3 {key} has shape {actual}, expected {wanted}")
    auxiliary_suffixes = (".weight_scale", ".scale_weight", ".weight_quant", ".int8_convrot_groupsize")
    unexpected = sorted(key for key in shapes if key not in expected and not key.endswith(auxiliary_suffixes))
    if unexpected:
        raise ValueError(
            "H3 checkpoint contains unexpected tensor names; supply the unprefixed, "
            f"unrenamed transformer topology only: {unexpected[:8]}"
        )
    return config, linears


def _validate_groups(shapes: Mapping[str, tuple[int, ...]], groups: Mapping[str, int], linears: set[str]):
    scale_keys: dict[str, str] = {}
    for key in shapes:
        for suffix in (".weight_scale", ".scale_weight"):
            if key.endswith(suffix):
                name = key[:-len(suffix)]
                if name in scale_keys:
                    raise ValueError(f"H3 {name!r} has both ConvRot scale names")
                scale_keys[name] = key
                break
    scales = set(scale_keys)
    if scales != set(groups):
        raise ValueError(
            "H3 ConvRot scale bases and static group bases must match exactly: "
            f"missing groups={sorted(scales - set(groups))[:5]}, missing scales={sorted(set(groups) - scales)[:5]}"
        )
    markers = {key[:-len(".weight_quant")] for key in shapes if key.endswith(".weight_quant")}
    if markers and markers != scales:
        raise ValueError("H3 .weight_quant marker bases do not match ConvRot scale bases")
    scalar_bases = {
        key[:-len(".int8_convrot_groupsize")] for key in shapes if key.endswith(".int8_convrot_groupsize")
    }
    if scalar_bases and scalar_bases != scales:
        raise ValueError("H3 .int8_convrot_groupsize bases do not match ConvRot scale bases")
    for name in markers:
        _shape(shapes, name + ".weight_quant", 1)
    for name in scalar_bases:
        if tuple(shapes[name + ".int8_convrot_groupsize"]) != ():
            raise ValueError(f"H3 {name}.int8_convrot_groupsize must be a scalar")
    for name, group in groups.items():
        if name not in linears:
            raise ValueError(f"H3 ConvRot group {name!r} does not name a model Linear")
        if isinstance(group, bool) or not isinstance(group, int) or not _power_of_four(group):
            raise ValueError(f"H3 ConvRot group for {name!r} must be a static power of four >= 4, got {group!r}")
        out_features, in_features = _shape(shapes, name + ".weight", 2)
        if in_features % group:
            raise ValueError(f"H3 ConvRot group {group} does not divide {name}'s input width {in_features}")
        scale_key = scale_keys[name]
        scale_shape = _shape(shapes, scale_key)
        if math.prod(scale_shape) not in (1, out_features):
            raise ValueError(
                f"H3 {scale_key} has shape {scale_shape}; expected a scalar or {out_features} scale values"
            )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FL2VAState:
    """Immutable block boundary and differentiable JAX pytree.

    Array leaves are ``hidden_states [B,S,H]``, ``timestep_embedding [B,2,R]``
    (video then audio), ``rotary_cos/sin [S,6*rope_freq_dim]``, ``text_tags
    [B,L]``, and ``key_mask [B,1,1,S]`` or None. The tags and mask are stored
    as floats and converted to integer/bool only when used, so a VJP of the
    *whole* state does not require float0 cotangents. Shapes, lengths and the
    latent output geometry and projection dtype are static pytree auxiliary data.
    Under BF16 autocast the residual stream is FP32 while projections use BF16.

    Except for hidden_states, these leaves are invariant across blocks, but
    timestep_embedding and (in general) rotary tables can affect every block.
    A manual blockwise reverse pass must carry/accumulate their cotangents, not
    just the hidden-state cotangent, if differentiating their producer. For the
    MVP they originate in frozen weights and fixed batch conditioning, so a
    trainer optimizing only block LoRAs may intentionally stop their gradients.
    """

    hidden_states: Any
    timestep_embedding: Any
    rotary_cos: Any
    rotary_sin: Any
    text_tags: Any
    key_mask: Any | None
    video_shape: tuple[int, int, int, int]
    audio_length: int
    text_length: int
    projection_dtype: Any = None

    def __post_init__(self):
        if self.projection_dtype is None:
            object.__setattr__(self, "projection_dtype", self.hidden_states.dtype)

    def tree_flatten(self):
        children = (self.hidden_states, self.timestep_embedding, self.rotary_cos, self.rotary_sin, self.text_tags, self.key_mask)
        return children, (self.video_shape, self.audio_length, self.text_length, self.projection_dtype)

    @classmethod
    def tree_unflatten(cls, auxiliary, children):
        return cls(*children, *auxiliary)

    def replace(self, **updates):
        return replace(self, **updates)


def _timesteps(value: Any, batch_size: int, name: str):
    value = jnp.asarray(value, dtype=jnp.float32)
    if value.ndim == 0:
        return jnp.broadcast_to(value, (batch_size,))
    if value.shape == (1,):
        return jnp.broadcast_to(value, (batch_size,))
    if value.shape == (batch_size,):
        return value
    if value.shape == (batch_size, 1):
        return value[:, 0]
    raise ValueError(f"H3 {name} must be a scalar or one value per batch item, got {value.shape}")


def _batch_text_array(value: Any, batch_size: int, length: int, name: str):
    value = jnp.asarray(value)
    if value.shape == (length,):
        return jnp.broadcast_to(value[None, :], (batch_size, length))
    if value.shape == (batch_size, length):
        return value
    raise ValueError(f"H3 {name} must have shape [{length}] or [{batch_size},{length}], got {value.shape}")


class FL2VAModel:
    """FL2VA checkpoint evaluated as the joint prompt-only T2VA model.

    Constructor:
      * ``metadata`` is a safetensors string metadata dict. Optional
        ``h3x.compute_dtype`` is ``bfloat16``, ``float16`` or ``float32``;
        default ``checkpoint`` uses ``condition_proj.weight``'s dtype. The
        released checkpoint uses BF16 here, reproducing BF16 reference autocast,
        including BF16 dense matmuls on the FP32 patch/output projections and
        FP16 compact AdaLN projections. No global JAX precision flag is changed.
      * ``shapes`` describes the complete root-level checkpoint, including
        ``.weight_scale`` or ``.scale_weight`` tensors. Shapes determine block
        count, widths, heads (Q norm and fused QKV), and compact table dimensions.
        The released video patch is fixed to (1,2,2); it cannot be inferred
        uniquely from a matrix.
      * ``groups`` is an optional static Python dict keyed by exact Linear module
        path, with values extracted from reference marker JSON. Its bases must equal
        the ConvRot scale bases. Do not pass device scalar group sizes to jit.

    ``prepare(prefix_weights, batch)`` accepts noisy ``video [B,C,T,H,W]``,
    noisy stereo ``audio [B,2,C,T]``, ``text [B,L,text_dim]``, and
    ``video_timestep`` / ``audio_timestep`` as scalars or [B]. These are H3
    timesteps 1-sigma, not sigmas. ``text_mask [B,L]`` (or [L]) is true for
    valid rows; None means all valid. Padding is right-sided, padded input rows
    are zeroed, and L, including padding, anchors media RoPE. Optional
    ``text_tags [B,L]`` (or [L]) supplies cached reference modality tags: VIDEO=0,
    TEXT=1, AUDIO=2, padding=-1. It defaults to TEXT, which is exact for a
    pure T2VA prompt. Input masks/tags must be validated by the host: active
    tags must be in 0..2 and masks must contain 0/1 with at least one valid
    text row per item. The refiner intentionally sees padded rows without a
    mask, as in the pinned reference model; only main attention hides padded keys.
    The source cache's logical ``mmh3_hidden_states`` and ``mmh3_token_tags``
    are [L,text_dim] and [L]; the loader must explicitly remove the cache dtype
    suffix/optional ``varlen_`` prefix, add the batch axis, and construct the
    mask. For the joint prompt-only path it must also validate task id T2VA=0.

    ``block(index, block_weights, adapters, state)`` accepts a static Python
    index and flat adapters keyed by exact reference module paths, values
    ``(down [rank,in], up [out,rank], scale)``. Only this block's weights are
    needed. The MVP's trainable paths are its ``attn.qkv_proj``,
    ``attn.out_proj``, ``mlp.fc1``, and ``mlp.fc2``; prefix and final modules
    are frozen. ``finish(final_weights, state)`` returns video/audio predictions
    in the same layouts as their inputs. Each group of weights is an explicit
    argument: do not capture the complete base in a JIT closure.

    The state is an immutable pytree documented by :class:`FL2VAState`.
    JIT/VJP can operate on the entire state; VJP through a sequence of blocks
    retains the dependencies of every invariant leaf. Base tensors are
    stop-gradient, while adapters and activations remain differentiable. A
    manual VJP scheduler must accumulate invariant-leaf cotangents or explicitly
    stop them only when their producers are not trainable. Dense attention is
    delegated to the bounded-memory attention op, with at most an O(B*S)
    key-validity mask here, never a materialized S-by-S mask.

    Not supported: observed/keyframe/reference rows, alternate layouts, custom
    attention topology, per-token timesteps, sparse attention, and other tasks.
    The loader/data pipeline must reject those modes before calling this model.
    """

    def __init__(
        self, metadata: dict[str, str], shapes: dict[str, tuple[int, ...]],
        groups: dict[str, int] | None = None, *, cudnn_attention: bool = False,
        convrot_large_backward_tiles: bool = False,
        fp32_time_embedding: bool | None = False,
        model_dtype_residual: bool = False,
        reference_output_head: bool = False,
        reference_head_projection: Callable | None = None,
        reference_bf16_projection: Callable | None = None,
        reference_time_silu: Callable | None = None,
        reference_flash_attention: Callable | None = None,
        reference_patch_projections: bool = False,
        reference_block_modulation: bool = False,
        reference_rotary: bool = False,
        native_int8: bool = False,
    ):
        self.metadata = dict(metadata)
        self.config, linears = _infer_config(shapes)
        self.groups = dict(groups or {})
        _validate_groups(shapes, self.groups, linears)
        precision = self.metadata.get("h3x.compute_dtype", "checkpoint")
        if precision not in ("checkpoint", "bfloat16", "float16", "float32"):
            raise ValueError(f"unsupported h3x.compute_dtype {precision!r}")
        self.compute_dtype = precision
        self.cudnn_attention = cudnn_attention
        self.convrot_large_backward_tiles = convrot_large_backward_tiles
        self.fp32_time_embedding = fp32_time_embedding
        self.model_dtype_residual = model_dtype_residual
        self.reference_output_head = reference_output_head
        if reference_head_projection is not None:
            if not reference_output_head or any(
                f"final_layer.{kind}_out" in self.groups for kind in ("video", "audio")
            ):
                raise ValueError("cuBLASLt output projections require reference mode and dense output weights")
        self.reference_head_projection = reference_head_projection
        self.reference_bf16_projection = reference_bf16_projection
        self.reference_time_silu = reference_time_silu
        self.reference_flash_attention = reference_flash_attention
        self.reference_patch_projections = reference_patch_projections
        self.reference_block_modulation = reference_block_modulation
        self.reference_rotary = reference_rotary
        if native_int8 and (self.config.pruned or not self.groups or reference_bf16_projection is None
                            or reference_flash_attention is None or not jax.config.x64_enabled):
            raise ValueError("native INT8 inference requires unpruned ConvRot, CUDA projections and attention, and JAX x64")
        self.native_int8 = native_int8
        self.num_blocks = self.config.num_layers

    def _dtype(self, weights: Mapping[str, Any]):
        if self.compute_dtype == "checkpoint":
            dtype = jnp.asarray(weights["condition_proj.weight"]).dtype
            if not jnp.issubdtype(dtype, jnp.floating):
                raise TypeError("condition_proj.weight must be floating for the default checkpoint compute dtype")
            return dtype
        return {"bfloat16": jnp.bfloat16, "float16": jnp.float16, "float32": jnp.float32}[self.compute_dtype]

    def _time_embedding(self, weights: Mapping[str, Any], times: Any, dtype: Any):
        if self.config.pruned:
            table = jnp.asarray(weights["adaln_t_table"])
            if not jnp.issubdtype(table.dtype, jnp.floating):
                raise TypeError(f"H3 adaln_t_table must be floating, got {table.dtype}")
            if table.shape != (self.config.adaln_t_table_size, self.config.time_embed_dim):
                raise ValueError(f"H3 adaln_t_table has an unexpected runtime shape {table.shape}")
            table = jax.lax.stop_gradient(table.astype(jnp.float32))
            position = jnp.clip(times.astype(jnp.float32), 0.0, 1.0) * (self.config.adaln_t_table_size - 1)
            lower = jnp.floor(position).astype(jnp.int32)
            upper = jnp.minimum(lower + 1, self.config.adaln_t_table_size - 1)
            fraction = (position - lower.astype(jnp.float32))[..., None]
            return table[lower] * (1.0 - fraction) + table[upper] * fraction
        half = self.config.freq_dim // 2
        if half < 1:
            raise ValueError("H3 unpruned timestep frequency width must be at least two")
        exponent = -math.log(10000.0) * jnp.arange(half, dtype=jnp.float32) / half
        angles = times.astype(jnp.float32)[..., None] * jnp.exp(exponent)
        embedding = jnp.concatenate((jnp.cos(angles), jnp.sin(angles)), axis=-1)
        if self.config.freq_dim % 2:
            embedding = jnp.pad(embedding, ((0, 0), (0, 0), (0, 1)))

        def project(x, name):
            if self.native_int8:
                return self.reference_bf16_projection(x.astype(dtype), weights[name + ".weight"].astype(dtype),
                                                 weights[name + ".bias"].astype(dtype))
            if dtype == jnp.float32 and self.reference_head_projection is not None and name not in self.groups:
                return self.reference_head_projection(x, weights[name + ".weight"], weights[name + ".bias"])
            if dtype == jnp.bfloat16:
                # Keep BF16 rounding at the layer boundaries. Expanding the rounded operands
                # to FP32 avoids the low-accuracy BF16 GEMM used for these narrow projections.
                weight_key, bias_key = name + ".weight", name + ".bias"
                rows, weight, bias = preserve_rounding((
                    x.reshape(-1, x.shape[-1]).astype(dtype),
                    jnp.asarray(weights[weight_key]).astype(dtype),
                    jnp.asarray(weights[bias_key]).astype(dtype),
                ))
                output = frozen_linear(
                    rows, {weight_key: weight, bias_key: bias}, name, groups=self.groups,
                    compute_dtype=jnp.float32, has_bias=True,
                ).astype(dtype)
                return preserve_rounding(output).reshape(*x.shape[:-1], weight.shape[0])
            return frozen_linear(x, weights, name, groups=self.groups, compute_dtype=dtype, has_bias=True)

        embedding = project(embedding, "time_embedder.proj_in")
        activate = self.reference_time_silu if dtype == jnp.float32 and self.reference_time_silu is not None else silu
        return project(activate(embedding), "time_embedder.proj_out")

    def prepare(self, weights: Mapping[str, Any], batch: Mapping[str, Any]) -> FL2VAState:
        unsupported = (
            "position_ids", "timestep_indices", "token_tags", "video_indices", "audio_indices", "text_indices",
            "attention_mask", "condition_video", "condition_audio", "condition_video_rows", "condition_audio_rows",
            "condition_video_timestep", "condition_audio_timestep", "keyframes", "keyframe_anchors", "references",
            "reference_sparse_layout", "observed", "observed_video_rows", "observed_audio_rows", "video_row_schedule",
        )
        present = [key for key in unsupported if key in batch and batch[key] is not None]
        if present:
            raise ValueError(f"H3 prompt-only model does not accept alternate/conditioned layout fields: {present}")
        for key in ("video", "audio", "video_timestep", "audio_timestep", "text", "text_mask"):
            if key not in batch:
                raise KeyError(f"H3 batch is missing {key!r}")
        video, audio, text = jnp.asarray(batch["video"]), jnp.asarray(batch["audio"]), jnp.asarray(batch["text"])
        if video.ndim != 5 or video.shape[1] != self.config.in_channels:
            raise ValueError(f"H3 video must have shape [B,{self.config.in_channels},T,H,W], got {video.shape}")
        if audio.ndim != 4 or audio.shape[1:3] != (2, self.config.audio_in_channels):
            raise ValueError(f"H3 audio must have shape [B,2,{self.config.audio_in_channels},T], got {audio.shape}")
        if text.ndim != 3 or text.shape[-1] != self.config.text_dim:
            raise ValueError(f"H3 text must have shape [B,L,{self.config.text_dim}], got {text.shape}")
        batch_size, text_length = text.shape[:2]
        if batch_size < 1 or text_length < 1 or video.shape[0] != batch_size or audio.shape[0] != batch_size:
            raise ValueError("H3 video, audio and nonempty text must share a positive batch dimension")
        video_shape = tuple(video.shape[1:])
        audio_length = audio.shape[-1]
        video_rows = patchify_video(video, self.config.patch_size)
        audio_rows = pack_audio(audio)
        dtype = self._dtype(weights)
        if self.native_int8 and dtype != jnp.bfloat16:
            raise ValueError("native INT8 inference requires BF16 model activations")

        tags_given = batch.get("text_tags") is not None
        if tags_given:
            raw_tags = _batch_text_array(batch["text_tags"], batch_size, text_length, "text_tags")
            if not jnp.issubdtype(raw_tags.dtype, jnp.integer):
                raise TypeError("H3 text_tags must have an integer dtype")
        else:
            raw_tags = jnp.ones((batch_size, text_length), dtype=jnp.int32)
        mask_given = batch["text_mask"] is not None
        if mask_given:
            valid = _batch_text_array(batch["text_mask"], batch_size, text_length, "text_mask").astype(jnp.bool_)
        else:
            valid = jnp.ones((batch_size, text_length), dtype=jnp.bool_)
        valid = valid & (raw_tags >= 0)
        tags = jnp.where(valid, raw_tags, -1).astype(jnp.float32)
        # Integration pads the raw cached embeddings with zero rows before the
        # unmasked token refiner, so ignore any garbage in supplied pad slots.
        text = jnp.where(valid[..., None], text, jnp.zeros((), dtype=text.dtype))
        text = frozen_linear(
            text, weights, "condition_proj", groups=self.groups, compute_dtype=dtype, has_bias=True,
            bf16_projection=self.reference_bf16_projection,
        )
        text = refine_text(
            text, weights, self.config, self.groups, cudnn_attention=self.cudnn_attention,
            bf16_projection=self.reference_bf16_projection,
            flash_attention=self.reference_flash_attention,
            native_int8=self.native_int8,
        )
        patch_dtype = jnp.float32 if self.reference_patch_projections else dtype
        video_rows = frozen_linear(
            video_rows, weights, "video_patch_proj", groups=self.groups, compute_dtype=patch_dtype, has_bias=True,
        )
        audio_rows = frozen_linear(
            audio_rows, weights, "audio_patch_proj", groups=self.groups, compute_dtype=patch_dtype, has_bias=True,
        )
        hidden = jnp.concatenate((text, audio_rows.astype(text.dtype), video_rows.astype(text.dtype)), axis=1)

        positions = prompt_positions(text_length, video_shape, audio_length, self.config.patch_size)
        inv_freq = jax.lax.stop_gradient(jnp.asarray(weights["rope.inv_freq"]))
        if not jnp.issubdtype(inv_freq.dtype, jnp.floating):
            raise TypeError(f"H3 rope.inv_freq must be floating, got {inv_freq.dtype}")
        if inv_freq.shape != (self.config.rope_freq_dim,):
            raise ValueError(f"H3 rope.inv_freq has an unexpected runtime shape {inv_freq.shape}")
        cos, sin = rotary_tables(positions, inv_freq, hidden.dtype)
        if self.reference_rotary:
            cos, sin = preserve_rounding((cos.astype(dtype), sin.astype(dtype)))
        times = jnp.stack(
            (_timesteps(batch["video_timestep"], batch_size, "video_timestep"),
             _timesteps(batch["audio_timestep"], batch_size, "audio_timestep")), axis=1,
        )
        fp32_time_embedding = self.fp32_time_embedding
        if fp32_time_embedding is None and not self.config.pruned and not self.native_int8:
            # Dense mixed-precision checkpoints store both timestep projections in FP32.
            fp32_time_embedding = not self.groups and all(
                jnp.asarray(weights[f"time_embedder.{projection}.{parameter}"]).dtype == jnp.float32
                for projection in ("proj_in", "proj_out") for parameter in ("weight", "bias")
            )
        if self.native_int8 and times.shape == (1, 2):
            def shared_time():
                row = self._time_embedding(weights, times[:, :1], dtype)
                return jnp.broadcast_to(row, (1, 2, row.shape[-1]))

            time_embedding = jax.lax.cond(
                times[0, 0] == times[0, 1], shared_time,
                lambda: self._time_embedding(weights, times, dtype),
            )
        elif fp32_time_embedding and not self.config.pruned:
            if self.reference_block_modulation and times.shape == (1, 2):
                # reference embeds each distinct timestep once. A repeated
                # row can select a different projection kernel on CUDA.
                def shared_time():
                    row = self._time_embedding(weights, times[:, :1], jnp.float32)
                    return jnp.broadcast_to(row, (1, 2, row.shape[-1]))

                time_embedding = jax.lax.cond(
                    times[0, 0] == times[0, 1],
                    shared_time,
                    lambda: self._time_embedding(weights, times, jnp.float32),
                )
            else:
                time_embedding = self._time_embedding(weights, times, jnp.float32)
            time_embedding = time_embedding.astype(dtype)
        else:
            time_embedding = self._time_embedding(weights, times, dtype)
        key_mask = None
        # The training loader sets this marker only after checking both host
        # masks and tags. Its presence is static across each compiled call.
        use_unmasked = (
            self.cudnn_attention and dtype == jnp.bfloat16
            and self.config.attention_head_dim == 128 and "_all_text_valid" in batch
        )
        if (mask_given or tags_given) and not use_unmasked:
            media_valid = jnp.ones((batch_size, audio_rows.shape[1] + video_rows.shape[1]), dtype=jnp.bool_)
            key_mask = jnp.concatenate((valid, media_valid), axis=1)[:, None, None, :].astype(jnp.float32)
        if self.model_dtype_residual:
            hidden = hidden.astype(dtype)
        return FL2VAState(
            hidden, time_embedding, cos, sin, tags, key_mask, video_shape, audio_length, text_length, jnp.dtype(dtype),
        )

    def block(self, index: int, weights: Mapping[str, Any], adapters: Mapping[str, Any] | None, state: FL2VAState) -> FL2VAState:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("H3 block index must be a static Python int (close over it when using jit)")
        if index < 0 or index >= self.config.num_layers:
            raise IndexError(f"H3 block index {index} is outside [0,{self.config.num_layers})")
        return transformer_block(
            index, weights, adapters, state, self.config, self.groups, cudnn_attention=self.cudnn_attention,
            large_backward_tiles=self.convrot_large_backward_tiles,
            reference_block_modulation=self.reference_block_modulation,
            reference_rotary=self.reference_rotary,
            bf16_projection=self.reference_bf16_projection,
            flash_attention=self.reference_flash_attention,
            native_int8=self.native_int8,
        )

    def finish(self, weights: Mapping[str, Any], state: FL2VAState):
        x = state.hidden_states
        dtype = state.projection_dtype
        time = state.timestep_embedding if self.config.pruned else silu(state.timestep_embedding)
        modulation = adaln_linear(
            time, weights, "final_layer.adaln_proj.linear", groups=self.groups, adapters=None, activation_dtype=dtype,
            large_backward_tiles=self.convrot_large_backward_tiles,
            shared_bf16_projection=self.reference_bf16_projection if self.reference_output_head or self.native_int8 else None,
            project_distinct_rows=self.native_int8,
        )
        modulation_dtype = dtype if self.reference_output_head else x.dtype
        modulation = modulation.reshape(x.shape[0], 2, 2, self.config.hidden_size).astype(modulation_dtype)
        text_len, audio_len = state.text_length, 2 * state.audio_length
        audio = x[:, text_len:text_len + audio_len]
        video = x[:, text_len + audio_len:]
        norm_weight = weights["final_layer.norm.weight"]
        norm = native_rms_norm if self.native_int8 else rms_norm
        if self.reference_output_head and x.dtype == jnp.bfloat16 and x.shape[-1] == 5376:
            norm = _reference_wide_norm
        audio = norm(audio, norm_weight, self.config.final_norm_eps)
        video = norm(video, norm_weight, self.config.final_norm_eps)
        if self.reference_output_head:
            audio, video = preserve_rounding((audio.astype(dtype), video.astype(dtype)))
        # final_layer has one shift/scale per time, not per modality.
        audio = audio * (1.0 + _repeat_select(modulation[:, 1, 1], audio.shape[1]))
        video = video * (1.0 + _repeat_select(modulation[:, 0, 1], video.shape[1]))
        if self.reference_output_head:
            audio, video = preserve_rounding((audio, video))
        audio = audio + _repeat_select(modulation[:, 1, 0], audio.shape[1])
        video = video + _repeat_select(modulation[:, 0, 0], video.shape[1])
        head_dtype = jnp.float32 if self.reference_output_head else dtype
        def output_project(rows, name):
            if self.reference_head_projection is not None:
                return self.reference_head_projection(rows, weights[name + ".weight"], weights[name + ".bias"])
            return frozen_linear(
                rows, weights, name, groups=self.groups, compute_dtype=head_dtype, has_bias=True,
                large_backward_tiles=self.convrot_large_backward_tiles,
                bf16_projection=self.reference_bf16_projection if self.native_int8 else None,
            )

        video = output_project(video, "final_layer.video_out")
        audio = output_project(audio, "final_layer.audio_out")
        return (
            unpatchify_video(video, state.video_shape, self.config.patch_size),
            unpack_audio(audio, state.audio_length),
        )

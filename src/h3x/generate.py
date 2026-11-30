"""Prompt-only MiniMax H3 generation and stereo MP4 output."""

from contextlib import nullcontext
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path
from uuid import uuid4

import jax
import jax.numpy as jnp
import numpy as np

from .data.media import AUDIO_SAMPLE_RATE, VIDEO_FPS
from .io.adapter import MergedAdapterCheckpoint, load_adapters
from .io.base import Checkpoint
from .model import FL2VAModel
from .model.audio_vae import AudioVAEDecoder
from .model.qwen_text import QwenTextEncoder
from .model.video_vae import VideoVAEDecoder
from .runtime import SwappedModel
from .sample import sample_euler
from .train.trainer import _resolve_device


def _deblock_video(video: np.ndarray) -> np.ndarray:
    """Soften small RGB discontinuities at the video VAE's 16-pixel patch boundaries."""
    video = video.copy()
    for axis in (1, 2):
        pixels = np.moveaxis(video, axis, -2)
        left_outer = pixels[..., 14:-3:16, :]
        left = pixels[..., 15:-2:16, :]
        right = pixels[..., 16:-1:16, :]
        right_outer = pixels[..., 17::16, :]
        slope_left = left - left_outer
        slope_right = right_outer - right
        jump = right - left
        boundary_sum = np.abs(jump).sum(dtype=np.float64)
        total_sum = sum(np.abs(np.diff(frame, axis=-2)).sum(dtype=np.float64) for frame in pixels)
        off_grid_count = pixels[..., 1:, :].size - jump.size
        background = max(0, total_sum - boundary_sum) / off_grid_count
        excess_sum = boundary_sum - background * jump.size
        if excess_sum <= 0:
            continue
        smooth = (
            (np.max(np.abs(jump), axis=-1, keepdims=True) < 32 / 255)
            & (np.max(np.maximum(np.abs(slope_left), np.abs(slope_right)), axis=-1, keepdims=True) < 12 / 255)
        )
        # Remove only the excess over the surrounding slope, with a cap per pixel.
        direction = np.sign(jump)
        signed_excess = jump - (slope_left + slope_right) / 2
        excess = direction * signed_excess
        estimate = excess * smooth
        # A single aligned contour is insufficient evidence to relax the edge limit.
        seam_means = np.abs(jump).mean(axis=(0, 1, 3))
        if np.count_nonzero(seam_means > background) >= 2:
            for frame_excess, frame_jump, sign, frame_estimate in zip(signed_excess, jump, direction, estimate):
                along_seam = np.pad(frame_excess, ((3, 3), (0, 0), (0, 0)), mode="edge")
                window = np.lib.stride_tricks.sliding_window_view(along_seam, 7, axis=0)
                coherent = np.maximum(0, sign * np.median(window, axis=-1))
                coherent *= np.max(np.abs(frame_jump), axis=-1, keepdims=True) < 64 / 255
                np.maximum(frame_estimate, np.minimum(sign * frame_excess, coherent), out=frame_estimate)
        correction = direction * np.clip(estimate / 2, 0, np.minimum(np.abs(jump) / 2, 6 / 255))
        # Corrections can raise the two adjacent off-grid gradients by at most
        # the same total by which they lower the grid gradients.
        reduction = 2 * np.abs(correction).sum(dtype=np.float64)
        if reduction > 0:
            correction *= min(1, excess_sum / (reduction * (1 + jump.size / off_grid_count)))
        left += correction
        right -= correction
    return video


def _write_mp4(path, video, audio):
    import av

    if path.exists():
        raise FileExistsError(f"output already exists: {path}")
    temporary = path.with_name(f".{path.stem}.{uuid4().hex}.mp4")
    try:
        with av.open(str(temporary), mode="w", format="mp4") as container:
            picture = container.add_stream("libx264", rate=VIDEO_FPS)
            picture.width, picture.height = video.shape[2], video.shape[1]
            picture.pix_fmt = "yuv420p"
            sound = container.add_stream("aac", rate=AUDIO_SAMPLE_RATE)
            sound.layout = "stereo"
            for i, pixels in enumerate(video):
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                frame.pts, frame.time_base = i, Fraction(1, VIDEO_FPS)
                container.mux(picture.encode(frame))
            container.mux(picture.encode())
            for offset in range(0, audio.shape[1], 1024):
                samples = np.ascontiguousarray(audio[:, offset:offset + 1024])
                frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="stereo")
                frame.sample_rate = AUDIO_SAMPLE_RATE
                frame.pts, frame.time_base = offset, Fraction(1, AUDIO_SAMPLE_RATE)
                container.mux(sound.encode(frame))
            container.mux(sound.encode())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def generate(
    checkpoint: Path,
    prompt: str,
    output: Path,
    *,
    text_encoder: Path,
    tokenizer: Path,
    video_vae: Path,
    audio_vae: Path,
    width: int,
    height: int,
    frames: int,
    steps: int,
    seed: int,
    device: str,
    online_convrot: bool = False,
    online_convrot_group_size: int | None = None,
    adapter: Path | None = None,
    multiplier: float = 1.0,
    resident_blocks: int = 0,
    fp32_time_embedding: bool | None = None,
    model_dtype_residual: bool = False,
    reference_output_head: bool = False,
    reference_head_library: Path | None = None,
    reference_attention_library: Path | None = None,
    reference_lora_merge_map: Path | None = None,
    reference_patch_projections: bool = False,
    reference_block_modulation: bool = False,
    reference_rotary: bool = False,
    reference_schedule: bool = False,
    raw_video_vae: bool = False,
    native_int8: bool = False,
) -> None:
    if not prompt.strip():
        raise ValueError("prompt must contain text")
    if min(width, height) <= 0 or width % 32 or height % 32:
        raise ValueError("width and height must be positive multiples of 32")
    if frames < 5 or (frames - 5) % 17:
        raise ValueError("frames must be 17n+5")
    if steps < 2 or not 0 <= seed < 2**32:
        raise ValueError("steps must be at least 2 sigma points and seed must be an unsigned 32-bit integer")
    if output.suffix.lower() != ".mp4" or output.exists() or not output.parent.is_dir():
        raise ValueError("output must be a new .mp4 file in an existing directory")
    if adapter is None and multiplier != 1.0:
        raise ValueError("multiplier requires an adapter")
    if online_convrot_group_size is not None and not online_convrot:
        raise ValueError("--online-convrot-group-size requires --online-convrot")
    if reference_lora_merge_map is not None and (adapter is None or online_convrot):
        raise ValueError("a reference LoRA merge map requires an adapter and a dense checkpoint")
    if native_int8:
        if not online_convrot or reference_head_library is None or reference_attention_library is None:
            raise ValueError("--native-int8 requires online ConvRot, a BF16 projection library and a split-KV attention library")
        if any((fp32_time_embedding, model_dtype_residual, reference_output_head, reference_patch_projections,
                reference_block_modulation, reference_rotary, reference_schedule)):
            raise ValueError("--native-int8 uses its own reference arithmetic and Euler schedule")
        if not hasattr(jax, "enable_x64"):
            raise RuntimeError("--native-int8 requires JAX with the enable_x64 context manager")
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("generation requires the h3x media extra") from exc
    if find_spec("tokenizers") is None:
        raise RuntimeError("generation requires the h3x media extra")
    for codec in ("libx264", "aac"):
        av.codec.Codec(codec, "w")
    selected = _resolve_device(device)
    projection = None
    bf16_projection = None
    time_silu = None
    flash_attention = None
    if reference_attention_library is not None:
        if selected.platform != "gpu" or "cuda" not in selected.client.platform_version.lower():
            raise ValueError("the FlashAttention library requires a CUDA device")
        from .ops import flash

        flash.register(reference_attention_library)
        flash_attention = flash.attention
    if reference_head_library is not None:
        if (not (reference_output_head or native_int8) or selected.platform != "gpu"
                or "cuda" not in selected.client.platform_version.lower()):
            raise ValueError("the cuBLASLt projection library requires --reference-output-head or --native-int8 on CUDA")
        from .ops import cublaslt

        if cublaslt.register_projection(reference_head_library):
            bf16_projection = cublaslt.project_bf16
        elif native_int8:
            raise ValueError("--native-int8 requires a library exporting H3XProjectBF16")
        projection = None if native_int8 else cublaslt.project
        if cublaslt.has_time_silu():
            time_silu = cublaslt.time_silu
    text, tags = QwenTextEncoder(text_encoder, tokenizer, selected).encode(prompt)
    condition = {
        "text": text[None],
        "text_tags": tags[None],
        "text_mask": np.ones((1, text.shape[0]), dtype=np.bool_),
        "_all_text_valid": np.bool_(True),
    }
    with jax.default_device(selected), (jax.enable_x64(True) if native_int8 else nullcontext()):
        vk, ak = jax.random.split(jax.random.key(seed))
        video_shape = (1, 24, 2 + (frames - 5) // 17 * 5, height // 16, width // 16)
        audio_shape = (1, 2, 32, (10 * frames + 3) // 6)
        video_noise = jax.random.normal(vk, video_shape, dtype=jnp.float32)
        audio_noise = jax.random.normal(ak, audio_shape, dtype=jnp.float32)

        base = Checkpoint(
            checkpoint,
            online_convrot=online_convrot,
            group_size=256 if online_convrot_group_size is None else online_convrot_group_size,
            quantization_device=selected,
        )
        adapters = {} if adapter is None else load_adapters(adapter, base, multiplier=multiplier)
        if reference_lora_merge_map is not None:
            if selected.platform != "gpu" or "cuda" not in selected.client.platform_version.lower():
                raise ValueError("a reference LoRA merge map requires a CUDA device")
            base = MergedAdapterCheckpoint(base, adapters, reference_lora_merge_map, selected)
            adapters = {}
        use_cuda = selected.platform == "gpu"
        model = FL2VAModel(
            base.metadata, base.shapes, base.groups,
            cudnn_attention=use_cuda, fp32_time_embedding=fp32_time_embedding,
            model_dtype_residual=model_dtype_residual,
            reference_output_head=reference_output_head,
            reference_head_projection=projection,
            reference_bf16_projection=bf16_projection,
            reference_time_silu=time_silu,
            reference_flash_attention=flash_attention,
            reference_patch_projections=reference_patch_projections,
            reference_block_modulation=reference_block_modulation,
            reference_rotary=reference_rotary,
            native_int8=native_int8,
        )
        runtime = SwappedModel(
            base, model, resident_blocks=resident_blocks, device=selected, prefetch_weights=use_cuda,
        )
        video_latents, audio_latents = sample_euler(
            lambda batch: runtime.predict(batch, adapters), condition, video_noise, audio_noise,
            sigma_points=steps, reference_schedule=reference_schedule,
        )
        del runtime, base, adapters
    with jax.default_device(selected):
        video = VideoVAEDecoder(video_vae, selected).decode(video_latents)
        video = np.asarray(jax.device_get(video[0])).transpose(1, 2, 3, 0)
        audio = np.asarray(jax.device_get(AudioVAEDecoder(audio_vae, selected).decode(audio_latents)[0]))
    if video.shape != (frames, height, width, 3) or not np.isfinite(video).all() or not np.isfinite(audio).all():
        raise FloatingPointError("decoder returned invalid video or audio")
    if not raw_video_vae:
        video = _deblock_video(video)
    audio_samples = round(frames * AUDIO_SAMPLE_RATE / VIDEO_FPS)
    if audio.shape[1] < audio_samples:
        audio = np.pad(audio, ((0, 0), (0, audio_samples - audio.shape[1])))
    _write_mp4(output, np.rint(255 * video).astype(np.uint8), audio[:, :audio_samples])

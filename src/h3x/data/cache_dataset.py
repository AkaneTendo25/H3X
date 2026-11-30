"""Build a T2VA cache manifest from media and captions using local H3 encoders."""

from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import tomllib

import jax
import numpy as np
from safetensors import SafetensorError, safe_open

from .media import decode_t2va_clip
from ..io.cache import build_cache_index
from ..io.cache_write import write_joint_latents, write_t2va_text
from ..model.audio_vae import AudioVAEEncoder
from ..model.qwen_text import QwenTextEncoder
from ..model.video_vae import VideoVAEEncoder
from ..runtime.swap import select_device
from ..train.run_directory import RunDirectory


_TEXT_SCHEMA = 1
_LATENT_SCHEMA = 2
_WINDOW_FIELDS = {"width", "height", "frame_count", "start_frame", "source_fps", "audio_stream"}


def _checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _identity(*parts) -> str:
    encoded = json.dumps(parts, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _versions(*packages: str) -> dict[str, str | None]:
    result = {}
    for package in packages:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def _reusable(path: Path, identity: str) -> bool:
    try:
        with safe_open(str(path), framework="np") as source:
            return (source.metadata() or {}).get("h3jax_cache_identity") == identity
    except (OSError, SafetensorError):
        return False


def _publish_manifest(path: Path, samples: list[dict]) -> None:
    document = {"format": "h3jax-cache-manifest", "version": 1, "root": ".", "samples": samples}
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            prefix=".dataset-", suffix=".json", delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(document, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            build_cache_index(pending)
            os.replace(pending, path)
        finally:
            stream.close()
            pending.unlink(missing_ok=True)


def cache_dataset(config_path: str | Path) -> Path:
    """Encode missing cache entries and atomically publish the training manifest."""
    path = Path(config_path).expanduser().resolve()
    with path.open("rb") as stream:
        config = tomllib.load(stream)

    def resolve(value):
        return (path.parent / Path(value).expanduser()).resolve()

    required = {"output_dir", "video_vae", "audio_vae", "text_encoder", "tokenizer", "samples"}
    missing = required - config.keys()
    unknown = config.keys() - required - {"device", "max_caption_tokens"}
    if missing or unknown:
        raise ValueError(f"cache config missing {sorted(missing)} and has unknown fields {sorted(unknown)}")
    samples = config["samples"]
    if not isinstance(samples, list) or not samples:
        raise ValueError("cache config must have at least one [[samples]] table")

    output = resolve(config["output_dir"])
    manifest = output / "dataset.json"
    weights = {name: resolve(config[name]) for name in ("video_vae", "audio_vae", "text_encoder", "tokenizer")}
    if weights["tokenizer"].is_dir():
        weights["tokenizer"] /= "tokenizer.json"
    device = select_device(config.get("device"))
    cap = config.get("max_caption_tokens", 0)
    if type(cap) is not int or cap < 0:
        raise ValueError("max_caption_tokens must be a nonnegative integer")
    backend = (device.platform, device.device_kind, jax.__version__)
    media_versions = _versions("av", "opencv-python-headless", "Pillow", "numpy")
    text_versions = _versions("tokenizers", "numpy")
    file_digests = {name: _checksum(weights[name]) for name in weights}
    rows, seen, encoders = [], set(), {}
    with RunDirectory(output):
        for sample in samples:
            expected = {"id", "video", "caption", "width", "height", "frame_count"}
            if (not isinstance(sample, dict) or not expected <= sample.keys()
                    or sample.keys() - expected - _WINDOW_FIELDS - {"audio"}):
                raise ValueError(f"invalid cache sample; expected {sorted(expected)} and optional window/audio settings")
            sample_id = sample["id"]
            if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in seen:
                raise ValueError(f"blank or duplicate cache sample id {sample_id!r}")
            seen.add(sample_id)
            video = resolve(sample["video"])
            audio = resolve(sample["audio"]) if "audio" in sample else video
            caption_path = resolve(sample["caption"])
            if manifest in {path, video, audio, caption_path, *weights.values()}:
                raise ValueError("dataset.json would overwrite a cache input")
            caption = caption_path.read_text(encoding="utf-8-sig").strip()
            window = {key: sample[key] for key in _WINDOW_FIELDS if key in sample}
            source_hash = _checksum(video)
            audio_hash = source_hash if audio == video else _checksum(audio)
            latent_id = _identity(_LATENT_SCHEMA, "latent", backend, media_versions, file_digests["video_vae"], file_digests["audio_vae"],
                                  source_hash, audio_hash, "audio" in sample, audio != video, window)
            text_id = _identity(_TEXT_SCHEMA, "text", backend, text_versions, file_digests["text_encoder"], file_digests["tokenizer"],
                                caption, cap)
            latent = output / f"{latent_id}_{window['width']:04d}x{window['height']:04d}_mmh3.safetensors"
            text = output / f"{text_id}_mmh3_te.safetensors"
            if not _reusable(latent, latent_id):
                if "video" not in encoders:
                    encoders["video"] = VideoVAEEncoder(weights["video_vae"], device)
                    encoders["audio"] = AudioVAEEncoder(weights["audio_vae"], device)
                decoded = decode_t2va_clip(video, audio_path=audio if "audio" in sample else None, **window)
                video_latent = np.asarray(encoders["video"].encode(decoded.frames), dtype=np.float16)
                audio_latent = np.asarray(encoders["audio"].encode(decoded.stereo), dtype=np.float16)
                write_joint_latents(latent, video_latent, audio_latent, audio_loss_mask=decoded.audio_loss_mask,
                                    metadata={"h3jax_cache_identity": latent_id})
            if not _reusable(text, text_id):
                if "text" not in encoders:
                    encoders["text"] = QwenTextEncoder(weights["text_encoder"], weights["tokenizer"], device)
                hidden, tags = encoders["text"].encode(caption, max_caption_tokens=cap)
                write_t2va_text(text, hidden, tags, metadata={"h3jax_cache_identity": text_id})
            rows.append({"id": sample_id, "latent": latent.name, "text": text.name})
        _publish_manifest(manifest, rows)
    return manifest

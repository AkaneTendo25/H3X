"""Decode an H3 T2VA video window and its aligned stereo waveform."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

VIDEO_FPS = 24
AUDIO_SAMPLE_RATE = 32_000
AUDIO_HOP_LENGTH = 800


@dataclass(frozen=True)
class DecodedClip:
    frames: np.ndarray
    stereo: np.ndarray
    audio_loss_mask: np.ndarray


def _resize(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    src_height, src_width = frame.shape[:2]
    if (src_width, src_height) == (width, height):
        return frame
    scale = max(width / src_width, height / src_height)
    size = int(src_width * scale + 0.5), int(src_height * scale + 0.5)
    if scale > 1:
        from PIL import Image

        frame = np.asarray(Image.fromarray(frame).resize(size, Image.Resampling.LANCZOS))
    else:
        import cv2

        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    left, top = (size[0] - width) // 2, (size[1] - height) // 2
    return frame[top:top + height, left:left + width]


def _timestamp(frame) -> float | None:
    if frame.pts is None or frame.time_base is None:
        return None
    return float(frame.pts * frame.time_base)


def _stereo_window(
    path: Path, stream_index: int, start_time: float, frame_count: int, *, separate: bool, required: bool
) -> tuple[np.ndarray, np.ndarray]:
    import av

    target_steps = (10 * frame_count + 3) // 6
    duration = round(frame_count * AUDIO_SAMPLE_RATE / VIDEO_FPS)
    output = np.zeros((2, target_steps * AUDIO_HOP_LENGTH), dtype=np.float32)
    valid = np.zeros(output.shape[-1], dtype=np.bool_)

    start = round(start_time * AUDIO_SAMPLE_RATE)
    stop = start + min(duration, output.shape[-1])
    with av.open(str(path)) as container:
        if required and stream_index >= len(container.streams.audio):
            raise ValueError(f"{path} has no audio stream {stream_index}")
        if stream_index < len(container.streams.audio):
            stream = container.streams.audio[stream_index]
            resampler = None
            origin = next_offset = expected_input = None

            def write(frames, *, continuous: bool, tolerance: int):
                nonlocal origin, next_offset
                for frame in frames:
                    samples = frame.to_ndarray()
                    timestamp = _timestamp(frame)
                    offset = round(timestamp * AUDIO_SAMPLE_RATE) if timestamp is not None else next_offset
                    if offset is None:
                        offset = 0
                    if continuous and next_offset is not None and abs(offset - next_offset) <= tolerance:
                        offset = next_offset
                    continuous = True
                    if separate and origin is None:
                        origin = offset
                    offset -= origin or 0
                    end = offset + samples.shape[-1]
                    lower, upper = max(start, offset), min(stop, end)
                    if lower < upper:
                        output[:, lower - start:upper - start] = samples[:, lower - offset:upper - offset]
                        valid[lower - start:upper - start] = True
                    next_offset = end + (origin or 0)

            for frame in container.decode(stream):
                timestamp = _timestamp(frame)
                # Reset conversion state at gaps so resampling does not bridge them.
                tolerance = max(1 / frame.sample_rate, float(frame.time_base or 0))
                rounding = math.ceil(tolerance * AUDIO_SAMPLE_RATE)
                continuous = resampler is not None
                if (continuous and timestamp is not None and expected_input is not None
                        and abs(timestamp - expected_input) > tolerance + 1e-9):
                    write(resampler.resample(None), continuous=True, tolerance=rounding)
                    resampler = None
                    continuous = False
                if resampler is None:
                    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=AUDIO_SAMPLE_RATE)
                write(resampler.resample(frame), continuous=continuous, tolerance=rounding)
                base = timestamp if timestamp is not None else expected_input
                expected_input = None if base is None else base + frame.samples / frame.sample_rate
                if next_offset is not None and next_offset - (origin or 0) >= stop:
                    break
            else:
                if resampler is not None:
                    write(resampler.resample(None), continuous=True, tolerance=rounding)
    return output, valid.reshape(target_steps, AUDIO_HOP_LENGTH).all(axis=1)


def decode_t2va_clip(
    video_path: str | Path,
    *,
    width: int,
    height: int,
    frame_count: int,
    start_frame: int = 0,
    source_fps: float | None = None,
    audio_path: str | Path | None = None,
    audio_stream: int | None = None,
) -> DecodedClip:
    """Decode RGB [F,H,W,3], stereo [2,samples], and a latent audio validity mask."""
    import av

    if (min(width, height) <= 0 or width % 32 or height % 32 or frame_count < 5
            or (frame_count - 5) % 17 or min(start_frame, audio_stream or 0) < 0):
        raise ValueError("T2VA needs a positive 32-aligned canvas, a 17n+5 window and nonnegative indices")
    if source_fps is not None and (not math.isfinite(source_fps) or source_fps <= 0):
        raise ValueError("source_fps must be positive and finite")
    video_path = Path(video_path)
    frames = []
    first_time = previous_time = None
    timestamp_slop = 1e-9
    previous_frame = None
    index = start_frame
    end = start_frame + frame_count
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        rate = source_fps or float(stream.average_rate or VIDEO_FPS)
        for source_index, frame in enumerate(container.decode(stream)):
            timestamp = _timestamp(frame)
            tick = float(frame.time_base or 0)
            timestamp_slop = (min(tick / 2, 0.001) if tick < 1 / rate else 0) + 1e-9
            if first_time is None:
                first_time = timestamp if timestamp is not None else 0.0
            if timestamp is None:
                timestamp = (first_time + source_index / rate if previous_time is None
                             else previous_time + 1 / rate)
            if previous_time is not None and timestamp < previous_time:
                raise ValueError(f"{video_path} has nonmonotonic video timestamps")
            if index < end and first_time + index / VIDEO_FPS < timestamp - timestamp_slop:
                rgb = _resize(previous_frame.to_ndarray(format="rgb24"), width, height)
                while index < end and first_time + index / VIDEO_FPS < timestamp - timestamp_slop:
                    frames.append(rgb)
                    index += 1
            if index == end:
                break
            previous_frame = frame
            previous_time = timestamp
        else:
            if previous_frame is not None:
                duration = getattr(previous_frame, "duration", None)
                last_end = previous_time + 1 / rate
                if duration and previous_frame.time_base:
                    last_end = previous_time + float(duration * previous_frame.time_base)
                elif stream.duration and stream.time_base:
                    stream_end = first_time + float(stream.duration * stream.time_base)
                    if stream_end > previous_time:
                        last_end = stream_end
                rgb = _resize(previous_frame.to_ndarray(format="rgb24"), width, height)
                while index < end and first_time + index / VIDEO_FPS < last_end - 1e-9:
                    frames.append(rgb)
                    index += 1
    if len(frames) != frame_count:
        raise ValueError(f"{video_path} yielded {len(frames)} frames for a window of {frame_count}")
    audio = Path(audio_path) if audio_path is not None else video_path
    separate = audio.resolve() != video_path.resolve()
    start_time = start_frame / VIDEO_FPS + (0 if separate else first_time)
    stereo, mask = _stereo_window(
        audio, audio_stream or 0, start_time, frame_count,
        separate=separate, required=audio_path is not None or audio_stream is not None,
    )
    return DecodedClip(np.stack(frames), stereo, mask)

"""Frame reading and writing through the ffmpeg binary bundled with imageio-ffmpeg.

Stego output is AVI with the lossless FFV1 codec in YUV 4:4:4 (limited range,
BT.601), the layout players expect for standard-definition video. FFV1 stores
that YUV exactly; only the BGR to YUV conversion rounds, by at most 2 levels
(0.4 on average), which does not flip hidden bits. (FFV1 as RGB, ``bgr0`` or
``gbrp``, would be bit-exact, but VLC shows it with a yellowish cast.) AVI
cannot store colour tags, so players assume BT.601; for HD sizes some players
assume BT.709 instead, which would tint the picture slightly. The source audio
is muxed back in as 16-bit PCM, which every AVI player supports.
"""

import re
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
_PASSTHROUGH = ["-fps_mode", "passthrough"]


@dataclass(frozen=True)
class VideoInfo:
    """Basic properties of a video file."""

    width: int
    height: int
    fps: float
    n_frames: int
    has_audio: bool


def probe(path: str | Path) -> VideoInfo:
    """Read size, frame rate, frame count and whether there is an audio stream."""
    frames = imageio_ffmpeg.read_frames(str(path), pix_fmt="bgr24", output_params=_PASSTHROUGH)
    try:
        meta = next(frames)
    finally:
        frames.close()
    n_frames, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
    info = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    has_audio = re.search(r"Stream #\S+.*: Audio:", info.stderr) is not None
    width, height = meta["size"]
    return VideoInfo(width, height, float(meta["fps"]), n_frames, has_audio)


def read_frames(path: str | Path) -> Iterator[np.ndarray]:
    """Yield every frame exactly once, as an (H, W, 3) uint8 BGR array.

    ``-fps_mode passthrough`` stops ffmpeg from duplicating or dropping frames
    to fit a constant frame rate (it would otherwise pad a video whose audio
    runs longer, changing the frame count).
    """
    frames = imageio_ffmpeg.read_frames(str(path), pix_fmt="bgr24", output_params=_PASSTHROUGH)
    try:
        meta = next(frames)
        width, height = meta["size"]
        for raw in frames:
            yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
    finally:
        frames.close()


def write_ffv1(
    frames: Iterable[np.ndarray],
    out_path: str | Path,
    width: int,
    height: int,
    fps: float,
    audio_from: str | Path | None = None,
) -> None:
    """Write BGR frames to an FFV1 AVI (YUV 4:4:4), copying audio from ``audio_from``."""
    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.6g}",
        "-i", "pipe:0",
    ]  # fmt: skip
    if audio_from is not None:
        cmd += ["-i", str(audio_from), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "pcm_s16le"]
    cmd += ["-vf", "scale=out_color_matrix=bt601:out_range=tv",
            "-c:v", "ffv1", "-level", "3", "-pix_fmt", "yuv444p", str(out_path)]  # fmt: skip
    _pipe_frames(cmd, frames, width, height)


def reencode_h264(src: str | Path, dst: str | Path, crf: int) -> None:
    """Re-encode a video with libx264 at ``crf`` (yuv420p), keeping the audio (AAC)."""
    cmd = [
        FFMPEG, "-y", "-loglevel", "error", "-i", str(src),
        "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "medium",
        "-crf", str(crf), "-pix_fmt", "yuv420p", "-c:a", "aac", str(dst),
    ]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True)


def reencode_mjpeg(src: str | Path, dst: str | Path, quality: int = 5) -> None:
    """Re-encode a video as MJPEG AVI (``quality`` 2 = best ... 31 = worst), keeping the audio."""
    cmd = [
        FFMPEG, "-y", "-loglevel", "error", "-i", str(src),
        "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "mjpeg", "-q:v", str(quality),
        "-pix_fmt", "yuvj420p", "-c:a", "pcm_s16le", str(dst),
    ]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True)


def _pipe_frames(cmd: list[str], frames: Iterable[np.ndarray], width: int, height: int) -> None:
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames:
            if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                raise ValueError("frame has the wrong shape or dtype")
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    except BrokenPipeError:
        pass  # ffmpeg exited early; its error is reported below
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    finally:
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
    stderr = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {stderr.strip()}")

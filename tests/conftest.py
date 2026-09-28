"""Shared test helpers: small synthetic video clips."""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from stego.video_io import FFMPEG


def textured_frames(n_frames: int, width: int = 640, height: int = 480, seed: int = 0) -> list:
    """Mid-grey textured frames with a slow pan, avoiding 0/255 clipping."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0 : height + n_frames, 0 : width + 2 * n_frames]  # room for the pan
    base = 128 + 45 * np.sin(xx / 23.0) * np.cos(yy / 31.0) + 20 * np.sin((xx + yy) / 11.0)
    canvas = np.stack([base, base * 0.8 + 25, base * 0.9 + 10], axis=2)
    canvas = np.clip(canvas + rng.normal(0, 7, canvas.shape), 20, 235).astype(np.uint8)
    frames = [canvas[i : i + height, 2 * i : 2 * i + width].copy() for i in range(n_frames)]
    assert all(f.shape == (height, width, 3) for f in frames)
    return frames


def write_clip(path: Path, frames: list, fps: int = 25, audio: bool = True, codec: str = "libx264") -> Path:
    """Encode frames to ``path`` (container from the suffix), optionally with a sine tone."""
    height, width = frames[0].shape[:2]
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]  # fmt: skip
    if audio:
        # Audio slightly longer than the video; the frame count must not change.
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={len(frames) / fps + 0.5}"]
    if codec == "libx264":
        cmd += ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p"]
    else:
        cmd += ["-c:v", codec]
    cmd += ["-c:a", "aac"] if audio and path.suffix != ".avi" else (["-c:a", "pcm_s16le"] if audio else [])
    cmd.append(str(path))
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)
    return path


@pytest.fixture(scope="session")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 48-frame 640x480 MP4 with audio."""
    path = tmp_path_factory.mktemp("clips") / "clip.mp4"
    return write_clip(path, textured_frames(48))

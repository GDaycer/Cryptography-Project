"""Built-in sample clips: the same synthetic content as MP4, MKV and AVI, fixed seed.

The content is a slow pan across a collage of photos bundled with
scikit-image, with a textured shape moving across it and light sensor-like
noise. Everything is derived from a fixed seed, so the clips (and therefore
the test results) are the same on every run.
"""

import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
from skimage import data

from stego.video_io import FFMPEG

SEED = 2026
WIDTH, HEIGHT, FPS = 640, 480, 25
CACHE = Path("results") / "samples"

# name: (suffix, video codec options, audio codec options)
FORMATS = {
    "MP4": (".mp4", ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"], ["-c:a", "aac"]),
    "MKV": (".mkv", ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"], ["-c:a", "aac"]),
    "AVI": (".avi", ["-c:v", "mjpeg", "-q:v", "3", "-pix_fmt", "yuvj420p"], ["-c:a", "pcm_s16le"]),
}


def _canvas() -> np.ndarray:
    """A 1280x720 collage of bundled photos (BGR)."""
    tiles = [data.coffee(), data.chelsea(), data.astronaut(), data.rocket()]
    tiles = [cv2.resize(cv2.cvtColor(t, cv2.COLOR_RGB2BGR), (640, 360), interpolation=cv2.INTER_AREA)
             for t in tiles]  # fmt: skip
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def frames(seconds: float = 10.0, seed: int = SEED) -> Iterator[np.ndarray]:
    """Yield the sample's frames (640x480 BGR)."""
    rng = np.random.default_rng(seed)
    canvas = _canvas()
    n = int(round(seconds * FPS))
    max_x, max_y = canvas.shape[1] - WIDTH, canvas.shape[0] - HEIGHT
    texture = rng.integers(60, 200, (80, 80, 3), dtype=np.uint8)
    for i in range(n):
        t = i / max(n - 1, 1)
        x, y = int(max_x * t), int(max_y * (0.5 - 0.5 * np.cos(np.pi * t)))
        frame = canvas[y : y + HEIGHT, x : x + WIDTH].astype(np.int16)
        cx, cy = int(80 + (WIDTH - 160) * t), int(HEIGHT / 2 + 120 * np.sin(2 * np.pi * t))
        frame[cy - 40 : cy + 40, cx - 40 : cx + 40] = texture
        frame += rng.normal(0, 2.0, frame.shape).astype(np.int16)
        yield np.clip(frame, 0, 255).astype(np.uint8)


def write(path: Path, fmt: str, seconds: float = 10.0, seed: int = SEED) -> Path:
    """Encode the sample clip to ``path`` in format ``fmt`` (MP4, MKV or AVI), with a tone."""
    _, video_opts, audio_opts = FORMATS[fmt]
    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={seconds}",
        "-map", "0:v", "-map", "1:a", *video_opts, *audio_opts, str(path),
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for frame in frames(seconds, seed):
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(proc.stderr.read().decode() if proc.stderr else "ffmpeg failed")
    return path


def ensure(seconds: float = 10.0, cache: Path = CACHE, formats: tuple[str, ...] = tuple(FORMATS)) -> dict[str, Path]:
    """Paths of the sample clips, generating any that are not cached yet."""
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}
    for fmt in formats:
        path = cache / f"sample_{SEED}_{seconds:g}s{FORMATS[fmt][0]}"
        if not path.exists():
            tmp = path.with_name(f"tmp_{path.name}")
            write(tmp, fmt, seconds)
            tmp.replace(path)
        paths[fmt] = path
    return paths

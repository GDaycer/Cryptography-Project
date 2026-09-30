"""Tests for stego.video_io."""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from stego import dct_qim, ecc, video_io
from tests.conftest import textured_frames, write_clip


def test_probe(clip: Path) -> None:
    info = video_io.probe(clip)
    assert (info.width, info.height, info.n_frames) == (640, 480, 48)
    assert info.fps == pytest.approx(25)
    assert info.has_audio


def test_probe_without_audio(tmp_path: Path) -> None:
    path = write_clip(tmp_path / "silent.mp4", textured_frames(5), audio=False)
    assert not video_io.probe(path).has_audio


def near_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Within the BGR -> YUV 4:4:4 rounding: at most 2 levels, 0.5 on average."""
    diff = np.abs(a.astype(int) - b.astype(int))
    return diff.max() <= 2 and diff.mean() < 0.5


def test_ffv1_is_near_lossless_and_keeps_audio(clip: Path, tmp_path: Path) -> None:
    frames = list(video_io.read_frames(clip))
    rng = np.random.default_rng(0)
    frames[0] = rng.integers(0, 256, frames[0].shape, dtype=np.uint8)  # worst case for a codec
    out = tmp_path / "out.avi"
    video_io.write_ffv1(frames, out, 640, 480, 25, audio_from=clip)
    back = list(video_io.read_frames(out))
    assert len(back) == len(frames)
    assert all(near_equal(a, b) for a, b in zip(frames, back))
    info = video_io.probe(out)
    assert info.has_audio and info.n_frames == 48


def test_ffv1_is_stored_as_yuv444_for_players(tmp_path: Path) -> None:
    # VLC shows FFV1 stored as RGB with a colour cast; YUV 4:4:4 displays correctly.
    out = tmp_path / "fmt.avi"
    video_io.write_ffv1(textured_frames(2), out, 640, 480, 25)
    info = subprocess.run([video_io.FFMPEG, "-hide_banner", "-i", str(out)], capture_output=True, text=True)
    stream = next(line for line in info.stderr.splitlines() if "Video:" in line)
    assert "ffv1" in stream and "yuv444p" in stream


def test_hidden_bits_survive_the_ffv1_file(tmp_path: Path) -> None:
    frames = textured_frames(3)
    n = dct_qim.capacity(frames[0].shape)
    rng = np.random.default_rng(1)
    bits = [rng.integers(0, 2, n, dtype=np.uint8) for _ in frames]
    stego = [dct_qim.embed_bits(f, b, dither=ecc.dither(n)) for f, b in zip(frames, bits)]
    out = tmp_path / "bits.avi"
    video_io.write_ffv1(stego, out, 640, 480, 25)
    for frame, sent in zip(video_io.read_frames(out), bits):
        assert np.array_equal(dct_qim.extract_bits(frame, None, dither=ecc.dither(n)), sent)


def test_odd_frame_size_round_trip(tmp_path: Path) -> None:
    frames = [f[:239, :321].copy() for f in textured_frames(3, 322, 240)]
    out = tmp_path / "odd.avi"
    video_io.write_ffv1(frames, out, 321, 239, 25)
    assert all(near_equal(a, b) for a, b in zip(frames, video_io.read_frames(out)))


def test_write_rejects_wrong_frame_shape(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        video_io.write_ffv1([np.zeros((10, 10, 3), np.uint8)], tmp_path / "x.avi", 20, 20, 25)


def test_reencode_h264(clip: Path, tmp_path: Path) -> None:
    out = tmp_path / "re.mp4"
    video_io.reencode_h264(clip, out, 28)
    info = video_io.probe(out)
    assert info.n_frames == 48 and info.has_audio


@pytest.mark.parametrize("suffix,codec", [(".mkv", "libx264"), (".avi", "mjpeg")])
def test_reads_other_containers(tmp_path: Path, suffix: str, codec: str) -> None:
    path = write_clip(tmp_path / f"c{suffix}", textured_frames(4), codec=codec)
    assert len(list(video_io.read_frames(path))) == 4

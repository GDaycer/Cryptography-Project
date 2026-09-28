"""Tests for stego.video_io."""

from pathlib import Path

import numpy as np
import pytest

from stego import video_io
from tests.conftest import textured_frames, write_clip


def test_probe(clip: Path) -> None:
    info = video_io.probe(clip)
    assert (info.width, info.height, info.n_frames) == (640, 480, 48)
    assert info.fps == pytest.approx(25)
    assert info.has_audio


def test_probe_without_audio(tmp_path: Path) -> None:
    path = write_clip(tmp_path / "silent.mp4", textured_frames(5), audio=False)
    assert not video_io.probe(path).has_audio


def test_ffv1_is_lossless_and_keeps_audio(clip: Path, tmp_path: Path) -> None:
    frames = list(video_io.read_frames(clip))
    rng = np.random.default_rng(0)
    frames[0] = rng.integers(0, 256, frames[0].shape, dtype=np.uint8)  # worst case for a codec
    out = tmp_path / "out.avi"
    video_io.write_ffv1(frames, out, 640, 480, 25, audio_from=clip)
    back = list(video_io.read_frames(out))
    assert len(back) == len(frames)
    assert all(np.array_equal(a, b) for a, b in zip(frames, back))
    info = video_io.probe(out)
    assert info.has_audio and info.n_frames == 48


def test_odd_frame_size_round_trip(tmp_path: Path) -> None:
    frames = [f[:239, :321].copy() for f in textured_frames(3, 322, 240)]
    out = tmp_path / "odd.avi"
    video_io.write_ffv1(frames, out, 321, 239, 25)
    assert all(np.array_equal(a, b) for a, b in zip(frames, video_io.read_frames(out)))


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

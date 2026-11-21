"""End-to-end tests for core.pipeline: encode, decode, failure modes, robustness."""

import subprocess
import time
from pathlib import Path

import pytest

from core import pipeline
from crypto.ciphers import Algorithm
from crypto.errors import GENERIC_MESSAGE, DecryptionError
from stego import video_io
from tests.conftest import textured_frames, write_clip

TEXT = "Meet at the old library, 5 pm. Bring the blue folder. Şifre: ✓"
PW = "correct horse battery staple"


@pytest.fixture(scope="module")
def encoded(clip: Path, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """One Robust and one Standard stego video, each with a different cipher."""
    out = tmp_path_factory.mktemp("stego")
    return {
        "robust": pipeline.encode(clip, TEXT, PW, Algorithm.AES_256_GCM, out / "r.avi", pipeline.ROBUST),
        "standard": pipeline.encode(clip, TEXT, PW, Algorithm.CHACHA20_POLY1305, out / "s.avi",
                                    pipeline.STANDARD),  # fmt: skip
    }


@pytest.mark.parametrize("kind", ["robust", "standard"])
def test_round_trip(encoded: dict, kind: str) -> None:
    assert pipeline.decode(encoded[kind].output, PW) == TEXT


@pytest.mark.parametrize("kind", ["robust", "standard"])
def test_output_properties(encoded: dict, kind: str) -> None:
    res = encoded[kind]
    info = video_io.probe(res.output)
    assert res.output.suffix == ".avi"
    assert (info.width, info.height, info.n_frames) == (640, 480, 48)
    assert info.has_audio
    assert 0 < res.frames_modified < res.frames_total == 48
    assert res.psnr_db > 40
    assert res.crypto_seconds > 0 and res.embed_seconds > 0


def test_only_needed_frames_are_modified(clip: Path, encoded: dict) -> None:
    # Every frame gets the small BGR -> YUV 4:4:4 rounding of the output file
    # (PSNR ~55 dB); only frames carrying data get the embedding (~43 dB).
    from metrics.quality import psnr

    res = encoded["standard"]
    original = list(video_io.read_frames(clip))
    stego = list(video_io.read_frames(res.output))
    changed = [i for i, (a, b) in enumerate(zip(original, stego)) if psnr(a, b) < 50]
    assert changed == list(range(res.frames_modified))


def test_default_output_name(clip: Path, tmp_path: Path) -> None:
    src = tmp_path / "holiday.mp4"
    src.write_bytes(clip.read_bytes())
    res = pipeline.encode(src, "hi", PW, level=pipeline.STANDARD)
    assert res.output == tmp_path / "holiday_stego.avi" and res.output.exists()


@pytest.mark.parametrize("password", ["wrong", PW[:-1] + "f", ""])
def test_wrong_password_gives_generic_error(encoded: dict, password: str) -> None:
    with pytest.raises(DecryptionError) as exc:
        pipeline.decode(encoded["robust"].output, password)
    assert str(exc.value) == GENERIC_MESSAGE
    assert exc.value.__cause__ is None


def test_video_without_message_gives_generic_error(clip: Path) -> None:
    with pytest.raises(DecryptionError) as exc:
        pipeline.decode(clip, PW)
    assert str(exc.value) == GENERIC_MESSAGE


def test_non_video_file_gives_generic_error(tmp_path: Path) -> None:
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video at all" * 100)
    with pytest.raises(DecryptionError):
        pipeline.decode(junk, PW)


def test_failures_take_similar_time(encoded: dict, clip: Path) -> None:
    # Argon2id runs in every case, so a missing message is not much faster.
    def timed(video: Path) -> float:
        start = time.perf_counter()
        with pytest.raises(DecryptionError):
            pipeline.decode(video, "wrong")
        return time.perf_counter() - start

    assert timed(clip) > 0.05  # at least one Argon2id derivation
    assert timed(encoded["standard"].output) > 0.05


def test_custom_delta_is_detected(clip: Path, tmp_path: Path) -> None:
    res = pipeline.encode(clip, TEXT, PW, output=tmp_path / "d.avi", level=pipeline.STANDARD, delta=18)
    assert pipeline.decode(res.output, PW) == TEXT


@pytest.mark.parametrize("delta", [3, 65, 26.5])
def test_invalid_delta(clip: Path, delta: float) -> None:
    with pytest.raises(ValueError):
        pipeline.encode(clip, TEXT, PW, delta=delta)  # type: ignore[arg-type]


def test_text_too_long(clip: Path, tmp_path: Path) -> None:
    import secrets

    limit = pipeline.max_text_bytes(clip, pipeline.ROBUST)
    with pytest.raises(ValueError):
        pipeline.encode(clip, secrets.token_urlsafe(limit * 2), PW, output=tmp_path / "x.avi")


def test_max_text_bytes_fits(clip: Path, tmp_path: Path) -> None:
    import secrets

    limit = pipeline.max_text_bytes(clip, pipeline.ROBUST)
    assert limit > 100
    text = secrets.token_bytes(limit).hex()[:limit]  # hex compresses a little; stays under the limit
    res = pipeline.encode(clip, text, PW, output=tmp_path / "m.avi", level=pipeline.ROBUST)
    assert pipeline.decode(res.output, PW) == text


def test_standard_has_more_capacity(clip: Path) -> None:
    assert pipeline.max_text_bytes(clip, pipeline.STANDARD) > 10 * pipeline.max_text_bytes(clip, pipeline.ROBUST)


def test_robust_survives_h264_crf23(encoded: dict, tmp_path: Path) -> None:
    recompressed = tmp_path / "re.mp4"
    video_io.reencode_h264(encoded["robust"].output, recompressed, 23)
    assert pipeline.decode(recompressed, PW) == TEXT


@pytest.mark.parametrize("suffix,codec", [(".mkv", "libx264"), (".avi", "mjpeg")])
def test_other_input_formats(tmp_path: Path, suffix: str, codec: str) -> None:
    src = write_clip(tmp_path / f"in{suffix}", textured_frames(16, seed=5), codec=codec)
    res = pipeline.encode(src, TEXT, PW, output=tmp_path / "o.avi", level=pipeline.STANDARD)
    assert pipeline.decode(res.output, PW) == TEXT


def test_typical_mkv_input(tmp_path: Path) -> None:
    """An MKV as players and recorders write it: VP9 video, Opus audio and a subtitle track."""
    plain = write_clip(tmp_path / "plain.mkv", textured_frames(16, seed=6))
    subs = tmp_path / "subs.srt"
    subs.write_text("1\n00:00:00,000 --> 00:00:00,500\nHello\n")
    src = tmp_path / "typical.mkv"
    subprocess.run([video_io.FFMPEG, "-y", "-loglevel", "error", "-i", str(plain), "-i", str(subs),
                    "-map", "0:v", "-map", "0:a", "-map", "1:s", "-c:v", "libvpx-vp9", "-b:v", "2M",
                    "-deadline", "realtime", "-cpu-used", "8", "-c:a", "libopus", "-c:s", "srt", str(src)],
                   check=True)  # fmt: skip
    res = pipeline.encode(src, TEXT, PW, output=tmp_path / "o.avi", level=pipeline.STANDARD)
    out = video_io.probe(res.output)
    assert pipeline.decode(res.output, PW) == TEXT
    assert out.n_frames == video_io.probe(src).n_frames == 16
    assert out.has_audio


def test_progress_is_reported(clip: Path, tmp_path: Path) -> None:
    seen: list[tuple[float, str]] = []
    res = pipeline.encode(clip, TEXT, PW, output=tmp_path / "p.avi", level=pipeline.STANDARD,
                          progress=lambda f, s: seen.append((f, s)))  # fmt: skip
    fractions = [f for f, _ in seen]
    assert fractions[0] == 0.0 and fractions[-1] == 1.0 and fractions == sorted(fractions)
    assert len(seen) > 10

    seen.clear()
    assert pipeline.decode(res.output, PW, progress=lambda f, s: seen.append((f, s))) == TEXT
    fractions = [f for f, _ in seen]
    assert fractions[-1] == 1.0 and fractions == sorted(fractions)
    assert {"Reading the video", "Deriving key and decrypting"} <= {s for _, s in seen}


def test_progress_reaches_end_on_failure(clip: Path) -> None:
    seen: list[float] = []
    with pytest.raises(DecryptionError):
        pipeline.decode(clip, PW, progress=lambda f, s: seen.append(f))
    assert seen[-1] == 1.0


def test_too_small_for_robust(tmp_path: Path) -> None:
    small = write_clip(tmp_path / "small.mp4", textured_frames(20, 320, 240), audio=False)
    assert pipeline.max_text_bytes(small, pipeline.ROBUST) == 0
    with pytest.raises(ValueError, match="too small"):
        pipeline.encode(small, "hi", PW, output=tmp_path / "o.avi", level=pipeline.ROBUST)
    res = pipeline.encode(small, "hi", PW, output=tmp_path / "o.avi", level=pipeline.STANDARD)
    assert pipeline.decode(res.output, PW) == "hi"

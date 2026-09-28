"""encode(video, text, pw, alg) / decode(video, pw): the only entry points the UI and tests use.

Encoding: seal the text in a crypto container, Reed-Solomon encode and chunk it
(:mod:`stego.ecc`), embed one frame's bits into each of the first frames that
the payload needs (:mod:`stego.dct_qim`), and write every frame to a lossless
FFV1 AVI with the original audio (:mod:`stego.video_io`).

Decoding reads the DCT coefficients of every frame, finds the robustness level
and step size by checking which candidate makes frame headers validate,
combines all copies, and opens the container. Every failure raises
:class:`crypto.errors.DecryptionError` with the same generic message.
"""

import math
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from crypto.ciphers import Algorithm
from crypto.container import OVERHEAD, is_well_formed, open_container, seal
from metrics.quality import ber, psnr, ssim
from stego import dct_qim, ecc, video_io
from stego.ecc import LEVELS, ROBUST, STANDARD, Level

__all__ = [
    "EmbedResult", "EncodeResult", "LEVELS", "ROBUST", "STANDARD", "combined_chunks", "decode",
    "embed_payload", "encode", "extract", "max_text_bytes", "raw_bits",
]  # fmt: skip

MIN_DELTA, MAX_DELTA = 4, 64  # Δ must be an integer in this range so decode can find it
Progress = Callable[[float, str], None]
"""Progress callback: ``progress(fraction_done, stage_description)``, fraction in [0, 1]."""

_SEARCH_FRAMES = 64  # frames used to detect the level and step size


@dataclass(frozen=True)
class EmbedResult:
    """What :func:`embed_payload` did."""

    output: Path
    level: Level
    delta: int
    payload_bytes: int
    frames_modified: int
    frames_total: int
    embed_seconds: float  # ECC + embedding + reading and writing the video
    psnr_db: float  # mean over modified frames
    # With detailed=True: one dict per modified frame (frame, psnr_db, ssim, ber).
    frame_stats: list[dict] | None = None


@dataclass(frozen=True)
class EncodeResult(EmbedResult):
    """What :func:`encode` did, for the UI summary and the test scenarios."""

    algorithm: Algorithm = Algorithm.AES_256_GCM
    crypto_seconds: float = 0.0  # Argon2id + compression + encryption

    @property
    def container_bytes(self) -> int:
        """Size of the encrypted container that was hidden."""
        return self.payload_bytes


def max_text_bytes(video: str | Path, level: Level = ROBUST) -> int:
    """Longest text (UTF-8 bytes) guaranteed to fit, assuming it does not compress."""
    info = video_io.probe(video)
    payload = ecc.max_payload(dct_qim.capacity((info.height, info.width)), info.n_frames, level)
    # zlib worst case: 6 bytes of header/trailer plus 5 per 16 KiB block.
    text = payload - OVERHEAD - 6 - 5 * math.ceil(max(payload, 1) / 16384)
    return max(0, text)


def encode(
    video: str | Path,
    text: str,
    password: str,
    algorithm: Algorithm = Algorithm.AES_256_GCM,
    output: str | Path | None = None,
    level: Level = ROBUST,
    delta: int = int(dct_qim.DEFAULT_DELTA),
    progress: Progress | None = None,
    detailed: bool = False,
) -> EncodeResult:
    """Hide ``text``, encrypted with ``password``, in ``video``; write an FFV1 AVI.

    ``output`` defaults to ``<video stem>_stego.avi`` next to the input.
    ``progress`` is called as work proceeds (see :data:`Progress`); ``detailed``
    adds per-frame PSNR, SSIM and bit error rate (slower).
    Raises ``ValueError`` if the video is too small for ``level`` or the text
    does not fit.
    """
    report = progress or _ignore
    _check_delta(delta)
    report(0.0, "Deriving key and encrypting")
    start = time.perf_counter()
    container = seal(text, password, algorithm)
    crypto_seconds = time.perf_counter() - start
    embedded = embed_payload(video, container, output, level, delta,
                             lambda f, stage: report(0.05 + 0.95 * f, stage), detailed)  # fmt: skip
    return EncodeResult(**embedded.__dict__, algorithm=Algorithm(algorithm),
                        crypto_seconds=crypto_seconds)  # fmt: skip


def embed_payload(
    video: str | Path,
    payload: bytes,
    output: str | Path | None = None,
    level: Level = ROBUST,
    delta: int = int(dct_qim.DEFAULT_DELTA),
    progress: Progress | None = None,
    detailed: bool = False,
) -> EmbedResult:
    """Hide raw ``payload`` bytes in ``video`` (no encryption); write an FFV1 AVI.

    :func:`encode` uses this after sealing the text. Test scenarios use it
    directly to hide deliberately tampered containers.
    """
    report = progress or _ignore
    _check_delta(delta)
    video = Path(video)
    output = Path(output) if output else video.with_name(f"{video.stem}_stego.avi")
    info = video_io.probe(video)
    n_blocks = dct_qim.capacity((info.height, info.width))
    if ecc.layout(n_blocks, level).chunk_bytes == 0:
        raise ValueError(f"The video resolution is too small for the {level.name} level.")

    start = time.perf_counter()
    if len(payload) > ecc.max_payload(n_blocks, info.n_frames, level):
        raise ValueError("Text is too long for this video at this robustness level.")
    needed = ecc.frames_needed(len(payload), n_blocks, level)
    frame_bits = ecc.encode(payload, n_blocks, level)
    dither = ecc.dither(n_blocks)
    scores: list[float] = []
    stats: list[dict] = []

    def frames() -> Iterator[np.ndarray]:
        count = 0
        for frame in video_io.read_frames(video):
            report(count / max(info.n_frames, 1), "Hiding the message in the video")
            if count < needed:
                bits = next(frame_bits)
                stego = dct_qim.embed_bits(frame, bits, delta, dither=dither)
                scores.append(psnr(frame, stego))
                if detailed:
                    read = dct_qim.extract_bits(stego, None, delta, dither=dither)
                    stats.append({"frame": count, "psnr_db": scores[-1], "ssim": ssim(frame, stego),
                                  "ber": ber(bits, read)})  # fmt: skip
                frame = stego
            count += 1
            yield frame
        if count < needed:
            raise ValueError("Video has fewer frames than reported.")

    video_io.write_ffv1(frames(), output, info.width, info.height, info.fps,
                        audio_from=video if info.has_audio else None)  # fmt: skip
    embed_seconds = time.perf_counter() - start
    report(1.0, "Done")
    return EmbedResult(
        output=output,
        level=level,
        delta=delta,
        payload_bytes=len(payload),
        frames_modified=needed,
        frames_total=info.n_frames,
        embed_seconds=embed_seconds,
        psnr_db=float(np.mean(scores)),
        frame_stats=stats if detailed else None,
    )


def _check_delta(delta: int) -> None:
    if not (isinstance(delta, int) and not isinstance(delta, bool) and MIN_DELTA <= delta <= MAX_DELTA):
        raise ValueError(f"delta must be an integer from {MIN_DELTA} to {MAX_DELTA}")


def decode(video: str | Path, password: str, progress: Progress | None = None) -> str:
    """Recover and decrypt the hidden text.

    Raises :class:`crypto.errors.DecryptionError` for every failure: no hidden
    message, damaged data or wrong password. Argon2id runs in every case, so
    the time taken does not reveal which step failed. ``progress`` is called as
    work proceeds (see :data:`Progress`).
    """
    report = progress or _ignore
    try:
        container = extract(video, report)
    except Exception:
        container = b""
    report(0.95, "Deriving key and decrypting")
    try:
        return open_container(container, password)
    finally:
        report(1.0, "Done")


def extract(video: str | Path, progress: Progress | None = None) -> bytes:
    """Recover the raw container bytes; raises ``ecc.ExtractionError`` if none is found."""
    report = progress or _ignore
    total = max(video_io.probe(video).n_frames, 1)
    rows = []
    for frame in video_io.read_frames(video):
        report(0.7 * len(rows) / total, "Reading the video")
        rows.append(dct_qim.coefficients(frame))
    coeffs = np.array(rows, np.float32)
    if coeffs.size == 0:
        raise ecc.ExtractionError()
    report(0.7, "Looking for a hidden message")
    dither = ecc.dither(coeffs.shape[1])
    candidates = _candidates(coeffs)
    for i, (level, delta) in enumerate(candidates):
        report(0.75 + 0.2 * i / len(candidates), "Combining copies and correcting errors")
        assembler = ecc.Assembler(ecc.layout(coeffs.shape[1], level))
        for frame_coeffs in coeffs:
            assembler.add(dct_qim.soft_bits(frame_coeffs, delta, dither))
        try:
            payload = assembler.result()
        except ecc.ExtractionError:
            continue
        if is_well_formed(payload):
            return payload
    raise ecc.ExtractionError()


def _ignore(fraction: float, stage: str) -> None:
    """Default progress callback."""


def _candidates(coeffs: np.ndarray) -> list[tuple[Level, int]]:
    """(level, delta) pairs under which some frame headers validate, best first.

    The payload always starts at frame 0, so the first frames are enough.
    Several step sizes near the true one can make a header validate; ranking by
    the number of valid headers, then by how strongly their copies agree, puts
    the true one first. A wrong candidate only costs a failed decoding attempt.
    """
    n_blocks = coeffs.shape[1]
    head = coeffs[:_SEARCH_FRAMES]
    found = []
    for level in (ROBUST, STANDARD):
        lay = ecc.layout(n_blocks, level)
        if lay.chunk_bytes == 0:
            continue
        region, dither = head[:, lay.header_pos], ecc.dither(n_blocks)[lay.header_pos]
        for delta in range(MIN_DELTA, MAX_DELTA + 1):
            sums = dct_qim.soft_bits(region, delta, dither).sum(axis=1)  # (frames, bits)
            ok = [f for f in sums if ecc.parse_header(f, level) is not None]
            if ok:
                agreement = float(np.mean(np.abs(ok))) / level.header_copies
                found.append((len(ok), agreement, level, delta))
    found.sort(key=lambda item: item[:2], reverse=True)
    return [(level, delta) for _, _, level, delta in found]


# -- diagnostics for the test scenarios ---------------------------------------


def raw_bits(video: str | Path, delta: int, n_frames: int | None = None) -> np.ndarray:
    """Hard bit decisions of every block of the first ``n_frames`` frames.

    Comparing a degraded copy with the clean stego video gives the raw bit
    error rate before any error correction (test b).
    """
    rows = []
    for i, frame in enumerate(video_io.read_frames(video)):
        if n_frames is not None and i >= n_frames:
            break
        n = dct_qim.capacity(frame.shape)
        rows.append(dct_qim.extract_bits(frame, None, delta, dither=ecc.dither(n)))
    return np.array(rows, np.uint8)


def combined_chunks(video: str | Path, level: Level, delta: int) -> tuple[dict[int, np.ndarray], dict]:
    """Chunk bits after soft-combining all copies, before Reed-Solomon (test b).

    Returns ({chunk index: bits}, assembler statistics). Comparing with the
    clean stego video gives the bit error rate after combining copies.
    """
    coeffs = [dct_qim.coefficients(f) for f in video_io.read_frames(video)]
    if not coeffs:
        return {}, {}
    dither = ecc.dither(len(coeffs[0]))
    assembler = ecc.Assembler(ecc.layout(len(coeffs[0]), level))
    for c in coeffs:
        assembler.add(dct_qim.soft_bits(c, delta, dither))
    try:
        assembler.result()
    except ecc.ExtractionError:
        pass
    bits = {i: (s < 0).astype(np.uint8) for i, s in assembler.sums.items()}
    return bits, dict(assembler.stats)

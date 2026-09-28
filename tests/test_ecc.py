"""Tests for stego.ecc, using ideal and noisy soft values instead of video."""

import numpy as np
import pytest

from stego import ecc
from stego.ecc import ROBUST, STANDARD

N = 4800  # blocks in a 640x480 frame
RNG = np.random.default_rng(3)


def soft_frames(payload: bytes, level: ecc.Level, ber: float = 0.0, seed: int = 0) -> list[np.ndarray]:
    """Encode, then turn bits into soft values (+1 for 0, -1 for 1) with bit flips."""
    rng = np.random.default_rng(seed)
    frames = []
    for bits in ecc.encode(payload, N, level):
        soft = 1.0 - 2.0 * bits
        flips = rng.random(N) < ber
        soft[flips] *= -1
        frames.append(soft * rng.uniform(0.3, 1.0, N))  # uneven confidence
    return frames


def assemble(frames: list[np.ndarray], level: ecc.Level) -> bytes:
    asm = ecc.Assembler(ecc.layout(N, level))
    for f in frames:
        asm.add(f)
    return asm.result()


@pytest.mark.parametrize("level", [STANDARD, ROBUST], ids=lambda l: l.name)
def test_layout_regions_are_disjoint(level: ecc.Level) -> None:
    lay = ecc.layout(N, level)
    header = set(lay.header_pos.ravel().tolist())
    region = set(lay.chunk_region.tolist())
    assert len(header) == level.header_copies * ecc.HEADER_BITS
    assert not header & region and header | region == set(range(N))
    a, b = lay.chunk_positions(0, 0), lay.chunk_positions(0, 1)
    assert a.shape == (level.bit_copies, lay.chunk_bits)
    assert len(set(a.ravel().tolist())) == a.size and set(a.ravel().tolist()) <= region
    assert not np.array_equal(a, b)  # copies use different blocks
    assert lay.chunk_bits % 8 == 0


def test_frame_too_small_for_robust() -> None:
    n = 300  # e.g. 160x120
    assert ecc.layout(n, ROBUST).chunk_bytes == 0
    assert ecc.max_payload(n, 1000, ROBUST) == 0
    with pytest.raises(ValueError):
        list(ecc.encode(b"x", n, ROBUST))


@pytest.mark.parametrize("level", [STANDARD, ROBUST], ids=lambda l: l.name)
@pytest.mark.parametrize("size", [1, 100, 3000])
def test_round_trip_clean(level: ecc.Level, size: int) -> None:
    payload = RNG.bytes(size)
    frames = soft_frames(payload, level)
    assert len(frames) == ecc.frames_needed(size, N, level)
    assert assemble(frames, level) == payload


def test_standard_survives_clipping_level_errors() -> None:
    payload = RNG.bytes(2000)
    assert assemble(soft_frames(payload, STANDARD, ber=0.004), STANDARD) == payload


def test_robust_survives_crf23_level_noise() -> None:
    payload = RNG.bytes(600)
    assert assemble(soft_frames(payload, ROBUST, ber=0.20), ROBUST) == payload


def test_robust_survives_dropped_and_reordered_frames() -> None:
    payload = RNG.bytes(600)
    frames = soft_frames(payload, ROBUST, ber=0.1)
    keep = [f for i, f in enumerate(frames) if i % 5 != 2]  # drop 20 %
    RNG.shuffle(keep)
    assert assemble(keep, ROBUST) == payload


def test_whole_chunk_lost_is_repaired_as_erasures() -> None:
    payload = RNG.bytes(2500)
    frames = soft_frames(payload, ROBUST)
    k = len(frames) // ROBUST.frame_copies
    assert k >= 16  # one chunk is then at most 16 bytes of each codeword
    kept = [f for i, f in enumerate(frames) if i % k != 3]  # every copy of chunk 3 lost
    asm = ecc.Assembler(ecc.layout(N, ROBUST))
    for f in kept:
        asm.add(f)
    assert asm.result() == payload
    assert asm.stats["chunks_missing"] == 1


def test_stats_report_diagnostics() -> None:
    payload = RNG.bytes(600)
    asm = ecc.Assembler(ecc.layout(N, ROBUST))
    for f in soft_frames(payload, ROBUST, ber=0.1):
        asm.add(f)
    asm.result()
    assert set(asm.stats) >= {"frames_used", "chunks", "chunks_missing", "chunks_bad_crc",
                              "codewords", "bytes_corrected"}  # fmt: skip
    assert asm.stats["chunks_missing"] == 0


def test_noise_only_raises() -> None:
    asm = ecc.Assembler(ecc.layout(N, STANDARD))
    for _ in range(10):
        asm.add(RNG.uniform(-1, 1, N))
    with pytest.raises(ecc.ExtractionError):
        asm.result()


def test_header_from_other_level_is_rejected() -> None:
    frame = soft_frames(RNG.bytes(50), STANDARD)[0]
    assert ecc.read_header(frame, ecc.layout(N, STANDARD)) == (0, 0)
    assert ecc.read_header(frame, ecc.layout(N, ROBUST)) is None


@pytest.mark.parametrize("level", [STANDARD, ROBUST], ids=lambda l: l.name)
def test_max_payload_is_tight(level: ecc.Level) -> None:
    n_frames = 64
    most = ecc.max_payload(N, n_frames, level)
    assert most > 0
    assert ecc.frames_needed(most, N, level) <= n_frames
    assert ecc.frames_needed(most + 1, N, level) > n_frames


def test_dither_is_fixed_and_in_range() -> None:
    d = ecc.dither(N)
    assert d.shape == (N,) and d.min() >= 0 and d.max() < 2
    assert np.array_equal(d, ecc.dither(N))


def test_filler_bits_differ_between_encodings() -> None:
    a = next(ecc.encode(b"same", N, STANDARD))
    b = next(ecc.encode(b"same", N, STANDARD))
    region = ecc.layout(N, STANDARD).chunk_region
    assert not np.array_equal(a[region], b[region])  # unused blocks get fresh random bits


def test_frames_without_headers_are_assigned_by_correlation() -> None:
    payload = RNG.bytes(600)
    frames = soft_frames(payload, ROBUST, ber=0.15)
    header = ecc.layout(N, ROBUST).header_pos
    for i, f in enumerate(frames):
        if i % 4:  # destroy three of every four frame headers
            f[header] = RNG.uniform(-1, 1, header.shape)
    asm = ecc.Assembler(ecc.layout(N, ROBUST))
    for f in frames:
        asm.add(f)
    assert asm.result() == payload
    assert asm.stats["frames_by_correlation"] > asm.stats["frames_by_header"]


def test_unmodified_frames_after_payload_are_ignored() -> None:
    payload = RNG.bytes(300)
    frames = soft_frames(payload, ROBUST, ber=0.1) + [RNG.uniform(-1, 1, N) for _ in range(40)]
    asm = ecc.Assembler(ecc.layout(N, ROBUST))
    for f in frames:
        asm.add(f)
    assert asm.result() == payload
    assert asm.frames_used == ecc.frames_needed(300, N, ROBUST)

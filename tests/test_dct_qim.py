"""Tests for stego.dct_qim (no compression; the H.264 sweep is in experiments/)."""

import cv2
import numpy as np
import pytest

from metrics.quality import psnr
from stego import dct_qim

RNG = np.random.default_rng(1)


def textured_frame(h: int = 480, w: int = 640) -> np.ndarray:
    """Mid-range frame with gradients and noise, away from 0/255 clipping."""
    yy, xx = np.mgrid[0:h, 0:w]
    base = 128 + 50 * np.sin(xx / 37.0) * np.cos(yy / 23.0)
    frame = np.stack([base, base * 0.9 + 10, base * 0.8 + 20], axis=2)
    frame += RNG.normal(0, 8, frame.shape)
    return np.clip(frame, 0, 255).astype(np.uint8)


FRAME = textured_frame()


def test_dct_matrix_matches_cv2() -> None:
    block = RNG.uniform(0, 255, (8, 8)).astype(np.float32)
    ours = dct_qim._DCT @ block @ dct_qim._DCT.T
    assert np.allclose(ours, cv2.dct(block), atol=1e-3)


def test_capacity() -> None:
    assert dct_qim.capacity((480, 640, 3)) == 4800
    assert dct_qim.capacity((487, 645)) == 60 * 80


@pytest.mark.parametrize("delta", [8.0, 16.0, 24.0])
@pytest.mark.parametrize("coeff", [(2, 3), (3, 2), (1, 2)])
def test_round_trip_full_frame(delta: float, coeff: tuple[int, int]) -> None:
    bits = RNG.integers(0, 2, dct_qim.capacity(FRAME.shape), dtype=np.uint8)
    stego = dct_qim.embed_bits(FRAME, bits, delta, coeff)
    assert stego.dtype == np.uint8 and stego.shape == FRAME.shape
    assert np.array_equal(dct_qim.extract_bits(stego, None, delta, coeff), bits)


def test_partial_payload_leaves_other_blocks_untouched() -> None:
    bits = RNG.integers(0, 2, 100, dtype=np.uint8)
    stego = dct_qim.embed_bits(FRAME, bits)
    assert np.array_equal(dct_qim.extract_bits(stego, 100), bits)
    # Block 100 onwards (row 1, col 20 of an 80-column grid) is unchanged.
    assert np.array_equal(stego[16:, :], FRAME[16:, :])
    assert np.array_equal(stego[8:16, 160:], FRAME[8:16, 160:])


def test_odd_frame_size() -> None:
    frame = textured_frame(250, 333)
    bits = RNG.integers(0, 2, dct_qim.capacity(frame.shape), dtype=np.uint8)
    stego = dct_qim.embed_bits(frame, bits)
    assert np.array_equal(dct_qim.extract_bits(stego), bits)
    assert np.array_equal(stego[248:, :], frame[248:, :])  # partial edge rows untouched


def test_quality_matches_theory() -> None:
    # QIM error is uniform in [-delta, delta] -> pixel MSE ~ delta^2 / (3 * 64).
    delta = 16.0
    bits = RNG.integers(0, 2, dct_qim.capacity(FRAME.shape), dtype=np.uint8)
    stego = dct_qim.embed_bits(FRAME, bits, delta)
    expected = 10 * np.log10(255**2 / (delta**2 / 192))
    assert psnr(FRAME, stego) == pytest.approx(expected, abs=1.5)


def test_input_validation() -> None:
    with pytest.raises(ValueError):
        dct_qim.embed_bits(FRAME, np.zeros(4801, np.uint8))
    with pytest.raises(ValueError):
        dct_qim.embed_bits(FRAME, np.array([0, 2]))
    with pytest.raises(ValueError):
        dct_qim.embed_bits(FRAME, np.array([1]), coeff=(0, 0))
    with pytest.raises(ValueError):
        dct_qim.extract_bits(FRAME, 4801)

"""Tests for metrics.quality."""

import math

import numpy as np
import pytest

from metrics.quality import ber, psnr, ssim

RNG = np.random.default_rng(0)
IMG = RNG.integers(0, 256, (64, 64, 3), dtype=np.uint8)


def test_psnr_identical_is_inf() -> None:
    assert psnr(IMG, IMG) == math.inf


def test_psnr_known_value() -> None:
    a = np.full((8, 8), 100, np.uint8)
    b = a + 1  # MSE = 1
    assert psnr(a, b) == pytest.approx(10 * math.log10(255**2))


def test_ssim_identical_and_degraded() -> None:
    assert ssim(IMG, IMG) == pytest.approx(1.0)
    smooth = np.tile(np.linspace(50, 200, 64, dtype=np.uint8), (64, 1))
    noisy = np.clip(smooth + RNG.integers(-40, 41, smooth.shape), 0, 255).astype(np.uint8)
    assert ssim(smooth, noisy) < 0.9
    assert ssim(IMG[:, :, 0], IMG[:, :, 0]) == pytest.approx(1.0)


def test_ber() -> None:
    assert ber([0, 1, 1, 0], [0, 1, 1, 0]) == 0.0
    assert ber([0, 1, 1, 0], [1, 1, 0, 0]) == 0.5
    assert ber([], []) == 0.0


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        psnr(IMG, IMG[:32])
    with pytest.raises(ValueError):
        ber([0, 1], [0])

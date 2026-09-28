"""Tests for metrics.histogram and metrics.perf."""

import numpy as np
import pytest

from metrics import histogram, perf

RNG = np.random.default_rng(0)


def test_histograms_normalised_per_channel() -> None:
    frames = [RNG.integers(0, 256, (32, 32, 3), dtype=np.uint8) for _ in range(3)]
    h = histogram.histograms(frames)
    assert set(h) == {"Y", "B", "G", "R"}
    assert all(v.shape == (256,) and v.sum() == pytest.approx(1.0) for v in h.values())


def test_histogram_of_constant_frame() -> None:
    frame = np.full((8, 8, 3), (10, 20, 30), np.uint8)
    h = histogram.histograms([frame])
    assert h["B"][10] == 1 and h["G"][20] == 1 and h["R"][30] == 1


def test_distances_identical_and_disjoint() -> None:
    p = np.zeros(256); p[10] = 1
    q = np.zeros(256); q[200] = 1
    assert histogram.chi_square(p, p) == 0
    assert histogram.kl_divergence(p, p) == pytest.approx(0, abs=1e-6)
    assert histogram.intersection(p, p) == pytest.approx(1)
    assert histogram.chi_square(p, q) == pytest.approx(1)
    assert histogram.intersection(p, q) == 0
    assert histogram.kl_divergence(p, q) > 10


def test_small_change_gives_small_distance() -> None:
    p = RNG.random(256); p /= p.sum()
    q = p * (1 + RNG.normal(0, 0.01, 256)); q /= q.sum()
    assert histogram.chi_square(p, q) < 1e-3
    assert histogram.intersection(p, q) > 0.99


def test_roughness_detects_a_comb() -> None:
    smooth = np.exp(-(((np.arange(256) - 128) / 40.0) ** 2))
    comb = smooth.copy()
    comb[::7] *= 3
    assert histogram.roughness(smooth) < 0.01
    assert histogram.roughness(comb) > 10 * histogram.roughness(smooth)
    assert histogram.roughness(np.zeros(256)) == 0


def test_measure_counts_time_cpu_and_memory() -> None:
    def work() -> bytes:
        return bytes(2_000_000) + b"x"

    m = perf.measure(work, runs=3)
    assert m.runs == 3 and m.wall_seconds > 0 and m.cpu_seconds >= 0
    assert m.peak_bytes >= 2_000_000
    assert m.throughput(2_000_000) > 0


def test_measure_rejects_zero_runs() -> None:
    with pytest.raises(ValueError):
        perf.measure(lambda: None, runs=0)

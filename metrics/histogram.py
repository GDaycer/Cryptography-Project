"""Histogram comparison: chi-square distance, KL divergence, intersection."""

from collections.abc import Iterable

import cv2
import numpy as np

CHANNELS = ("Y", "B", "G", "R")
_EPS = 1e-10


def histograms(frames: Iterable[np.ndarray]) -> dict[str, np.ndarray]:
    """Normalised 256-bin histograms of Y (luma) and B, G, R over all ``frames``."""
    counts = {c: np.zeros(256) for c in CHANNELS}
    for frame in frames:
        y = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        for name, plane in zip(CHANNELS, (y, frame[:, :, 0], frame[:, :, 1], frame[:, :, 2])):
            counts[name] += np.bincount(plane.ravel(), minlength=256)
    return {c: h / h.sum() if h.sum() else h for c, h in counts.items()}


def chi_square(p: np.ndarray, q: np.ndarray) -> float:
    """Symmetric chi-square distance: 0.5 * sum((p - q)^2 / (p + q)). 0 = identical."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    return float(0.5 * np.sum((p - q) ** 2 / (p + q + _EPS)))


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Kullback-Leibler divergence D(p || q) in bits; empty bins are smoothed."""
    p = np.asarray(p, float) + _EPS
    q = np.asarray(q, float) + _EPS
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum(p * np.log2(p / q)))


def intersection(p: np.ndarray, q: np.ndarray) -> float:
    """Histogram intersection: sum(min(p, q)) for normalised histograms. 1 = identical."""
    return float(np.minimum(np.asarray(p, float), np.asarray(q, float)).sum())


def roughness(p: np.ndarray) -> float:
    """Bin-to-bin zig-zag of a histogram: mean |p[i] - (p[i-1] + p[i+1]) / 2| relative to the mean bin.

    Natural histograms are smooth (low values). A "comb" of regular spikes
    and dips, such as the one left by stretching limited-range video to
    0-255, gives high values.
    """
    p = np.asarray(p, float)
    if p.size < 3 or p.mean() == 0:
        return 0.0
    return float(np.mean(np.abs(p[1:-1] - (p[:-2] + p[2:]) / 2)) / p.mean())

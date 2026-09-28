"""PSNR, SSIM and BER."""

import numpy as np
from skimage.metrics import structural_similarity


def psnr(original: np.ndarray, modified: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB for 8-bit images; ``inf`` if identical."""
    if original.shape != modified.shape:
        raise ValueError("images must have the same shape")
    mse = np.mean((original.astype(np.float64) - modified.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def ssim(original: np.ndarray, modified: np.ndarray) -> float:
    """Structural similarity for 8-bit grayscale or colour (H, W, C) images."""
    if original.shape != modified.shape:
        raise ValueError("images must have the same shape")
    channel_axis = 2 if original.ndim == 3 else None
    return float(
        structural_similarity(original, modified, data_range=255, channel_axis=channel_axis)
    )


def ber(sent: np.ndarray, received: np.ndarray) -> float:
    """Bit error rate: fraction of positions where the two bit arrays differ."""
    sent, received = np.asarray(sent).ravel(), np.asarray(received).ravel()
    if sent.size != received.size:
        raise ValueError("bit arrays must have the same length")
    if sent.size == 0:
        return 0.0
    return float(np.count_nonzero(sent != received) / sent.size)

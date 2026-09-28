"""DCT + QIM embedding on the Y channel, 1 bit per 8x8 block.

Each frame is converted to YCrCb and the Y plane is split into 8x8 blocks in
raster order. One mid-frequency DCT coefficient per block carries one bit via
Quantization Index Modulation: the coefficient is moved to the nearest point
of the lattice ``(2k + bit) * delta``. Extraction reads the bit back as
``round(c / delta) mod 2``.

Only one coefficient per block changes, so the DCT and its inverse reduce to a
projection onto (and an update along) a single orthonormal DCT-II basis image.
This is exactly what ``cv2.dct`` would give, without transforming all 64
coefficients of every block.
"""

import cv2
import numpy as np

BLOCK = 8

DEFAULT_DELTA = 16.0  # largest step meeting SSIM >= 0.98 at full capacity (build step 3)
DEFAULT_COEFF = (3, 3)  # most robust mid-frequency position in the step 3 sweep


def _dct_matrix(n: int = BLOCK) -> np.ndarray:
    """Orthonormal DCT-II matrix (same convention as ``cv2.dct``)."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    m[0] /= np.sqrt(2.0)
    return m


_DCT = _dct_matrix()


def capacity(shape: tuple[int, ...]) -> int:
    """Number of bits one frame of ``shape`` (H, W[, C]) can carry."""
    return (shape[0] // BLOCK) * (shape[1] // BLOCK)


def _basis(coeff: tuple[int, int]) -> np.ndarray:
    u, v = coeff
    if not (0 <= u < BLOCK and 0 <= v < BLOCK) or (u, v) == (0, 0):
        raise ValueError("coeff must be an AC position inside the 8x8 block")
    return np.outer(_DCT[u], _DCT[v]).astype(np.float32)


def _blocks(y: np.ndarray) -> np.ndarray:
    """View of the top-left block-aligned area of ``y`` as (rows, cols, 8, 8)."""
    rows, cols = y.shape[0] // BLOCK, y.shape[1] // BLOCK
    area = y[: rows * BLOCK, : cols * BLOCK]
    return area.reshape(rows, BLOCK, cols, BLOCK).swapaxes(1, 2)


def _to_y(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame_bgr.astype(np.float32), cv2.COLOR_BGR2YCrCb)


def embed_bits(
    frame_bgr: np.ndarray,
    bits: np.ndarray,
    delta: float = DEFAULT_DELTA,
    coeff: tuple[int, int] = DEFAULT_COEFF,
) -> np.ndarray:
    """Embed ``bits`` into ``frame_bgr`` and return the new uint8 BGR frame.

    Bit ``i`` goes into block ``i`` in raster order; blocks past ``len(bits)``
    are left untouched. ``bits`` must fit in :func:`capacity` blocks.
    """
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    n = bits.size
    if n > capacity(frame_bgr.shape):
        raise ValueError("more bits than blocks in the frame")
    if np.any(bits > 1):
        raise ValueError("bits must be 0 or 1")
    basis = _basis(coeff)

    ycc = _to_y(frame_bgr)
    y = np.ascontiguousarray(ycc[:, :, 0])
    blocks = _blocks(y)  # a view into y
    c = np.einsum("rcij,ij->rc", blocks, basis).ravel()[:n]
    target = 2 * delta * np.round((c - bits * delta) / (2 * delta)) + bits * delta
    shift = np.zeros(blocks.shape[0] * blocks.shape[1], dtype=np.float32)
    shift[:n] = target - c
    blocks += shift.reshape(blocks.shape[:2])[:, :, None, None] * basis
    ycc[:, :, 0] = y

    out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def extract_bits(
    frame_bgr: np.ndarray,
    n_bits: int | None = None,
    delta: float = DEFAULT_DELTA,
    coeff: tuple[int, int] = DEFAULT_COEFF,
) -> np.ndarray:
    """Read ``n_bits`` bits (default: all blocks) from ``frame_bgr``."""
    total = capacity(frame_bgr.shape)
    n = total if n_bits is None else n_bits
    if not 0 <= n <= total:
        raise ValueError("n_bits out of range for this frame")
    basis = _basis(coeff)
    y = np.ascontiguousarray(_to_y(frame_bgr)[:, :, 0])
    c = np.einsum("rcij,ij->rc", _blocks(y), basis).ravel()[:n]
    return (np.rint(c / delta).astype(np.int64) % 2).astype(np.uint8)

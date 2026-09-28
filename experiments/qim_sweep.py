"""Build step 3: does DCT-QIM survive H.264 re-encoding, and at what quality cost?

For every (coefficient, delta) pair, full-capacity random bits are embedded in
every frame of short panning clips made from real photos. Each clip is
re-encoded with libx264 at several CRF values, decoded, and the raw bit error
rate (before any error correction) is measured. PSNR and SSIM are measured
between the original and stego frames, before compression.

Run from the repo root::

    python -m experiments.qim_sweep            # full sweep (a few minutes)
    python -m experiments.qim_sweep --quick    # smaller sweep

Writes ``results/qim_sweep.csv`` (one row per clip and setting) and
``results/qim_sweep_summary.csv`` (averaged over clips) and ``results/qim_sweep.png``.
"""

import argparse
import itertools
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
from skimage import data

from metrics.quality import ber, psnr, ssim
from stego import dct_qim

W, H, FPS = 640, 480, 25
RESULTS = Path("results")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

COEFFS = [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3), (3, 2), (3, 3), (3, 4)]
DELTAS = [8, 12, 16, 20, 24, 32, 40]
CRFS = [18, 23, 28]


def source_images() -> dict[str, np.ndarray]:
    """Real photos from scikit-image plus one synthetic frame, as 640x480 BGR."""
    images = {
        name: cv2.cvtColor(getattr(data, name)(), cv2.COLOR_RGB2BGR)
        for name in ["astronaut", "coffee", "chelsea", "rocket"]
    }
    yy, xx = np.mgrid[0:H, 0:W]
    base = 128 + 60 * np.sin(xx / 41.0) * np.cos(yy / 29.0)
    rng = np.random.default_rng(3)
    synth = np.stack([base, 255 - base, base * 0.5 + 40], axis=2) + rng.normal(0, 6, (H, W, 3))
    images["synthetic"] = np.clip(synth, 0, 255).astype(np.uint8)
    return {k: cv2.resize(v, (W, H), interpolation=cv2.INTER_AREA) for k, v in images.items()}


def panning_clip(image: np.ndarray, n_frames: int) -> list[np.ndarray]:
    """Slow diagonal pan so the encoder sees real motion (P/B frames)."""
    frames = []
    for i in range(n_frames):
        m = np.float32([[1.05, 0, -16 + 1.5 * i], [0, 1.05, -12 + 1.0 * i]])
        frames.append(cv2.warpAffine(image, m, (W, H), borderMode=cv2.BORDER_REFLECT))
    return frames


def h264_round_trip(frames: list[np.ndarray], crf: int) -> list[np.ndarray]:
    """Encode frames with libx264 (yuv420p, preset medium) and decode them again."""
    encode = [
        FFMPEG, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-f", "h264", "-",
    ]  # fmt: skip
    stream = subprocess.run(encode, input=b"".join(f.tobytes() for f in frames),
                            capture_output=True, check=True).stdout  # fmt: skip
    decode = [FFMPEG, "-loglevel", "error", "-f", "h264", "-i", "-",
              "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]  # fmt: skip
    raw = subprocess.run(decode, input=stream, capture_output=True, check=True).stdout
    out = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    assert len(out) == len(frames), "decoder dropped frames"
    return list(out)


def _ber_row(per_frame: list[float]) -> dict:
    """Frame 0 of an x264 stream is always an I-frame; the rest are P/B frames."""
    return {"ber": np.mean(per_frame), "ber_iframe": per_frame[0],
            "ber_pb": np.mean(per_frame[1:]), "ber_worst_frame": np.max(per_frame)}  # fmt: skip


def run_clip(name: str, image: np.ndarray, coeffs: list, deltas: list, crfs: list,
             n_frames: int, seed: int) -> list[dict]:  # fmt: skip
    """Sweep every (coeff, delta, crf) on one clip."""
    rng = np.random.default_rng(seed)
    frames = panning_clip(image, n_frames)
    n_bits = dct_qim.capacity((H, W))
    rows = []
    for coeff, delta in itertools.product(coeffs, deltas):
        bits = [rng.integers(0, 2, n_bits, dtype=np.uint8) for _ in frames]
        stego = [dct_qim.embed_bits(f, b, delta, coeff) for f, b in zip(frames, bits)]
        base = {
            "clip": name,
            "coeff": f"{coeff[0]},{coeff[1]}",
            "delta": delta,
            "psnr_db": np.mean([psnr(f, s) for f, s in zip(frames, stego)]),
            "ssim": np.mean([ssim(f, s) for f, s in zip(frames, stego)]),
        }
        per_frame = [ber(b, dct_qim.extract_bits(s, None, delta, coeff))
                     for b, s in zip(bits, stego)]  # fmt: skip
        rows.append({**base, "crf": "none", **_ber_row(per_frame)})
        for crf in crfs:
            decoded = h264_round_trip(stego, crf)
            per_frame = [ber(b, dct_qim.extract_bits(d, None, delta, coeff))
                         for b, d in zip(bits, decoded)]  # fmt: skip
            rows.append({**base, "crf": str(crf), **_ber_row(per_frame)})
        print(f"{name:10s} coeff={base['coeff']} delta={delta:>2}  "
              f"PSNR={base['psnr_db']:.1f}  BER@CRF{crfs[-1]}={rows[-1]['ber']:.4f}", flush=True)  # fmt: skip
    return rows


def run(coeffs: list, deltas: list, crfs: list, n_frames: int) -> pd.DataFrame:
    """Run the sweep (one worker process per clip); one row per (clip, coeff, delta, crf)."""
    images = source_images()
    with ProcessPoolExecutor() as pool:
        futures = [pool.submit(run_clip, name, img, coeffs, deltas, crfs, n_frames, seed)
                   for seed, (name, img) in enumerate(images.items())]  # fmt: skip
        rows = [row for fut in futures for row in fut.result()]
    return pd.DataFrame(rows)


SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]  # validated categorical slots 1-3
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def plot(summary: pd.DataFrame, coeffs: list[str], path: Path) -> None:
    """PSNR and SSIM vs delta, then P/B-frame BER vs delta at each CRF, one panel each."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    crfs = [c for c in summary["crf"].unique() if c != "none"]
    fig, axes = plt.subplots(1, 2 + len(crfs), figsize=(3.6 * (2 + len(crfs)), 3.8),
                             gridspec_kw={"wspace": 0.28})  # fmt: skip
    for ax in axes:
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK_MUTED)
        ax.tick_params(colors=INK_MUTED, labelsize=9)
        ax.set_xlabel("Step size Δ", color=INK_MUTED, fontsize=9)

    clean = summary[summary["crf"] == "none"].groupby("delta")[["psnr_db", "ssim"]].mean()
    for ax, col, target, unit in [(axes[0], "psnr_db", 40, "dB"), (axes[1], "ssim", 0.98, "")]:
        ax.plot(clean.index, clean[col], color=INK, linewidth=2, marker="o", markersize=5)
        ax.axhline(target, color=INK_MUTED, linewidth=1, linestyle="--")
        ax.annotate(f"target {target:g} {unit}".rstrip(), (clean.index.min(), target),
                    xytext=(0, -11), textcoords="offset points", fontsize=8, color=INK_MUTED)  # fmt: skip
    axes[0].set_title("Quality cost: PSNR (dB)", loc="left", fontsize=10, color=INK)
    axes[1].set_title("Quality cost: SSIM", loc="left", fontsize=10, color=INK)

    for ax, crf in zip(axes[2:], crfs):
        rows = summary[summary["crf"] == crf]
        for color, coeff in zip(SERIES_COLORS, coeffs):
            s = rows[rows["coeff"] == coeff].sort_values("delta")
            ax.plot(s["delta"], s["ber_pb"], color=color, linewidth=2, marker="o", markersize=5,
                    markeredgecolor="white", markeredgewidth=1, label=f"coeff ({coeff})")  # fmt: skip
        ax.set_ylim(0, 0.52)
        ax.axhline(0.5, color=INK_MUTED, linewidth=1, linestyle=":")
        ax.set_title(f"P/B-frame BER after H.264 CRF {crf}", loc="left", fontsize=10, color=INK)
    axes[2].annotate("0.5 = random guessing", (clean.index.min(), 0.5), xytext=(0, 3),
                     textcoords="offset points", fontsize=8, color=INK_MUTED)  # fmt: skip
    axes[-1].legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    fig.suptitle("DCT-QIM, 1 bit per 8×8 block: raw bit error rate before error correction",
                 x=0.01, ha="left", fontsize=11, color=INK)  # fmt: skip
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plotted_coeffs(summary: pd.DataFrame, crf: str = "23") -> list[str]:
    """The current default coefficient plus the two most robust others at ``crf``."""
    default = f"{dct_qim.DEFAULT_COEFF[0]},{dct_qim.DEFAULT_COEFF[1]}"
    ranked = summary[summary["crf"] == crf].groupby("coeff")["ber_pb"].mean().sort_values()
    others = [c for c in ranked.index if c != default][:2]
    return [c for c in [*others, default] if c in ranked.index]


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="fewer settings and frames")
    parser.add_argument("--plot-only", action="store_true", help="redraw the PNG from the CSV")
    args = parser.parse_args()
    if args.quick:
        coeffs, deltas, n_frames = [(2, 3), (3, 2)], [12, 24, 32], 6
    else:
        coeffs, deltas, n_frames = COEFFS, DELTAS, 12

    RESULTS.mkdir(exist_ok=True)
    if args.plot_only:
        summary = pd.read_csv(RESULTS / "qim_sweep_summary.csv", dtype={"crf": str})
    else:
        start = time.perf_counter()
        df = run(coeffs, deltas, CRFS, n_frames)
        df.to_csv(RESULTS / "qim_sweep.csv", index=False)
        summary = (
            df.groupby(["coeff", "delta", "crf"], as_index=False)
            .agg(psnr_db=("psnr_db", "mean"), ssim=("ssim", "mean"), ber=("ber", "mean"),
                 ber_iframe=("ber_iframe", "mean"), ber_pb=("ber_pb", "mean"),
                 ber_worst_clip=("ber", "max"), ber_worst_frame=("ber_worst_frame", "max"))  # fmt: skip
        )
        summary.to_csv(RESULTS / "qim_sweep_summary.csv", index=False)
        print(f"\n{len(df)} rows in {time.perf_counter() - start:.0f}s -> {RESULTS}/qim_sweep*.csv")
    plot(summary, plotted_coeffs(summary), RESULTS / "qim_sweep.png")
    print(f"chart -> {RESULTS}/qim_sweep.png")


if __name__ == "__main__":
    main()

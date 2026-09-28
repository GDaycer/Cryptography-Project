"""Test e: visual quality. Original vs stego frame by frame; crypto time vs embedding time."""

import tempfile
from pathlib import Path

import pandas as pd

from core import pipeline
from crypto.ciphers import Algorithm
from scenarios.a_accuracy import PASSWORD, random_text
from scenarios.base import SERIES, Progress, ScenarioResult, figure, ignore_progress, target_line, title
from stego.ecc import Level

PSNR_TARGET, SSIM_TARGET = 40.0, 0.95


def run(
    video: Path,
    level: Level = pipeline.ROBUST,
    text_bytes: int = 500,
    algorithm: Algorithm = Algorithm.AES_256_GCM,
    progress: Progress = ignore_progress,
) -> ScenarioResult:
    """Hide ``text_bytes`` of text and measure every modified frame."""
    with tempfile.TemporaryDirectory() as tmp:
        res = pipeline.encode(video, random_text(text_bytes, 11), PASSWORD, algorithm,
                              Path(tmp) / "s.avi", level, progress=progress, detailed=True)  # fmt: skip
    table = pd.DataFrame(res.frame_stats)
    summary = pd.DataFrame([{
        "frames_modified": res.frames_modified, "frames_total": res.frames_total,
        "psnr_mean_db": table["psnr_db"].mean(), "psnr_min_db": table["psnr_db"].min(),
        "ssim_mean": table["ssim"].mean(), "ssim_min": table["ssim"].min(),
        "ber_mean": table["ber"].mean(),
        "crypto_s": res.crypto_seconds, "embed_s": res.embed_seconds,
    }]).round(4)  # fmt: skip
    s = summary.iloc[0]
    passed = bool(s.psnr_mean_db >= PSNR_TARGET and s.ssim_mean >= SSIM_TARGET)
    verdict = (f"Mean PSNR {s.psnr_mean_db:.1f} dB (target ≥ {PSNR_TARGET:g}), mean SSIM {s.ssim_mean:.3f} "
               f"(target ≥ {SSIM_TARGET}), extraction BER {s.ber_mean:.2%} over {res.frames_modified} "
               f"modified frames. Encryption {s.crypto_s * 1e3:.0f} ms vs embedding {s.embed_s:.1f} s.")  # fmt: skip
    return ScenarioResult("e", "Visual quality", table.round(5), verdict, passed,
                          {"per_frame": _per_frame(table), "timing": _timing(res)},
                          {"summary": summary})  # fmt: skip


def _per_frame(table: pd.DataFrame):  # noqa: ANN202
    fig, axes = figure(2, width=5.4, height=3.4)
    for ax, col, target, label in [(axes[0], "psnr_db", PSNR_TARGET, "PSNR (dB)"),
                                   (axes[1], "ssim", SSIM_TARGET, "SSIM")]:  # fmt: skip
        ax.plot(table["frame"], table[col], color=SERIES[0], linewidth=2, marker="o", markersize=3)
        target_line(ax, target, f"target {target:g}")
        ax.set_xlabel("frame")
        low = min(target, float(table[col].min()))
        ax.set_ylim(low - (2 if col == "psnr_db" else 0.01), None)
        title(ax, f"{label} per modified frame")
    return fig


def _timing(res: pipeline.EncodeResult):  # noqa: ANN202
    fig, (ax,) = figure(1, width=6, height=2.2)
    labels = ["Encryption (Argon2id + AEAD)", "Embedding (ECC + DCT-QIM + video I/O)"]
    values = [res.crypto_seconds, res.embed_seconds]
    ax.barh([1, 0], values, color=[SERIES[1], SERIES[0]], height=0.55)
    ax.set_yticks([1, 0], labels, fontsize=8)
    for y, v in zip([1, 0], values):
        ax.annotate(f"{v:.2f} s", (v, y), xytext=(4, -3), textcoords="offset points", fontsize=8)
    ax.set_xlim(0, max(values) * 1.25)
    ax.set_xlabel("seconds")
    title(ax, "Where the time goes")
    return fig

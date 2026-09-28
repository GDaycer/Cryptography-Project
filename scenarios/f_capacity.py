"""Test f: capacity. Sweep payload fill (10-100 %) and Δ; quality against payload size.

Each modified frame is changed the same way whatever the payload, so quality
per modified frame depends only on Δ. A larger payload modifies more frames,
so whole-video quality (averaged over all frames, unmodified ones included)
falls as the payload grows. Both are reported.
"""

import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from core import pipeline
from crypto.errors import DecryptionError
from metrics.quality import ssim
from scenarios.a_accuracy import PASSWORD, random_text
from scenarios.base import SERIES, Progress, ScenarioResult, figure, ignore_progress, target_line, title
from scenarios.e_visual_quality import PSNR_TARGET, SSIM_TARGET
from stego import dct_qim, ecc, video_io
from stego.ecc import Level

DELTAS = (16, 26, 32, 40)
FILLS = (0.1, 0.25, 0.5, 0.75, 1.0)
SSIM_SAMPLE = 8  # modified frames sampled for SSIM (it is slow)


def run(
    video: Path,
    level: Level = pipeline.ROBUST,
    deltas: tuple[int, ...] = DELTAS,
    fills: tuple[float, ...] = FILLS,
    progress: Progress = ignore_progress,
) -> ScenarioResult:
    """Encode at every (Δ, fill) and measure quality; check the text still decodes."""
    original = list(video_io.read_frames(video))
    max_container = ecc.max_payload(dct_qim.capacity(original[0].shape), len(original), level)
    rows = []
    cases = [(d, f) for d in deltas for f in fills]
    with tempfile.TemporaryDirectory() as tmp:
        for i, (delta, fill) in enumerate(cases):
            progress(i / len(cases), f"Δ = {delta}, {fill:.0%} full")
            text = _text_for_container(int(max_container * fill), seed=i)
            res = pipeline.encode(video, text, PASSWORD, output=Path(tmp) / "s.avi", level=level, delta=delta)
            stego = list(video_io.read_frames(res.output))
            mse = [np.mean((a.astype(float) - b.astype(float)) ** 2) for a, b in zip(original, stego)]
            sample = np.linspace(0, res.frames_modified - 1, min(SSIM_SAMPLE, res.frames_modified)).astype(int)
            ssim_mod = float(np.mean([ssim(original[k], stego[k]) for k in sample]))
            try:
                ok = pipeline.decode(res.output, PASSWORD) == text
            except DecryptionError:
                ok = False
            share = res.frames_modified / res.frames_total
            rows.append({"delta": delta, "fill_target": fill, "container_bytes": res.container_bytes,
                         "fill_actual": res.container_bytes / max_container,
                         "frames_modified": res.frames_modified,
                         "psnr_modified_db": res.psnr_db, "ssim_modified": ssim_mod,
                         "psnr_video_db": 10 * np.log10(255**2 / max(np.mean(mse), 1e-12)),
                         "ssim_video": share * ssim_mod + (1 - share),
                         "decoded": ok})  # fmt: skip
    progress(1.0, "Done")
    table = pd.DataFrame(rows)
    table["meets_targets"] = (table["psnr_modified_db"] >= PSNR_TARGET) & (table["ssim_modified"] >= SSIM_TARGET)
    ok = table[table["meets_targets"] & table["decoded"]]
    if len(ok):
        best = ok.sort_values(["container_bytes", "delta"], ascending=[False, False]).iloc[0]
        verdict = (f"Largest payload meeting PSNR ≥ {PSNR_TARGET:g} dB and SSIM ≥ {SSIM_TARGET} on every "
                   f"modified frame: {int(best.container_bytes):,} bytes (container) at Δ = {int(best.delta)}, "
                   f"{level.name} level. Δ values meeting the targets: "
                   f"{', '.join(str(d) for d in sorted(set(ok['delta'])))}.")  # fmt: skip
    else:
        verdict = "No tested setting met the quality targets."
    return ScenarioResult("f", "Capacity", table.round(4), verdict, bool(len(ok)), {"quality_vs_payload": _chart(table)})


def _text_for_container(target: int, seed: int) -> str:
    """Longest random text whose container (54 bytes + zlib output) fits in ``target`` bytes."""
    lo, hi = 1, max(2, target * 2)
    while lo < hi:  # binary search on the text length
        mid = (lo + hi + 1) // 2
        if 54 + len(zlib.compress(random_text(mid, seed).encode(), 9)) <= target:
            lo = mid
        else:
            hi = mid - 1
    return random_text(lo, seed)


def _chart(table: pd.DataFrame):  # noqa: ANN202
    fig, axes = figure(2, width=5.4, height=3.6)
    colors = SERIES + ["#e87ba4", "#4a3aa7"]
    for ax, col, target, label in [(axes[0], "psnr_video_db", PSNR_TARGET, "PSNR (dB)"),
                                   (axes[1], "ssim_video", SSIM_TARGET, "SSIM")]:  # fmt: skip
        for color, (delta, rows) in zip(colors, table.groupby("delta")):
            ax.plot(rows["container_bytes"], rows[col], color=color, linewidth=2, marker="o", markersize=5,
                    label=f"Δ = {delta}")  # fmt: skip
        target_line(ax, target, f"target {target:g} (per modified frame)")
        ax.set_xlabel("hidden payload (bytes)")
        title(ax, f"Whole-video {label} vs payload")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    return fig

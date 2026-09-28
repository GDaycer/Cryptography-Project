"""Test g: histograms. Y and RGB histograms of original vs stego frames.

As a yardstick for "statistically suspicious", the same distances are
computed between the original and a mild re-encode of it (H.264 CRF 18),
a change nobody would consider suspicious.

The table also reports each histogram's roughness. Frames decoded from H.264
store luma in 16-235 and stretch it to 0-255, which leaves a regular "comb"
of spikes and dips. Embedding smooths the comb, which a histogram-based
detector can notice even though the histograms look the same.
"""

import tempfile
from pathlib import Path

import pandas as pd

from core import pipeline
from metrics import histogram
from scenarios.a_accuracy import PASSWORD, random_text
from scenarios.base import INK_MUTED, SERIES, Progress, ScenarioResult, figure, ignore_progress, title
from stego import video_io
from stego.ecc import Level


def run(
    video: Path,
    level: Level = pipeline.ROBUST,
    fill: float = 1.0,
    progress: Progress = ignore_progress,
) -> ScenarioResult:
    """Hide a message filling ``fill`` of the capacity and compare histograms of the modified frames."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        limit = pipeline.max_text_bytes(video, level)
        progress(0.0, "Hiding the message")
        res = pipeline.encode(video, random_text(max(1, int(limit * fill)), 3), PASSWORD,
                              output=tmp / "s.avi", level=level)  # fmt: skip
        n = res.frames_modified
        progress(0.5, "Re-encoding the original for the baseline")
        video_io.reencode_h264(video, tmp / "baseline.mp4", 18)
        progress(0.7, "Computing histograms")
        orig = histogram.histograms(_first(video, n))
        stego = histogram.histograms(_first(res.output, n))
        base = histogram.histograms(_first(tmp / "baseline.mp4", n))
    rows = []
    for c in histogram.CHANNELS:
        rows.append({"channel": c,
                     "chi_square": histogram.chi_square(orig[c], stego[c]),
                     "kl_divergence_bits": histogram.kl_divergence(orig[c], stego[c]),
                     "intersection": histogram.intersection(orig[c], stego[c]),
                     "baseline_chi_square": histogram.chi_square(orig[c], base[c]),
                     "baseline_kl_divergence_bits": histogram.kl_divergence(orig[c], base[c]),
                     "baseline_intersection": histogram.intersection(orig[c], base[c]),
                     "roughness_original": histogram.roughness(orig[c]),
                     "roughness_stego": histogram.roughness(stego[c]),
                     "roughness_baseline": histogram.roughness(base[c])})  # fmt: skip
    progress(1.0, "Done")
    table = pd.DataFrame(rows)
    within = table["chi_square"] <= table["baseline_chi_square"]
    passed = bool(within.all() and (table["intersection"] >= 0.95).all())
    verdict = (f"Over {n} modified frames: intersection {table['intersection'].min():.3f}–"
               f"{table['intersection'].max():.3f}; chi-square below the CRF 18 re-encode baseline "
               f"in {int(within.sum())} of {len(table)} channels.")  # fmt: skip
    y = table.set_index("channel").loc["Y"]
    if y.roughness_stego < 0.7 * y.roughness_original:
        verdict += (f" Main cause: the original's Y histogram has a comb from H.264's limited range "
                    f"(roughness {y.roughness_original:.2f}, re-encode {y.roughness_baseline:.2f}); embedding "
                    f"smooths it to {y.roughness_stego:.2f}. Invisible, but a histogram-based detector could "
                    "notice it.")  # fmt: skip
    return ScenarioResult("g", "Histogram", table.round(6), verdict, passed, {"overlay": _chart(orig, stego)})


def _first(path: Path, n: int):  # noqa: ANN202
    for i, frame in enumerate(video_io.read_frames(path)):
        if i >= n:
            return
        yield frame


def _chart(orig: dict, stego: dict):  # noqa: ANN202
    fig, axes = figure(4, width=3.6, height=3.0)
    for ax, c in zip(axes, histogram.CHANNELS):
        ax.plot(orig[c], color=INK_MUTED, linewidth=2, label="original")
        ax.plot(stego[c], color=SERIES[0], linewidth=1, label="stego")
        ax.set_xlim(0, 255)
        ax.set_xlabel("value")
        ax.set_yticks([])
        title(ax, f"{c} histogram")
    axes[0].legend(frameon=False, fontsize=8)
    return fig

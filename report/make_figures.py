"""Column-width versions of the test charts for the report.

The Tests tab exports charts sized for the screen. A two-column IEEE page
needs narrower charts with readable 7-8 pt text, so this script redraws
tests a, c, d, e, f and g from the exported CSV files in the same colours,
plus an example of an original and a stego frame. Test h's figure
(figures/fig_h_keys.png) is the chart the Tests tab exports, used as is in a
full-width figure.

Usage: python report/make_figures.py [results_dir]  (default: results)
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenarios.base import GRID, INK, INK_MUTED, SERIES, style  # noqa: E402

OUT = Path(__file__).parent / "figures"
COL = 3.45  # IEEE column width in inches
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": GRID})  # fmt: skip
EXTRA = "#e87ba4"  # fourth series colour, as in the app's test f chart


def axes(rows: int, cols: int = 1, height: float = 1.55):  # noqa: ANN201
    fig, axs = plt.subplots(rows, cols, figsize=(COL, height * rows), squeeze=False)
    for ax in axs.ravel():
        style(ax)
        ax.tick_params(labelsize=6.5)
        ax.xaxis.label.set_color(INK_MUTED)
        ax.yaxis.label.set_color(INK_MUTED)
    return fig, axs


def target(ax, value: float, label: str) -> None:  # noqa: ANN001
    ax.axhline(value, color=INK_MUTED, linewidth=0.8, linestyle="--")
    ax.annotate(label, (0.01, value), xycoords=("axes fraction", "data"), xytext=(0, 2),
                textcoords="offset points", fontsize=6, color=INK_MUTED)  # fmt: skip


def title(ax, text: str) -> None:  # noqa: ANN001
    ax.set_title(text, loc="left", color=INK)


def save(fig, name: str) -> None:  # noqa: ANN001
    fig.tight_layout(pad=0.3, h_pad=0.6)
    fig.savefig(OUT / name, dpi=300, facecolor="white")
    plt.close(fig)


def accuracy(res: Path) -> None:
    from matplotlib.colors import ListedColormap

    from scenarios.base import GOOD, CRITICAL

    t = pd.read_csv(res / "test_a_accuracy.csv")
    rows = list(dict.fromkeys(zip(t["format"], t["cipher"])))
    cols = list(dict.fromkeys(t["payload"]))
    ok = [[(t[(t["format"] == f) & (t["cipher"] == c) & (t["payload"] == p)]["result"] == "pass").all()
           for p in cols] for f, c in rows]  # fmt: skip
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    ax.imshow(ok, cmap=ListedColormap([CRITICAL, GOOD]), vmin=0, vmax=1, aspect="auto")
    for i, r in enumerate(ok):
        for j, v in enumerate(r):
            ax.text(j, i, "pass" if v else "fail", ha="center", va="center", color="white", fontsize=6.5)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), [f"{f} · {c}" for f, c in rows])
    ax.tick_params(which="both", length=0, labelsize=6.5)
    ax.set_xticks([x + 0.5 for x in range(len(cols) - 1)], minor=True)
    ax.set_yticks([y + 0.5 for y in range(len(rows) - 1)], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    for side in ax.spines.values():
        side.set_visible(False)
    save(fig, "fig_a_matrix.png")


def incorrect_key(res: Path) -> None:
    t = pd.read_csv(res / "test_c_incorrect_key.csv")
    fig, axs = axes(1, height=1.9)
    ax = axs[0, 0]
    y = range(len(t))[::-1]
    colors = [SERIES[2] if e == "text" else SERIES[0] for e in t["expected"]]
    ax.barh(list(y), t["avg_response_time_s"], xerr=t["response_time_std_s"], color=colors, height=0.6,
            error_kw={"elinewidth": 0.8, "ecolor": INK_MUTED})  # fmt: skip
    for yi, v in zip(y, t["avg_response_time_s"]):
        ax.annotate(f"{v:.2f} s", (v, yi), xytext=(8, 0), textcoords="offset points", va="center", fontsize=6)
    ax.set_yticks(list(y), t["case"])
    ax.set_xlabel("decode time (s), mean ± std")
    ax.set_xlim(0, t["avg_response_time_s"].max() * 1.25)
    ax.grid(axis="y", visible=False)
    save(fig, "fig_c_response_time.png")


def perf(res: Path) -> None:
    t = pd.read_csv(res / "test_d_performance.csv")
    fig, axs = axes(1, height=2.0)
    ax = axs[0, 0]
    for color, (cipher, rows) in zip(SERIES, t.groupby("cipher", sort=False)):
        for op, ls in (("encrypt", "-"), ("decrypt", "--")):
            r = rows[rows["operation"] == op]
            ax.plot(r["bytes"], r["throughput_MB_per_s"], color=color, linestyle=ls, linewidth=1.4, marker="o",
                    markersize=3, label=f"{cipher}, {op}")  # fmt: skip
    ax.set_xscale("log")
    ax.set_xticks(sorted(set(t["bytes"])), list(dict.fromkeys(t["payload"])))
    ax.minorticks_off()
    ax.set_xlabel("payload size")
    ax.set_ylabel("throughput (MB/s)")
    ax.set_ylim(bottom=0)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=SERIES[0], linewidth=1.4, label="AES-256-GCM"),
               Line2D([], [], color=INK_MUTED, linewidth=1.2, label="encrypt"),
               Line2D([], [], color=SERIES[1], linewidth=1.4, label="ChaCha20-Poly1305"),
               Line2D([], [], color=INK_MUTED, linewidth=1.2, linestyle="--", label="decrypt")]  # fmt: skip
    ax.legend(handles=handles, frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=2.2,
              columnspacing=1.2)  # fmt: skip
    save(fig, "fig_d_throughput.png")


def quality(res: Path) -> None:
    t = pd.read_csv(res / "test_e_visual_quality.csv")
    fig, axs = axes(2, height=1.3)
    for ax, col, lim, tgt, lab in ((axs[0, 0], "psnr_db", (39, 44), 40, "PSNR (dB)"),
                                   (axs[1, 0], "ssim", (0.94, 0.98), 0.95, "SSIM")):  # fmt: skip
        ax.plot(t["frame"], t[col], color=SERIES[0], linewidth=1, marker="o", markersize=1.5)
        ax.set_ylim(*lim)
        ax.set_ylabel(lab)
        target(ax, tgt, f"target {tgt}")
    axs[1, 0].set_xlabel("modified frame")
    save(fig, "fig_e_per_frame.png")


def timing(res: Path) -> None:
    t = pd.read_csv(res / "test_e_visual_quality_summary.csv").iloc[0]
    if "crypto_s" not in t:  # test e no longer exports timings; keep the existing figure
        return
    fig, axs = axes(1, height=1.05)
    ax = axs[0, 0]
    labels = ["Encryption\n(Argon2id + AEAD)", "Embedding\n(ECC + DCT-QIM + video I/O)"]
    values = [t["crypto_s"], t["embed_s"]]
    ax.barh([1, 0], values, color=[SERIES[1], SERIES[0]], height=0.55)
    for y, v in zip([1, 0], values):
        ax.annotate(f"{v:.2f} s", (v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=6.5)
    ax.set_yticks([1, 0], labels)
    ax.set_xlim(0, max(values) * 1.3)
    ax.set_xlabel("seconds")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_e_timing.png")


def capacity(res: Path) -> None:
    t = pd.read_csv(res / "test_f_capacity.csv")
    fig, axs = axes(2, height=1.55)
    colors = SERIES + [EXTRA]
    for ax, col, tgt, lab in ((axs[0, 0], "psnr_video_db", 40, "whole-video PSNR (dB)"),
                              (axs[1, 0], "ssim_video", 0.95, "whole-video SSIM")):  # fmt: skip
        for color, (delta, rows) in zip(colors, t.groupby("delta")):
            ax.plot(rows["container_bytes"], rows[col], color=color, linewidth=1.4, marker="o", markersize=3,
                    label=f"Δ = {delta}")  # fmt: skip
        target(ax, tgt, f"target {tgt} (per modified frame)")
        ax.set_ylabel(lab)
    axs[0, 0].legend(frameon=False, ncols=4, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.5,
                     columnspacing=1.0)  # fmt: skip
    axs[1, 0].set_xlabel("hidden payload (bytes)")
    save(fig, "fig_f_capacity.png")


def histograms() -> None:
    """Recompute the test g histograms (full Robust capacity, built-in MP4 sample)."""
    import tempfile

    from core import pipeline
    from metrics import histogram
    from scenarios import samples
    from scenarios.a_accuracy import PASSWORD, random_text
    from stego import video_io

    video = samples.ensure()["MP4"]
    with tempfile.TemporaryDirectory() as tmp:
        res = pipeline.encode(video, random_text(pipeline.max_text_bytes(video), 3), PASSWORD,
                              output=Path(tmp) / "s.avi")  # fmt: skip
        n = res.frames_modified
        first = lambda p: (f for i, f in zip(range(n), video_io.read_frames(p)))  # noqa: E731
        orig, stego = histogram.histograms(first(video)), histogram.histograms(first(res.output))
    fig, axs = axes(2, 2, height=1.25)
    for ax, c in zip(axs.ravel(), histogram.CHANNELS):
        ax.plot(orig[c], color=INK_MUTED, linewidth=1.2, label="original")
        ax.plot(stego[c], color=SERIES[0], linewidth=0.6, label="stego")
        ax.set_xlim(0, 255)
        ax.set_yticks([])
        title(ax, f"{c} histogram")
    axs[0, 0].legend(frameon=False, loc="upper right", handlelength=1.2)
    save(fig, "fig_g_histograms.png")


def example() -> None:
    """Original vs stego frame (a message hidden at the Robust level) and a zoomed crop of the stego frame."""
    import tempfile

    import cv2

    from core import pipeline
    from scenarios import samples
    from stego import video_io

    video = samples.ensure()["MP4"]
    with tempfile.TemporaryDirectory() as tmp:
        res = pipeline.encode(video, "Meet me at the library at 5 pm.", "correct horse", output=Path(tmp) / "s.avi")
        stego = next(video_io.read_frames(res.output))
    orig = next(video_io.read_frames(video))
    from metrics.quality import psnr, ssim

    diff = abs(orig.astype(int) - stego.astype(int)).max(axis=2)
    print(f"example frame: PSNR {psnr(orig, stego):.1f} dB, SSIM {ssim(orig, stego):.3f}, "
          f"max change {diff.max()}, mean change {diff.mean():.1f}")  # fmt: skip
    rgb = lambda f: cv2.cvtColor(f, cv2.COLOR_BGR2RGB)  # noqa: E731
    fig = plt.figure(figsize=(COL, 3.0))
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.05])
    panels = [(fig.add_subplot(grid[0, :2]), rgb(orig), "(a) original frame"),
              (fig.add_subplot(grid[0, 2:]), rgb(stego), "(b) stego frame"),
              (fig.add_subplot(grid[1, 1:3]), rgb(stego[200:280, 260:380]), "(c) stego frame, 4× zoom")]  # fmt: skip
    for ax, img, text in panels:
        ax.imshow(img, interpolation="nearest")
        ax.set_title(text, loc="left", color=INK)
        ax.axis("off")
    fig.tight_layout(pad=0.2, h_pad=0.6, w_pad=0.4)
    fig.savefig(OUT / "fig_example_frame.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    accuracy(results)
    incorrect_key(results)
    perf(results)
    quality(results)
    timing(results)
    capacity(results)
    histograms()
    example()

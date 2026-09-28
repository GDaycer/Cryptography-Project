"""Shared pieces of the test scenarios: the result type, export and chart style."""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

RESULTS = Path("results")

Progress = Callable[[float, str], None]

# Validated categorical slots (see the dataviz palette): series 1-3.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
GOOD, CRITICAL, WARNING = "#0ca30c", "#d03b3b", "#fab219"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def ignore_progress(fraction: float, stage: str) -> None:
    """Default progress callback."""


@dataclass
class ScenarioResult:
    """Outcome of one test scenario: a table, charts and a one-line verdict."""

    key: str  # "a" ... "g"
    title: str
    table: pd.DataFrame
    verdict: str
    passed: bool | None = None  # None when the test has no pass/fail criterion
    figures: dict[str, Figure] = field(default_factory=dict)
    extra_tables: dict[str, pd.DataFrame] = field(default_factory=dict)

    def save(self, out_dir: Path = RESULTS) -> list[Path]:
        """Write the tables as CSV and the charts as PNG; return the paths."""
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"test_{self.key}_{_slug(self.title)}"
        paths = [out_dir / f"{stem}.csv"]
        self.table.to_csv(paths[0], index=False)
        for name, table in self.extra_tables.items():
            paths.append(out_dir / f"{stem}_{_slug(name)}.csv")
            table.to_csv(paths[-1], index=False)
        for name, fig in self.figures.items():
            paths.append(out_dir / f"{stem}_{_slug(name)}.png")
            fig.savefig(paths[-1], dpi=150, bbox_inches="tight", facecolor="white")
        return paths


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def figure(ncols: int = 1, width: float = 5.0, height: float = 3.6) -> tuple[Figure, list]:
    """A white figure with ``ncols`` styled axes side by side."""
    fig, axes = plt.subplots(1, ncols, figsize=(width * ncols, height), squeeze=False)
    axes = list(axes[0])
    for ax in axes:
        style(ax)
    fig.set_facecolor("white")
    return fig, axes


def style(ax) -> None:  # noqa: ANN001 - matplotlib Axes
    """Recessive grid and axes, muted tick labels."""
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    ax.xaxis.label.set_color(INK_MUTED)
    ax.yaxis.label.set_color(INK_MUTED)


def title(ax, text: str) -> None:  # noqa: ANN001
    """Left-aligned axes title in ink."""
    ax.set_title(text, loc="left", fontsize=10, color=INK)


def target_line(ax, value: float, label: str, horizontal: bool = True) -> None:  # noqa: ANN001
    """Dashed reference line with a small muted label."""
    if horizontal:
        ax.axhline(value, color=INK_MUTED, linewidth=1, linestyle="--")
        ax.annotate(label, (0.01, value), xycoords=("axes fraction", "data"), xytext=(0, 3),
                    textcoords="offset points", fontsize=8, color=INK_MUTED)  # fmt: skip
    else:
        ax.axvline(value, color=INK_MUTED, linewidth=1, linestyle="--")

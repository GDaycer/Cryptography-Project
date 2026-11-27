"""Test b: degradation. Re-encode, drop frames or flip bytes; measure BER and recovery.

BER before error correction compares every block's bit in the degraded video
with the clean stego video (modified frames only). BER after combining
compares the chunk bits after all copies are soft-combined, before
Reed-Solomon. The difference shows how much of the robustness comes from
repetition and voting; the final column shows whether Reed-Solomon then
recovered the text.
"""

import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from core import pipeline
from crypto.errors import DecryptionError
from scenarios.a_accuracy import PASSWORD, random_text
from scenarios.base import CRITICAL, GOOD, INK_MUTED, SERIES, Progress, ScenarioResult, figure, ignore_progress
from stego import video_io
from stego.ecc import Level

CRFS = (18, 23, 28)  # defaults
DROP_RATES = (0.10, 0.50, 0.70)
BYTE_FLIPS = (10, 100, 200, 1000)
CRF_OPTIONS = (18, 23, 28, 35)  # preset choices offered in the UI (defaults plus extra values)
DROP_OPTIONS = (0.01, 0.05, 0.10, 0.20, 0.50, 0.70)
FLIP_OPTIONS = BYTE_FLIPS
MJPEG_QUALITY = 5


def run(
    video: Path,
    level: Level = pipeline.ROBUST,
    text_bytes: int = 300,
    crfs: tuple[int, ...] = CRFS,
    drop_rates: tuple[float, ...] = DROP_RATES,
    byte_flips: tuple[int, ...] = BYTE_FLIPS,
    seed: int = 7,
    progress: Progress = ignore_progress,
) -> ScenarioResult:
    """Hide a message, apply each degradation to the stego video and try to recover it."""
    rng = np.random.default_rng(seed)
    text = random_text(text_bytes, seed)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        progress(0.0, "Hiding the message")
        res = pipeline.encode(video, text, PASSWORD, output=tmp / "stego.avi", level=level)
        n_mod = res.frames_modified
        reference_bits = pipeline.raw_bits(res.output, res.delta, n_mod)
        reference_chunks, _ = pipeline.combined_chunks(res.output, level, res.delta)

        conditions: list[tuple[str, str, Callable[[Path], list[int] | None]]] = [("No degradation", "baseline", lambda d: _copy(res.output, d))]
        conditions += [(f"H.264 CRF {c}", "re-encode", _reencode(res.output, c)) for c in crfs]
        conditions += [(f"MJPEG q{MJPEG_QUALITY}", "re-encode", lambda d: _mjpeg(res.output, d))]
        conditions += [(f"Drop {r:.0%} of frames", "frame loss", _dropper(res.output, r, rng)) for r in drop_rates]
        conditions += [(f"Flip {n} bytes", "file damage", _flipper(res.output, n, rng)) for n in byte_flips]

        rows = []
        for i, (name, kind, make) in enumerate(conditions):
            progress(0.05 + 0.95 * i / len(conditions), name)
            degraded = tmp / f"d{i}{'.mp4' if 'H.264' in name else '.avi'}"
            try:
                kept = make(degraded)  # frame indices kept, when frames were dropped
            except Exception as exc:  # a damaged file that ffmpeg cannot even rewrite
                rows.append({"condition": name, "type": kind, "recovered": False, "note": str(exc)[:80]})
                continue
            rows.append({"condition": name, "type": kind,
                         **_measure(degraded, kept, reference_bits, reference_chunks, res, level, text)})  # fmt: skip
    progress(1.0, "Done")
    table = pd.DataFrame(rows)
    if (table["note"].fillna("") == "").all():  # only used when a damaged file could not be processed
        table = table.drop(columns="note")
    recovered = dict(zip(table["condition"], table["recovered"]))
    passed = all(recovered.get(f"H.264 CRF {c}", False) for c in (18, 23) if c in crfs)
    failing = [c for c in sorted(crfs) if not recovered.get(f"H.264 CRF {c}", True)]
    breaking = f"breaking point CRF {failing[0]}" if failing else "no H.264 breaking point in the tested range"
    verdict = (f"{level.name} level: recovered in {int(table['recovered'].sum())} of {len(table)} "
               f"conditions; {breaking}.")  # fmt: skip
    return ScenarioResult("b", "Degradation", table, verdict, passed, {"ber": _chart(table)})


def _measure(degraded: Path, kept: list[int] | None, reference_bits: np.ndarray,
             reference_chunks: dict, res: pipeline.EncodeResult, level: Level, text: str) -> dict:  # fmt: skip
    n_mod = len(reference_bits)
    bits = pipeline.raw_bits(degraded, res.delta, n_mod if kept is None else None)
    if kept is not None:  # align surviving frames with the frames they came from
        pairs = [(orig, new) for new, orig in enumerate(kept) if orig < n_mod]
        ber_raw = float(np.mean([np.mean(reference_bits[o] != bits[n]) for o, n in pairs])) if pairs else np.nan
    elif len(bits) == n_mod and bits.shape[1:] == reference_bits.shape[1:]:
        ber_raw = float(np.mean(bits != reference_bits))
    else:
        ber_raw = np.nan  # frame count changed: no reliable alignment
    chunks, stats = pipeline.combined_chunks(degraded, level, res.delta)
    common = [i for i in reference_chunks if i in chunks]
    ber_combined = (float(np.mean(np.concatenate([chunks[i] != reference_chunks[i] for i in common])))
                    if common else np.nan)  # fmt: skip
    start = time.perf_counter()
    try:
        recovered = pipeline.decode(degraded, PASSWORD) == text
    except DecryptionError:
        recovered = False
    return {"recovered": recovered, "ber_before_ecc": ber_raw, "ber_after_combining": ber_combined,
            "chunks_missing": len(reference_chunks) - len(common),
            "frames_used": stats.get("frames_by_header", 0) + stats.get("frames_by_schedule", 0)
                           + stats.get("frames_by_correlation", 0),
            "decode_s": round(time.perf_counter() - start, 2), "note": ""}  # fmt: skip


def _copy(src: Path, dst: Path) -> None:
    shutil.copy(src, dst)


def _reencode(src: Path, crf: int) -> Callable[[Path], None]:
    return lambda dst: video_io.reencode_h264(src, dst, crf)


def _mjpeg(src: Path, dst: Path) -> None:
    video_io.reencode_mjpeg(src, dst, MJPEG_QUALITY)


def _dropper(src: Path, rate: float, rng: np.random.Generator) -> Callable[[Path], list[int]]:
    def drop(dst: Path) -> list[int]:
        info = video_io.probe(src)
        n_drop = max(1, round(rate * info.n_frames))
        dropped = set(rng.choice(info.n_frames, n_drop, replace=False).tolist())
        kept = [i for i in range(info.n_frames) if i not in dropped]
        frames = (f for i, f in enumerate(video_io.read_frames(src)) if i not in dropped)
        video_io.write_ffv1(frames, dst, info.width, info.height, info.fps, audio_from=src)
        return kept

    return drop


def _flipper(src: Path, n_bytes: int, rng: np.random.Generator) -> Callable[[Path], None]:
    def flip(dst: Path) -> None:
        data = bytearray(src.read_bytes())
        start = min(8192, len(data) // 10)  # leave the AVI header readable
        for pos in rng.choice(np.arange(start, len(data)), n_bytes, replace=False):
            data[pos] ^= 1 << int(rng.integers(8))
        dst.write_bytes(bytes(data))

    return flip


def _chart(table: pd.DataFrame):  # noqa: ANN202
    fig, (ax,) = figure(1, width=11, height=4.4)
    x = np.arange(len(table))
    width = 0.38
    raw = table.get("ber_before_ecc", pd.Series([np.nan] * len(table))).fillna(0)
    comb = table.get("ber_after_combining", pd.Series([np.nan] * len(table))).fillna(0)
    ax.bar(x - width / 2 - 0.01, raw, width, color=SERIES[0], label="before error correction (raw)")
    ax.bar(x + width / 2 + 0.01, comb, width, color=SERIES[1], label="after combining copies")
    ax.axhline(0.5, color=INK_MUTED, linewidth=1, linestyle="--")
    ax.annotate("0.5 = random guessing", (1.0, 0.5), xycoords=("axes fraction", "data"), xytext=(0, 3),
                textcoords="offset points", ha="right", fontsize=8, color=INK_MUTED)  # fmt: skip
    missing = table.get("ber_after_combining", pd.Series([np.nan] * len(table))).isna()
    for xi, gap in zip(x, missing):
        if gap:  # nothing readable to combine: no value, not zero errors
            ax.annotate("n/a", (xi + width / 2, 0), xytext=(0, 2), textcoords="offset points", ha="center",
                        fontsize=7, color=INK_MUTED, rotation=90)  # fmt: skip
    for xi, ok in zip(x, table["recovered"]):
        ax.annotate("✓" if ok else "✗", (xi, 0), xytext=(0, -16), textcoords="offset points", ha="center",
                    fontsize=11, fontweight="bold", color=GOOD if ok else CRITICAL)  # fmt: skip
    ax.set_xticks(x, table["condition"], rotation=30, ha="right", fontsize=8)
    ax.tick_params(axis="x", pad=18)
    ax.set_ylim(0, 0.55)
    ax.set_ylabel("bit error rate")
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2)
    ax.set_title("Bit error rate per condition (✓ text recovered, ✗ lost)", loc="left", fontsize=10,
                 color="#0b0b0b", pad=22)  # fmt: skip
    return fig

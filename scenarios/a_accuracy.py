"""Test a: accuracy. Payload sizes x input formats x ciphers; the text must come back identical."""

import string
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from core import pipeline
from crypto.ciphers import Algorithm
from crypto.errors import DecryptionError
from scenarios.base import CRITICAL, GOOD, INK, INK_MUTED, Progress, ScenarioResult, figure, ignore_progress, title
from stego.ecc import Level

PAYLOADS = {"16 B": 16, "1 KB": 1024, "10 KB": 10240, "max": None}  # None = max capacity
PASSWORD = "correct horse battery staple"
_ALPHABET = np.array(list(string.ascii_letters + string.digits + string.punctuation + " "))


def random_text(n_bytes: int, seed: int) -> str:
    """ASCII text of exactly ``n_bytes`` that compresses poorly (about 82 %)."""
    return "".join(np.random.default_rng(seed).choice(_ALPHABET, n_bytes))


def run(
    videos: dict[str, Path],
    level: Level = pipeline.STANDARD,
    payloads: dict[str, int | None] = PAYLOADS,
    ciphers: tuple[Algorithm, ...] = tuple(Algorithm),
    progress: Progress = ignore_progress,
) -> ScenarioResult:
    """Encode and decode every (format, cipher, payload) combination."""
    rows = []
    cases = [(f, c, p) for f in videos for c in ciphers for p in payloads]
    with tempfile.TemporaryDirectory() as tmp:
        for i, (fmt, cipher, label) in enumerate(cases):
            progress(i / len(cases), f"{fmt}, {cipher.label}, {label}")
            video = videos[fmt]
            limit = pipeline.max_text_bytes(video, level)
            n_bytes = limit if payloads[label] is None else payloads[label]
            row = {"format": fmt, "cipher": cipher.label, "payload": label, "text_bytes": n_bytes}
            if n_bytes == 0 or n_bytes > limit:
                rows.append({**row, "result": "too large", "detail": f"capacity {limit} bytes"})
                continue
            text = random_text(n_bytes, seed=i)
            start = time.perf_counter()
            res = pipeline.encode(video, text, PASSWORD, cipher, Path(tmp) / "s.avi", level)
            encode_s = time.perf_counter() - start
            start = time.perf_counter()
            try:
                ok = pipeline.decode(res.output, PASSWORD) == text
            except DecryptionError:
                ok = False
            rows.append({**row, "result": "pass" if ok else "FAIL", "detail": "",
                         "frames_modified": res.frames_modified, "encode_s": round(encode_s, 2),
                         "decode_s": round(time.perf_counter() - start, 2)})  # fmt: skip
    progress(1.0, "Done")
    table = pd.DataFrame(rows)
    tried = table[table["result"] != "too large"]
    passed = bool(len(tried)) and bool((tried["result"] == "pass").all())
    verdict = (f"{(tried['result'] == 'pass').sum()} of {len(tried)} combinations recovered the text "
               f"exactly ({level.name} level)")  # fmt: skip
    skipped = (table["result"] == "too large").sum()
    if skipped:
        verdict += f"; {skipped} payloads exceed this video's capacity"
    return ScenarioResult("a", "Accuracy", table, verdict + ".", passed,
                          {"pass_fail_matrix": _matrix(table)})  # fmt: skip


def _matrix(table: pd.DataFrame):  # noqa: ANN202
    rows = list(dict.fromkeys(zip(table["format"], table["cipher"])))
    cols = list(dict.fromkeys(table["payload"]))
    fig, (ax,) = figure(1, width=1.6 * len(cols) + 2.5, height=0.5 * len(rows) + 1.2)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colors = {"pass": GOOD, "FAIL": CRITICAL, "too large": "#d9d8d4"}
    for r, key in enumerate(rows):
        for c, payload in enumerate(cols):
            cell = table[(table["format"] == key[0]) & (table["cipher"] == key[1]) & (table["payload"] == payload)]
            result = cell["result"].iloc[0]
            ax.add_patch(matplotlib_rect(c, r, colors[result]))
            label = {"pass": "✓ pass", "FAIL": "✗ FAIL", "too large": "too large"}[result]
            ax.text(c + 0.5, r + 0.5, label, ha="center", va="center", fontsize=9,
                    color="white" if result != "too large" else INK_MUTED)  # fmt: skip
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks([c + 0.5 for c in range(len(cols))], cols)
    ax.set_yticks([r + 0.5 for r in range(len(rows))], [f"{f} · {c}" for f, c in rows])
    ax.tick_params(length=0, labelcolor=INK)
    title(ax, "Decrypted text identical to the original")
    return fig


def matplotlib_rect(x: float, y: float, color: str):  # noqa: ANN201
    """A cell rectangle with a 2 px white gap."""
    from matplotlib.patches import Rectangle

    return Rectangle((x + 0.03, y + 0.05), 0.94, 0.9, facecolor=color, edgecolor="none")

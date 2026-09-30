"""Test c: incorrect key. Wrong, near-miss and empty passwords; tampered header or ciphertext.

Every failing case must give the same generic error, return no text, and take
about as long as the others (so timing does not reveal which step failed).

"No hidden message" is reported too but is outside the timing criterion: it
answers faster because there is nothing to combine. That reveals nothing new,
since the embedding is not keyed and anyone with this software can check a
video for a message.
"""

import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from core import pipeline
from crypto.ciphers import Algorithm
from crypto.container import HEADER_SIZE, seal
from crypto.errors import GENERIC_MESSAGE, DecryptionError
from scenarios.a_accuracy import PASSWORD
from scenarios.base import GOOD, INK_MUTED, SERIES, Progress, ScenarioResult, figure, ignore_progress, title
from stego.ecc import Level

TEXT = "The meeting moved to Thursday, 10:00, room B-214."
MAX_TIME_RATIO = 1.5  # slowest failing case / fastest failing case


def near_miss(password: str) -> str:
    """The password with its last character changed by one code point."""
    return password[:-1] + chr(ord(password[-1]) + 1)


def run(
    video: Path,
    level: Level = pipeline.ROBUST,
    runs: int = 3,
    algorithm: Algorithm = Algorithm.AES_256_GCM,
    progress: Progress = ignore_progress,
) -> ScenarioResult:
    """Try each wrong-key or tampered case ``runs`` times and time it."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        progress(0.0, "Preparing stego videos")
        good = pipeline.encode(video, TEXT, PASSWORD, algorithm, tmp / "good.avi", level).output
        container = bytearray(seal(TEXT, PASSWORD, algorithm))
        header = bytearray(container)
        header[HEADER_SIZE - 10] ^= 0x01  # a nonce bit: the header is the AEAD's associated data
        body = bytearray(container)
        body[HEADER_SIZE + 3] ^= 0x01  # a ciphertext bit
        bad_header = pipeline.embed_payload(video, bytes(header), tmp / "hdr.avi", level).output
        bad_body = pipeline.embed_payload(video, bytes(body), tmp / "ct.avi", level).output

        cases = [
            ("Correct password (control)", good, PASSWORD, True),
            ("Wrong password", good, "letmein", False),
            ("Near-miss (1 character off)", good, near_miss(PASSWORD), False),
            ("Empty password", good, "", False),
            ("Tampered header (1 nonce bit)", bad_header, PASSWORD, False),
            ("Tampered ciphertext (1 bit)", bad_body, PASSWORD, False),
            ("No hidden message", video, PASSWORD, False),
        ]
        rows = []
        for i, (name, path, password, should_work) in enumerate(cases):
            times, outputs, errors = [], set(), set()
            for r in range(runs):
                progress((i * runs + r) / (len(cases) * runs), name)
                start = time.perf_counter()
                try:
                    outputs.add(pipeline.decode(path, password))
                except DecryptionError as exc:
                    errors.add(str(exc))
                times.append(time.perf_counter() - start)
            text_out = next(iter(outputs)) if outputs else None
            correct = (text_out == TEXT) if should_work else (not outputs and errors == {GENERIC_MESSAGE})
            rows.append({"case": name, "expected": "text" if should_work else "generic error",
                         "timed": path != video,
                         "error_message": " | ".join(sorted(errors)) or "—",
                         "output": "—" if text_out is None else text_out,
                         "correct": correct, "avg_response_time_s": statistics.mean(times),
                         "response_time_std_s": statistics.stdev(times) if runs > 1 else 0.0})  # fmt: skip
    progress(1.0, "Done")
    table = pd.DataFrame(rows)
    failing = table[table["expected"] == "generic error"]
    timed = failing[failing["timed"]]
    ratio = float(timed["avg_response_time_s"].max() / timed["avg_response_time_s"].min())
    passed = bool(table["correct"].all()) and ratio <= MAX_TIME_RATIO
    verdict = (f"{int(failing['correct'].sum())} of {len(failing)} failure cases gave only "
               f'"{GENERIC_MESSAGE}" with no text; wrong-password and tampering cases answered within '
               f"×{ratio:.2f} of each other (limit ×{MAX_TIME_RATIO}).")  # fmt: skip
    table["avg_response_time_s"] = table["avg_response_time_s"].round(3)
    table["response_time_std_s"] = table["response_time_std_s"].round(3)
    return ScenarioResult("c", "Incorrect key", table, verdict, passed, {"response_time": _chart(table)})


def _chart(table: pd.DataFrame):  # noqa: ANN202
    fig, (ax,) = figure(1, width=9, height=3.6)
    y = np.arange(len(table))[::-1]
    colors = [SERIES[2] if e == "text" else SERIES[0] for e in table["expected"]]
    ax.barh(y, table["avg_response_time_s"], xerr=table["response_time_std_s"], color=colors, height=0.6,
            error_kw={"ecolor": INK_MUTED, "elinewidth": 1})  # fmt: skip
    ax.set_yticks(y, table["case"], fontsize=8)
    for yi, t, ok in zip(y, table["avg_response_time_s"], table["correct"]):
        ax.annotate(f"{t:.2f} s {'✓' if ok else '✗'}", (t, yi), xytext=(4, -3), textcoords="offset points",
                    fontsize=8, color=GOOD if ok else "#d03b3b")  # fmt: skip
    ax.set_xlabel("decode time (s), mean ± std")
    ax.set_xlim(0, float(table["avg_response_time_s"].max()) * 1.3)
    title(ax, "Response time per case (control in green)")
    return fig

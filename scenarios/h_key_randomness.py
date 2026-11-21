"""Test h: generated keys. NIST SP 800-22 statistical tests on Argon2id keys.

The keys are made exactly as encryption makes them: Argon2id of one fixed
password with a fresh 16-byte salt from the OS CSPRNG each time. The keys
are concatenated into one bit stream and NIST's 15 tests run on it. Every
key comes from the same password, so any pattern the password left in the
keys would show up here.

A p-value below 0.01 counts as "not random" for that statistic (NIST's
level). Truly random data fails about 1 in 100 statistics by chance, so the
test passes when no more statistics fail than chance explains at 99 %.
Tests that need more bits than the stream has are skipped, as NIST says.
"""

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from crypto.keygen import KEY_SIZE, derive_key, new_salt
from metrics import nist_sp800_22 as nist
from scenarios.a_accuracy import PASSWORD
from scenarios.base import CRITICAL, GOOD, SERIES, Progress, ScenarioResult, figure, ignore_progress
from scenarios.base import target_line, title

KEYS = 1_600  # 409,600 bits: enough for 11 of the 15 tests in about a minute
FULL_KEYS = math.ceil(1_000_000 / (8 * KEY_SIZE))  # 3,907 keys: 1,000,000 bits, all 15 tests
KEYGEN_SHARE = 0.85  # progress bar share for key generation


def generate_keys(count: int, password: str = PASSWORD, progress: Progress = ignore_progress) -> list[bytes]:
    """``count`` keys, each Argon2id(password, fresh random salt), derived on all CPU cores."""
    keys = []
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        for i, key in enumerate(pool.map(lambda _: derive_key(password, new_salt()), range(count))):
            keys.append(key)
            if i % 50 == 0:
                progress(KEYGEN_SHARE * i / count, f"Deriving Argon2id keys ({i:,} / {count:,})")
    return keys


def run(keys: int = KEYS, progress: Progress = ignore_progress) -> ScenarioResult:
    """Derive ``keys`` keys, run the NIST SP 800-22 battery on them and judge the result."""
    if keys < 1:
        raise ValueError("Generate at least one key.")
    start = time.perf_counter()
    material = generate_keys(keys, progress=progress)
    keygen_s = time.perf_counter() - start
    bits = nist.to_bits(b"".join(material))

    start = time.perf_counter()
    results = nist.run_battery(bits, lambda f, s: progress(KEYGEN_SHARE + (1 - KEYGEN_SHARE) * f, f"NIST: {s}"))
    tests_s = time.perf_counter() - start

    table = pd.DataFrame([{"test": r.test, "section": r.section, "statistic": r.statistic or "—",
                           "p_value": None if r.p_value is None else round(r.p_value, 6),
                           "result": {True: "pass", False: "fail", None: "skipped"}[r.passed],
                           "note": r.note or "—"} for r in results])  # fmt: skip
    ran = [r for r in results if r.p_value is not None]
    failed = sum(not r.passed for r in ran)
    allowed = nist.allowed_failures(len(ran))
    skipped = sorted({r.test for r in results if r.p_value is None}, key=[t.name for t in nist.TESTS].index)
    passed = bool(ran) and failed <= allowed

    verdict = (f"{keys:,} keys ({len(bits):,} bits) from one password with fresh salts: "
               f"{len(ran) - failed} of {len(ran)} NIST statistics have p ≥ {nist.ALPHA} "
               f"({failed} below; chance allows up to {allowed}). "
               f"{15 - len(skipped)} of 15 tests ran")  # fmt: skip
    verdict += f"; {len(skipped)} need more bits ({FULL_KEYS:,} keys run all 15)." if skipped else "."
    summary = pd.DataFrame([{"keys": keys, "bits": len(bits), "ones_fraction": round(bits.count("1") / len(bits), 5),
                             "distinct_keys": len(set(material)), "statistics_run": len(ran),
                             "statistics_failed": failed, "failures_allowed": allowed,
                             "tests_skipped": len(skipped), "keygen_s": round(keygen_s, 2),
                             "nist_tests_s": round(tests_s, 2)}])  # fmt: skip
    progress(1.0, "Done")
    return ScenarioResult("h", "Generated keys", table, verdict, passed, {"p_values": _chart(table, keys)},
                          {"summary": summary})  # fmt: skip


def _chart(table: pd.DataFrame, keys: int):  # noqa: ANN202
    ran = table[table["result"] != "skipped"].reset_index(drop=True)
    labels = [t if s == "—" else f"{t}  ({s})" for t, s in zip(ran["test"], ran["statistic"])]
    fig, (ax,) = figure(1, width=9, height=max(3.0, 0.24 * len(ran) + 1.2))
    y = np.arange(len(ran))[::-1]
    colors = [SERIES[0] if r == "pass" else CRITICAL for r in ran["result"]]
    ax.barh(y, ran["p_value"], color=colors, height=0.65)
    for yi, p, r in zip(y, ran["p_value"], ran["result"]):
        ax.annotate(f"{p:.3f}", (p, yi), xytext=(4, -3), textcoords="offset points", fontsize=7,
                    color=GOOD if r == "pass" else CRITICAL)  # fmt: skip
    ax.set_yticks(y, labels, fontsize=7)
    ax.set_xlim(0, 1.08)
    target_line(ax, nist.ALPHA, "", horizontal=False)
    ax.set_xlabel(f"p-value (dashed line: α = {nist.ALPHA}; at or above it passes)")
    title(ax, f"NIST SP 800-22 on {keys:,} Argon2id keys ({keys * 8 * KEY_SIZE:,} bits)")
    return fig

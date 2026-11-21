"""Test h: generated keys. Uniqueness, unpredictability and randomness of Argon2id keys.

The keys are made exactly as encryption makes them: Argon2id of one fixed
password with a fresh 16-byte salt from the OS CSPRNG each time. Every key
comes from the same password, so any pattern the password left in the keys
would show up here.

- Uniqueness: no duplicate keys, and key pairs differ in as many bits as
  independent random keys do (metrics/key_tests.py).
- Unpredictability: one salt bit or one password character changed gives a
  key with about half its bits changed, each bit on its own included
  (avalanche and strict avalanche criterion; metrics/key_tests.py).
- Randomness: NIST SP 800-22's 15 statistical tests on all keys joined into
  one bit stream (metrics/nist_sp800_22.py). Tests that need more bits than
  the stream has are skipped, as NIST says.

Each p-value is judged at NIST's level, p ≥ 0.01. Truly random keys put
about 1 p-value in 100 below that by chance, so, as in NIST's own method,
the whole set is judged: the test passes when no more p-values fall below
0.01 than chance explains at 99 %, and none falls below 0.0001. Such a
forgiven p-value is shown as "pass (chance)". A real weakness gives p-values
near 0, usually on several checks at once.
"""

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from crypto.keygen import KEY_SIZE, derive_key, new_salt
from metrics import key_tests
from metrics import nist_sp800_22 as nist
from scenarios.a_accuracy import PASSWORD
from scenarios.base import (CRITICAL, GOOD, INK_MUTED, SERIES, WARNING, Progress, ScenarioResult, figure, ignore_progress,
                            target_line, title)  # fmt: skip

KEYS = 1_600  # 409,600 bits: enough for 11 of the 15 tests in about a minute
FULL_KEYS = math.ceil(1_000_000 / (8 * KEY_SIZE))  # 3,907 keys: 1,000,000 bits, all 15 tests
STRICT_ALPHA = 0.0001  # a p-value this small is never put down to chance
CHANCE = "pass (chance)"  # result of a p-value in [STRICT_ALPHA, ALPHA) that chance explains
KEYGEN_SHARE, AVALANCHE_SHARE = 0.75, 0.15  # progress bar shares; the NIST tests get the rest


def generate_keys(count: int, password: str = PASSWORD, progress: Progress = ignore_progress) -> list[bytes]:
    """``count`` keys, each Argon2id(password, fresh random salt), derived on all CPU cores."""
    keys = []
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        for i, key in enumerate(pool.map(lambda _: derive_key(password, new_salt()), range(count))):
            keys.append(key)
            if i % 50 == 0:
                progress(KEYGEN_SHARE * i / count, f"Deriving Argon2id keys ({i:,} / {count:,})")
    return keys


def derive_all(password_salt_pairs: list[tuple[str, bytes]]) -> list[bytes]:
    """Argon2id keys for the given (password, salt) pairs, in order, on all CPU cores."""
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        return list(pool.map(lambda ps: derive_key(*ps), password_salt_pairs))


def run(keys: int = KEYS, progress: Progress = ignore_progress) -> ScenarioResult:
    """Derive ``keys`` keys and check their uniqueness, unpredictability and randomness."""
    if keys < 2:
        raise ValueError("Generate at least two keys.")
    start = time.perf_counter()
    material = generate_keys(keys, progress=progress)
    keygen_s = time.perf_counter() - start

    progress(KEYGEN_SHARE, "Uniqueness: comparing every pair of keys")
    unique_checks, distances = key_tests.uniqueness(material)

    progress(KEYGEN_SHARE + AVALANCHE_SHARE / 3, "Unpredictability: deriving keys from near-miss inputs")
    salt = new_salt()
    salts, passwords = key_tests.flipped_salts(salt), key_tests.near_miss_passwords(PASSWORD)
    derived = derive_all([(PASSWORD, salt), (PASSWORD, salt)] + [(PASSWORD, s) for s in salts]
                         + [(p, salt) for p in passwords])  # fmt: skip
    base, again, by_salt, by_password = derived[0], derived[1], derived[2 : 2 + len(salts)], derived[2 + len(salts) :]
    unpredictable_checks = [
        key_tests.Check("Same password and salt give the same key (needed to decrypt)",
                        "same key" if again == base else "different key", "same key", ok=again == base),
        key_tests.avalanche(f"One salt bit flipped ({len(salts)} cases)", base, by_salt),
        key_tests.avalanche(f"One password character changed ({len(passwords)} cases)", base, by_password),
        key_tests.strict_avalanche(base, by_salt + by_password),
    ]  # fmt: skip

    bits = nist.to_bits(b"".join(material))
    start = time.perf_counter()
    share = KEYGEN_SHARE + AVALANCHE_SHARE
    results = nist.run_battery(bits, lambda f, s: progress(share + (1 - share) * f, f"Randomness: NIST {s}"))
    tests_s = time.perf_counter() - start

    # One rule for every p-value of the test: below ALPHA counts against the keys, but random keys put
    # about 1 in 100 there by chance, so a few are forgiven (as many as chance explains at 99 %).
    # Below STRICT_ALPHA is never chance: one such p-value fails the test.
    ran = [r for r in results if r.p_value is not None]
    p_values = [c.p_value for c in unique_checks + unpredictable_checks if c.p_value is not None]
    p_values += [r.p_value for r in ran]
    below = sum(p < nist.ALPHA for p in p_values)
    hard = sum(p < STRICT_ALPHA for p in p_values)
    allowed = nist.allowed_failures(len(p_values))
    chance_ok = hard == 0 and below <= allowed

    def outcome(p: float | None, ok: bool | None = None) -> str:
        if p is None:
            return "pass" if ok else "fail"
        if p >= nist.ALPHA:
            return "pass"
        return CHANCE if p >= STRICT_ALPHA and chance_ok else "fail"

    nist_table = pd.DataFrame([{"test": r.test, "section": r.section, "statistic": r.statistic or "—",
                                "p_value": None if r.p_value is None else round(r.p_value, 6),
                                "result": "skipped" if r.p_value is None else outcome(r.p_value),
                                "note": r.note or "—"} for r in results])  # fmt: skip
    nist_below = sum(r.p_value < nist.ALPHA for r in ran)
    skipped = sorted({r.test for r in results if r.p_value is None}, key=[t.name for t in nist.TESTS].index)
    short = {r.test for r in results if r.p_value is None and r.note.startswith("needs")}
    why = (f"{len(short)} need more bits ({FULL_KEYS:,} keys run all 15)" if short else "") + (
        (", " if short else "") + f"{len(skipped) - len(short)} skipped as NIST rules: the random walk returned to "
        "zero fewer than 500 times, as in about 4 of 10 random sequences" if len(skipped) > len(short) else "")
    nist_results = set(nist_table.loc[nist_table["result"] != "skipped", "result"])
    random_check = key_tests.Check(
        f"NIST SP 800-22: {15 - len(skipped)} of 15 tests ran"
        + (f" ({len(skipped)} skipped, see the NIST table)" if skipped else ""),
        f"{len(ran) - nist_below} of {len(ran)} statistics have p ≥ {nist.ALPHA}",
        f"about 1 in 100 below {nist.ALPHA} by chance", ok=bool(ran) and "fail" not in nist_results)  # fmt: skip

    rows = [(prop, c) for prop, checks in (("Uniqueness", unique_checks), ("Unpredictability", unpredictable_checks),
                                           ("Randomness", [random_check])) for c in checks]  # fmt: skip
    table = pd.DataFrame([{"property": prop, "check": c.check, "measured": c.measured, "random keys give": c.expected,
                           "p_value": None if c.p_value is None else round(c.p_value, 4),
                           "result": outcome(c.p_value, c.ok)} for prop, c in rows])  # fmt: skip
    verdicts = {prop: "fail" not in set(table.loc[table["property"] == prop, "result"])
                for prop in ("Uniqueness", "Unpredictability", "Randomness")}  # fmt: skip
    passed = all(verdicts.values())
    verdict = (f"{keys:,} keys ({len(bits):,} bits) from one password with fresh salts. "
               + ", ".join(f"{prop}: {'pass' if ok else 'FAIL'}" for prop, ok in verdicts.items())
               + f". {below} of {len(p_values)} p-values below {nist.ALPHA} (chance allows up to {allowed}), "
               + (f"none below {STRICT_ALPHA}" if hard == 0 else f"{hard} below {STRICT_ALPHA}"))  # fmt: skip
    verdict += f". Of the NIST tests, {why}." if skipped else "."
    summary = pd.DataFrame([{"keys": keys, "bits": len(bits), "ones_fraction": round(bits.count("1") / len(bits), 5),
                             "key_pairs_compared": int(distances.size), "near_miss_keys": len(salts) + len(passwords),
                             "p_values": len(p_values), "p_values_below_0.01": below, "chance_allows": allowed,
                             "nist_statistics_run": len(ran),
                             "nist_tests_skipped": len(skipped), "keygen_s": round(keygen_s, 2),
                             "nist_tests_s": round(tests_s, 2)}])  # fmt: skip
    progress(1.0, "Done")
    figures = {"uniqueness_unpredictability": _distance_chart(distances, base, by_salt, by_password),
               "nist_p_values": _chart(nist_table, keys)}  # fmt: skip
    return ScenarioResult("h", "Generated keys", table, verdict, passed, figures,
                          {"NIST SP 800-22": nist_table, "summary": summary})  # fmt: skip


def _distance_chart(distances: np.ndarray, base: bytes, by_salt: list[bytes], by_password: list[bytes]):  # noqa: ANN202
    n_bits = 8 * KEY_SIZE
    fig, (left, right) = figure(2, width=4.8, height=3.4)
    values, counts = np.unique(distances, return_counts=True)
    left.bar(values, counts / distances.size, width=1.0, color=SERIES[0], label="key pairs")
    x = np.arange(values.min() - 5, values.max() + 6)
    left.plot(x, stats.binom.pmf(x, n_bits, 0.5), color=INK_MUTED, linewidth=1.2, label="random keys")
    left.set_xlabel("bits that differ between two keys")
    left.set_ylabel("share of pairs")
    left.legend(fontsize=8, frameon=False)
    title(left, f"Uniqueness: {distances.size:,} key pairs")

    changed = [key_tests.changed_fraction(base, by_salt) * n_bits, key_tests.changed_fraction(base, by_password) * n_bits]
    bins = np.arange(96, 162, 4)
    right.hist(changed, bins=bins, stacked=True, color=SERIES[:2],
               label=[f"1 salt bit flipped ({len(by_salt)})", f"1 password character ({len(by_password)})"])  # fmt: skip
    target_line(right, n_bits / 2, "", horizontal=False)
    right.set_xlabel(f"key bits changed (of {n_bits}; dashed: half)")
    right.set_ylabel("cases")
    right.set_ylim(0, right.get_ylim()[1] * 1.35)  # room for the legend above the bars
    right.legend(fontsize=8, frameon=False, loc="upper left")
    title(right, "Unpredictability: near-miss inputs")
    return fig


def _chart(table: pd.DataFrame, keys: int):  # noqa: ANN202
    ran = table[table["result"] != "skipped"].reset_index(drop=True)
    labels = [t if s == "—" else f"{t}  ({s})" for t, s in zip(ran["test"], ran["statistic"])]
    fig, (ax,) = figure(1, width=9, height=max(3.0, 0.24 * len(ran) + 1.2))
    y = np.arange(len(ran))[::-1]
    colors = [{"pass": SERIES[0], CHANCE: WARNING}.get(r, CRITICAL) for r in ran["result"]]
    ax.barh(y, ran["p_value"], color=colors, height=0.65)
    for yi, p, r in zip(y, ran["p_value"], ran["result"]):
        ax.annotate(f"{p:.3f}", (p, yi), xytext=(4, -3), textcoords="offset points", fontsize=7,
                    color={"pass": GOOD, CHANCE: INK_MUTED}.get(r, CRITICAL))  # fmt: skip
    ax.set_yticks(y, labels, fontsize=7)
    ax.set_xlim(0, 1.08)
    target_line(ax, nist.ALPHA, "", horizontal=False)
    ax.set_xlabel(f"p-value (dashed line: α = {nist.ALPHA}; at or above it passes)")
    title(ax, f"NIST SP 800-22 on {keys:,} Argon2id keys ({keys * 8 * KEY_SIZE:,} bits)")
    return fig

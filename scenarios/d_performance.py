"""Test d: performance of the ciphers alone (no embedding), 1 KB to 10 MB, averaged over N runs.

Argon2id key derivation is measured separately: it costs the same for any
payload size and would otherwise hide the difference between the ciphers.
"""

import secrets

import pandas as pd

from crypto.ciphers import Algorithm, get_cipher
from crypto.keygen import derive_key, new_nonce, new_salt
from metrics.perf import measure
from scenarios.base import SERIES, Progress, ScenarioResult, figure, ignore_progress, title

SIZES = {"1 KB": 1024, "10 KB": 10 * 1024, "100 KB": 100 * 1024, "1 MB": 1024**2, "10 MB": 10 * 1024**2}


def run(
    sizes: dict[str, int] = SIZES,
    runs: int = 5,
    ciphers: tuple[Algorithm, ...] = tuple(Algorithm),
    progress: Progress = ignore_progress,
) -> ScenarioResult:
    """Encrypt and decrypt each payload size with each cipher; time, CPU and peak memory."""
    key = secrets.token_bytes(32)
    rows = []
    steps = len(sizes) * len(ciphers) + 1
    for i, (label, n) in enumerate(sizes.items()):
        data = secrets.token_bytes(n)
        for j, alg in enumerate(ciphers):
            progress((i * len(ciphers) + j) / steps, f"{alg.label}, {label}")
            cipher, nonce = get_cipher(alg), new_nonce()
            sealed = cipher.encrypt(key, nonce, data, b"aad")
            # A fresh nonce per encryption, as in real use; creating it costs ~1 µs.
            enc = measure(lambda: cipher.encrypt(key, new_nonce(), data, b"aad"), runs)
            dec = measure(lambda: cipher.decrypt(key, nonce, sealed, b"aad"), runs)
            for op, m in (("encrypt", enc), ("decrypt", dec)):
                rows.append({"cipher": alg.label, "operation": op, "payload": label, "bytes": n,
                             "mean_s": m.wall_seconds, "throughput_Byte_ps": n / m.wall_seconds,
                             "cpu_ms": m.cpu_seconds * 1e3, "peak_memory_MB": m.peak_bytes / 1e6,
                             "runs": runs})  # fmt: skip
    progress(len(sizes) * len(ciphers) / steps, "Argon2id key derivation")
    salt = new_salt()
    kdf = measure(lambda: derive_key("password", salt), max(1, min(runs, 3)))
    progress(1.0, "Done")

    table = pd.DataFrame(rows)
    kdf_table = pd.DataFrame([{"operation": "Argon2id (64 MiB, 3 passes)", "mean_s": kdf.wall_seconds,
                               "cpu_ms": kdf.cpu_seconds * 1e3, "runs": kdf.runs}])  # fmt: skip
    table["mean_s"] = table["mean_s"].round(9)  # a 1 KB encryption takes microseconds
    table["throughput_Byte_ps"] = table["throughput_Byte_ps"].round().astype("int64")
    for col in ("cpu_ms", "peak_memory_MB"):
        table[col] = table[col].round(3)
    big = table[(table["operation"] == "encrypt") & (table["bytes"] == max(sizes.values()))]
    speeds = ", ".join(f"{r.cipher} {r.throughput_Byte_ps / 1e6:,.0f} MB/s" for r in big.itertuples())
    verdict = (f"Encryption throughput at {max(sizes, key=sizes.get)}: {speeds}. "
               f"Argon2id adds {kdf.wall_seconds * 1e3:.0f} ms per message regardless of size.")  # fmt: skip
    return ScenarioResult("d", "Performance", table, verdict, None, {"throughput": _chart(table)},
                          {"key_derivation": kdf_table.round({"mean_s": 4, "cpu_ms": 2})})  # fmt: skip


def _chart(table: pd.DataFrame):  # noqa: ANN202
    fig, axes = figure(2, width=5.2, height=3.6)
    for ax, op in zip(axes, ("encrypt", "decrypt")):
        for color, (alg, rows) in zip(SERIES, table[table["operation"] == op].groupby("cipher", sort=False)):
            ax.plot(rows["bytes"], rows["throughput_Byte_ps"] / 1e6, color=color, linewidth=2, marker="o",
                    markersize=5, label=alg)  # fmt: skip
        ax.set_xscale("log")
        ax.set_xticks(sorted(set(table["bytes"])), list(dict.fromkeys(table["payload"])), fontsize=8)
        ax.minorticks_off()
        ax.set_xlabel("payload size")
        ax.set_ylabel("throughput (MB/s)")
        ax.set_ylim(bottom=0)
        title(ax, f"{op.capitalize()} throughput")
    axes[0].legend(frameon=False, fontsize=8)
    return fig

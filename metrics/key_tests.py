"""Uniqueness and unpredictability checks for derived keys (test h).

Uniqueness: no two keys are the same, and any two keys differ in as many bits
as two independent random keys would. For 256-bit keys the Hamming distance
of a pair is Binomial(256, 1/2): 128 bits on average, almost never below 64.

Unpredictability: the avalanche effect and the strict avalanche criterion
(Webster and Tavares, 1985). Changing one bit of the salt or one character of
the password must change each key bit with probability 1/2, so a near-miss
input says nothing about the key. This is the "unpredictability" property of
NIST SP 800-22 section 1.1.1: the output cannot be predicted from related
inputs or outputs.

Each check returns a p-value under the hypothesis "the keys behave like
independent uniform random bits" and passes at NIST's level, p ≥ 0.01.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from metrics.nist_sp800_22 import ALPHA, allowed_failures


@dataclass(frozen=True)
class Check:
    """One check: what was measured, what random keys would give, and its p-value."""

    check: str
    measured: str
    expected: str
    p_value: float | None = None
    ok: bool | None = None  # set for checks without a p-value

    @property
    def passed(self) -> bool:
        return self.ok if self.p_value is None else self.p_value >= ALPHA


def bit_matrix(keys: list[bytes]) -> np.ndarray:
    """Keys as an (n_keys, n_bits) array of 0/1."""
    return np.unpackbits(np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(len(keys), -1), axis=1)


def pairwise_distances(keys: list[bytes]) -> np.ndarray:
    """Hamming distance of every pair of keys (each pair once)."""
    bits = bit_matrix(keys).astype(np.int32)
    ones = bits.sum(axis=1)
    distances = ones[:, None] + ones[None, :] - 2 * (bits @ bits.T)
    return distances[np.triu_indices(len(keys), k=1)]


def uniqueness(keys: list[bytes]) -> tuple[list[Check], np.ndarray]:
    """Duplicate keys, mean and smallest pairwise Hamming distance; also returns the distances."""
    n, n_bits = len(keys), 8 * len(keys[0])
    distinct = len(set(keys))
    checks = [Check("No two keys are the same", f"{distinct:,} distinct of {n:,}", f"{n:,} distinct",
                    ok=distinct == n)]  # fmt: skip
    if n < 2:
        return checks, np.array([], dtype=np.int32)
    d = pairwise_distances(keys)
    # The pairwise mean is a sum over bit positions of k(n-k)/C(n,2), k ~ Binomial(n, 1/2) ones in that
    # position. Each term has mean 1/2 and standard deviation 1/(sqrt(2)(n-1)), so the mean is normal with
    # mean n_bits/2 and standard deviation sqrt(n_bits)/(sqrt(2)(n-1)).
    sd = math.sqrt(n_bits) / (math.sqrt(2) * (n - 1))
    z = (float(d.mean()) - n_bits / 2) / sd
    checks.append(Check(f"Average Hamming distance between two keys ({d.size:,} pairs)",
                        f"{d.mean():.3f} bits ({d.mean() / n_bits:.2%})", f"{n_bits / 2:.0f} bits (50%)",
                        float(2 * stats.norm.sf(abs(z)))))  # fmt: skip
    # Chance that the closest of d.size random pairs is this close or closer.
    p_min = float(-np.expm1(d.size * np.log1p(-stats.binom.cdf(int(d.min()), n_bits, 0.5))))
    expected_min = int(stats.binom.ppf(1 / d.size, n_bits, 0.5))
    checks.append(Check("Closest pair of keys", f"{int(d.min())} bits apart", f"about {expected_min} bits apart",
                        p_min))  # fmt: skip
    return checks, d


def changed_fraction(base: bytes, others: list[bytes]) -> np.ndarray:
    """For each key in ``others``, the fraction of its bits that differ from ``base``."""
    return (bit_matrix(others) != bit_matrix([base])).mean(axis=1)


def avalanche(name: str, base: bytes, others: list[bytes]) -> Check:
    """Bits changed between ``base`` and keys from inputs one step away; random keys change half of them."""
    n_bits = 8 * len(base)
    flipped = int(round(changed_fraction(base, others).sum() * n_bits))
    total = len(others) * n_bits
    return Check(name, f"{flipped / total:.2%} of key bits changed", "50%",
                 float(stats.binomtest(flipped, total, 0.5).pvalue))  # fmt: skip


def strict_avalanche(base: bytes, others: list[bytes]) -> Check:
    """Each key bit on its own must flip in about half of the near-miss cases (no bit is predictable)."""
    flips = (bit_matrix(others) != bit_matrix([base])).sum(axis=0)
    p_values = [stats.binomtest(int(f), len(others), 0.5).pvalue for f in flips]
    failed, allowed = sum(p < ALPHA for p in p_values), allowed_failures(len(p_values))
    return Check(f"Each key bit flips in about half of the {len(others)} cases",
                 f"{len(p_values) - failed} of {len(p_values)} bits pass (flip rate "
                 f"{flips.min() / len(others):.0%}–{flips.max() / len(others):.0%})",
                 f"at most {allowed} of {len(p_values)} fail by chance", ok=failed <= allowed)  # fmt: skip


def near_miss_passwords(password: str) -> list[str]:
    """The password with one character changed, once for each position."""
    return [password[:i] + chr(ord(c) ^ 1) + password[i + 1 :] for i, c in enumerate(password)]


def flipped_salts(salt: bytes) -> list[bytes]:
    """The salt with one bit flipped, once for each bit."""
    return [bytes(b ^ (1 << (7 - bit % 8)) if j == bit // 8 else b for j, b in enumerate(salt))
            for bit in range(8 * len(salt))]  # fmt: skip

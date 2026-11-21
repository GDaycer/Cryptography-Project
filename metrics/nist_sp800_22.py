"""NIST SP 800-22 Rev 1a statistical tests for random bit sequences.

The tests themselves come from the ``nist80022`` package (MIT), bundled in
``third_party/nist80022`` with two bugs fixed (see its PATCHES.md). Together
they reproduce the reference p-values of NIST's own Statistical Test Suite
(STS 2.1.2) on NIST's ``data.e`` sample; tests/test_nist_sp800_22.py checks
that. This module only picks the parameters NIST's suite uses, skips a test
when the sequence is shorter than NIST requires, and applies NIST's decision
rule: a p-value below ALPHA = 0.01 means "not random" for that statistic.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from third_party.nist80022.ApproximateEntropy import ApproximateEntropy
from third_party.nist80022.Complexity import ComplexityTest
from third_party.nist80022.CumulativeSum import CumulativeSums
from third_party.nist80022.FrequencyTest import FrequencyTest
from third_party.nist80022.Matrix import Matrix
from third_party.nist80022.RandomExcursions import RandomExcursions
from third_party.nist80022.RunTest import RunTest
from third_party.nist80022.Serial import Serial
from third_party.nist80022.Spectral import SpectralTest
from third_party.nist80022.TemplateMatching import TemplateMatching
from third_party.nist80022.Universal import Universal

ALPHA = 0.01  # NIST's significance level (SP 800-22 section 4.2)
EXCURSION_STATES = ("-4", "-3", "-2", "-1", "+1", "+2", "+3", "+4")
VARIANT_STATES = tuple(f"{x:+d}" for x in (*range(-9, 0), *range(1, 10)))


@dataclass(frozen=True)
class NistTest:
    """One of the 15 tests: its name, SP 800-22 section and minimum length in bits."""

    name: str
    section: str
    min_bits: int
    run: Callable[[str], list[tuple[str, float]]]  # bits -> [(statistic label, p-value)]


@dataclass(frozen=True)
class PValue:
    """One p-value from one test, or a skipped test (p_value None) with the reason."""

    test: str
    section: str
    statistic: str
    p_value: float | None
    note: str = ""

    @property
    def passed(self) -> bool | None:
        return None if self.p_value is None else self.p_value >= ALPHA


def _serial_m(n: int) -> int:
    """Block length for the serial test: NIST's 16, kept below log2(n) - 2 (section 2.11.7)."""
    return min(16, int(math.log2(n)) - 3)


def _apen_m(n: int) -> int:
    """Block length for approximate entropy: NIST's 10, kept below log2(n) - 5 (section 2.12.7)."""
    return min(10, int(math.log2(n)) - 6)


def _only(results: list | tuple) -> list[tuple[str, float]]:
    if isinstance(results, tuple):  # runs test: (0.0, False) when the frequency pre-test fails (section 2.3.4)
        return [("", float(results[0]))]
    return [("", float(p)) for _, p, _ in results]


def _labelled(results: list, labels: tuple[str, ...]) -> list[tuple[str, float]]:
    return [(label, float(p)) for label, (_, p, _) in zip(labels, results, strict=True)]


def _excursions(bits: str) -> list[tuple[str, float]]:
    return _labelled(RandomExcursions.random_excursions_test(bits), tuple(f"x = {s}" for s in EXCURSION_STATES))


def _variant(bits: str) -> list[tuple[str, float]]:
    return _labelled(RandomExcursions.variant_test(bits), tuple(f"x = {s}" for s in VARIANT_STATES))


# Parameters are NIST STS 2.1.2's defaults (serial and approximate entropy shrink
# m for short inputs). Minimum lengths are each test's "input size
# recommendation" in SP 800-22 Rev 1a, section 2; where NIST gives none, the
# minimum is what the parameters need (serial, approximate entropy, template).
TESTS: tuple[NistTest, ...] = (
    NistTest("Frequency (monobit)", "2.1", 100, lambda b: _only(FrequencyTest.monobit_test(b))),
    NistTest("Frequency within a block", "2.2", 100, lambda b: _only(FrequencyTest.block_frequency(b, 128))),
    NistTest("Runs", "2.3", 100, lambda b: _only(RunTest.run_test(b))),
    NistTest("Longest run of ones in a block", "2.4", 128, lambda b: _only(RunTest.longest_one_block_test(b))),
    NistTest("Binary matrix rank", "2.5", 38_912, lambda b: _only(Matrix.binary_matrix_rank_text(b))),
    NistTest("Discrete Fourier transform (spectral)", "2.6", 1_000, lambda b: _only(SpectralTest.spectral_test(b))),
    NistTest("Non-overlapping template matching", "2.7", 1_000,  # no NIST minimum; 8 blocks
             lambda b: _labelled(TemplateMatching.non_overlapping_test(b, template_pattern="000000001", block=8),
                                 ("B = 000000001",))),
    NistTest("Overlapping template matching", "2.8", 1_000_000,
             lambda b: _only(TemplateMatching.overlapping_patterns(b, pattern_size=9, block_size=1032))),
    NistTest("Maurer's universal statistical", "2.9", 387_840, lambda b: _only(Universal.statistical_test(b))),
    NistTest("Linear complexity", "2.10", 1_000_000,
             lambda b: _only(ComplexityTest.linear_complexity_test(b, block_size=500))),
    NistTest("Serial", "2.11", 2**10,
             lambda b: _labelled(Serial.serial_test(b, pattern_length=_serial_m(len(b))),
                                 (f"∇ψ², m = {_serial_m(len(b))}", f"∇²ψ², m = {_serial_m(len(b))}"))),
    NistTest("Approximate entropy", "2.12", 2**10,
             lambda b: _labelled(ApproximateEntropy.approximate_entropy_test(b, pattern_length=_apen_m(len(b))),
                                 (f"m = {_apen_m(len(b))}",))),
    NistTest("Cumulative sums", "2.13", 100,
             lambda b: [("forward", float(CumulativeSums.cumulative_sums_test(b, 0)[0][1])),
                        ("backward", float(CumulativeSums.cumulative_sums_test(b, 1)[0][1]))]),
    NistTest("Random excursions", "2.14", 1_000_000, _excursions),
    NistTest("Random excursions variant", "2.15", 1_000_000, _variant),
)  # fmt: skip


def cycles(bits: str) -> int:
    """Number of cycles J of the ±1 random walk (returns to zero), as in sections 2.14 and 2.15."""
    steps = np.where(np.frombuffer(bits.encode(), dtype=np.uint8) == ord("1"), 1, -1)
    return int(np.count_nonzero(np.cumsum(steps) == 0)) + 1


def run_battery(bits: str, progress: Callable[[float, str], None] | None = None) -> list[PValue]:
    """Run all 15 tests on ``bits`` (a string of "0" and "1"); return every p-value in order."""
    if not bits or set(bits) - {"0", "1"}:
        raise ValueError("bits must be a non-empty string of 0 and 1")
    n, out = len(bits), []
    for i, test in enumerate(TESTS):
        if progress:
            progress(i / len(TESTS), test.name)
        if n < test.min_bits:
            out.append(PValue(test.name, test.section, "", None, f"needs ≥ {test.min_bits:,} bits"))
            continue
        if test.section in ("2.14", "2.15") and (j := cycles(bits)) < max(0.005 * math.sqrt(n), 500):
            out.append(PValue(test.name, test.section, "", None, f"only {j} cycles; NIST needs ≥ 500"))
            continue
        out += [PValue(test.name, test.section, label, p) for label, p in test.run(bits)]
    if progress:
        progress(1.0, "Done")
    return out


def allowed_failures(count: int, alpha: float = ALPHA, confidence: float = 0.99) -> int:
    """How many of ``count`` p-values may fall below ``alpha`` by chance alone.

    For truly random data each p-value is below alpha with probability alpha,
    so the number of failures is Binomial(count, alpha). This returns the
    smallest k with P(failures > k) ≤ 1 - confidence.
    """
    total, k = 0.0, 0
    while True:
        total += math.comb(count, k) * alpha**k * (1 - alpha) ** (count - k)
        if 1 - total <= 1 - confidence:
            return k
        k += 1


def to_bits(data: bytes) -> str:
    """Bytes as a string of "0"/"1", most significant bit first."""
    return "".join(f"{b:08b}" for b in data)

"""The bundled SP 800-22 tests must reproduce NIST's own suite (STS 2.1.2) on NIST's data.e.

data.e, shipped with NIST's suite, is the first 1,000,000 bits of the binary
expansion of e. It is computed here instead of being stored. The expected
p-values are the ones NIST STS 2.1.2 prints for it with its default
parameters (they also appear in SP 800-22 Rev 1a, Appendix B).
"""

import pytest

from metrics import nist_sp800_22 as nist

N = 1_000_000
STS_REFERENCE = {  # (test, statistic) -> p-value from NIST STS 2.1.2 on data.e
    ("Frequency (monobit)", ""): 0.953749,
    ("Frequency within a block", ""): 0.211072,
    ("Runs", ""): 0.561917,
    ("Longest run of ones in a block", ""): 0.718945,
    ("Binary matrix rank", ""): 0.306156,
    ("Discrete Fourier transform (spectral)", ""): 0.847187,
    ("Non-overlapping template matching", "B = 000000001"): 0.078790,
    ("Overlapping template matching", ""): 0.110434,
    ("Maurer's universal statistical", ""): 0.282568,
    ("Linear complexity", ""): 0.826335,
    ("Serial", "∇ψ², m = 16"): 0.766182,
    ("Serial", "∇²ψ², m = 16"): 0.462921,
    ("Approximate entropy", "m = 10"): 0.700073,
    ("Cumulative sums", "forward"): 0.669886,
    ("Cumulative sums", "backward"): 0.724265,
    ("Random excursions", "x = -4"): 0.573306,
    ("Random excursions", "x = -3"): 0.197996,
    ("Random excursions", "x = -2"): 0.164011,
    ("Random excursions variant", "x = -9"): 0.858946,
    ("Random excursions variant", "x = -8"): 0.794755,
    ("Random excursions variant", "x = -7"): 0.576249,
}


def e_bits(n: int) -> str:
    """The first n bits of e in binary (10.1011011...), by binary splitting of sum 1/k!."""

    def split(a: int, b: int) -> tuple[int, int]:  # sum_{k=a+1}^{b} a!/k! as p/q
        if b - a == 1:
            return 1, b
        m = (a + b) // 2
        p1, q1 = split(a, m)
        p2, q2 = split(m, b)
        return p1 * q2 + p2, q1 * q2

    p, q = split(0, 70_000)  # 70,000! >> 2^(n+64), so the tail is far below the last bit
    return bin(((p + q) << (n + 64)) // q)[2 : 2 + n]


@pytest.fixture(scope="module")
def battery() -> dict[tuple[str, str], float]:
    bits = e_bits(N)
    assert bits.startswith("1010110111111000010101000101100010100010") and bits.count("1") == 500_029
    return {(r.test, r.statistic): r.p_value for r in nist.run_battery(bits)}


def test_all_fifteen_tests_run_on_a_million_bits(battery: dict) -> None:
    assert {test for test, _ in battery} == {t.name for t in nist.TESTS}
    assert None not in battery.values()
    assert len(battery) == 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 2 + 1 + 2 + 8 + 18


@pytest.mark.parametrize("key", list(STS_REFERENCE), ids=lambda k: f"{k[0]} {k[1]}".strip())
def test_matches_nist_sts_reference(battery: dict, key: tuple[str, str]) -> None:
    assert battery[key] == pytest.approx(STS_REFERENCE[key], abs=2e-6)


def test_short_input_skips_tests_nist_says_need_more_bits() -> None:
    results = nist.run_battery(e_bits(50_000))
    skipped = {r.test for r in results if r.p_value is None}
    assert skipped == {"Overlapping template matching", "Maurer's universal statistical", "Linear complexity",
                       "Random excursions", "Random excursions variant"}  # fmt: skip
    assert all(r.passed for r in results if r.p_value is not None)


def test_obviously_non_random_input_fails() -> None:
    results = nist.run_battery("0110" * 25_000)
    assert sum(r.passed is False for r in results) >= 5


def test_input_validation_and_helpers() -> None:
    with pytest.raises(ValueError):
        nist.run_battery("0102")
    assert nist.to_bits(b"\x80\x01") == "1000000000000001"
    assert nist.allowed_failures(1) == 0 and nist.allowed_failures(15) == 1 and nist.allowed_failures(41) == 2
    assert nist.cycles("1010") == 3  # walk 1,0,1,0 returns to zero twice -> J = 3 (NIST counts the end)

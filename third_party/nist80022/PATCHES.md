# nist80022 (bundled)

NIST SP 800-22 Rev 1a statistical tests, from the `nist80022` package 0.2.0 on PyPI
(https://github.com/cpagravel/randomness_testsuite, MIT licence, see `LICENSE`).
It is bundled because the published version has two bugs. Everything else is
unchanged.

1. `RunTest.py`, longest run of ones: it called `scipy.zeros`, which recent SciPy
   versions no longer have, so the test crashed. It now uses `numpy.zeros`.
2. `Universal.py`, Maurer's universal test: the block length L was chosen by an
   `elif` chain that checked the smallest length first, so every sequence of
   387,840 bits or more got L = 6 (1,000,000 bits should get L = 7), and the
   p-value was wrong. It now picks the largest L the length allows (SP 800-22
   section 2.9.7), and L = 16 is accepted.

With both fixes, all 15 tests reproduce the p-values of NIST's own Statistical
Test Suite (STS 2.1.2, from csrc.nist.gov) on NIST's `data.e` sample, the first
1,000,000 bits of e. `tests/test_nist_sp800_22.py` checks this.

The other Python port on PyPI, `nistrng` 1.2.3, was checked the same way and
got 5 of the 15 tests wrong, so it is not used.

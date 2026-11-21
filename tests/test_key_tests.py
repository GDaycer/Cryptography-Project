"""Uniqueness and unpredictability checks (metrics/key_tests.py) on keys with known properties.

"Random" keys come from a seeded generator so the tests are repeatable: a
check at alpha = 0.01 fails truly random keys 1 time in 100 by design.
"""

import random

import numpy as np

from metrics import key_tests


RNG = random.Random(2026)


def random_keys(n: int, size: int = 32) -> list[bytes]:
    return [RNG.randbytes(size) for _ in range(n)]


def test_random_keys_are_unique() -> None:
    checks, d = key_tests.uniqueness(random_keys(300))
    assert all(c.passed for c in checks), checks
    assert d.size == 300 * 299 // 2 and 120 < d.mean() < 136


def test_duplicates_and_related_keys_fail_uniqueness() -> None:
    keys = random_keys(100)
    checks, _ = key_tests.uniqueness(keys + keys[:1])
    assert not checks[0].passed  # a duplicate key
    assert not checks[2].passed  # closest pair 0 bits apart
    near = [bytes([k[0] ^ 1]) + k[1:] for k in keys]  # each key has a twin one bit away
    assert not key_tests.uniqueness(keys + near)[0][2].passed
    biased = [bytes(b & 0x7F for b in k) for k in keys]  # every byte's top bit is 0
    assert not key_tests.uniqueness(biased)[0][1].passed  # pairs too close on average


def test_pairwise_distances_match_a_direct_count() -> None:
    keys = random_keys(5)
    direct = [sum(bin(x ^ y).count("1") for x, y in zip(a, b)) for i, a in enumerate(keys) for b in keys[i + 1 :]]
    assert key_tests.pairwise_distances(keys).tolist() == direct


def test_avalanche_passes_for_random_and_fails_for_weak_derivation() -> None:
    base = random_keys(1)[0]
    assert key_tests.avalanche("random", base, random_keys(156)).passed
    assert key_tests.strict_avalanche(base, random_keys(156)).passed
    weak = [bytes([base[0] ^ (1 << (i % 8))]) + base[1:] for i in range(156)]  # one input bit -> one key bit
    assert not key_tests.avalanche("weak", base, weak).passed
    assert not key_tests.strict_avalanche(base, weak).passed


def test_near_miss_inputs() -> None:
    salt = random_keys(1, 16)[0]
    salts = key_tests.flipped_salts(salt)
    assert len(set(salts)) == 128
    assert all(np.unpackbits(np.frombuffer(bytes(a ^ b for a, b in zip(s, salt)), np.uint8)).sum() == 1 for s in salts)
    passwords = key_tests.near_miss_passwords("abc")
    assert passwords == ["`bc", "acc", "abb"]

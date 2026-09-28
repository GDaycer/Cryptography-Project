"""Tests for crypto.container."""

import struct
import zlib

import pytest

from crypto import container
from crypto.ciphers import Algorithm
from crypto.errors import GENERIC_MESSAGE, DecryptionError

PW = "correct horse battery staple"
ALGS = list(Algorithm)


@pytest.fixture(scope="module", params=ALGS, ids=lambda a: a.label)
def sealed(request: pytest.FixtureRequest) -> tuple[Algorithm, bytes]:
    return request.param, container.seal("Meet at noon. Ünïcödé ✓", PW, request.param)


def test_round_trip(sealed: tuple[Algorithm, bytes]) -> None:
    _, blob = sealed
    assert container.open_container(blob, PW) == "Meet at noon. Ünïcödé ✓"


def test_header_layout(sealed: tuple[Algorithm, bytes]) -> None:
    alg, blob = sealed
    magic, version, alg_id, salt, nonce, length = struct.unpack(">4sBB16s12sI", blob[:38])
    assert magic == container.MAGIC
    assert version == container.VERSION
    assert alg_id == alg.value
    assert len(blob) == 38 + length + 16


def test_overhead_is_54_bytes() -> None:
    assert container.HEADER_SIZE == 38
    assert container.OVERHEAD == 54
    text = "hello " * 50
    blob = container.seal(text, PW, Algorithm.AES_256_GCM)
    compressed = zlib.compress(text.encode(), level=9)
    assert len(blob) == container.sealed_size(len(compressed)) == 54 + len(compressed)


@pytest.mark.parametrize("text", ["", "a", "x" * 20_000])
def test_edge_case_texts(text: str) -> None:
    blob = container.seal(text, PW, Algorithm.CHACHA20_POLY1305)
    assert container.open_container(blob, PW) == text


def test_fresh_salt_and_nonce_every_seal() -> None:
    a = container.seal("same", PW, Algorithm.AES_256_GCM)
    b = container.seal("same", PW, Algorithm.AES_256_GCM)
    assert a[6:22] != b[6:22]  # salt
    assert a[22:34] != b[22:34]  # nonce
    assert a[38:] != b[38:]


def test_trailing_bytes_ignored(sealed: tuple[Algorithm, bytes]) -> None:
    _, blob = sealed
    assert container.open_container(blob + bytes(100), PW) == "Meet at noon. Ünïcödé ✓"


@pytest.mark.parametrize("password", ["wrong", "correct horse battery staplf", ""])
def test_wrong_password(sealed: tuple[Algorithm, bytes], password: str) -> None:
    _, blob = sealed
    with pytest.raises(DecryptionError) as exc:
        container.open_container(blob, password)
    assert str(exc.value) == GENERIC_MESSAGE
    assert exc.value.__cause__ is None


# One byte in every field: magic, version, alg id, salt, nonce, length, ciphertext, tag.
@pytest.mark.parametrize("pos", [0, 4, 5, 10, 30, 37, 40, -1])
def test_tampering_fails(sealed: tuple[Algorithm, bytes], pos: int) -> None:
    _, blob = sealed
    tampered = bytearray(blob)
    tampered[pos] ^= 0x01
    with pytest.raises(DecryptionError):
        container.open_container(bytes(tampered), PW)


def test_swapped_alg_id_fails(sealed: tuple[Algorithm, bytes]) -> None:
    alg, blob = sealed
    other = next(a for a in Algorithm if a != alg)
    tampered = blob[:5] + bytes([other.value]) + blob[6:]
    with pytest.raises(DecryptionError):
        container.open_container(tampered, PW)


@pytest.mark.parametrize("data", [b"", b"SVS", bytes(53), bytes(200)])
def test_garbage_and_truncated_input(data: bytes) -> None:
    with pytest.raises(DecryptionError):
        container.open_container(data, PW)


def test_truncated_container(sealed: tuple[Algorithm, bytes]) -> None:
    _, blob = sealed
    with pytest.raises(DecryptionError):
        container.open_container(blob[:-1], PW)


def test_argon2_runs_even_for_garbage(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    real = container.derive_key
    monkeypatch.setattr(container, "derive_key", lambda pw, salt: calls.append(1) or real(pw, salt))
    with pytest.raises(DecryptionError):
        container.open_container(b"not a container", PW)
    assert calls == [1]

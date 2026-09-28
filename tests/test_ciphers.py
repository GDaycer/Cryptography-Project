"""Tests for crypto.ciphers."""

import pytest

from crypto.ciphers import TAG_SIZE, Algorithm, get_cipher
from crypto.errors import GENERIC_MESSAGE, DecryptionError
from crypto.keygen import new_nonce

KEY = bytes(range(32))
ALGS = list(Algorithm)


@pytest.mark.parametrize("alg", ALGS)
@pytest.mark.parametrize("size", [0, 1, 16, 1000])
def test_round_trip_and_no_padding(alg: Algorithm, size: int) -> None:
    cipher = get_cipher(alg)
    nonce = new_nonce()
    plaintext = bytes(range(256)) * 4
    plaintext = plaintext[:size]
    ct = cipher.encrypt(KEY, nonce, plaintext, b"aad")
    assert len(ct) == size + TAG_SIZE
    assert cipher.decrypt(KEY, nonce, ct, b"aad") == plaintext


@pytest.mark.parametrize("alg", ALGS)
def test_any_change_fails_with_generic_error(alg: Algorithm) -> None:
    cipher = get_cipher(alg)
    nonce = new_nonce()
    ct = cipher.encrypt(KEY, nonce, b"secret message", b"header")
    flipped = bytes([ct[0] ^ 1]) + ct[1:]
    bad_cases = [
        (bytes(32), nonce, ct, b"header"),  # wrong key
        (KEY, new_nonce(), ct, b"header"),  # wrong nonce
        (KEY, nonce, ct, b"headeR"),  # wrong AAD
        (KEY, nonce, flipped, b"header"),  # tampered ciphertext
        (KEY, nonce, ct[:-1], b"header"),  # truncated tag
    ]
    for key, n, c, aad in bad_cases:
        with pytest.raises(DecryptionError) as exc:
            cipher.decrypt(key, n, c, aad)
        assert str(exc.value) == GENERIC_MESSAGE


def test_ciphers_differ() -> None:
    nonce = new_nonce()
    aes = get_cipher(Algorithm.AES_256_GCM).encrypt(KEY, nonce, b"x" * 32, b"")
    chacha = get_cipher(Algorithm.CHACHA20_POLY1305).encrypt(KEY, nonce, b"x" * 32, b"")
    assert aes != chacha


def test_alg_ids_and_labels() -> None:
    assert Algorithm.AES_256_GCM.value == 1
    assert Algorithm.CHACHA20_POLY1305.value == 2
    assert Algorithm.AES_256_GCM.label == "AES-256-GCM"
    assert Algorithm.CHACHA20_POLY1305.label == "ChaCha20-Poly1305"


@pytest.mark.parametrize("alg", ALGS)
def test_rejects_bad_key_or_nonce_size(alg: Algorithm) -> None:
    cipher = get_cipher(alg)
    with pytest.raises(ValueError):
        cipher.encrypt(bytes(16), new_nonce(), b"x", b"")
    with pytest.raises(ValueError):
        cipher.encrypt(KEY, bytes(8), b"x", b"")

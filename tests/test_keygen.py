"""Tests for crypto.keygen."""

import pytest

from crypto import keygen


def test_key_is_32_bytes_and_deterministic() -> None:
    salt = bytes(range(16))
    key = keygen.derive_key("correct horse", salt)
    assert len(key) == 32
    assert keygen.derive_key("correct horse", salt) == key


def test_key_depends_on_password_and_salt() -> None:
    salt = bytes(16)
    key = keygen.derive_key("password", salt)
    assert keygen.derive_key("passwore", salt) != key
    assert keygen.derive_key("password", b"\x01" + bytes(15)) != key


def test_empty_and_unicode_passwords_accepted() -> None:
    salt = bytes(16)
    assert len(keygen.derive_key("", salt)) == 32
    assert len(keygen.derive_key("şifre-🔑", salt)) == 32


def test_known_argon2id_parameters() -> None:
    # Pins the KDF parameters: a change here breaks decryption of old videos.
    from argon2.low_level import Type, hash_secret_raw

    salt = b"0123456789abcdef"
    expected = hash_secret_raw(b"pw", salt, 3, 65536, 4, 32, Type.ID)
    assert keygen.derive_key("pw", salt) == expected


def test_rejects_wrong_salt_size() -> None:
    with pytest.raises(ValueError):
        keygen.derive_key("pw", bytes(15))


def test_salt_and_nonce_sizes_and_freshness() -> None:
    salts = {keygen.new_salt() for _ in range(100)}
    nonces = {keygen.new_nonce() for _ in range(100)}
    assert len(salts) == 100 and all(len(s) == 16 for s in salts)
    assert len(nonces) == 100 and all(len(n) == 12 for n in nonces)

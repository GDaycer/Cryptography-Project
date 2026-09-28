"""Argon2id key derivation and CSPRNG salt/nonce generation."""

import secrets

from argon2.low_level import Type, hash_secret_raw

KEY_SIZE = 32
SALT_SIZE = 16
NONCE_SIZE = 12

# Argon2id cost parameters. They are not stored in the container, so changing
# them makes existing stego videos undecryptable (bump the container VERSION).
ARGON2_TIME_COST = 3
ARGON2_MEMORY_KIB = 64 * 1024
ARGON2_PARALLELISM = 4


def new_salt() -> bytes:
    """Return a fresh 16-byte salt from the OS CSPRNG."""
    return secrets.token_bytes(SALT_SIZE)


def new_nonce() -> bytes:
    """Return a fresh 12-byte nonce from the OS CSPRNG."""
    return secrets.token_bytes(NONCE_SIZE)


def derive_key(password: str, salt: bytes) -> bytes:
    """Derive a 32-byte key from ``password`` and ``salt`` with Argon2id.

    The password is UTF-8 encoded. An empty password is accepted (it simply
    yields a key that will not match), so the UI can treat it like any other
    wrong password.
    """
    if len(salt) != SALT_SIZE:
        raise ValueError(f"salt must be {SALT_SIZE} bytes")
    return hash_secret_raw(
        secret=password.encode("utf-8"),
        salt=salt,
        time_cost=ARGON2_TIME_COST,
        memory_cost=ARGON2_MEMORY_KIB,
        parallelism=ARGON2_PARALLELISM,
        hash_len=KEY_SIZE,
        type=Type.ID,
    )

"""AES-256-GCM and ChaCha20-Poly1305 behind one interface.

Both are AEAD ciphers with a 256-bit key, 96-bit nonce and 16-byte tag, and
neither pads, so ``len(ciphertext) == len(plaintext) + TAG_SIZE``.
"""

from dataclasses import dataclass
from enum import Enum

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305

from crypto.errors import DecryptionError
from crypto.keygen import KEY_SIZE, NONCE_SIZE

TAG_SIZE = 16


class Algorithm(Enum):
    """Supported ciphers; the value is the ALG_ID byte in the container."""

    AES_256_GCM = 1
    CHACHA20_POLY1305 = 2

    @property
    def label(self) -> str:
        """Human-readable name for the UI and result tables."""
        return _LABELS[self]


_LABELS = {
    Algorithm.AES_256_GCM: "AES-256-GCM",
    Algorithm.CHACHA20_POLY1305: "ChaCha20-Poly1305",
}

_AEAD_CLASSES = {
    Algorithm.AES_256_GCM: AESGCM,
    Algorithm.CHACHA20_POLY1305: ChaCha20Poly1305,
}


@dataclass(frozen=True)
class Cipher:
    """One AEAD cipher. Use :func:`get_cipher` to obtain an instance."""

    algorithm: Algorithm

    def encrypt(self, key: bytes, nonce: bytes, plaintext: bytes, aad: bytes) -> bytes:
        """Encrypt and authenticate; returns ``ciphertext || tag``.

        The caller supplies the nonce because it is part of the container
        header, which is itself the AAD. It must come from
        :func:`crypto.keygen.new_nonce` and never be reused with the same key.
        """
        _check_sizes(key, nonce)
        return _AEAD_CLASSES[self.algorithm](key).encrypt(nonce, plaintext, aad)

    def decrypt(self, key: bytes, nonce: bytes, ciphertext: bytes, aad: bytes) -> bytes:
        """Verify and decrypt ``ciphertext || tag``.

        Raises :class:`DecryptionError` if the key, nonce, AAD or ciphertext
        is wrong.
        """
        _check_sizes(key, nonce)
        try:
            return _AEAD_CLASSES[self.algorithm](key).decrypt(nonce, ciphertext, aad)
        except InvalidTag:
            raise DecryptionError() from None


def get_cipher(algorithm: Algorithm) -> Cipher:
    """Return the cipher for ``algorithm``."""
    return Cipher(Algorithm(algorithm))


def _check_sizes(key: bytes, nonce: bytes) -> None:
    if len(key) != KEY_SIZE:
        raise ValueError(f"key must be {KEY_SIZE} bytes")
    if len(nonce) != NONCE_SIZE:
        raise ValueError(f"nonce must be {NONCE_SIZE} bytes")

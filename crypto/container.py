"""Container format for the bytes hidden in the video.

Layout (big-endian integers)::

    MAGIC(4) | VERSION(1) | ALG_ID(1) | SALT(16) | NONCE(12) | LEN(4) | CIPHERTEXT | TAG(16)

``LEN`` is the length of CIPHERTEXT (without the tag). The 38-byte header is
passed to the cipher as AAD, so any change to it fails decryption. The text is
zlib-compressed before encryption. Fixed overhead is 54 bytes.
"""

import struct
import zlib
from dataclasses import dataclass

from crypto.ciphers import TAG_SIZE, Algorithm, get_cipher
from crypto.errors import DecryptionError
from crypto.keygen import NONCE_SIZE, SALT_SIZE, derive_key, new_nonce, new_salt

MAGIC = b"SVS\x00"
VERSION = 1

_HEADER = struct.Struct(f">4sBB{SALT_SIZE}s{NONCE_SIZE}sI")
HEADER_SIZE = _HEADER.size
OVERHEAD = HEADER_SIZE + TAG_SIZE

# Upper bound on decompressed text, so a crafted container cannot exhaust memory.
MAX_TEXT_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class Header:
    """Parsed container header."""

    algorithm: Algorithm
    salt: bytes
    nonce: bytes
    length: int

    def pack(self) -> bytes:
        """Serialize to the 38 header bytes."""
        return _HEADER.pack(MAGIC, VERSION, self.algorithm.value, self.salt, self.nonce, self.length)


def seal(text: str, password: str, algorithm: Algorithm) -> bytes:
    """Compress, encrypt and wrap ``text`` in a container.

    A fresh salt and nonce are generated on every call, so sealing the same
    text twice with the same password gives unrelated output.
    """
    compressed = zlib.compress(text.encode("utf-8"), level=9)
    if len(compressed) > 0xFFFFFFFF:
        raise ValueError("text too large for the container")
    header = Header(Algorithm(algorithm), new_salt(), new_nonce(), len(compressed))
    aad = header.pack()
    key = derive_key(password, header.salt)
    return aad + get_cipher(header.algorithm).encrypt(key, header.nonce, compressed, aad)


def sealed_size(compressed_len: int) -> int:
    """Container size in bytes for a compressed plaintext of ``compressed_len`` bytes."""
    return OVERHEAD + compressed_len


def open_container(data: bytes, password: str) -> str:
    """Verify, decrypt and decompress a container; return the text.

    Bytes after the end of the container (e.g. chunk padding) are ignored.
    Every failure, whatever its cause, raises :class:`DecryptionError`.
    Argon2id runs even when the header is malformed, so response time does not
    reveal which step failed.
    """
    header = _parse_header(data)
    key = derive_key(password, header.salt if header else bytes(SALT_SIZE))
    if header is None:
        raise DecryptionError()

    aad = data[:HEADER_SIZE]
    body = data[HEADER_SIZE : HEADER_SIZE + header.length + TAG_SIZE]
    compressed = get_cipher(header.algorithm).decrypt(key, header.nonce, body, aad)
    try:
        inflater = zlib.decompressobj()
        raw = inflater.decompress(compressed, MAX_TEXT_BYTES)
        if inflater.unconsumed_tail or not inflater.eof:
            raise DecryptionError()
        return raw.decode("utf-8")
    except (zlib.error, UnicodeDecodeError):
        raise DecryptionError() from None


def is_well_formed(data: bytes) -> bool:
    """True if ``data`` starts with a valid-looking container header.

    Cheap and password-free: used by the extractor to reject garbage before
    trying the next candidate. It says nothing about authenticity.
    """
    return _parse_header(data) is not None


def _parse_header(data: bytes) -> Header | None:
    """Parse and sanity-check the header; ``None`` if it is not a valid container."""
    if len(data) < OVERHEAD:
        return None
    magic, version, alg_id, salt, nonce, length = _HEADER.unpack_from(data)
    if magic != MAGIC or version != VERSION:
        return None
    if alg_id not in {a.value for a in Algorithm}:
        return None
    if len(data) < OVERHEAD + length:
        return None
    return Header(Algorithm(alg_id), salt, nonce, length)

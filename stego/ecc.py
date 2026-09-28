"""Reed-Solomon coding, chunking, frame layout and soft combining of copies.

Encoding a payload (the crypto container):

1. Reed-Solomon encode it: 32 parity bytes per 255-byte codeword. Call the
   result the *stream*; its length is ``stream_len``.
2. Stripe the stream over K chunks byte by byte (byte j goes to chunk j mod K),
   so losing a whole chunk costs only a few bytes of every codeword, which RS
   repairs as erasures. Each chunk ends with a trailer (K, stream_len) and a
   CRC32 over data and trailer.
3. The ``K * frame_copies`` frames used form rounds of K frames; round c
   carries copy c of every chunk, in an order shuffled per round (see
   :func:`slot_chunk`). Without the shuffle, K could match the encoder's
   I/P/B frame pattern, and some chunks would only ever land on B-frames,
   where headers rarely survive.

Every frame has two regions at pseudo-random block positions:

- **Frame header** (chunk index, copy number, CRC-16), repeated
  ``header_copies`` times and read frame by frame. The CRC also lets the
  decoder recognise the robustness level and step size.
- **Chunk** (data, trailer, CRC32), repeated ``bit_copies`` times, at a block
  order that depends on (chunk index, copy number). Copies therefore sit on
  different blocks, so a block that H.264 always destroys (flat or clipped
  areas) cannot spoil every copy of the same bit.

Decoding sums soft decisions (see :func:`stego.dct_qim.soft_bits`) over every
copy of every bit, and only then checks CRCs and runs Reed-Solomon.
"""

import binascii
import math
import struct
import zlib
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from reedsolo import RSCodec

RS_NSYM = 32
RS_NSIZE = 255
_RS = RSCodec(RS_NSYM, nsize=RS_NSIZE)

_SEED = 0x5653_5300  # layout seed; changing it breaks existing stego videos
_HEADER = struct.Struct(">HB")  # chunk index, copy number
HEADER_BITS = (_HEADER.size + 2) * 8  # + CRC-16
_TRAILER = struct.Struct(">HI")  # K, stream_len
_CRC32 = 4
CHUNK_OVERHEAD = _TRAILER.size + _CRC32
# Erasing all 32 parity symbols would let RS "correct" any word into some valid
# codeword; keeping 8 in reserve lets it still detect a hopeless one.
MAX_ERASURES = RS_NSYM - 8
# A frame without a readable header is assigned to a chunk copy only if its
# correlation with that chunk's estimate is this many standard deviations above chance.
Z_MIN = 6.0


class ExtractionError(Exception):
    """No valid payload could be recovered. Callers map this to DecryptionError."""


@dataclass(frozen=True)
class Level:
    """A robustness level: how many copies of each piece of data are embedded."""

    id: int
    name: str
    header_copies: int  # frame header copies per frame
    bit_copies: int  # copies of each chunk bit inside one frame
    frame_copies: int  # frames carrying each chunk


STANDARD = Level(1, "Standard", header_copies=3, bit_copies=1, frame_copies=1)
ROBUST = Level(2, "Robust", header_copies=24, bit_copies=8, frame_copies=8)  # tuned in step 4
LEVELS = {level.id: level for level in (STANDARD, ROBUST)}


@lru_cache(maxsize=16)
def dither(n_blocks: int) -> np.ndarray:
    """Per-block QIM dither in [0, 2) for a frame of ``n_blocks`` blocks."""
    return np.random.default_rng([_SEED, n_blocks, 1]).uniform(0, 2, n_blocks)


@dataclass(frozen=True)
class Layout:
    """Block positions of every region in a frame of ``n_blocks`` blocks."""

    n_blocks: int
    level: Level
    header_pos: np.ndarray  # (header_copies, HEADER_BITS)
    chunk_region: np.ndarray  # remaining blocks
    chunk_bits: int  # bits per chunk copy, including trailer and CRC32

    @property
    def chunk_bytes(self) -> int:
        """Stream bytes per chunk; 0 if the frame is too small for this level."""
        return max(0, self.chunk_bits // 8 - CHUNK_OVERHEAD)

    def chunk_positions(self, index: int, copy: int) -> np.ndarray:
        """(bit_copies, chunk_bits) block positions of one chunk copy."""
        rng = np.random.default_rng([_SEED, self.n_blocks, 2, index, copy])
        used = self.level.bit_copies * self.chunk_bits
        return rng.permutation(self.chunk_region)[:used].reshape(self.level.bit_copies, -1)


@lru_cache(maxsize=16)
def layout(n_blocks: int, level: Level) -> Layout:
    """The frame layout for ``level`` in a frame with ``n_blocks`` blocks."""
    h = level.header_copies * HEADER_BITS
    # A frame too small for the headers gets an empty layout (chunk_bytes == 0).
    perm = np.random.default_rng([_SEED, n_blocks]).permutation(max(n_blocks, h))
    region = perm[h:] if h <= n_blocks else perm[:0]
    return Layout(
        n_blocks=n_blocks,
        level=level,
        header_pos=perm[:h].reshape(level.header_copies, HEADER_BITS),
        chunk_region=region,
        chunk_bits=(len(region) // level.bit_copies) // 8 * 8,
    )


@lru_cache(maxsize=256)
def _round_order(k: int, copy: int) -> tuple[np.ndarray, np.ndarray]:
    """Chunk order of round ``copy`` and its inverse (chunk index -> position)."""
    order = np.random.default_rng([_SEED, 3, k, copy]).permutation(k)
    return order, np.argsort(order)


def slot_chunk(slot: int, k: int) -> tuple[int, int]:
    """(chunk index, copy number) carried by schedule slot ``slot`` (frame ``slot``)."""
    copy, position = divmod(slot, k)
    return int(_round_order(k, copy)[0][position]), copy


def chunk_slot(index: int, copy: int, k: int) -> int:
    """Schedule slot of chunk ``index``, copy ``copy``: the inverse of :func:`slot_chunk`."""
    return copy * k + int(_round_order(k, copy)[1][index])


# -- sizes -------------------------------------------------------------------


def rs_encoded_len(payload_len: int) -> int:
    """Stream length after Reed-Solomon encoding ``payload_len`` bytes."""
    return payload_len + RS_NSYM * math.ceil(payload_len / (RS_NSIZE - RS_NSYM))


def max_payload(n_blocks: int, n_frames: int, level: Level) -> int:
    """Largest payload (bytes) that fits in ``n_frames`` frames of ``n_blocks`` blocks."""
    lay = layout(n_blocks, level)
    if lay.chunk_bytes == 0:
        return 0
    max_k = min(n_frames // level.frame_copies, 0xFFFF)
    full, rest = divmod(max_k * lay.chunk_bytes, RS_NSIZE)
    return full * (RS_NSIZE - RS_NSYM) + max(0, rest - RS_NSYM)


def frames_needed(payload_len: int, n_blocks: int, level: Level) -> int:
    """Number of frames that encoding ``payload_len`` bytes will modify."""
    lay = layout(n_blocks, level)
    if lay.chunk_bytes == 0:
        raise ValueError("frame too small for this robustness level")
    return math.ceil(rs_encoded_len(payload_len) / lay.chunk_bytes) * level.frame_copies


# -- encoding ----------------------------------------------------------------


def _bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, np.uint8))


def _header(index: int, copy: int, level: Level) -> bytes:
    body = _HEADER.pack(index, copy)
    # The level id salts the CRC so headers only validate under the right layout.
    return body + struct.pack(">H", binascii.crc_hqx(body, level.id))


def encode(payload: bytes, n_blocks: int, level: Level) -> Iterator[np.ndarray]:
    """Yield one bit array (length ``n_blocks``) per frame to modify.

    Blocks not used by any region get random bits, so every block of a
    modified frame is changed in the same way.
    """
    lay = layout(n_blocks, level)
    if lay.chunk_bytes == 0:
        raise ValueError("frame too small for this robustness level")
    stream = bytes(_RS.encode(payload))
    k = math.ceil(len(stream) / lay.chunk_bytes)
    if k > 0xFFFF:
        raise ValueError("payload too large")
    trailer = _TRAILER.pack(k, len(stream))
    filler = np.random.default_rng()
    chunks = []
    for index in range(k):
        data = stream[index::k]
        pad = filler.bytes(lay.chunk_bytes - len(data))  # random, not zeros: no fingerprint
        body = data + pad + trailer
        chunks.append(_bits(body + struct.pack(">I", zlib.crc32(body))))

    for f in range(k * level.frame_copies):
        index, copy = slot_chunk(f, k)
        bits = filler.integers(0, 2, n_blocks, dtype=np.uint8)
        bits[lay.header_pos] = _bits(_header(index, copy, level))
        bits[lay.chunk_positions(index, copy)] = chunks[index]
        yield bits


# -- decoding ----------------------------------------------------------------


def _decide(soft: np.ndarray) -> bytes:
    """Soft values (> 0 means bit 0) to bytes."""
    return np.packbits((soft < 0).astype(np.uint8)).tobytes()


def read_header(soft_frame: np.ndarray, lay: Layout) -> tuple[int, int] | None:
    """(chunk index, copy number) from one frame's soft values; None if invalid."""
    return parse_header(soft_frame[lay.header_pos].sum(axis=0), lay.level)


def parse_header(soft_sum: np.ndarray, level: Level) -> tuple[int, int] | None:
    """Parse a frame header from soft values already summed over its copies."""
    raw = _decide(soft_sum)
    index, copy = _HEADER.unpack(raw[: _HEADER.size])
    if raw != _header(index, copy, level) or copy >= level.frame_copies:
        return None
    return index, copy


@dataclass
class Assembler:
    """Collects frames, works out which chunk copy each carries, then rebuilds the payload.

    A frame is assigned to a chunk copy by its frame header if that validates.
    Frames between two such frames are assigned by the schedule when no frame
    in between was dropped (frame gap equals slot gap). Otherwise the decoder
    uses the schedule (frame p holds schedule slot p, or
    a later one if earlier frames were dropped) to list the few copies the
    frame can hold, and accepts one only if the frame's soft values correlate
    overwhelmingly (z > ``Z_MIN``) with that chunk's combined estimate. After
    heavy re-encoding many headers are lost while the chunk data is still
    usable, so this recovers copies that would otherwise be wasted.
    """

    lay: Layout
    sums: dict[int, np.ndarray] = field(default_factory=dict)
    copies: dict[int, int] = field(default_factory=dict)
    frames_used: int = 0
    stats: dict[str, int] = field(default_factory=dict)  # filled by result()
    _frames: list[np.ndarray] = field(default_factory=list)
    _headers: list[tuple[int, int] | None] = field(default_factory=list)
    _positions: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)

    def add(self, soft_frame: np.ndarray) -> bool:
        """Add the next frame in video order; returns True if its header validated."""
        header = read_header(soft_frame, self.lay)
        self._frames.append(np.asarray(soft_frame, np.float32))
        self._headers.append(header)
        return header is not None

    def _chunk_soft(self, p: int, index: int, copy: int) -> np.ndarray:
        if (index, copy) not in self._positions:
            self._positions[index, copy] = self.lay.chunk_positions(index, copy)
        return self._frames[p][self._positions[index, copy]].sum(axis=0, dtype=np.float64)

    def _accumulate(self, p: int, index: int, copy: int) -> None:
        self.sums[index] = self.sums.get(index, 0) + self._chunk_soft(p, index, copy)
        self.copies[index] = self.copies.get(index, 0) + self.lay.level.bit_copies

    def _assign(self) -> None:
        """Fill ``sums`` and ``copies`` from header and correlation assignments."""
        self.sums, self.copies = {}, {}
        known = {p: h for p, h in enumerate(self._headers) if h is not None}
        if not known:
            self.frames_used = 0
            return
        k = _estimate_k(known)
        slots = {p: chunk_slot(index, copy, k) for p, (index, copy) in known.items() if index < k}
        by_header = len(slots)
        # Between two frames with known slots and no frame dropped in between
        # (the frame gap equals the slot gap), every frame's slot is determined.
        anchors = [(-1, -1), *sorted(slots.items())]
        for (pa, sa), (pb, sb) in zip(anchors, anchors[1:]):
            if sb - sa == pb - pa:
                slots.update({q: sa + (q - pa) for q in range(pa + 1, pb)})
        by_schedule = len(slots) - by_header
        for p, slot in slots.items():
            self._accumulate(p, *slot_chunk(slot, k))
        for _ in range(2):  # the second pass benefits from the first pass's copies
            for p in range(len(self._frames)):
                if p not in slots and (slot := self._match(p, slots, k)) is not None:
                    slots[p] = slot
                    self._accumulate(p, *slot_chunk(slot, k))
        self.frames_used = len(slots)
        self.stats = {"frames_by_header": by_header, "frames_by_schedule": by_schedule,
                      "frames_by_correlation": len(slots) - by_header - by_schedule}  # fmt: skip

    def _match(self, p: int, slots: dict[int, int], k: int) -> int | None:
        """The schedule slot frame ``p`` most likely carries, if the evidence is overwhelming."""
        before = [q for q in slots if q < p]
        after = [q for q in slots if q > p]
        lo = slots[max(before)] + (p - max(before)) if before else p
        if after:
            hi = slots[min(after)] - (min(after) - p)
        else:
            hi = lo + math.ceil(0.3 * (p - (max(before) if before else 0))) + 3
        hi = min(hi, k * self.lay.level.frame_copies - 1)
        taken = set(slots.values())
        best, best_z = None, Z_MIN
        for slot in range(max(0, lo - 1), hi + 1):
            index, copy = slot_chunk(slot, k)
            if slot in taken or index not in self.sums:
                continue
            v = self._chunk_soft(p, index, copy)
            norm = float(np.sqrt(v @ v))
            z = float(v @ np.sign(self.sums[index])) / norm if norm else 0.0
            if z > best_z:
                best, best_z = slot, z
        return best

    def result(self) -> bytes:
        """Reed-Solomon decode the combined chunks; raises ExtractionError on failure.

        Each codeword is tried with 0, 4, ... up to ``MAX_ERASURES`` of its least
        confident bytes marked as erasures (plus any bytes of chunks never
        seen). RS can repair twice as many erasures as unknown errors, so
        pointing it at the likely-bad bytes extends its reach.
        """
        self._assign()
        assigned = self.stats
        size = self.lay.chunk_bytes
        chunks, confidence, good = {}, {}, set()
        for index, soft in self.sums.items():
            raw = _decide(soft)
            body, crc = raw[:-_CRC32], raw[-_CRC32:]
            chunks[index] = body
            # Byte confidence: its weakest bit's |soft sum|, per copy combined.
            weakest = np.abs(soft[: size * 8]).reshape(size, 8).min(axis=1)
            confidence[index] = weakest / self.copies[index]
            if struct.unpack(">I", crc)[0] == zlib.crc32(body):
                good.add(index)
        k, n = self._trailer(chunks, good)
        stream = np.zeros(k * size, np.uint8)
        conf = np.full(k * size, -1.0)  # -1: chunk never seen, always erased
        for index in range(k):
            if index in chunks:
                stream[index::k] = np.frombuffer(chunks[index][:size], np.uint8)
                conf[index::k] = confidence[index]
        stream, conf = stream[:n], conf[:n]
        self.stats = {"frames_used": self.frames_used, "chunks": k,
                      "chunks_missing": sum(i not in chunks for i in range(k)),
                      "chunks_bad_crc": sum(i in chunks and i not in good for i in range(k)),
                      "codewords": math.ceil(n / RS_NSIZE), "bytes_corrected": 0, **assigned}  # fmt: skip

        out = bytearray()
        for start in range(0, n, RS_NSIZE):
            word, word_conf = stream[start : start + RS_NSIZE], conf[start : start + RS_NSIZE]
            decoded = _decode_codeword(word.tobytes(), word_conf)
            if decoded is None:
                raise ExtractionError()
            message, corrected = decoded
            out += message
            self.stats["bytes_corrected"] += corrected
        return bytes(out)

    def _trailer(self, chunks: dict[int, bytes], good: set[int]) -> tuple[int, int]:
        """K and stream_len: the most common trailer among CRC-valid chunks (or all)."""
        pool = [chunks[i] for i in good] or list(chunks.values())
        if not pool:
            raise ExtractionError()
        size = self.lay.chunk_bytes
        (k, n), _ = Counter(_TRAILER.unpack(c[size:]) for c in pool).most_common(1)[0]
        if k == 0 or math.ceil(n / size) != k:
            raise ExtractionError()
        return k, n


def _estimate_k(known: dict[int, tuple[int, int]]) -> int:
    """Number of chunks K that best explains the headers read at frame positions.

    Frame p with header (index, copy) holds schedule slot chunk_slot(index,
    copy, K), which is p or a little later if earlier frames were dropped.
    """
    p = np.array(list(known))
    index = np.array([h[0] for h in known.values()])
    copy = np.array([h[1] for h in known.values()])
    best_k, best_score = int(index.max()) + 1, -1
    for k in range(int(index.max()) + 1, int(index.max()) + 2 + int(p.max())):
        slots = np.array([chunk_slot(i, c, k) for i, c in zip(index, copy)])
        drift = slots - p
        score = int(np.count_nonzero((drift >= -1) & (drift <= 0.3 * p + 3)))
        if score > best_score:
            best_k, best_score = k, score
    return best_k


def _decode_codeword(word: bytes, confidence: np.ndarray) -> tuple[bytes, int] | None:
    """RS-decode one codeword, erasing its least confident bytes if needed.

    Returns (message bytes, bytes corrected) or None if every attempt fails.
    """
    order = np.argsort(confidence, kind="stable")
    unseen = int(np.count_nonzero(confidence < 0))
    if unseen > MAX_ERASURES:
        return None
    for extra in range(0, MAX_ERASURES - unseen + 1, 4):
        erase = sorted(order[: unseen + extra].tolist())
        try:
            message, _, errata = _RS.decode(word, erase_pos=erase or None)
        except Exception:  # reedsolo raises several types on failure
            continue
        return bytes(message), len(errata)
    return None

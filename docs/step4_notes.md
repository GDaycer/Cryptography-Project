# Build step 4: error correction, video I/O and pipeline

Modules: `stego/ecc.py`, `stego/video_io.py`, `core/pipeline.py`, plus a soft
read-out and dither in `stego/dct_qim.py`. Tuning script:
`python -m experiments.robust_tuning` (writes `results/robust_tuning.csv`).

## Final scheme

- **Dithered QIM.** Each block's Δ grid is shifted by a fixed pseudo-random
  offset. Blocks that H.264 flattens (dark, flat or clipped areas, shrunk
  coefficients) then read as random bits instead of confident zeros.
- **Reed-Solomon** 32/255, the stream striped byte-wise over K chunks. Each
  chunk: data + trailer (K, stream length) + CRC32.
- **Frame header** (chunk index, copy number, CRC-16 salted with the level id),
  repeated 3× (Standard) or 24× (Robust) per frame.
- **Schedule:** rounds of K frames, one copy of every chunk per round, chunk
  order shuffled per round; each copy at a different block order.
- **Decoder:**
  1. soft values per block;
  2. Δ and level found by trying candidates against the frame headers;
  3. frames assigned by header, else by schedule (no drop between two known
     frames), else by correlation with the chunk estimate (z > 6);
  4. all copies soft-summed; RS with the least confident bytes marked as
     erasures (at most 24, keeping 8 parity symbols to detect nonsense);
  5. result accepted only if it parses as a container, then Argon2id + AEAD.
- **Levels:** Standard = 1 copy; Robust = 8 copies per frame × 8 frames.

## Problems found and fixed along the way

| Symptom | Cause | Fix |
|---|---|---|
| Global header failed even with 256 copies summed | Fixed block positions + plain QIM: dead blocks are wrong the same way in every frame | Dithered QIM; header data moved into chunks at varying positions |
| RS failed with few chunks | Erasing a whole bad chunk costs ~37 bytes per codeword | Byte-level soft-decision erasures |
| Garbage "decoded" at a wrong Δ | 32 erasures let RS turn any word into a codeword | Cap erasures at 24; require a well-formed container; rank Δ candidates by header agreement |
| At CRF 23 only 1 in 4 headers readable | x264 B-frames | Assign header-less frames by schedule and correlation |
| One chunk never recovered | K = 4 matched x264's 4-frame I/P-B pattern | Shuffle chunk order per round |
| MKV read with an extra frame | ffmpeg duplicated frames to fill the audio's duration | Read frames with `-fps_mode passthrough` |

## Robust level validation (5 clips × 3 payloads, ~600-byte container, 640×480)

| Copies | CRF 18 | CRF 23 | CRF 28 | Worst RS load at CRF 23 |
|---|---|---|---|---|
| 8 × 4 = 32 | 15/15 | 15/15 | 0/15 | 5.75 bytes/codeword |
| **8 × 8 = 64 (chosen)** | 15/15 | 15/15 | 6/15 | 0.25 bytes/codeword |

32 copies also failed CRF 23 every time on the synthetic noise-texture test
clip (about 33 % raw errors); 64 copies decoded it every time. CRF 28 is the
breaking point.

## 1920×1080, 20 s (500 frames), 2,000-character text, Robust

| | coffee | astronaut |
|---|---|---|
| Robust capacity | 26 KB | 26 KB |
| Standard capacity | 1.76 MB | 1.76 MB |
| Frames modified | 24 | 24 |
| PSNR (modified frames) | 42.7 dB | 42.8 dB |
| Encode time | 24–31 s | 24 s |
| FFV1 output size | 0.51 GB | 0.46 GB |
| Decode (FFV1 / CRF 18 / CRF 23) | ok / ok / ok, 17–21 s | ok / ok / ok, 17–21 s |
| Peak memory | 0.36 GB | 0.37 GB |

Headers cost a fixed number of blocks per frame, so capacity per frame grows
faster than the pixel count: at 640×480 Robust holds 5.4 bytes/frame, at
1080p 52 bytes/frame.

## Notes for step 5 (UI)

- A 20 s 1080p FFV1 output is about 0.5 GB. Streamlit's default upload limit
  is 200 MB, so decrypting such a file needs `server.maxUploadSize` raised in
  `.streamlit/config.toml`.
- Encode and decode take a few seconds at 640×480 (15–30 s at 1080p). `encode` and `decode` accept a `progress(fraction, stage)` callback for a progress bar.
- Robust needs at least ~480×360; below that `encode` raises "too small" and `max_text_bytes` returns 0. 240p is out of scope for Robust.

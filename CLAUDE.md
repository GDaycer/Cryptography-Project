# Secure Video Share System

University cryptography project (COM0430): hide a password-encrypted text message inside a video so it survives compression. Python + Streamlit.

The full design is in `docs/design.md`. Read it before starting any new module. The decisions below are fixed; do not change them without asking.

## Fixed decisions

- **Ciphers:** AES-256-GCM and ChaCha20-Poly1305 only, from the `cryptography` library. Both behind one interface in `crypto/ciphers.py`. No ECB, CBC or RSA.
- **Key derivation:** Argon2id (`argon2-cffi`), 32-byte key, ~64 MB memory, 3 passes. Salt (16 B) and nonce (12 B) always from `secrets.token_bytes`. Never `random`, never a fixed salt or nonce, never reuse a nonce.
- **Container format** (big-endian), header passed to the cipher as AAD:
  ```
  MAGIC(4) | VERSION(1) | ALG_ID(1) | SALT(16) | NONCE(12) | LEN(4) | CIPHERTEXT | TAG(16)
  ```
  Plaintext is zlib-compressed before encryption. Fixed overhead is 54 bytes.
- **Hiding method:** DCT + dithered QIM on the Y channel (YCrCb), 8×8 blocks, 1 bit per block in coefficient (3,3), step size Δ an integer 4–64 (default 26; see `docs/step3_findings.md`). The decoder detects Δ and the level itself. Not pixel LSB: the text must survive H.264 re-encoding.
- **Robustness:** Reed-Solomon (`reedsolo`, 32 parity per 255) → stream striped byte-wise over K chunks, each chunk = data + trailer (K, length) + CRC32 → each frame carries one chunk copy + a frame header (index, copy, CRC-16) repeated inside the frame → rounds of K frames, chunk order shuffled per round, each copy at a different block order → decoder soft-combines all copies *before* any CRC, assigns header-less frames by schedule and correlation, and uses soft-decision erasures in RS. Details in `docs/step4_notes.md`.
- **Robustness level:** a user setting that fixes the number of copies per bit, trading capacity for survival: *Standard* (1 copy; FFV1 output only, ~500 B/frame at 640×480) and *Robust* (64 copies: 8 per frame × 8 frames; survives H.264 re-encoding up to CRF 23, ~5.4 B/frame). CRF 28+ is the documented breaking point.
- **Quality targets:** PSNR ≥ 40 dB and mean SSIM ≥ 0.95.
- **Output:** AVI with FFV1 (lossless codec) in YUV 4:4:4, limited range, BT.601, via ffmpeg from `imageio-ffmpeg`; original audio muxed back in. Not RGB: VLC shows FFV1 RGB with a yellowish cast. The BGR→YUV step rounds by ≤ 2 levels, which flips no hidden bits. Modify only as many frames as the payload needs.
- **Errors:** every decryption or extraction failure raises one error type and the UI shows only "Wrong password or corrupted data." Never reveal which step failed, never return partial plaintext.

## Structure

```
app.py              Streamlit: Encrypt, Decrypt, Tests tabs
core/pipeline.py    encode(video, text, pw, alg) / decode(video, pw) — the only entry points UI and tests use
crypto/             keygen.py, ciphers.py, container.py
stego/              dct_qim.py, ecc.py, video_io.py
scenarios/          one module per test a–h + samples.py (synthetic MP4/MKV/AVI clips, fixed seed)
metrics/            quality.py (PSNR, SSIM, BER), histogram.py, perf.py, nist_sp800_22.py, key_tests.py
third_party/        nist80022: NIST SP 800-22 tests (MIT), two bugs fixed; see its PATCHES.md
tests/              pytest unit tests
results/            CSV + PNG outputs (gitignored)
```

## Conventions

- Python 3.11+, type hints, docstrings on public functions.
- Keep Streamlit code in `app.py` only; all logic lives in importable modules so tests can run without the UI.
- Crypto timing is measured separately from embedding timing (test d; the Encrypt tab shows both times).
- Every module gets pytest unit tests before the next layer is built on it.
- Test scenarios show results in the UI and export them as CSV and PNG.

## Commands

```
pip install -r requirements.txt
streamlit run app.py
pytest
```

## Build order

1. Project skeleton, `requirements.txt`.
2. `crypto/` with unit tests.
3. DCT-QIM prototype on single frames: verify bits survive H.264 re-encoding before building further. Tune Δ and the coefficient here. **Done:** results in `docs/step3_findings.md`; target range revised to CRF 18–23.
4. `stego/ecc.py`, `stego/video_io.py`, `core/pipeline.py`. **Done:** see `docs/step4_notes.md`.
5. Tabs 1 and 2. **Done** (`.streamlit/config.toml` raises the upload limit for large FFV1 files).
6. Test scenarios a–g and Tab 3. **Done:** results and findings in `docs/step6_results.md`.
7. Test h (generated keys). **Done:** uniqueness (duplicates, pairwise Hamming distance) and unpredictability (avalanche, strict avalanche criterion) in `metrics/key_tests.py`; randomness with NIST SP 800-22, engine checked against NIST STS 2.1.2 in `tests/test_nist_sp800_22.py`.

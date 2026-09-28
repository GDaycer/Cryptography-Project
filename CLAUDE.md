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
- **Hiding method:** DCT + QIM on the Y channel (YCrCb), 8×8 blocks, 1 bit per block in coefficient (3,3), step size Δ configurable (default 26; see `docs/step3_findings.md`). Not pixel LSB: the text must survive H.264 re-encoding.
- **Robustness:** Reed-Solomon (`reedsolo`) → split into K chunks, each frame carries one chunk + a header (index, K, CRC32) repeated many times inside the frame → chunks repeat cyclically across frames, each copy with a different block order → decoder combines header copies within a frame, then combines chunk copies across frames *before* checking the CRC (never skip frames on a per-frame CRC: after re-encoding almost every frame fails it).
- **Robustness level:** a user setting that fixes the number of copies per bit, trading capacity for survival: *Standard* (FFV1 output only, near-full capacity) and *Robust* (survives H.264 re-encoding up to CRF 23). CRF 28+ is the documented breaking point.
- **Quality targets:** PSNR ≥ 40 dB and mean SSIM ≥ 0.95.
- **Output:** AVI with FFV1 (lossless) via ffmpeg from `imageio-ffmpeg`; original audio muxed back in. Modify only as many frames as the payload needs.
- **Errors:** every decryption or extraction failure raises one error type and the UI shows only "Wrong password or corrupted data." Never reveal which step failed, never return partial plaintext.

## Structure

```
app.py              Streamlit: Encrypt, Decrypt, Tests tabs
core/pipeline.py    encode(video, text, pw, alg) / decode(video, pw) — the only entry points UI and tests use
crypto/             keygen.py, ciphers.py, container.py
stego/              dct_qim.py, ecc.py, video_io.py
scenarios/          one module per test a–g + samples.py (synthetic MP4/MKV/AVI clips, fixed seed)
metrics/            quality.py (PSNR, SSIM, BER), histogram.py, perf.py
tests/              pytest unit tests
results/            CSV + PNG outputs (gitignored)
```

## Conventions

- Python 3.11+, type hints, docstrings on public functions.
- Keep Streamlit code in `app.py` only; all logic lives in importable modules so tests can run without the UI.
- Crypto timing is measured separately from embedding timing (tests d and e).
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
4. `stego/ecc.py`, `stego/video_io.py`, `core/pipeline.py`.
5. Tabs 1 and 2.
6. Test scenarios a–g and Tab 3.

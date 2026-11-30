# Secure Video Share System — Design Plan

COM0430 Cryptography, 2026–2027 Fall project.

## 1. Overview

The system hides a password-encrypted text message inside a video so that it survives later compression. It is built in Python with a Streamlit UI.

Key design decisions:

- **Ciphers:** AES-256-GCM and ChaCha20-Poly1305, both authenticated (AEAD) and padding-free.
- **Key generation:** Argon2id derives the key from the user's password plus a CSPRNG salt from Python's `secrets` module.
- **Hiding method:** DCT-domain embedding with Quantization Index Modulation (QIM) on the brightness (Y) channel, chosen because the text must survive compression.
- **Robustness:** Reed-Solomon error correction plus chunks repeated across frames and combined by voting. A robustness level setting trades capacity for surviving re-encoding up to CRF 23.
- **Input / output:** MP4, MKV or AVI in; AVI out, encoded with the lossless FFV1 codec, original audio kept.
- **UI:** three tabs — Encrypt, Decrypt, Tests.

## 2. Cryptography

AES-256-GCM and ChaCha20-Poly1305 are used because neither makes any test scenario harder. Both come from Python's `cryptography` library and sit behind one shared interface: `encrypt(key, nonce, plaintext, aad) -> ciphertext`. The caller supplies a fresh CSPRNG nonce because the nonce is part of the container header, which is itself the AAD.

### Why this pair

| Property | AES-256-GCM | ChaCha20-Poly1305 | Test it helps |
| --- | --- | --- | --- |
| Authentication | Built in (GCM tag) | Built in (Poly1305 tag) | c. Incorrect key: a wrong key fails cleanly, nothing leaks |
| Padding | None | None | f. Capacity: ciphertext = plaintext + 16 bytes, exact math |
| Speed source | Hardware (AES-NI) | Pure software | d. Performance: a real contrast to measure |
| Key / nonce size | 256-bit / 96-bit | 256-bit / 96-bit | Same header layout for both |

Rejected options: ECB and CBC (they leak patterns or need padding) and RSA (it cannot encrypt large text directly).

### Key generation

1. Create a 16-byte salt and a 12-byte nonce with `secrets.token_bytes` (CSPRNG).
2. Derive a 32-byte key: `key = Argon2id(password, salt)`, about 64 MB of memory and 3 passes (`argon2-cffi`).
3. Make a fresh salt and nonce on every encryption, so a password never reuses a key/nonce pair.

### Container format

These are the exact bytes hidden in the video (big-endian integers):

```
MAGIC(4) | VERSION(1) | ALG_ID(1) | SALT(16) | NONCE(12) | LEN(4) | CIPHERTEXT | TAG(16)
```

- The header is passed to the cipher as associated data (AAD), so tampering with it also fails decryption.
- `ALG_ID` records the cipher, so the Decrypt tab detects it automatically.
- The text is zlib-compressed before encryption to raise effective capacity.
- Fixed overhead: 54 bytes per message.

## 3. Hiding method

The encrypted container is hidden in DCT coefficients of the brightness channel, because pixel LSB embedding would not survive compression. Error correction and repetition across frames make it survive re-encoding and frame loss.

### Embedding

1. Convert each frame to YCrCb and use only the Y (brightness) channel. H.264 keeps Y better than the colour channels, which it downsamples.
2. Split Y into 8×8 blocks and apply the DCT to each block (vectorized `cv2.dct`).
3. Embed 1 bit per block in the mid-frequency coefficient (3,3) with dithered QIM:
    - The coefficient is snapped to an even or odd multiple of a step size Δ, depending on the bit, shifted by a fixed pseudo-random per-block offset (the dither). Without the dither, blocks that H.264 flattens always read as 0; with it they read as random bits, which averaging removes.
    - Δ is the strength setting: higher Δ survives compression better but lowers PSNR and SSIM. Default Δ = 26, the largest step meeting mean SSIM ≥ 0.95 (PSNR ≈ 41.7 dB). Tuning results are in `docs/step3_findings.md`.
    - Mid frequencies survive compression better than high ones and are less visible than low ones.
4. Apply the inverse DCT, round and clip to 0–255, and convert back to BGR.

### Error correction and frame-loss resilience

- **Reed-Solomon** (`reedsolo`), 32 parity bytes per 255-byte codeword. This is essential: AEAD rejects even one wrong bit, so every error must be fixed before decryption.
- **Chunking:** the RS stream is striped byte by byte over K chunks, so a lost chunk costs only a few bytes of every codeword. Each chunk carries a trailer (K, stream length) and a CRC32.
- **Frame header:** each frame carries one chunk copy plus a small header (chunk index, copy number, CRC-16), repeated many times inside the frame, because after re-encoding 10–30 % of raw bits are wrong.
- **Repetition:** frames come in rounds of K; each round carries one copy of every chunk, in an order shuffled per round (otherwise K could line up with the encoder's I/P/B pattern and some chunks would only ever sit on B-frames). The decoder soft-combines all copies of each chunk and only then checks the CRC.
- **Robustness level:** the number of copies per bit is a user setting. *Standard* (1 copy) is for the FFV1 output as saved, at near-full capacity. *Robust* (8 copies per frame × 8 frames = 64) survives H.264 re-encoding up to CRF 23 at about 1/90 of the capacity.
- **Interleaving** spreads each chunk's bits across the frame, so a damaged region causes scattered, correctable errors. Each copy of a chunk uses a different block order, because copies at the same position in neighbouring frames fail together.

### Extraction

1. Read each frame's Y channel, apply the DCT, and turn each block's coefficient into a soft value (how close it is to the 0-grid or the 1-grid).
2. Find Δ and the robustness level: try each candidate and keep those under which frame headers validate.
3. Assign frames to chunk copies: by header where it validates; otherwise by the schedule when no frame was dropped in between, or by correlating the frame with each possible chunk.
4. Sum the soft values of all copies, check each chunk's CRC, then Reed-Solomon decode, marking the least confident bytes as erasures if needed.
5. Parse the container header, derive the key with Argon2id, and decrypt.

### Capacity

A 640×480 frame has 4,800 blocks, so about 600 raw bytes per frame. At the Standard level about 500 bytes per frame remain after headers and Reed-Solomon; at the Robust level about 5.4 bytes per frame (a 10-second clip at 25 fps holds about 1.3 KB of text). The exact figures are measured in test f. The Encrypt tab shows the maximum text length for the uploaded video.

### Output

- Container: AVI with the FFV1 lossless codec, so saving the file adds no damage.
- The original audio is muxed back in with ffmpeg, as 16-bit PCM.
- FFV1 stores the frames as YUV 4:4:4 (limited range, BT.601), the layout players expect. An earlier RGB (`bgr0`) output was bit-exact, but VLC displayed it with a yellowish cast. The BGR→YUV conversion rounds pixels by at most 2 levels (0.4 on average), which flips no hidden bits; all tests pass on this output.
- Only as many frames as the payload needs are modified, to keep encryption fast.

## 4. System architecture

One pipeline module does all encoding and decoding; the UI and the test scenarios both call it, so tests exercise exactly the code users run.

```
app.py                     Streamlit UI: Encrypt, Decrypt, Tests tabs
  ├─> core/pipeline.py     encode(video, text, pw, alg) / decode(video, pw)
  │     ├─> crypto/        keygen.py (Argon2id + CSPRNG), ciphers.py (AES-GCM, ChaCha20), container.py (header format)
  │     └─> stego/         dct_qim.py (DCT + QIM embed), ecc.py (Reed-Solomon, chunking, voting), video_io.py (OpenCV + ffmpeg)
  └─> scenarios/           7 test scenarios a–g, samples.py (generates MP4/MKV/AVI clips)
        ├─> core/pipeline.py
        └─> metrics/       quality.py (PSNR, SSIM, BER), histogram.py (chi-square, KL), perf.py (psutil, tracemalloc)
tests/                     pytest unit tests per module
results/                   CSV + PNG exports for the report
```

### Libraries

| Library | Used for |
| --- | --- |
| streamlit | UI |
| cryptography | AES-256-GCM, ChaCha20-Poly1305 |
| argon2-cffi | Argon2id key derivation |
| opencv-python, numpy | Frame reading/writing, DCT |
| imageio-ffmpeg | Bundled ffmpeg: FFV1 output, audio mux, re-encoding in tests |
| reedsolo | Reed-Solomon error correction |
| scikit-image | SSIM |
| psutil | CPU time in the performance test |
| pandas, matplotlib | Result tables and charts (the same figure is shown in the app and exported as PNG) |

## 5. User interface

### Tab 1: Encrypt

1. Choose the cipher: AES-256-GCM or ChaCha20-Poly1305 (radio button).
2. Choose the robustness level: Robust (default) or Standard.
3. Upload an MP4, MKV or AVI video. The tab shows the maximum text length for this video and level, or warns if the resolution is too small for Robust.
4. Enter the secret text and the password (no need to enter it twice). An "Advanced" section sets Δ.
5. Click Encrypt. A progress bar runs through key derivation, encryption and embedding.
6. A summary shows encryption time, embedding time, PSNR and the number of frames changed.
7. Download the stego video as .avi.

The message, password and Δ are in a form, so the button submits them together (Streamlit otherwise commits a typed value only on Enter or blur, which can swallow the first click).

### Tab 2: Decrypt

1. Upload the stego video. AVI, MP4 and MKV are accepted, so a recompressed copy also works.
2. Enter the password. The cipher is read from the header, so the user does not choose it.
3. Click Decrypt. A progress bar runs through reading the video, finding the message, error correction and decryption. On success the text is shown with a copy button.
4. Any failure (wrong password, damaged data, no hidden message) shows one generic message: "Wrong password or corrupted data."

### Tab 3: Tests

- **Video source:** built-in generated samples (MP4, MKV, AVI) by default, or an uploaded video.
- **One section per test (a–g):** a Run button, parameter inputs, a results table and charts.
- **Export:** each result is shown in the UI and saved to `results/` as CSV and PNG for the report.

## 6. Test scenarios

| Test | Method | Measured output | Pass criterion |
| --- | --- | --- | --- |
| a. Accuracy | Payloads of 16 B, 1 KB, 10 KB and max capacity × input formats MP4, MKV, AVI × both ciphers | Pass/fail matrix | Decrypted text identical to the original |
| b. Degradation | Re-encode the stego video with H.264 at CRF 18, 23, 28, 35 and with MJPEG. Drop 1–20% of frames. Flip random bytes in the file. | Raw BER before error correction; recovery success per condition | Robust level: text recovered at CRF 18 and 23; the breaking point (expected CRF 28) is reported |
| c. Incorrect key | Wrong, near-miss (1 character off) and empty passwords. Tampered header or ciphertext. | Error message, output content, response time | One generic error; no partial plaintext; similar response times |
| d. Performance | Crypto only (no embedding), payloads 1 KB to 10 MB, averaged over N runs | Throughput (MB/s), CPU time (psutil), peak memory (tracemalloc) | Comparison chart, AES vs ChaCha20 |
| e. Visual quality | Original vs stego, frame by frame | PSNR, SSIM, BER; encryption time vs embedding time | Target PSNR ≥ 40 dB, mean SSIM ≥ 0.95 |
| f. Capacity | Sweep payload fill (10–100%) and Δ | PSNR/SSIM curves vs payload size | Largest payload still meeting the quality targets |
| g. Histogram | Y and RGB histograms, original vs stego | Overlay plots, chi-square distance, KL divergence, histogram intersection | No visible or statistically suspicious deviation |

Notes:

- Crypto time is measured separately from embedding time: test d times the ciphers alone, and the Encrypt tab reports both times. Embedding dominates and would otherwise hide the AES vs ChaCha20 difference.
- Test b measures BER both before and after error correction, which shows how much of the robustness comes from Reed-Solomon and voting.
- Built-in samples are generated synthetically at a fixed seed, so results are repeatable between runs: a 10 s, 640×480 pan across photos bundled with scikit-image, as MP4, MKV and AVI.
- Test c also reports a video with no hidden message; it answers faster (nothing to combine) and is outside the timing criterion, since the unkeyed embedding lets anyone with the software check for a message anyway.
- Test g compares against a mild H.264 CRF 18 re-encode of the original as a baseline for "statistically suspicious", and reports histogram roughness (see `docs/step6_results.md`).
- Results of the default runs are summarised in `docs/step6_results.md`.

## 7. Risks, limitations and assumptions

### Risks and limitations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Very low bitrate (CRF 35+) | Extraction may fail | Tune Δ and redundancy; report the breaking point as a limitation |
| Resizing, cropping, frame-rate change | Block grid or frame order is lost | Out of scope; stated as a limitation |
| Slow Python DCT on long videos | Long encode times | Vectorized `cv2.dct`; modify only the frames the payload needs |
| Large FFV1 files | Big downloads | Acceptable for a demo; MJPEG AVI as an optional fallback |
| Clipping at pixel values 0 and 255 | Bit errors in very dark or bright blocks | Error correction absorbs them; optionally skip saturated blocks |

### Assumptions

- The original audio is kept in the output .avi.
- Argon2id is used for key derivation (confirmed).
- Only as many frames as the payload needs are modified.
- Input video resolution and frame rate are preserved when the stego video is recompressed.

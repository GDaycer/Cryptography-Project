# Build step 6: test scenarios a–g

Each test is a module in `scenarios/` returning a table, charts and a
verdict. The Tests tab runs them with editable parameters, shows the results
and offers every CSV and PNG for download; they are also written to
`results/` (gitignored). The built-in samples (`scenarios/samples.py`) are a
10 s, 640×480 pan across photos bundled with scikit-image, with a moving
textured square, light noise and a 440 Hz tone, generated from a fixed seed
as MP4 (H.264), MKV (H.264) and AVI (MJPEG).

Results below: default parameters on the built-in samples (Robust level
unless noted), one run on the 4-core development container.

| Test | Result | Verdict |
|---|---|---|
| a. Accuracy (Standard) | 24 / 24 pass | 16 B, 1 KB, 10 KB and max capacity (~50 KB) × MP4/MKV/AVI × both ciphers all decode exactly |
| b. Degradation | pass | Recovered after CRF 18 and 23, MJPEG, 1–20 % frame loss, 10 and 100 flipped bytes. Lost at CRF 28, CRF 35 and 1,000 flipped bytes. Breaking point CRF 28 |
| c. Incorrect key | pass | All 6 failure cases give only the generic message and no text; password and tampering cases within ×1.29 of each other's time |
| d. Performance | (comparison) | At 10 MB: AES-256-GCM ~2,100 MB/s, ChaCha20-Poly1305 ~1,400 MB/s (AES-NI). Argon2id ~90 ms per message |
| e. Visual quality | pass | Mean PSNR 42.7 dB, SSIM 0.972, extraction BER 0 % over 96 frames; encryption 92 ms vs embedding 20 s |
| f. Capacity | pass | Max 1,338 bytes (container) in 10 s. Δ 16, 26 and 32 meet the targets on every modified frame; Δ 40 does not |
| g. Histogram | (informational) | Overlap 91–97 % per channel; the Y "comb" of the H.264 source is smoothed (see below) |

## Findings worth reporting

- **Test b: raw vs combined BER.** At CRF 23, 23 % of raw bits are wrong, yet
  after combining the 64 copies no chunk bit is: repetition and soft
  combining do almost all the work, Reed-Solomon mops up. At CRF 28 about 6 %
  of combined bits are still wrong, beyond Reed-Solomon's reach.
- **Test b: flipped bytes.** FFV1 is fragile to byte damage: a flipped byte
  corrupts the rest of its slice. 100 flips are survived thanks to the copies
  in other frames; 1,000 are not. (Frame loss is harmless up to 20 %.)
- **Test c: "no hidden message" answers faster** (0.7 s vs ~1.8 s) because
  there is nothing to combine. It is reported but excluded from the timing
  criterion: the embedding is not keyed, so anyone with this software can
  check a video for a message anyway. Hiding the message's *presence* from
  someone who has the software would need a keyed layout (future work).
- **Test g: histogram comb** (the test reports its numbers without a pass/fail verdict). Frames decoded from H.264 store luma in 16–235
  and stretch it to 0–255, which leaves a regular comb in the Y histogram
  (roughness 0.25). Embedding adds small, varied changes to every block and
  smooths it (roughness 0.05). The histograms overlap 91–97 % and look the
  same, but a histogram-based steganalysis tool could notice the missing comb.
  After the stego video is re-encoded to H.264 the comb returns.
- **Test f:** quality per modified frame depends only on Δ; whole-video
  quality falls as the payload modifies more frames. At Δ = 32 all targets
  are still met on this content, with a smaller margin than the default 26.

## Notes

- The pipeline gained `embed_payload` (hide raw bytes, used to hide tampered
  containers in test c), per-frame statistics (`detailed=True`, test e), and
  `raw_bits` / `combined_chunks` (BER before and after combining, test b).
- `metrics/perf.measure` repeats fast operations until a run lasts 50 ms,
  since psutil counts CPU time in ~10 ms ticks.
- Charts are matplotlib: the figure shown in the app is the PNG exported.
  plotly was removed from the requirements.
- Full default runs take about 10 minutes in total; tests a, b and f take
  the longest (2–4 minutes each).

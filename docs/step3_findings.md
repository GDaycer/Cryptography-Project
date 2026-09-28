# Build step 3: DCT-QIM prototype findings

Goal (from `CLAUDE.md`): verify that bits embedded with DCT + QIM survive H.264
re-encoding at CRF 18–28, and tune Δ and the coefficient, before building on it.

Reproduce with `python -m experiments.qim_sweep` (≈6 min on 4 cores). Output:
`results/qim_sweep.csv`, `results/qim_sweep_summary.csv`, `results/qim_sweep.png`.

## Setup

- 5 clips of 12 frames at 640×480: four real photos from scikit-image
  (astronaut, coffee, chelsea, rocket) and one synthetic texture, each with a
  slow pan so the encoder produces genuine P/B frames.
- Every block of every frame carries a random bit (4,800 bits/frame).
- Re-encoded with libx264 (preset medium, yuv420p) at CRF 18, 23, 28, decoded,
  bits read back. BER is the **raw** error rate, before any error correction.
- Frame 0 of each x264 stream is an I-frame; the rest are P/B frames. A
  re-encoder inserts an I-frame only every ~250 frames or at scene cuts, so the
  **P/B-frame BER is the number that matters** for real recompressed videos.
- Swept: coefficients (1,1) (1,2) (2,1) (2,2) (2,3) (3,2) (3,3) (3,4) ×
  Δ = 8, 12, 16, 20, 24, 32, 40.

## Results

### Quality cost (independent of coefficient)

| Δ | 8 | 12 | 16 | 20 | 24 | 32 | 40 |
|---|---|---|---|---|---|---|---|
| PSNR (dB) | 51.9 | 48.6 | 46.1 | 44.0 | 42.5 | 39.9 | 37.9 |
| SSIM | 0.996 | 0.991 | **0.984** | 0.974 | 0.965 | 0.939 | 0.909 |

PSNR matches theory (QIM error is uniform in [−Δ, Δ], so pixel MSE ≈ Δ²/192).
**SSIM is the binding target:** SSIM ≥ 0.98 allows Δ ≤ ~17, whereas PSNR ≥ 40 dB
would allow Δ ≤ ~32. At Δ = 16 the worst clip is at 0.976.

### Raw BER at Δ = 16

| Coefficient | I-frame CRF 18 | CRF 23 | CRF 28 | P/B CRF 18 | CRF 23 | CRF 28 |
|---|---|---|---|---|---|---|
| (1,1) | 0.019 | 0.153 | 0.257 | 0.204 | 0.399 | 0.466 |
| (2,3) | 0.027 | 0.160 | 0.255 | 0.232 | 0.405 | 0.489 |
| **(3,3)** | 0.020 | 0.102 | 0.328 | **0.210** | **0.353** | 0.485 |
| (3,4) | 0.032 | 0.074 | 0.358 | 0.231 | 0.378 | 0.496 |

Without compression (FFV1 output) BER is 0.1–0.4 %, all from clipping in
near-black or near-white blocks (a risk the design already lists).

The coefficient matters much less than Δ and CRF. (3,3) is the best or close to
it in the P/B frames at the Δ values allowed by the quality target.

## Why the errors happen

Extra one-off experiments (not committed) established:

1. **Colour conversion is not the cause.** Through lossless x264 (4:2:0 chroma,
   limited-range luma), BER stays at the no-codec level.
2. **H.264 shrinks coefficients.** Fitting decoded against embedded
   coefficients gives a gain of 0.84–0.88 in I-frames at CRF 23, falling to
   0.32–0.40 in P/B frames at CRF 28. A "1" stored at an odd multiple of Δ decays
   toward an even multiple, so errors are lopsided: at CRF 28, 57–78 % of 1-bits
   flip against 1–12 % of 0-bits.
3. **P/B frames are much worse than I-frames**, because the random bit pattern
   is a residual that the encoder spends few bits on.

## Alternatives tried and rejected

| Idea | Result |
|---|---|
| Decoder-side gain estimation (rescale Δ per frame) | Helps only I-frames at CRF 28 (0.27 → 0.13); P/B frames unchanged |
| Sign modulation (bit = sign of coefficient, margin T) | No better than QIM at equal PSNR |
| Larger Δ on a subset of blocks, same quality | Marginal at CRF 23, worse at CRF 18 |
| Soft combining of copies instead of majority vote | Large gain when one noisy frame has many copies (CRF 28, 9 copies: 0.079 → 0.016); otherwise about the same as majority vote |

## Repetition works, with caveats

Combining R copies of each bit (Δ = 32, CRF 23):

- Copies spread across blocks **inside one frame** are nearly independent:
  9 copies bring the I-frame BER to 0.
- Copies at the **same block position in consecutive frames** have correlated
  errors, because the content is almost the same. Shuffling the block positions
  per copy fixes this (12 frames × 9 copies: BER 0.0026 → 0.0000).

## Recommendation

- **Coefficient (3,3), Δ = 16**, embedding in every block (Δ later raised to 26,
  see below). Δ stays configurable.
- **CRF 28 is the breaking point** within the quality targets (P/B BER ≈ 0.49).
  Report it as the limitation in test b.
- **CRF 18–23 is recoverable, but only with far more redundancy than the design
  assumes.** At P/B BER 0.21 (CRF 18) and 0.35 (CRF 23), a hard majority vote
  needs very roughly 40 and 160 copies per bit to reach ~10⁻³ before
  Reed-Solomon. That is about 15 bytes/frame at CRF 18 and 4 bytes/frame at
  CRF 23: a 10 s clip at 25 fps holds a few KB at CRF 18 and under 1 KB at CRF 23.
  The FFV1 output itself (no recompression) needs almost no redundancy.

## Decisions taken after this step

- **Quality target relaxed to mean SSIM ≥ 0.95** (PSNR ≥ 40 dB unchanged). A follow-up
  run with coefficient (3,3) chose **Δ = 26**:

  | Δ | PSNR | SSIM mean | SSIM worst clip | P/B BER CRF 18 | CRF 23 | CRF 28 |
  |---|---|---|---|---|---|---|
  | 16 | 45.7 | 0.982 | 0.976 | 0.212 | 0.358 | 0.486 |
  | 24 | 42.1 | 0.961 | 0.947 | 0.101 | 0.216 | 0.419 |
  | **26** | **41.7** | **0.958** | 0.945 | **0.090** | **0.204** | 0.419 |
  | 28 | 40.8 | 0.949 | 0.930 | 0.075 | 0.178 | 0.387 |

  At CRF 23 this needs roughly 4× fewer copies per bit than Δ = 16. Visual
  trade-off: at 2× zoom a faint fine checkerboard shows in flat areas (dark
  backgrounds, white surfaces, out-of-focus regions); textured areas hide it.
- **Target range is CRF 18–23**; CRF 28 is reported as the breaking point.
- The three points below were accepted and are now in `CLAUDE.md` and
  `docs/design.md`.

## Consequences for step 4

1. **Redundancy has to be a setting**, not a constant: e.g. a robustness level
   ("lossless only" / "survives CRF 18" / "survives CRF 23") that trades
   capacity for survival. The capacity meter in the Encrypt tab depends on it.
2. **The per-frame "RS header + CRC, skip frames whose CRC fails" plan will not
   work after recompression**: at 20–35 % raw BER almost every frame's CRC
   fails, so nothing is left to vote on. The chunk header needs heavy repetition
   inside the frame, or copies must be combined across frames before any CRC
   check.
3. **Repeated copies need different block positions** (e.g. an interleaver
   seeded by copy number) so their errors are independent.

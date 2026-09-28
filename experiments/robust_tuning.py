"""Build step 4: choose the Robust level's copy counts.

Each candidate Level is used to hide a ~600-byte container in panning clips of
real photos. The FFV1 output is re-encoded with H.264 at CRF 18, 23 and 28 and
decoded with the known level and step size. Besides success, the run records
how many frames had a readable frame header and the most bytes Reed-Solomon
had to correct in one codeword (the safety margin).

Run from the repo root::

    python -m experiments.robust_tuning

Writes ``results/robust_tuning.csv``.
"""

import itertools
import secrets
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from core import pipeline
from crypto.ciphers import Algorithm
from experiments.qim_sweep import H, W, panning_clip, source_images
from stego import dct_qim, ecc, video_io
from stego.ecc import Level

RESULTS = Path("results")
N_FRAMES = 150
CRFS = [18, 23, 28]
DELTA = int(dct_qim.DEFAULT_DELTA)

CONFIGS = {  # Level(id, name, header_copies, bit_copies, frame_copies)
    "R8 M4 H24": Level(2, "Robust", 24, 8, 4),
    "R8 M8 H24": Level(2, "Robust", 24, 8, 8),  # chosen: stego.ecc.ROBUST
}
PAYLOADS_PER_CLIP = 3


def write_source(frames: list[np.ndarray], path: Path) -> None:
    """Write the clip as a high-quality H.264 MP4, like a typical input video."""
    cmd = [video_io.FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", "25", "-i", "-", "-c:v", "libx264", "-crf", "16",
           "-pix_fmt", "yuv420p", str(path)]  # fmt: skip
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)


def decode_known(path: Path, level: Level, n_modified: int) -> dict:
    """Decode with a known level and step size; return diagnostics."""
    coeffs = [dct_qim.coefficients(f) for f in video_io.read_frames(path)]
    lay = ecc.layout(len(coeffs[0]), level)
    dither = ecc.dither(len(coeffs[0]))
    asm = ecc.Assembler(lay)
    for c in coeffs:
        asm.add(dct_qim.soft_bits(c, DELTA, dither))
    try:
        asm.result()
        ok = True
    except ecc.ExtractionError:
        ok = False
    stats = asm.stats
    return {"ok": ok, "header_rate": stats.get("frames_by_header", 0) / n_modified,
            "frames_assigned": asm.frames_used / n_modified,
            "chunks_bad_crc": stats.get("chunks_bad_crc", np.nan),
            "chunks_missing": stats.get("chunks_missing", np.nan),
            "bytes_corrected": stats["bytes_corrected"] / stats["codewords"] if ok else np.nan}


def run_clip(name: str, image: np.ndarray) -> list[dict]:
    """Every config and CRF on one clip."""
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "src.mp4"
        write_source(panning_clip(image, N_FRAMES), src)
        for trial, (label, level) in itertools.product(range(PAYLOADS_PER_CLIP), CONFIGS.items()):
            text = secrets.token_hex(560)  # ~600-byte container after zlib
            res = pipeline.encode(src, text, "pw", Algorithm.AES_256_GCM, tmp / "s.avi", level, DELTA)
            for crf in CRFS:
                video_io.reencode_h264(res.output, tmp / "r.mp4", crf)
                row = decode_known(tmp / "r.mp4", level, res.frames_modified)
                rows.append({"clip": name, "trial": trial, "config": label, "crf": crf,
                             "frames_modified": res.frames_modified, **row})  # fmt: skip
            print(f"{name:10s} {label:11s} " + " ".join(
                f"CRF{r['crf']}={'ok' if r['ok'] else 'FAIL'}" for r in rows[-3:]), flush=True)  # fmt: skip
    return rows


def main() -> None:
    """Command-line entry point."""
    with ProcessPoolExecutor() as pool:
        futures = [pool.submit(run_clip, n, img) for n, img in source_images().items()]
        df = pd.DataFrame([row for f in futures for row in f.result()])
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "robust_tuning.csv", index=False)
    summary = df.groupby(["config", "crf"]).agg(
        success=("ok", "mean"), header_rate=("header_rate", "mean"),
        assigned=("frames_assigned", "mean"),
        bad_crc=("chunks_bad_crc", "mean"), corrected_per_cw=("bytes_corrected", "max"),
        frames=("frames_modified", "first"))  # fmt: skip
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()

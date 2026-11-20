"""Rough per-clip noise screen (no model, CPU). Numbers only; output is a private per-clip file (mode 600).

For each clip (16 kHz mono after resampling), 25 ms frames, 10 ms hop:
  - floor_db:  10th-percentile frame energy (the quiet parts = background)
  - peak_db:   95th-percentile frame energy (the loud parts = speech)
  - snr_db:    peak_db - floor_db  (rough SNR; low = speech barely above the background)
  - flat:      spectral flatness of the quietest 20% of frames (near 1 = broadband hiss/static, near 0 = tonal or silent)
  - clip_frac: share of samples at |x| >= 0.99 (clipping)
This is a screen, not a calibrated SNR. Model-based estimators (e.g. Brouhaha, DNSMOS) would be the next step.

    python -I scripts/noise_screen.py --clips <list.jsonl with clip_id, path> --out <private.jsonl> [--workers 8]
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import soundfile as sf

SR = 16000
CUTS = "/projects/p32576/simron/scratch/orthographic/cuts"   # clips without a path were pre-cut here (precut.py)


def measure(row):
    try:
        path = row.get("path") or os.path.join(CUTS, row["clip_id"] + ".wav")
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as e:  # unreadable file: report, do not stop
        return {"clip_id": row["clip_id"], "error": type(e).__name__}
    x = x.mean(1)
    clip_frac = float(np.mean(np.abs(x) >= 0.99))
    if sr != SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    n, h = 400, 160
    if len(x) < n * 4:
        return {"clip_id": row["clip_id"], "error": "too_short"}
    fr = np.lib.stride_tricks.sliding_window_view(x, n)[::h] * np.hanning(n)
    e = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-12)
    floor_db, peak_db = np.percentile(e, 10), np.percentile(e, 95)
    q = fr[e <= np.percentile(e, 20)]
    P = np.abs(np.fft.rfft(q, axis=1)) ** 2 + 1e-12
    flat = float(np.mean(np.exp(np.mean(np.log(P), 1)) / np.mean(P, 1)))
    return {"clip_id": row["clip_id"], "floor_db": round(float(floor_db), 2), "peak_db": round(float(peak_db), 2),
            "snr_db": round(float(peak_db - floor_db), 2), "flat": round(flat, 4), "clip_frac": round(clip_frac, 5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.clips, encoding="utf-8")]
    os.umask(0o077)
    with Pool(a.workers) as p, open(a.out + ".tmp", "w") as f:
        for r in p.imap(measure, rows, chunksize=64):
            f.write(json.dumps(r) + "\n")
    os.replace(a.out + ".tmp", a.out)
    os.chmod(a.out, 0o600)
    print(f"{len(rows)} clips measured", flush=True)


if __name__ == "__main__":
    main()
